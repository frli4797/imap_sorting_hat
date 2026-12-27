"""Define versioned embedding inputs independently of cache encodings."""

from dataclasses import dataclass
import hashlib

import numpy as np

LEGACY_INPUT = "body-only-8192"
STRUCTURED_INPUT = "structured-message-v1"
PREVIEW_INPUT = "bounded-preview-v1"
STANDALONE_CHARS = 8192
PREVIEW_CHARS = 6000
PREVIEW_HEADER_BYTES = 4096
PREVIEW_BODY_BYTES = 65536
OPENAI_ENDPOINT = "https://api.openai.com/v1"
MODEL_DIMENSIONS = {
    "text-embedding-ada-002": 1536,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def embedding_text(message, input_format, *, max_chars=None):
    """Format decoded message content using the selected input contract."""
    if input_format == LEGACY_INPUT:
        if not isinstance(message.body, str):
            raise ValueError("The legacy profile requires a decoded message body.")
        return message.body[:STANDALONE_CHARS]
    if input_format == STRUCTURED_INPUT:
        return message.embedding_text()[:STANDALONE_CHARS if max_chars is None else max_chars]
    if input_format == PREVIEW_INPUT:
        return message.embedding_text()[:PREVIEW_CHARS]
    raise ValueError("Unknown embedding input format.")


def has_embedding_input(message, profile):
    """Treat absent legacy bodies as unavailable input."""
    return profile.input_format != LEGACY_INPUT or isinstance(message.body, str)


def embedding_input(message, profile):
    """Return formatted text and its exact-input fingerprint."""
    text = profile.text(message)
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EmbeddingProfile:
    """Identify a supported API, model, input contract and output dimension."""

    input_format: str
    model: str
    dimension: int
    provider: str = "openai"
    endpoint: str = OPENAI_ENDPOINT

    @property
    def id(self):
        """Return the versioned profile key for the canonical endpoint."""
        return f"{self.provider}/{self.input_format}/{self.model}/v1"

    def text(self, message):
        """Use the same formatter for stored content and new full messages."""
        return embedding_text(message, self.input_format)

    def validate_matrix(self, values, count):
        """Validate training and prediction inputs against the declared dimension."""
        matrix = np.asarray(values, dtype="<f8")
        if matrix.shape != (count, self.dimension) or not np.isfinite(matrix).all():
            raise ValueError("Embedding inputs do not match the selected profile.")
        return matrix


PROFILES = {
    profile.id: profile
    for input_format in (LEGACY_INPUT, STRUCTURED_INPUT)
    for model, dimension in MODEL_DIMENSIONS.items()
    for profile in (EmbeddingProfile(input_format, model, dimension),)
}
