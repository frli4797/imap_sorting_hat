"""Count long embedding inputs with the packaged OpenAI tokenizer."""

import gzip
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files

MAX_INPUT_TOKENS = 8192
_CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
# The cl100k_base pattern and ranks are from openai/tiktoken 0.12.0.
# See embedding_data/tiktoken-LICENSE.txt for the upstream license.
_CL100K_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)


@lru_cache(maxsize=1)
def _cl100k():
    """Load verified ranks locally without the SDK's runtime download."""
    from tiktoken import Encoding

    data = gzip.decompress(files("ish").joinpath("embedding_data", "cl100k_base.tiktoken.gz").read_bytes())
    if sha256(data).hexdigest() != _CL100K_SHA256:
        raise ValueError("The packaged embedding tokenizer ranks failed verification.")
    ranks = {b64decode(token): int(rank) for token, rank in map(bytes.split, data.splitlines())}
    return Encoding("cl100k_base", pat_str=_CL100K_PATTERN, mergeable_ranks=ranks, special_tokens={})


def input_token_bound(model, text):
    """Use a cheap upper bound or count the exact ordinary tokens for long inputs."""
    byte_count = len(text.encode("utf-8"))
    if byte_count <= MAX_INPUT_TOKENS:
        return byte_count
    from tiktoken.model import encoding_name_for_model

    if encoding_name_for_model(model) != "cl100k_base":
        raise ValueError("No offline tokenizer is available for the selected embedding model.")
    return len(_cl100k().encode_ordinary(text))
