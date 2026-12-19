"""Keep one recent cache and model per registry account, mailbox and operating mode."""

import hashlib
import json
import os
import pickle
import stat
from bisect import bisect_right

import numpy as np
import sklearn

from .account_mailbox import mailbox_binding
from .model_training import fit_classifier, split_training_data
from .preview_runner import PreviewError

MAX_STATE_BYTES = 64 * 1024 * 1024


class AutomaticState:
    """Reuse a bounded private snapshot; replace it atomically after a complete pass."""

    def __init__(self, registry, account, config, *, dry_run):
        self.profile = (
            1, sklearn.__version__, config["openai_model"],
            hashlib.sha256(os.environ.get("OPENAI_BASE_URL", "").encode()).hexdigest(),
        )
        scope = json.dumps([account, mailbox_binding(config), dry_run])
        digest = hashlib.sha256(scope.encode()).hexdigest()
        self.path = registry.path.with_name(f".{registry.path.name}.automatic-state-{digest}")
        self.previous_texts, self.previous_vectors, self.previous_model, coverage = self._load()
        self.last_source, self.source_positions = coverage
        self.texts = {}
        self.vectors = {}
        self.model = None

    def _load(self):
        """Read only a private operator-owned snapshot from the current profile."""
        empty = ({}, {}, None, ("", {}))
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return empty
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
                raise PreviewError("configuration_invalid")
            if info.st_size > MAX_STATE_BYTES:
                return empty
            try:
                profile, texts, vectors, model, *extra = pickle.load(file)
                coverage = extra[0] if extra else ("", {})
                last_source, positions = coverage
                if isinstance(last_source, str) and isinstance(positions, dict):
                    if profile == self.profile and isinstance(texts, dict) and isinstance(vectors, dict):
                        return texts, vectors, model, coverage
                    return (*empty[:3], coverage)
            except Exception:
                pass  # The snapshot is discretionary and can be rebuilt.
        return empty

    def ordered_sources(self, folders):
        """Resume after the last visited folder, even when LIST order changes."""
        ordered = sorted(set(folders))
        start = bisect_right(ordered, self.last_source)
        self.source_positions = {
            folder: self.source_positions[folder] for folder in ordered if folder in self.source_positions
        }
        return ordered[start:] + ordered[:start]

    def source_position(self, folder, validity, newest):
        """Return the last observed UID and the next older range in this generation."""
        position = self.source_positions.get(folder)
        if isinstance(position, tuple) and len(position) in (2, 3) and position[0] == validity:
            ceiling = position[1]
            # Older snapshots stored only the descending cursor.
            observed = position[-1]
            if type(ceiling) is int and type(observed) is int and 0 <= ceiling <= observed <= newest:
                return observed, ceiling or observed
        return newest, newest

    def advance_source(self, folder, validity, newest, remaining_ceiling):
        """Save the arrival watermark and the next older range."""
        self.last_source = folder
        self.source_positions[folder] = (validity, remaining_ceiling, newest)

    def cached_text(self, folder, validity, uid):
        """Reuse only parsed text from the current UID namespace."""
        key = (folder, validity, uid)
        text = self.previous_texts.get(key)
        return text if isinstance(text, str) else None

    def remember_texts(self, folder, validity, texts):
        """Retain mappings only for the current pass's successfully parsed messages."""
        self.texts.update({(folder, validity, uid): text for uid, text in texts.items() if text is not None})

    def embed(self, texts, embed_missing):
        """Reuse compatible vectors and discard the cache if dimensions disagree."""
        for text in dict.fromkeys(texts):
            vector = self.previous_vectors.get(text)
            if isinstance(vector, np.ndarray) and vector.dtype == float and vector.ndim == 1:
                if vector.size and np.isfinite(vector).all():
                    self.vectors[text] = vector
        missing = [text for text in dict.fromkeys(texts) if text not in self.vectors]
        self.vectors.update(zip(missing, embed_missing(missing), strict=True))
        if len({vector.size for vector in self.vectors.values()}) != 1:
            unique = list(dict.fromkeys(texts))
            self.vectors = dict(zip(unique, embed_missing(unique), strict=True))
        if len({vector.size for vector in self.vectors.values()}) != 1:
            raise PreviewError("embedding_failed")
        return [self.vectors[text] for text in texts]

    def predict(self, vectors, labels, generations, sources):
        """Reuse only a compatible, functional model for the same training inputs."""
        samples = np.asarray(vectors, dtype=float)
        signature = hashlib.sha256(samples.tobytes() + json.dumps(
            [samples.shape, labels, generations], sort_keys=True,
        ).encode()).hexdigest()
        if isinstance(self.previous_model, tuple) and len(self.previous_model) == 2:
            saved_signature, model = self.previous_model
            try:
                if (signature == saved_signature and set(model.classes_) == generations.keys()
                        and model.n_features_in_ == samples.shape[1]):
                    probabilities = self._probabilities(model, sources)
                    self.model = self.previous_model
                    return model, probabilities
            except Exception:
                pass  # Refit if the cached classifier cannot make valid predictions.
        X_train, _, y_train, _ = split_training_data(samples, np.asarray(labels))
        model = fit_classifier(X_train, y_train)
        if set(model.classes_) != generations.keys():
            raise PreviewError("training_unavailable")
        probabilities = self._probabilities(model, sources)
        self.model = (signature, model)
        return model, probabilities

    @staticmethod
    def _probabilities(model, sources):
        """Reject missing or invalid probabilities before any move can be proposed."""
        probabilities = model.predict_proba(sources)
        if probabilities.shape != (len(sources), len(model.classes_)) or not np.isfinite(probabilities).all():
            raise PreviewError("training_unavailable")
        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise PreviewError("training_unavailable")
        return probabilities

    def save(self):
        """Replace the snapshot once complete; a crash leaves the previous file usable."""
        pending = self.path.with_name(self.path.name + ".pending")
        pending.unlink(missing_ok=True)
        fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "wb") as file:
                coverage = (self.last_source, self.source_positions)
                texts = self.texts if self.model is not None else self.previous_texts
                vectors = self.vectors if self.model is not None else self.previous_vectors
                model = self.model if self.model is not None else self.previous_model
                pickle.dump((self.profile, texts, vectors, model, coverage), file)
                if file.tell() > MAX_STATE_BYTES:
                    file.seek(0)
                    file.truncate()
                    pickle.dump((self.profile, {}, {}, None, coverage), file)
            os.replace(pending, self.path)
        finally:
            pending.unlink(missing_ok=True)
