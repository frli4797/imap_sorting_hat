"""Read known cache vector encodings as data without unpickling."""

import pickletools

import numpy as np

from .embedding_store import EMBEDDING_INPUT_FORMAT

_DIMENSIONS = {
    f"{EMBEDDING_INPUT_FORMAT}:text-embedding-ada-002": 1536,
    f"{EMBEDDING_INPUT_FORMAT}:text-embedding-3-small": 1536,
    f"{EMBEDDING_INPUT_FORMAT}:text-embedding-3-large": 3072,
}
_NUMERIC = frozenset({"BINFLOAT", "BININT", "BININT1", "BININT2"})
_ENVELOPE = frozenset({"PROTO", "FRAME", "MEMOIZE"})
_ARRAY = (
    "SHORT_BINUNICODE", "SHORT_BINUNICODE", "STACK_GLOBAL", "MARK", "BYTEARRAY8",
    "SHORT_BINUNICODE", "SHORT_BINUNICODE", "STACK_GLOBAL", "SHORT_BINUNICODE",
    "NEWFALSE", "NEWTRUE", "TUPLE3", "REDUCE", "MARK", "BININT1", "SHORT_BINUNICODE",
    "NONE", "NONE", "NONE", "BININT", "BININT", "BININT1", "TUPLE", "BUILD",
    "BININT2", "TUPLE1", "SHORT_BINUNICODE", "TUPLE", "REDUCE", "STOP",
)


def vector_dimension(profile):
    """Return the default vector length for a supported OpenAI profile."""
    return _DIMENSIONS.get(profile)


def _list_values(operations):
    """Read the flat numeric lists returned by the embedding API."""
    batch = None
    for opcode, value in operations:
        if opcode == "MARK" and batch is None:
            batch = []
        elif opcode in _NUMERIC and batch is not None:
            batch.append(value)
        elif opcode == "APPENDS" and batch:
            yield from batch
            batch = None
        else:
            raise ValueError
    if batch is not None:
        raise ValueError


def _array_values(operations, dimension):
    """Match NumPy's in-band protocol 5 encoding for a one-dimensional float array."""
    names, args = zip(*operations)
    if names != _ARRAY:
        return None
    module, reducer, _, _, buffer, dtype_module, dtype_name, _, dtype = args[:9]
    if (module not in ("numpy.core.numeric", "numpy._core.numeric") or reducer != "_frombuffer"
            or (dtype_module, dtype_name) != ("numpy", "dtype") or dtype not in ("f4", "f8")
            or args[14] != 3 or args[15] not in ("<", ">") or args[19:22] != (-1, -1, 0)
            or args[24] != dimension or args[26] not in ("C", "F")):
        return None
    encoding = np.dtype(args[15] + dtype)
    if len(buffer) != dimension * encoding.itemsize:
        return None
    return np.frombuffer(buffer, dtype=encoding)


def inspect_vector(data, dimension):
    """Validate the pickle envelope and return float bytes for known compatible vectors.

    Unprofiled or unsupported vectors remain opaque archive records.
    """
    if type(data) is not bytes or not 1 <= len(data) <= 1024 * 1024:
        raise ValueError("The cache contains an invalid embedding blob.")
    try:
        # Keep the raw blob. Opcode parsing reads values without resolving any globals.
        operations = []
        for opcode, value, position in pickletools.genops(data):
            if dimension is not None and opcode.name not in _ENVELOPE:
                operations.append((opcode.name, value))
        if position != len(data) - 1:
            raise ValueError
    except (ValueError, UnicodeError, OverflowError):
        raise ValueError("The cache contains an invalid embedding blob.") from None

    if dimension is None:
        return None
    if operations[0][0] == "EMPTY_LIST":
        try:
            values = list(_list_values(operations[1:-1]))
        except ValueError:
            return None
        vector = np.asarray(values) if len(values) == dimension else None
    else:
        vector = _array_values(operations, dimension)
    if vector is None or not np.isfinite(vector).all():
        return None
    return vector.astype("<f8", copy=False).tobytes()
