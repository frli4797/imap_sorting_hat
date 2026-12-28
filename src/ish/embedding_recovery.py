"""Compatibility reader until PR 4b's history integration removes this caller."""


def active_vector(db, library, profile, key, message):
    """Retain the old library result shape without reading historical vectors."""
    return None
