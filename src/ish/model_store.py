from .embedding_compatibility import PROFILES

MODEL_BUNDLE_VERSION = 1


def has_destination_classes(classifier, folders) -> bool:
    """Check that the fitted classifier predicts exactly the requested destinations."""
    classes = getattr(classifier, "classes_", ())
    try:
        return len(folders) >= 2 and sorted(classes) == sorted(folders)
    except (TypeError, ValueError):
        return False


def make_model_bundle(classifier, embedding_profile: str, destination_folders=None) -> dict:
    """Persist a classifier with the embedding and destination sets it learned."""
    return {
        "version": MODEL_BUNDLE_VERSION,
        "embedding_profile": embedding_profile,
        "destination_folders": sorted(destination_folders) if destination_folders is not None else None,
        "classifier": classifier,
    }


def unpack_model_bundle(payload, expected_embedding_profile: str, expected_destination_folders=None):
    """Reject models whose inputs or destination labels no longer match."""
    if not isinstance(payload, dict):
        return None, "classifier file does not include embedding profile metadata"

    if payload.get("version") != MODEL_BUNDLE_VERSION:
        return None, "classifier file has an unsupported bundle version"

    actual_embedding_profile = payload.get("embedding_profile")
    if actual_embedding_profile != expected_embedding_profile:
        return (
            None,
            (
                "classifier embedding profile mismatch "
                f"(found={actual_embedding_profile}, expected={expected_embedding_profile})"
            ),
        )

    if expected_destination_folders is not None and payload.get("destination_folders") != sorted(expected_destination_folders):
        return None, "classifier destination folders differ from current move targets"

    classifier = payload.get("classifier")
    if classifier is None:
        return None, "classifier bundle does not contain a classifier"

    if not has_destination_classes(classifier, payload.get("destination_folders")):
        return None, "fitted classes differ from saved destination folders"

    recovery = PROFILES.get(expected_embedding_profile)
    if recovery and getattr(classifier, "n_features_in_", None) != recovery.dimension:
        return None, "classifier dimensions differ from the embedding profile"

    return classifier, None
