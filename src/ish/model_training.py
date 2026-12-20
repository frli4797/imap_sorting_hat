"""In-memory training policy for the sorter and account preview."""

from collections import Counter

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def split_training_data(
    X: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use a deterministic stratified split for training and held-out examples."""
    label_count = len(set(y))
    test_size = min(max(0.25, label_count / len(y)), 0.5)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=0, stratify=y, test_size=test_size,
    )
    return X_train, X_test, y_train, y_test


def balanced_forest() -> RandomForestClassifier:
    """Create the deterministic forest shared by the training workflows."""
    return RandomForestClassifier(n_estimators=100, random_state=0, class_weight="balanced")


def fit_classifier(
    X_train: np.ndarray, y_train: np.ndarray
) -> RandomForestClassifier | CalibratedClassifierCV:
    """Fit the balanced forest and calibrate when each class can support it."""
    forest = balanced_forest()
    calibration_folds = min(3, min(Counter(y_train).values()))
    classifier = CalibratedClassifierCV(forest, cv=calibration_folds) if calibration_folds >= 2 else forest
    classifier.fit(X_train, y_train)
    return classifier
