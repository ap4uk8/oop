"""Train and evaluate a classifier on the bundled Iris dataset."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y


@dataclass(frozen=True)
class ExperimentConfig:
    model: str = "logistic_regression"
    test_size: float = 0.2
    random_state: int = 42


# Each factory owns the model-specific parameters and returns a fresh classifier.
MODEL_FACTORIES: dict[str, Callable[[int], ClassifierMixin]] = {
    "logistic_regression": lambda seed: LogisticRegression(
        max_iter=500, random_state=seed
    ),
    "decision_tree": lambda seed: DecisionTreeClassifier(max_depth=3, random_state=seed),
}


def validate_data(features, labels):
    """Check that the inputs can be used for stratified classification."""
    features, labels = check_X_y(
        features, labels, dtype="numeric", ensure_min_samples=2
    )
    check_classification_targets(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if classes.size < 2:
        raise ValueError("Classification requires at least two classes.")
    if counts.min() < 2:
        raise ValueError("Stratification requires at least two samples per class.")
    return features, labels


def build_pipeline(model: str, random_state: int) -> Pipeline:
    try:
        create_model = MODEL_FACTORIES[model]
    except KeyError:
        raise ValueError(f"Unknown model: {model}") from None
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", create_model(random_state)),
        ]
    )


def run_experiment(config: ExperimentConfig) -> float:
    features, labels = load_iris(return_X_y=True)
    features, labels = validate_data(features, labels)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=labels,
    )
    pipeline = build_pipeline(config.model, config.random_state)
    pipeline.fit(x_train, y_train)
    return float(accuracy_score(y_test, pipeline.predict(x_test)))
