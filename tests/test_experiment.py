import json

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import experiment
from experiment import ExperimentConfig, build_pipeline, run_experiment, validate_data
from main import main


def test_iris_passes_validation():
    features, labels = load_iris(return_X_y=True)

    checked_features, checked_labels = validate_data(features, labels)

    np.testing.assert_array_equal(checked_features, features)
    np.testing.assert_array_equal(checked_labels, labels)


@pytest.mark.parametrize(
    ("features", "labels", "message"),
    [
        ([[0], [1]], [0], "inconsistent numbers"),
        ([[0], [np.nan], [2], [3]], [0, 0, 1, 1], "NaN"),
        ([[0], [1], [2], [3]], [0, 0, 0, 0], "at least two classes"),
        ([[0], [1], [2], [3]], [0, 0, 0, 1], "two samples per class"),
        ([[0], [1], [2], [3]], [0.1, 0.2, 0.3, 0.4], "Unknown label type"),
    ],
)
def test_invalid_data_is_rejected(features, labels, message):
    with pytest.raises(ValueError, match=message):
        validate_data(features, labels)


def test_scaler_fits_only_the_training_split(monkeypatch):
    config = ExperimentConfig()
    pipeline = build_pipeline(config.model, config.random_state)
    monkeypatch.setattr(experiment, "build_pipeline", lambda model, random_state: pipeline)
    features, labels = load_iris(return_X_y=True)
    x_train, _, _, _ = train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=labels,
    )

    run_experiment(config)

    scaler = pipeline.named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(x_train)
    np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, features.mean(axis=0))


@pytest.mark.parametrize(
    ("model", "classifier_type"),
    [
        ("logistic_regression", LogisticRegression),
        ("decision_tree", DecisionTreeClassifier),
    ],
)
def test_model_choice_and_reproducible_report(model, classifier_type, tmp_path, capsys):
    classifier = build_pipeline(model, 42).named_steps["classifier"]
    assert isinstance(classifier, classifier_type)
    assert classifier.random_state == 42
    assert build_pipeline(model, 42).named_steps["classifier"] is not classifier

    output = tmp_path / "report.json"
    args = ["--model", model, "--output", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["config"] == {
        "dataset": "iris",
        "model": model,
        "test_size": 0.2,
        "random_state": 42,
    }
    assert report["status"] == "success"
    assert report["metric"] == "accuracy"
    assert 0.8 <= report["value"] <= 1

    assert main(args) == 0
    assert report == json.loads(output.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)


def test_experiment_error_is_saved(tmp_path, capsys):
    output = tmp_path / "report.json"
    assert main(["--test-size", "0.01", "--output", str(output)]) == 1

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().err)
    assert report["status"] == "error"
    assert report["value"] is None
    assert report["error"]


def test_missing_output_directory_is_reported(tmp_path, capsys):
    output = tmp_path / "missing" / "report.json"
    assert main(["--output", str(output)]) == 1

    report = json.loads(capsys.readouterr().err)
    assert report["status"] == "error"
    assert report["output_error"]
    assert not output.exists()
