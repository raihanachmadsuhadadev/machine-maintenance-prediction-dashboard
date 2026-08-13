import joblib
import numpy as np
import pandas as pd

from train import DATA_PATH, FEATURES, REQUIRED_COLUMNS, TARGET, build_pipeline, calculate_metrics


def data(): return pd.read_csv(DATA_PATH)


def test_dataset_schema_and_size():
    assert list(data().columns) == REQUIRED_COLUMNS
    assert data().shape == (300, 6)


def test_dataset_has_no_missing_or_duplicates():
    frame = data()
    assert not frame.isna().any().any()
    assert not frame.duplicated().any()


def test_target_is_binary_with_both_classes():
    assert set(data()[TARGET]) == {0, 1}


def test_pipeline_fits_and_predicts_valid_class():
    frame = data().head(60)
    model = build_pipeline().fit(frame[FEATURES], frame[TARGET])
    assert int(model.predict(frame[FEATURES].head(1))[0]) in {0, 1}


def test_pipeline_predict_proba_is_valid():
    frame = data().head(60)
    probabilities = build_pipeline().fit(frame[FEATURES], frame[TARGET]).predict_proba(frame[FEATURES].head(2))
    assert probabilities.shape == (2, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_artifact_roundtrip(test_artifacts):
    model = joblib.load(test_artifacts[0])
    sample = pd.DataFrame([[65, 2, 900, 45, 0]], columns=FEATURES)
    assert model.predict(sample).shape == (1,)
    assert model.predict_proba(sample).shape == (1, 2)


def test_metrics_are_numeric():
    metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score"}
    assert all(isinstance(value, float) for value in metrics.values())
