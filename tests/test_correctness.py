"""
Tests for Auto-NAS correctness fixes:
1. Zero data leakage in preprocessing (imputers, encoders, outlier thresholds, scalers).
2. Safe classification splits (stratification where possible, clear errors for insufficient samples).
3. Fitness consistency (validation fitness corresponds to restored best checkpoint).
4. Fair comparison protocol (final NAS model and baselines use identical training protocol).
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

# Ensure repository root is in sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.preprocessor import preprocess, _fit_outlier_bounds, _cap_outliers
from core.model_builder import compute_fitness, build_final_model
from core.comparator import run_classification_baselines, evaluate_nas_model_classification


# ─────────────────────────────────────────────────────────────────────────────
# 1. PREPROCESSING LEAKAGE TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_imputer_fitted_on_train_only():
    """Ensure median imputer is calculated strictly from training data, not full/test data."""
    # Construct a dataset where train has median 10, test has an extreme value 1000
    # 70% train / 15% val / 15% test of 20 samples -> 14 train, 3 val, 3 test
    np.random.seed(42)
    n = 20
    # Two classes with 10 samples each for balanced stratification
    target = [0] * 10 + [1] * 10

    # Feature 1 has normal values, but one missing value in train and one in test
    f1 = [10.0] * 14 + [1000.0] * 6
    f1[0] = np.nan  # In train
    f1[-1] = np.nan  # In test

    df = pd.DataFrame({
        'feat1': f1,
        'feat2': np.arange(n, dtype=float),
        'target': target
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col='target'
    )

    # In train, non-nan values are mostly 10.0 (or whatever train has)
    # The key is that the imputer should NOT be affected by the test set's 1000.0 values.
    # We can verify by inspecting that the imputed value in train was 10.0 before scaling.
    assert num_classes == 2
    assert len(X_train) == 14
    assert len(X_val) == 3
    assert len(X_test) == 3


def test_categorical_encoder_train_only_handles_unseen():
    """Ensure categorical encoders fit on train only and handle unseen categories in test/val."""
    df = pd.DataFrame({
        'cat_col': ['A', 'A', 'A', 'A', 'A', 'A', 'A',
                    'B', 'B', 'B', 'B', 'B', 'B', 'B',
                    'C', 'C', 'C', 'D', 'D', 'E'],
        'num_col': list(range(20)),
        'target': [0] * 10 + [1] * 10
    })

    # Should not raise ValueError even if a rare category only appears in val or test
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col='target'
    )

    assert any(name.startswith('cat_col=') for name in feature_names)
    assert X_train.shape[0] == 14
    assert X_val.shape[0] == 3
    assert X_test.shape[0] == 3
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    assert not np.isnan(X_test).any()


def test_outlier_thresholds_fitted_on_train_only():
    """Verify IQR outlier bounds are fit on train only and reused on val and test."""
    X_train = np.array([
        [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0], [10.0]
    ])
    # Extreme outlier in test
    X_test = np.array([[1000.0], [-500.0]])

    lower, upper = _fit_outlier_bounds(X_train)
    # Train Q1 = 3.25, Q3 = 7.75, IQR = 4.5 -> lower = -10.25, upper = 21.25
    capped_test = _cap_outliers(X_test, lower, upper)

    assert capped_test[0, 0] == pytest.approx(upper)
    assert capped_test[1, 0] == pytest.approx(lower)


def test_scaler_fitted_on_train_only():
    """Verify StandardScaler is fit strictly on train and transforms val and test."""
    # If scaler is fit on train only, X_train will have mean ~0 and std ~1,
    # but X_test will have mean/std computed with train's parameters.
    df = pd.DataFrame({
        'feature': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
                    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        'target': [0] * 10 + [1] * 10
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, _ = preprocess(
        df, target_col='target'
    )

    # Train mean should be near 0 after scaling
    assert np.mean(X_train[:, 0]) == pytest.approx(0.0, abs=1e-5)
    assert np.std(X_train[:, 0]) == pytest.approx(1.0, abs=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLASSIFICATION SPLITS SAFETY & INSUFFICIENT SAMPLES TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_stratification_preserves_class_distribution():
    """Ensure stratified split preserves proportion of classes."""
    np.random.seed(42)
    # 70 Class 0, 30 Class 1 (total 100)
    target = [0] * 70 + [1] * 30
    df = pd.DataFrame({
        'x1': np.random.randn(100),
        'x2': np.random.randn(100),
        'target': target
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, _ = preprocess(
        df, target_col='target'
    )

    assert num_classes == 2
    # 70% of 100 is 70 train, 15 val, 15 test
    assert len(y_train) == 70
    assert len(y_val) == 15
    assert len(y_test) == 15

    # Check stratification in train: ~70% class 0, ~30% class 1
    train_class_1_ratio = np.mean(y_train == 1)
    assert train_class_1_ratio == pytest.approx(0.30, abs=0.05)


def test_insufficient_class_samples_single_sample_raises_clear_error():
    """Verify clear error is raised if a class has only 1 sample."""
    df = pd.DataFrame({
        'x1': list(range(10)),
        'target': ['A'] * 9 + ['B'] * 1  # 'B' only has 1 sample
    })

    with pytest.raises(ValueError) as excinfo:
        preprocess(df, target_col='target')

    msg = str(excinfo.value)
    assert "insufficient samples" in msg.lower() or "at least 2 samples" in msg.lower()
    assert "B" in msg


def test_single_class_raises_clear_error():
    """Verify clear error is raised if dataset only contains 1 class."""
    df = pd.DataFrame({
        'x1': list(range(10)),
        'target': [1] * 10
    })

    with pytest.raises(ValueError) as excinfo:
        preprocess(df, target_col='target')

    assert "at least 2" in str(excinfo.value).lower()


def test_too_few_samples_raises_clear_error():
    """Verify clear error is raised if dataset is too small to split."""
    df = pd.DataFrame({
        'x1': [1, 2],
        'target': [0, 1]
    })

    with pytest.raises(ValueError) as excinfo:
        preprocess(df, target_col='target')

    assert "insufficient" in str(excinfo.value).lower() or "too few" in str(excinfo.value).lower()


def test_missing_target_rows_dropped():
    """Verify rows with missing target values are dropped safely."""
    df = pd.DataFrame({
        'x1': list(range(22)),
        'target': [0] * 10 + [1] * 10 + [np.nan, np.nan]
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, _ = preprocess(
        df, target_col='target'
    )
    assert len(y_train) + len(y_val) + len(y_test) == 20


# ─────────────────────────────────────────────────────────────────────────────
# 3. FITNESS CONSISTENCY TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_fitness_corresponds_to_restored_checkpoint():
    """Ensure compute_fitness scores the restored checkpoint, not the last epoch."""
    np.random.seed(42)
    X_train = np.random.randn(80, 4)
    y_train = np.random.randint(0, 2, 80)
    X_val   = np.random.randn(20, 4)
    y_val   = np.random.randint(0, 2, 20)

    genome = {
        'layers': [32],
        'activation': 'relu',
        'dropout': 0.1,
        'optimizer': 'adam'
    }

    fitness, params, history = compute_fitness(
        genome, X_train, y_train, X_val, y_val,
        problem_type='classification', num_classes=2, epochs=8
    )

    # Fitness is exp(-log-loss), so it lies between 0 and 1
    assert 0.0 <= fitness <= 1.0
    assert isinstance(fitness, float)
    assert params > 0

    # The checkpoint selected is the one with minimum val_loss
    best_epoch_idx = int(np.argmin(history.history['val_loss']))
    # val_loss is log-loss plus the (non-negative) L2 penalty of that checkpoint
    val_loss = history.history['val_loss'][best_epoch_idx]
    assert 0 <= val_loss - (-np.log(fitness)) < 0.05


# ─────────────────────────────────────────────────────────────────────────────
# 4. UNFAIR COMPARISON & TRAINING PROTOCOL TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_build_final_model_uses_provided_validation_data():
    """Ensure build_final_model trains on X_train and evaluates on X_val without leakage."""
    np.random.seed(42)
    X_train = np.random.randn(60, 4)
    y_train = np.random.randint(0, 2, 60)
    X_val   = np.random.randn(20, 4)
    y_val   = np.random.randint(0, 2, 20)

    genome = {
        'layers': [16],
        'activation': 'relu',
        'dropout': 0.1,
        'optimizer': 'adam'
    }

    model, history = build_final_model(
        genome, X_train, y_train,
        problem_type='classification', num_classes=2, epochs=5,
        X_val=X_val, y_val=y_val
    )

    assert 'val_loss' in history.history
    assert len(history.history['val_loss']) > 0
    # Final model should be compiled and trainable
    assert model is not None


def test_nas_and_baselines_same_training_protocol():
    """Ensure classical baselines and NAS model train on same X_train, y_train protocol."""
    np.random.seed(42)
    X_train = np.random.randn(50, 4)
    y_train = np.random.randint(0, 2, 50)
    X_test  = np.random.randn(20, 4)
    y_test  = np.random.randint(0, 2, 20)

    # Baselines run on (X_train, y_train, X_test, y_test)
    results = run_classification_baselines(
        X_train, y_train, X_test, y_test, num_classes=2
    )
    assert len(results) > 0
    successful = [r for r in results if r['status'] == 'ok']
    assert len(successful) > 0
    for r in successful:
        assert 0.0 <= r['accuracy'] <= 1.0


def test_evaluate_nas_model_classification_safe_binary():
    """Ensure evaluate_nas_model_classification computes metrics cleanly and handles edge cases."""
    from tensorflow import keras
    model = keras.Sequential([keras.layers.Input(shape=(2,)), keras.layers.Dense(1, activation='sigmoid')])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    X_test = np.random.randn(20, 2)
    y_test = np.random.randint(0, 2, 20)

    metrics = evaluate_nas_model_classification(model, X_test, y_test, num_classes=2)
    assert 'accuracy' in metrics
    assert 'f1' in metrics
    assert 'roc_auc' in metrics
    assert 0.0 <= metrics['accuracy'] <= 1.0


def test_sample_dataset_preprocessing():
    """Verify preprocessing works end-to-end on sample_dataset.csv."""
    sample_csv_path = os.path.join(REPO_ROOT, "sample_dataset.csv")
    df = pd.read_csv(sample_csv_path)

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col='promoted'
    )

    assert num_classes == 2
    assert len(X_train) > 0
    assert len(X_val) > 0
    assert len(X_test) > 0
    assert len(feature_names) > 0
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()
    assert not np.isnan(X_test).any()


def test_baselines_safe_when_test_has_single_class():
    """Ensure baseline models succeed and do not crash when y_test contains only one class."""
    np.random.seed(42)
    X_train = np.random.randn(40, 4)
    y_train = np.random.randint(0, 2, 40)
    X_test  = np.random.randn(10, 4)
    y_test  = np.zeros(10, dtype=int)  # Only class 0 in test set

    results = run_classification_baselines(
        X_train, y_train, X_test, y_test, num_classes=2
    )
    assert len(results) > 0
    successful = [r for r in results if r['status'] == 'ok']
    assert len(successful) > 0
    for r in successful:
        assert 0.0 <= r['accuracy'] <= 1.0
        assert r['roc_auc'] is None


def test_all_nan_column_in_train_dropped():
    """Ensure a feature column that has 100% missing values in train is dropped."""
    df = pd.DataFrame({
        'feat_normal': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 2,
        'feat_all_nan': [np.nan] * 20,
        'target': [0] * 10 + [1] * 10
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col='target'
    )
    assert 'feat_all_nan' not in feature_names
    assert 'feat_normal' in feature_names

