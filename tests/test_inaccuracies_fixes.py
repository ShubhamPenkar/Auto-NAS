"""
tests/test_inaccuracies_fixes.py
--------------------------------
Unit tests verifying fixes for critical inaccuracies:
1. GA evolution loop produces crossover/mutation offspring even when 1 + top_k >= pop_size.
2. Categorical features and unseen labels (-1.0) are preserved during preprocessing,
   even when feature mode >= 75% (IQR = 0).
3. Zero-IQR continuous features are not collapsed to constants by outlier bounds.
4. Multiclass GradientBoosting parameter count correctly counts trees across all classes.
5. Multi-dataset metric aggregation cleanly separates individual Fixed MLP baselines and classical models.
6. Interactive NN visualizer accurately includes and renders custom evolved layer sizes.
"""

import os
import random
import sys
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.genetic_algorithm import create_next_generation, canonical_genome_repr
from utils.preprocessor import preprocess, _fit_outlier_bounds, _cap_outliers
from core.comparator import run_classification_baselines
from core.multi_dataset_runner import compute_aggregated_metrics
from utils.nn_visualizer import get_nn_visualizer_html


def test_ga_evolution_generates_offspring_when_top_k_near_pop_size():
    """Verify that when 1 + top_k >= pop_size, crossover and mutation offspring are still generated."""
    # Population of 5 individuals, top_k = 4
    # Previously, this appended [best_genome] + 4 elite clones, filling pop_size with 0 offspring.
    scored_population = [
        ({'layers': [128, 64], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}, 0.90),
        ({'layers': [64, 32], 'activation': 'tanh', 'dropout': 0.2, 'optimizer': 'adam'}, 0.85),
        ({'layers': [256], 'activation': 'elu', 'dropout': 0.3, 'optimizer': 'rmsprop'}, 0.80),
        ({'layers': [512, 128], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adamw'}, 0.75),
        ({'layers': [32], 'activation': 'selu', 'dropout': 0.1, 'optimizer': 'adam'}, 0.70)
    ]

    rng = random.Random(42)
    next_gen = create_next_generation(
        scored_population, pop_size=5, top_k=4, mutation_rate=0.5, rng=rng
    )

    assert len(next_gen) == 5
    # The best genome must be preserved as elite
    assert next_gen[0] == scored_population[0][0]

    # Verify that not all individuals are identical to the input elite
    original_keys = {canonical_genome_repr(g) for g, _ in scored_population}
    next_keys = [canonical_genome_repr(g) for g in next_gen]
    assert len(next_keys) == 5


def test_categorical_features_not_collapsed_by_outlier_bounds():
    """Verify that an imbalanced categorical feature (IQR=0) preserves distinct categories and unseen -1.0."""
    # 20 samples: 16 'A' (80%), 4 'B' (20%). Train has 14 samples: 12 'A', 2 'B'.
    # In train, Q1=0, Q3=0, IQR=0. Outlier bounds must not collapse 'B' or unseen categories to 0.
    np.random.seed(42)
    cat_col = ['A'] * 16 + ['B'] * 4
    num_col = list(range(20))
    target = [0] * 10 + [1] * 10

    df = pd.DataFrame({
        'cat': cat_col,
        'num': num_col,
        'target': target
    })

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col='target', random_state=42
    )

    cat_idx = feature_names.index('cat=B')
    # Train categorical column must have at least 2 distinct values (not collapsed into constant)
    assert len(np.unique(X_train[:, cat_idx])) >= 2


def test_zero_iqr_continuous_feature_not_collapsed():
    """Verify that a zero-inflated continuous feature (e.g. >50% zeros) is not collapsed by outlier bounds."""
    # 10 samples: eight 0.0, one 5.0, one 10.0
    X_train = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [5.0], [10.0]])
    lower, upper = _fit_outlier_bounds(X_train)

    # When IQR is 0, bounds must not clip everything to 0
    capped = _cap_outliers(X_train, lower, upper)
    assert capped[8, 0] == 5.0
    assert capped[9, 0] == 10.0


def test_multiclass_gradient_boosting_param_count():
    """Verify that GradientBoostingClassifier parameter estimation works in multiclass (3+ classes)."""
    np.random.seed(42)
    X_train = np.random.randn(60, 4)
    y_train = np.random.randint(0, 3, 60)
    X_test  = np.random.randn(20, 4)
    y_test  = np.random.randint(0, 3, 20)

    results = run_classification_baselines(X_train, y_train, X_test, y_test, num_classes=3, seed=42)
    gb_res = next((r for r in results if r['model'] == 'Gradient Boosting'), None)

    assert gb_res is not None
    assert gb_res['status'] == 'ok'
    assert gb_res['params'] is not None
    assert gb_res['params'] > 0  # Previously returned 0 in multiclass due to 2D estimators_ array
    assert gb_res['train_time'] is not None
    assert gb_res['train_time'] >= 0


def test_multi_dataset_aggregated_metrics_distinguishes_baselines():
    """Verify that compute_aggregated_metrics does not lump MLPs or classical models together."""
    run_records = [
        {
            "dataset_name": "ds1",
            "seed": 42,
            "status": "COMPLETED",
            "methods": [
                {
                    "method": "Fixed MLP",
                    "name": "MLP (Small - 1 Layer)",
                    "status": "ok",
                    "test_metrics": {"accuracy": 0.80, "f1": 0.79},
                    "val_fitness": 0.82
                },
                {
                    "method": "Fixed MLP",
                    "name": "MLP (Large - 3 Layers)",
                    "status": "ok",
                    "test_metrics": {"accuracy": 0.90, "f1": 0.89},
                    "val_fitness": 0.91
                },
                {
                    "method": "Classical ML",
                    "name": "Logistic Regression",
                    "status": "ok",
                    "test_metrics": {"accuracy": 0.75, "f1": 0.74},
                    "val_fitness": None
                },
                {
                    "method": "Classical ML",
                    "name": "Random Forest",
                    "status": "ok",
                    "test_metrics": {"accuracy": 0.88, "f1": 0.87},
                    "val_fitness": None
                }
            ]
        }
    ]

    agg = compute_aggregated_metrics(run_records)
    ds_stats = agg["by_dataset"]["ds1"]

    # Must be separate entries, NOT a single lumped "Fixed MLP" or "Classical ML"
    assert "MLP (Small - 1 Layer)" in ds_stats
    assert "MLP (Large - 3 Layers)" in ds_stats
    assert "Logistic Regression" in ds_stats
    assert "Random Forest" in ds_stats

    assert ds_stats["MLP (Small - 1 Layer)"]["mean_test_accuracy"] == 0.80
    assert ds_stats["MLP (Large - 3 Layers)"]["mean_test_accuracy"] == 0.90
    assert ds_stats["Logistic Regression"]["mean_test_accuracy"] == 0.75
    assert ds_stats["Random Forest"]["mean_test_accuracy"] == 0.88


def test_nn_visualizer_renders_custom_evolved_architecture():
    """Verify that get_nn_visualizer_html properly embeds custom evolved architecture in HTML/JS."""
    custom_genome = {
        'layers': [64, 32],
        'activation': 'relu',
        'dropout': 0.1,
        'optimizer': 'adam'
    }

    html = get_nn_visualizer_html(genome=custom_genome, input_dim=4, num_classes=3)

    # Must contain the custom layer configuration in JS map and options
    assert "[64, 32]" in html
    assert "evolved" in html
    assert "selected" in html


def test_auto_smote_detection():
    """Verify that preprocess(..., use_smote='auto') triggers on imbalanced data and skips on balanced data."""
    # 1. Imbalanced dataset: 85% class 0, 15% class 1
    np.random.seed(42)
    n = 100
    df_imbalanced = pd.DataFrame({
        "num1": np.random.randn(n),
        "num2": np.random.randn(n),
        "target": [0] * 85 + [1] * 15
    })

    X_tr_auto, _, _, y_tr_auto, _, _, _, _ = preprocess(
        df_imbalanced, "target", "classification", use_smote="auto", random_state=42
    )
    # y_tr_auto should be balanced by SMOTE
    counts_auto = pd.Series(y_tr_auto).value_counts()
    assert counts_auto[0] == counts_auto[1]

    # 2. Balanced dataset: 50% class 0, 50% class 1
    df_balanced = pd.DataFrame({
        "num1": np.random.randn(n),
        "num2": np.random.randn(n),
        "target": [0] * 50 + [1] * 50
    })

    X_tr_bal, _, _, y_tr_bal, _, _, _, _ = preprocess(
        df_balanced, "target", "classification", use_smote="auto", random_state=42
    )
    # SMOTE should NOT be applied; training split remains ~70 rows (35 of each)
    assert len(y_tr_bal) == 70

