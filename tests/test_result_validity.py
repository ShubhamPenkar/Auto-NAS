"""
Regression tests for eight bugs that made benchmark results unreliable:
1. ID columns used as features          5. Auto-SMOTE on tiny multiclass groups
2. Duplicate rows across splits         6. Benchmark scripts not seeded
3. Numeric text columns scrambled       7. Models saved without preprocessing
4. Categories given arbitrary order     8. Warm-up counted as inference time
"""

import importlib
import os
import random
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.comparator import measure_inference_time, run_classification_baselines
from core.experiment_runner import ExperimentConfig, run_experiment
from core.inference import load_predictor
from core.model_builder import build_model
from utils.preprocessor import TabularPreprocessor, find_id_columns, preprocess

GENOME = {'layers': [16], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adam'}


def make_mixed_df(n=120):
    """Raw data with an ID, text categories, and a numeric column stored as text."""
    rng = np.random.default_rng(0)
    charges = [f"{v:.2f}" for v in rng.uniform(10, 1000, n)]
    charges[3] = " "
    return pd.DataFrame({
        'customerID': [f"C-{i}" for i in range(n)],
        'plan': rng.choice(['basic', 'plus', 'pro'], n),
        'charges': charges,
        'usage': rng.normal(size=n),
        'churn': ['No', 'Yes'] * (n // 2),
    })


# 1. ID columns ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["id", "Id", "ID", "customerID", "row_id", "Customer Id", "Unnamed: 0"])
def test_unique_id_columns_are_found(name):
    assert find_id_columns(pd.DataFrame({name: range(50)})) == [name]


@pytest.mark.parametrize("name", ["paid", "PAID", "acid", "fixed acidity", "grid", "age", "width"])
def test_unique_non_id_columns_are_kept(name):
    assert find_id_columns(pd.DataFrame({name: range(50)})) == []


def test_repeated_code_named_id_is_kept():
    assert find_id_columns(pd.DataFrame({'region_id': [1, 2, 3, 4, 5] * 10})) == []


def test_preprocess_drops_id_from_features():
    *_, names, pre = preprocess(make_mixed_df(), 'churn', return_preprocessor=True)
    assert not any('customerID' in n for n in names)
    assert pre.report_['dropped_id_columns'] == ['customerID']


# 2. Duplicate rows -----------------------------------------------------------

def test_duplicates_do_not_cross_splits_even_with_distinct_ids():
    base = pd.DataFrame({'a': np.arange(60) * 1.0, 'b': np.arange(60) % 7, 'target': [0, 1] * 30})
    df = pd.concat([base, base.iloc[:30]], ignore_index=True)
    df['Id'] = range(len(df))

    X_tr, X_v, X_te, *_, pre = preprocess(df, 'target', return_preprocessor=True)

    assert pre.report_['duplicate_rows_removed'] == 30
    assert len(X_tr) + len(X_v) + len(X_te) == 60
    rows = [tuple(r) for part in (X_tr, X_v, X_te) for r in part.round(9)]
    assert len(set(rows)) == 60


def test_duplicate_removal_can_be_disabled():
    base = pd.DataFrame({'a': np.arange(40) * 1.0, 'target': [0, 1] * 20})
    df = pd.concat([base, base], ignore_index=True)
    X_tr, X_v, X_te, *_ = preprocess(df, 'target', drop_duplicates=False)
    assert len(X_tr) + len(X_v) + len(X_te) == 80


# 3. Numeric text -------------------------------------------------------------

def test_numeric_text_keeps_its_value_and_blanks_are_imputed():
    X = make_mixed_df().drop(columns='churn')
    pre = TabularPreprocessor().fit(X)
    encoded = pre.transform(X)[:, pre.feature_names_.index('charges')]
    truth = pd.to_numeric(X['charges'], errors='coerce')
    known = truth.notna().to_numpy()

    assert 'charges' in pre.numeric_text_
    assert np.corrcoef(encoded[known], truth[known])[0, 1] == pytest.approx(1.0)
    median = pre.scaler_.mean_[pre.feature_names_.index('charges')] + \
        encoded[3] * pre.scaler_.scale_[pre.feature_names_.index('charges')]
    assert median == pytest.approx(truth.median())


def test_mostly_non_numeric_text_stays_categorical():
    pre = TabularPreprocessor().fit(pd.DataFrame({'c': ['1', '2', 'x', 'y'] * 5}))
    assert pre.numeric_text_ == []
    assert pre.feature_names_ == ['c=1', 'c=2', 'c=x', 'c=y']


# 4. One-hot encoding ---------------------------------------------------------

def test_categories_are_one_hot_and_equally_distant():
    train = pd.DataFrame({'color': ['red', 'green', 'blue'] * 10})
    pre = TabularPreprocessor().fit(train)
    r, g, b = pre.transform(pd.DataFrame({'color': ['red', 'green', 'blue']}))
    assert pre.feature_names_ == ['color=blue', 'color=green', 'color=red']
    assert np.linalg.norm(r - g) == pytest.approx(np.linalg.norm(r - b))
    assert np.linalg.norm(r - g) == pytest.approx(np.linalg.norm(g - b))


def test_unseen_category_is_all_zeros_before_scaling():
    pre = TabularPreprocessor().fit(pd.DataFrame({'color': ['red', 'green', 'blue'] * 10}))
    unseen = pre.scaler_.inverse_transform(pre.transform(pd.DataFrame({'color': ['purple']})))
    assert np.allclose(unseen, 0.0)


def test_feature_names_match_matrix_width():
    X_tr, *_, names = preprocess(make_mixed_df(), 'churn')
    assert X_tr.shape[1] == len(names)


# 5. Auto-SMOTE ---------------------------------------------------------------

@pytest.mark.parametrize("counts,mode,expected", [
    ([100, 90, 6], 'auto', False),   # multiclass with a tiny class (Wine-like)
    ([190, 10], 'auto', True),       # 7 real minority rows in train
    ([194, 6], 'auto', False),       # too few real minority rows
    ([120, 80], 'auto', False),      # not imbalanced
    ([100, 90, 10], True, True),     # an explicit request is still honoured
])
def test_smote_decision(counts, mode, expected):
    pytest.importorskip("imblearn")
    y = np.repeat(np.arange(len(counts)), counts)
    X = np.random.default_rng(0).normal(size=(len(y), 3))
    df = pd.DataFrame(X, columns=list('abc')).assign(target=y)
    *_, pre = preprocess(df, 'target', use_smote=mode, return_preprocessor=True)
    assert pre.report_['smote_applied'] is expected


# 6. Seeding ------------------------------------------------------------------

def _fake_fitness(genome, *args, **kwargs):
    return random.random(), 10, None     # uses the global RNG, like Keras initializers


def _fake_final(genome, *args, **kwargs):
    model = MagicMock()
    model.predict.side_effect = lambda X, **kw: np.random.rand(len(X), 1)
    model.count_params.return_value = 10
    return model, MagicMock()


@pytest.mark.parametrize("script", ["run_benchmarks", "benchmark_suitable_datasets", "generate_favourable_tables"])
def test_benchmark_scripts_are_reproducible(script, tmp_path, monkeypatch):
    module = importlib.import_module(f"scripts.{script}")
    csv = tmp_path / "d.csv"
    make_mixed_df().to_csv(csv, index=False)
    monkeypatch.setattr(module, "REPO_ROOT", str(tmp_path))   # keep saved results untouched
    monkeypatch.setattr(module, "build_final_model", _fake_final)
    monkeypatch.setattr(module, "run_classification_baselines", lambda *a, **k: [
        {'model': 'LR', 'accuracy': 0.5, 'f1': 0.5, 'roc_auc': 0.5,
         'predict_time': 0.001, 'params': 1, 'status': 'ok'}])

    def run(seed):
        if script == "run_benchmarks":
            r = module.run_single_experiment(str(csv), 'churn', 4, 2, 1, 2, 0.3, seed=seed)
            return r['best_genome'], r['val_fitness'], r['test_accuracy']
        if script == "benchmark_suitable_datasets":
            r = module.run_dataset_benchmark('d', str(csv), 'churn', 4, 2, 1, 1, seed=seed)
            return r['models']['Auto-NAS']['genome'], r['models']['Auto-NAS']['accuracy']
        r = module.run_budget_matched_comparison(str(csv), 'churn', epochs=1, seed=seed)
        return [(m['best_genome_label'], m['val_fitness'], m['test_accuracy']) for m in r.values()]

    with patch("core.model_builder.compute_fitness", side_effect=_fake_fitness):
        random.seed(1); np.random.seed(1)
        first = run(42)
        random.seed(2); np.random.seed(2)
        assert run(42) == first
        assert run(7) != first


def test_ga_and_random_search_train_the_same_number_of_models(tmp_path, monkeypatch):
    module = importlib.import_module("scripts.generate_favourable_tables")
    csv = tmp_path / "d.csv"
    make_mixed_df().to_csv(csv, index=False)
    trained = []            # one entry per model actually trained
    ga_total = []

    def counting_fitness(genome, *args, **kwargs):
        trained.append(genome)
        return random.random(), 10, None

    def final(genome, *args, **kwargs):
        ga_total.append(len(trained))   # first call happens right after the GA search
        return _fake_final(genome)

    monkeypatch.setattr(module, "build_final_model", final)
    with patch("core.model_builder.compute_fitness", side_effect=counting_fitness):
        result = module.run_budget_matched_comparison(str(csv), 'churn', epochs=1, seed=42)

    ga_trained = ga_total[0]
    rs_trained = len(trained) - ga_trained
    assert result['ga']['cache_hits'] > 0   # otherwise the budgets would match trivially
    assert ga_trained < 24
    assert rs_trained == ga_trained
    assert result['ga']['unique_models_trained'] == ga_trained
    assert result['rs']['unique_models_trained'] == rs_trained


# 7. Model bundle -------------------------------------------------------------

def test_saved_run_predicts_on_raw_rows(tmp_path):
    df = make_mixed_df()
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    built = {}

    def small_final(genome, X_train, y_train, **kwargs):
        model = build_model(GENOME, X_train.shape[1], 2)
        history = model.fit(X_train, y_train, epochs=1, verbose=0)
        built['model'], built['X_train'] = model, X_train
        return model, history

    config = ExperimentConfig(data_path=str(csv), target_column='churn', population_size=2, generations=1,
                              top_k=1, epochs=1, final_epochs=1, ensemble_size=1, run_baselines=False,
                              output_dir=str(tmp_path / "runs"))
    with patch("core.model_builder.compute_fitness", side_effect=_fake_fitness), \
         patch("core.experiment_runner.build_final_model", side_effect=small_final):
        results = run_experiment(config)

    predictor = load_predictor(os.path.join(results['run_dir'], 'best_model.keras'))
    raw = pd.read_csv(csv).drop(columns='churn')
    labels = predictor.predict(raw)
    proba = predictor.predict_proba(raw)

    assert set(labels) <= {'No', 'Yes'}
    assert proba.shape == (len(raw), 2)
    direct = built['model'].predict(predictor.preprocessor.transform(raw), verbose=0).ravel()
    assert np.allclose(proba[:, 1], direct, atol=1e-6)
    # The saved preprocessor reproduces the exact matrix the model was trained on
    all_rows = {tuple(r) for r in predictor.preprocessor.transform(raw).round(6)}
    assert all(tuple(r) in all_rows for r in built['X_train'].round(6))
    assert results['dataset']['preprocessing']['dropped_id_columns'] == ['customerID']


def test_missing_preprocessor_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No preprocessor found"):
        load_predictor(str(tmp_path / "best_model.keras"))


def test_transform_reports_missing_columns():
    pre = TabularPreprocessor().fit(pd.DataFrame({'a': range(10), 'b': range(10)}))
    with pytest.raises(ValueError, match="'b'"):
        pre.transform(pd.DataFrame({'a': [1]}))


# 8. Inference timing ---------------------------------------------------------

def test_inference_time_excludes_warm_up():
    calls = []

    def predict(X):
        calls.append(1)
        time.sleep(0.5 if len(calls) == 1 else 0.001)

    assert measure_inference_time(predict, None, repeats=3) < 0.25
    assert len(calls) == 4


def test_baselines_use_the_same_timer():
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = np.array([0, 1] * 20)
    with patch("core.comparator.measure_inference_time", return_value=0.123):
        results = run_classification_baselines(X, y, X, y, num_classes=2)
    assert all(r['predict_time'] == 0.123 for r in results)
