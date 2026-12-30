"""
tests/test_search_quality.py
----------------------------
Tests for how well the search picks and combines models: log-loss fitness, mutations
that always change something, no repeated architectures, and the final ensemble.
"""

import os
import random
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow import keras

from core.benchmark_runner import BenchmarkConfig, run_benchmark
from core.comparator import run_classification_baselines
from core.ensemble import average_models, build_final_ensemble
from core.genetic_algorithm import (FitnessCache, canonical_genome_repr, crossover, genome_to_label,
                                    mutate, random_genome, run_ga_search, set_seed)
from core.experiment_runner import ExperimentConfig, run_experiment
from core.model_builder import balanced_class_weights, build_final_model, build_model, log_loss_score


def model_returning(probs):
    model = MagicMock()
    model.predict.return_value = np.array(probs)
    return model


# Fitness ---------------------------------------------------------------------

def test_fitness_separates_models_with_equal_accuracy():
    X, y = np.zeros((4, 2)), np.array([0, 0, 1, 1])
    sure = log_loss_score(model_returning([[.1], [.1], [.9], [.9]]), X, y)
    unsure = log_loss_score(model_returning([[.4], [.4], [.6], [.6]]), X, y)
    assert sure == pytest.approx(0.9)
    assert unsure == pytest.approx(0.6)


def test_fitness_multiclass_and_extreme_probabilities():
    X, y = np.zeros((2, 2)), np.array([2, 0])
    assert log_loss_score(model_returning([[.1, .1, .8], [.2, .4, .4]]), X, y) == pytest.approx(0.4)
    # A confidently wrong model scores about 0, but stays finite
    assert 0 < log_loss_score(model_returning([[1., 0., 0.], [0., 1., 0.]]), X, y) < 1e-6


# Search operators ------------------------------------------------------------

def test_triggered_mutation_always_changes_the_genome():
    rng = random.Random(0)
    for _ in range(2000):
        genome = random_genome(rng=rng)
        before = canonical_genome_repr(genome)
        assert canonical_genome_repr(mutate(genome, 1.0, rng=rng)) != before
        assert canonical_genome_repr(genome) == before      # original untouched


def test_training_settings_are_evolved_and_affect_the_model():
    rng = random.Random(1)
    a = dict(random_genome(rng=rng), learning_rate=0.0003, l2=1e-5)
    b = dict(random_genome(rng=rng), learning_rate=0.003, l2=1e-3)
    children = [crossover(a, b, rng=rng) for _ in range(50)]
    assert {c['learning_rate'] for c in children} == {0.0003, 0.003}
    assert {c['l2'] for c in children} == {1e-5, 1e-3}

    model = build_model(b, input_dim=3, num_classes=2)
    assert float(model.optimizer.learning_rate) == pytest.approx(0.003)
    assert float(model.layers[0].kernel_regularizer.l2) == pytest.approx(1e-3)
    assert 'lr=0.003' in genome_to_label(b)


def test_genomes_without_training_settings_use_the_defaults():
    old = {'layers': [16], 'activation': 'relu', 'dropout': 0.1, 'optimizer': 'adam'}
    assert canonical_genome_repr(old) == canonical_genome_repr({**old, 'learning_rate': 0.001, 'l2': 1e-4})
    assert float(build_model(old, 3, 2).optimizer.learning_rate) == pytest.approx(0.001)


def test_search_never_spends_budget_on_a_repeat():
    trained = []

    def fitness(genome, *args, **kwargs):
        trained.append(canonical_genome_repr(genome))
        return sum(genome['layers']) / 10000, 10, None

    # mutation_rate=0 used to fill later generations with copies
    result = run_ga_search(None, None, None, None, 2, pop_size=6, generations=5, top_k=2,
                           mutation_rate=0.0, compute_fitness_fn=fitness, rng=random.Random(3))
    assert len(trained) == len(set(trained)) == 6 + 4 * 5    # only the elite is carried over
    best = [s['best_fitness'] for s in result['generation_stats']]
    assert best == sorted(best)


def test_cache_returns_best_distinct_genomes_in_order():
    cache = FitnessCache()
    genomes = [{'layers': [n], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adam'} for n in (16, 32, 64)]
    for genome, score in zip(genomes, (0.5, 0.9, 0.7)):
        cache.set(genome, score, 1)
    assert cache.top_genomes(2) == [genomes[1], genomes[2]]
    assert len(cache.top_genomes(10)) == 3
    assert genomes[0] in cache and cache.hits == 0


# Ensemble --------------------------------------------------------------------

def constant_model(probability):
    """A network that always predicts `probability`, whatever the input."""
    bias = np.log(probability / (1 - probability))
    return keras.Sequential([
        keras.layers.Input(shape=(2,)),
        keras.layers.Dense(1, activation='sigmoid', kernel_initializer='zeros',
                           bias_initializer=keras.initializers.Constant(bias))])


def build(probabilities, y_val):
    models = iter([constant_model(p) for p in probabilities])
    genomes = [{'id': i} for i in range(len(probabilities))]
    X = np.zeros((len(y_val), 2), dtype='float32')
    return build_final_ensemble(genomes, X, y_val, 2, X, y_val,
                                build_fn=lambda *a, **k: (next(models), MagicMock())), X


def test_ensemble_is_kept_when_it_beats_the_best_model():
    result, X = build([0.2, 0.8], y_val=np.array([0, 1]))
    assert len(result['genomes']) == 2
    assert np.allclose(result['model'].predict(X, verbose=0), 0.5, atol=1e-5)


def test_ensemble_is_dropped_when_it_is_worse():
    result, X = build([0.9, 0.1], y_val=np.array([1, 1]))
    assert result['genomes'] == [{'id': 0}]
    assert np.allclose(result['model'].predict(X, verbose=0), 0.9, atol=1e-5)


@pytest.mark.parametrize("num_classes", [2, 4])
def test_ensemble_survives_saving_and_loading(tmp_path, num_classes):
    rng = random.Random(5)
    members = [build_model(random_genome(rng=rng), 3, num_classes) for _ in range(3)]
    X = np.random.default_rng(0).normal(size=(5, 3)).astype('float32')
    model = average_models(members)
    expected = np.mean([m.predict(X, verbose=0) for m in members], axis=0)
    assert np.allclose(model.predict(X, verbose=0), expected, atol=1e-5)
    model.save(tmp_path / "m.keras")
    assert np.allclose(keras.models.load_model(tmp_path / "m.keras").predict(X, verbose=0), expected, atol=1e-5)


# Imbalanced data -------------------------------------------------------------

def test_class_weights_depend_on_how_uneven_the_classes_are():
    weights = balanced_class_weights(np.array([0] * 90 + [1] * 10))
    assert weights == pytest.approx({0: 100 / 180, 1: 5.0})
    assert balanced_class_weights(np.array([0] * 52 + [1] * 48)) is None

    # Milder, square-root weights for the rest; the average row weight stays 1
    for counts in ([60, 40], [73, 27], [80, 15, 5]):
        y = np.repeat(np.arange(len(counts)), counts)
        weights = balanced_class_weights(y)
        assert weights[len(counts) - 1] / weights[0] == pytest.approx((counts[0] / counts[-1]) ** 0.5)
        assert np.mean([weights[c] for c in y]) == pytest.approx(1.0)


def test_class_weights_reach_the_network_and_find_more_rare_rows():
    rng = np.random.default_rng(0)
    y = np.array([0] * 270 + [1] * 30)
    X = (rng.normal(size=(300, 3)) + y[:, None] * 1.0).astype('float32')
    genome = {'layers': [16], 'activation': 'relu', 'dropout': 0.0, 'optimizer': 'adam', 'learning_rate': 0.003}

    def rare_rows_found(weights):
        set_seed(0)
        model, _ = build_final_model(genome, X, y, 'classification', 2, epochs=20, X_val=X, y_val=y,
                                     class_weight=weights)
        return int((model.predict(X, verbose=0).ravel()[y == 1] > 0.5).sum())

    assert rare_rows_found(balanced_class_weights(y)) > rare_rows_found(None) + 5


def test_baselines_get_the_same_class_weights():
    rng = np.random.default_rng(0)
    y = np.array([0] * 180 + [1] * 20)
    X = rng.normal(size=(200, 3)) + y[:, None]
    f1 = [{r['model']: r['f1'] for r in run_classification_baselines(X, y, X, y, 2, class_weight=w)}
          for w in (None, balanced_class_weights(y))]
    assert f1[0]['Logistic Regression'] != f1[1]['Logistic Regression']
    assert f1[0]['KNN'] == f1[1]['KNN']      # KNN has no sample weights


@pytest.mark.parametrize("options, expected", [({}, True), ({'class_weights': False}, False),
                                               ({'use_smote': True}, False)])
def test_headless_runner_uses_class_weights(tmp_path, options, expected):
    if options.get('use_smote'):
        pytest.importorskip("imblearn")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(150, 3)), columns=list('abc'))
    df['t'] = ['yes'] * 24 + ['no'] * 126
    df.to_csv(tmp_path / "d.csv", index=False)
    seen = []

    def fitness(genome, *args, class_weight=None, **kwargs):
        seen.append(class_weight)
        return 0.5, 10, None

    def final(genome, X, y, *args, class_weight=None, **kwargs):
        seen.append(class_weight)
        return build_model(genome, X.shape[1], 2), MagicMock(history={'loss': [1.0]})

    config = ExperimentConfig(data_path=str(tmp_path / "d.csv"), target_column='t', population_size=2,
                              generations=1, top_k=1, ensemble_size=1, run_baselines=False,
                              output_dir=str(tmp_path / "runs"), **options)
    with patch("core.experiment_runner.compute_fitness", side_effect=fitness), \
         patch("core.model_builder.compute_fitness", side_effect=fitness), \
         patch("core.experiment_runner.build_final_model", side_effect=final):
        results = run_experiment(config)
    assert len(seen) == 3
    assert all((w is not None) == expected for w in seen)
    assert (results['dataset']['class_weight'] is not None) == expected


@pytest.mark.parametrize("class_weights", [True, False])
def test_benchmark_gives_every_method_the_same_class_weights(tmp_path, class_weights):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(150, 3)), columns=list('abc'))
    df['t'] = ['x'] * 90 + ['y'] * 40 + ['z'] * 20
    df.to_csv(tmp_path / "d.csv", index=False)
    seen = {'search': [], 'final': [], 'mlp': [], 'classical': []}

    def fitness(genome, *args, class_weight=None, **kwargs):
        seen['search'].append(class_weight)
        return rng.random(), 10, None

    def final(kind):
        def build(genome, X_train, *args, class_weight=None, **kwargs):
            seen[kind].append(class_weight)
            return build_model(genome, X_train.shape[1], 3), MagicMock(history={'loss': [1.0]})
        return build

    def classical(*args, class_weight=None, **kwargs):
        seen['classical'].append(class_weight)
        return []

    config = BenchmarkConfig(data_path=str(tmp_path / "d.csv"), target_column='t', population_size=2,
                             generations=1, top_k=1, class_weights=class_weights,
                             output_dir=str(tmp_path / "runs"))
    with patch("core.model_builder.compute_fitness", side_effect=fitness), \
         patch("core.benchmark_runner.build_final_model", side_effect=final('final')), \
         patch("core.fixed_baselines.build_final_model", side_effect=final('mlp')), \
         patch("core.benchmark_runner.run_classification_baselines", side_effect=classical):
        run_benchmark(config)
    assert [len(seen[k]) for k in ('search', 'final', 'mlp', 'classical')] == [4, 2, 3, 1]
    every = [w for calls in seen.values() for w in calls]
    assert all(w == every[0] for w in every)
    assert (every[0] is not None) == class_weights
