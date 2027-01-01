"""
tests/test_pilot.py
-------------------
Checks that the pilot study compares its methods fairly. No real training.
"""

import json
import os
import random
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.ensemble
import core.genetic_algorithm as ga
import core.model_builder as mb
from scripts import run_pilot as pilot

CFG = {**pilot.FULL, 'epochs': 1, 'final_epochs': 1}


@pytest.fixture
def fake_training(monkeypatch):
    """Replace training with instant fakes and record what each stage was given."""
    log = {'search': [], 'final': [], 'seeds': []}
    X, y = np.zeros((6, 2)), np.array([0, 1] * 3)
    monkeypatch.setattr(pilot, 'load_split', lambda table, split: (X, X, X, y, y, y, 2, {0: 1.0, 1: 2.0}))
    real_set_seed = ga.set_seed

    def set_seed(seed):
        log['seeds'].append(seed)
        random.seed(seed)

    def fitness(genome, *args, class_weight=None, epochs=None, **kwargs):
        log['search'].append((genome, log['seeds'][-1], class_weight, epochs))
        return random.random(), 10, None

    def final(genome, *args, class_weight=None, epochs=None, **kwargs):
        log['final'].append((genome, log['seeds'][-1], class_weight, epochs))
        model = MagicMock()
        model.predict.side_effect = lambda X, **k: np.full((len(X), 1), 0.5)
        model.count_params.return_value = 10
        return model, MagicMock()

    monkeypatch.setattr(ga, 'set_seed', set_seed)
    monkeypatch.setattr(mb, 'compute_fitness', fitness)
    monkeypatch.setattr(mb, 'build_final_model', final)
    monkeypatch.setattr(core.ensemble, 'average_models', lambda models: models[0])
    assert real_set_seed is not set_seed
    return log


def test_full_plan_matches_the_written_plan():
    assert pilot.model_budget(pilot.FULL) == 26
    tasks = pilot.task_list(pilot.FULL)
    assert len(tasks) == len(set(tasks)) == 6 * 3 + 6 * 5 * 4
    noise = 6 * 3 * pilot.FULL['noise_archs'] * pilot.FULL['noise_repeats']
    assert noise == 540


@pytest.mark.parametrize("method", pilot.SEARCH_METHODS)
def test_each_method_trains_the_same_number_of_models(fake_training, method):
    result = pilot.run_search(method, 'vehicle', 2, CFG)
    search, final = fake_training['search'], fake_training['final']
    assert len(search) == 26
    assert len(final) == 3
    distinct = {ga.canonical_genome_repr(g) for g, *_ in search}
    assert len(distinct) == (1 if method == 'fixed' else 26)

    # Same training seeds in every method, and the same settings throughout
    assert [seed for _, seed, *_ in search] == list(range(2000, 2026))
    assert all(w == {0: 1.0, 1: 2.0} and e == 1 for _, _, w, e in search + final)

    # The three best candidates are trained again from their own seeds, best first
    best = sorted(result['candidates'], key=lambda c: -c['val_fitness'])[:3]
    assert [(g, s) for g, s, *_ in final] == [(c['genome'], c['seed']) for c in best]


def test_noise_part_reuses_architectures_and_restores_the_scorer(fake_training):
    original = mb.log_loss_score
    first = pilot.run_noise('vehicle', 1, CFG)
    second = pilot.run_noise('vehicle', 2, CFG)
    assert mb.log_loss_score is original
    assert first['genomes'] == second['genomes']
    assert len(first['rows']) == 30
    assert pilot.run_noise('car', 1, CFG)['genomes'] != first['genomes']


def test_noise_summary_separates_architectures_from_luck():
    def rows(test_scores, val_scores):
        return [{'arch': a, 'repeat': r, 'val_fitness': val_scores[a][r],
                 'test': {'log_loss': -np.log(test_scores[a][r])}}
                for a in range(len(test_scores)) for r in range(len(test_scores[a]))]

    real = np.array([[.5, .5], [.7, .7], [.9, .9]])
    summary = pilot.noise_summary(rows(real, real))
    assert summary['sd_repeats'] == pytest.approx(0)
    assert summary['sd_architectures'] == pytest.approx(0.2)
    assert summary['val_test_rank_corr'] == pytest.approx(1)
    assert summary['loss_from_picking'] == pytest.approx(0)

    luck = np.array([[.5, .9], [.9, .5], [.7, .7]])
    summary = pilot.noise_summary(rows(luck, -real))      # validation prefers architecture 0
    assert summary['sd_architectures'] == pytest.approx(0)
    assert summary['sd_repeats'] > 0.1


def test_paired_difference():
    mean, se, clear = pilot.paired([1.0, 2.0, 3.0], [0.9, 1.9, 2.9])
    assert mean == pytest.approx(-0.1) and clear
    assert pilot.paired([1.0, 2.0], [2.0, 1.0])[2] is False
    assert pilot.paired([1.0], [2.0]) == (1.0, None, None)


def test_changed_settings_cannot_be_mixed_into_a_run(tmp_path):
    out = str(tmp_path)
    pilot.prepare(out, CFG)
    pilot.prepare(out, CFG)                               # resuming is fine
    with pytest.raises(SystemExit, match="different settings"):
        pilot.prepare(out, {**CFG, 'epochs': 2})
    with open(os.path.join(out, 'config.json'), encoding='utf-8') as f:
        assert json.load(f)['budget'] == 26
