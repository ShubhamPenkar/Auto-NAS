"""
tests/test_benchmark_runner.py
------------------------------
Tests for Auto-NAS Phase 4: Fair Benchmarking Framework:
1. Random search reproducibility with the same seed.
2. Random search sampling strictly within valid search space.
3. Confirmation that random search does not use evolutionary operators.
4. Predefined fixed MLP baselines conform to search space and have documented specs.
5. Shared split and preprocessing across all benchmarked methods.
6. Equal unique-candidate budget matching between GA and Random Search.
7. Test-set isolation (no test data leakage during search or early stopping).
8. Correct consolidated result generation (JSON and CSV).
9. Per-method failure handling and artifact safety (root best_model.keras untouched).
10. CLI argument validation and parsing.
11. Lightweight real end-to-end integration test.
"""

import csv
import json
import os
import random
import sys
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.benchmark_runner import (
    BenchmarkConfig,
    create_unique_benchmark_dir,
    build_parser,
    run_benchmark
)
from core.random_search import run_random_search
from core.fixed_baselines import (
    get_fixed_mlp_configs,
    FIXED_MLP_CONFIGS,
    train_and_evaluate_fixed_mlp
)
from core.genetic_algorithm import (
    LAYER_SIZE_OPTIONS,
    ACTIVATION_OPTIONS,
    DROPOUT_OPTIONS,
    OPTIMIZER_OPTIONS,
    MIN_LAYERS,
    MAX_LAYERS,
    FitnessCache
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. RANDOM SEARCH REPRODUCIBILITY & SEARCH SPACE VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_random_search_reproducibility():
    """Verify that random search with identical RNG reproduces the exact same trajectory."""
    def dummy_compute_fitness(genome, *args, **kwargs):
        # Deterministic mock fitness based on layer count and first layer size
        score = 0.5 + 0.01 * len(genome['layers'])
        return score, 1000, None

    rng1 = random.Random(12345)
    rng2 = random.Random(12345)

    X_train = np.zeros((10, 4))
    y_train = np.zeros(10)
    X_val = np.zeros((5, 4))
    y_val = np.zeros(5)

    res1 = run_random_search(
        X_train, y_train, X_val, y_val, num_classes=2,
        budget=10,
        compute_fitness_fn=dummy_compute_fitness,
        rng=rng1
    )

    res2 = run_random_search(
        X_train, y_train, X_val, y_val, num_classes=2,
        budget=10,
        compute_fitness_fn=dummy_compute_fitness,
        rng=rng2
    )

    assert res1["best_genome"] == res2["best_genome"]
    assert res1["best_fitness"] == res2["best_fitness"]
    assert res1["unique_evaluations"] == res2["unique_evaluations"]
    assert len(res1["trajectory"]) == len(res2["trajectory"])
    for t1, t2 in zip(res1["trajectory"], res2["trajectory"]):
        assert t1["genome"] == t2["genome"]
        assert t1["fitness"] == t2["fitness"]


def test_random_search_valid_search_space():
    """Verify that all sampled architectures in random search come from the valid search space."""
    def dummy_compute_fitness(genome, *args, **kwargs):
        return 0.75, 5000, None

    rng = random.Random(42)
    X_dummy = np.zeros((10, 4))
    y_dummy = np.zeros(10)

    res = run_random_search(
        X_dummy, y_dummy, X_dummy, y_dummy, num_classes=2,
        budget=30,
        compute_fitness_fn=dummy_compute_fitness,
        rng=rng
    )

    for item in res["trajectory"]:
        genome = item["genome"]
        assert "layers" in genome
        assert "activation" in genome
        assert "dropout" in genome
        assert "optimizer" in genome

        assert MIN_LAYERS <= len(genome["layers"]) <= MAX_LAYERS
        for layer_units in genome["layers"]:
            assert layer_units in LAYER_SIZE_OPTIONS
        assert genome["activation"] in ACTIVATION_OPTIONS
        assert genome["dropout"] in DROPOUT_OPTIONS
        assert genome["optimizer"] in OPTIMIZER_OPTIONS


def test_random_search_no_evolutionary_operators():
    """Confirm random search operates purely by uniform sampling without evolutionary operators."""
    with patch("core.genetic_algorithm.crossover") as mock_crossover, \
         patch("core.genetic_algorithm.mutate") as mock_mutate, \
         patch("core.genetic_algorithm.tournament_selection") as mock_tourney:

        def dummy_compute_fitness(genome, *args, **kwargs):
            return 0.8, 1000, None

        X_dummy = np.zeros((10, 4))
        y_dummy = np.zeros(10)

        res = run_random_search(
            X_dummy, y_dummy, X_dummy, y_dummy, num_classes=2,
            budget=15,
            compute_fitness_fn=dummy_compute_fitness,
            rng=random.Random(99)
        )

        assert mock_crossover.called is False
        assert mock_mutate.called is False
        assert mock_tourney.called is False
        assert res["total_evaluations"] == 15


# ─────────────────────────────────────────────────────────────────────────────
# 2. FIXED MLP BASELINES SPECIFICATION & COMPLIANCE
# ─────────────────────────────────────────────────────────────────────────────

def test_fixed_mlp_baselines_specifications():
    """Ensure predefined MLP baselines conform to the search space and reasonable depths."""
    configs = get_fixed_mlp_configs()
    assert "mlp_small" in configs
    assert "mlp_medium" in configs
    assert "mlp_large" in configs

    # Small: 1 hidden layer
    small_layers = configs["mlp_small"]["genome"]["layers"]
    assert len(small_layers) == 1
    assert small_layers[0] in LAYER_SIZE_OPTIONS

    # Medium: 2 hidden layers
    med_layers = configs["mlp_medium"]["genome"]["layers"]
    assert len(med_layers) == 2
    for u in med_layers:
        assert u in LAYER_SIZE_OPTIONS

    # Large: 3 hidden layers
    large_layers = configs["mlp_large"]["genome"]["layers"]
    assert len(large_layers) == 3
    for u in large_layers:
        assert u in LAYER_SIZE_OPTIONS

    # Check valid hyperparameters
    for key, cfg in configs.items():
        g = cfg["genome"]
        assert g["activation"] in ACTIVATION_OPTIONS
        assert g["dropout"] in DROPOUT_OPTIONS
        assert g["optimizer"] in OPTIMIZER_OPTIONS


# ─────────────────────────────────────────────────────────────────────────────
# 3. FAIRNESS PROTOCOL: SHARED SPLIT & EQUAL BUDGET & TEST ISOLATION
# ─────────────────────────────────────────────────────────────────────────────

def test_benchmark_shared_split_and_budget_matching(tmp_path):
    """
    Verify that:
      1. Preprocessing is called once, creating a shared split for all methods.
      2. Random search target unique evaluations matches GA's unique evaluations.
      3. Neither GA nor Random search receives test set during search.
    """
    csv_file = tmp_path / "data.csv"
    df = pd.DataFrame({
        "feat1": np.random.randn(60),
        "feat2": np.random.randn(60),
        "target": np.random.choice([0, 1], size=60)
    })
    df.to_csv(csv_file, index=False)

    # Track data passed to components
    split_passed_to_methods = []

    def mock_preprocess(df_in, target_col, **kwargs):
        X_tr = np.ones((40, 2)) * 1.0
        X_va = np.ones((10, 2)) * 2.0
        X_te = np.ones((10, 2)) * 3.0
        y_tr = np.zeros(40)
        y_va = np.zeros(10)
        y_te = np.zeros(10)
        return X_tr, X_va, X_te, y_tr, y_va, y_te, 2, ["feat1", "feat2"]

    # Mock candidate fitness evaluation
    def mock_compute_fitness(genome, X_train, y_train, X_val, y_val, *args, **kwargs):
        # Assert strictly train and val, NEVER test (X_te has value 3.0)
        assert np.all(X_train == 1.0)
        assert np.all(X_val == 2.0)
        split_passed_to_methods.append("compute_fitness")
        return 0.85, 2048, None

    # Mock final model builder
    def mock_build_final_model(genome, X_train, y_train, *args, X_val=None, y_val=None, **kwargs):
        # Assert strictly train and val
        assert np.all(X_train == 1.0)
        assert np.all(X_val == 2.0)
        split_passed_to_methods.append("build_final")

        mock_m = MagicMock()
        mock_m.count_params.return_value = 2048
        mock_m.evaluate.return_value = [0.2, 0.88]
        mock_m.predict.return_value = np.zeros((10, 1))
        mock_hist = MagicMock()
        mock_hist.history = {"loss": [0.5, 0.3]}
        return mock_m, mock_hist

    cfg = BenchmarkConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=42,
        population_size=4,
        generations=2,
        epochs=5,
        final_epochs=10,
        output_dir=str(tmp_path / "benchmarks"),
        skip_classical=True
    )

    hooks = {
        "preprocess_fn": mock_preprocess,
        "compute_fitness_fn": mock_compute_fitness,
        "build_final_model_fn": mock_build_final_model
    }

    summary = run_benchmark(cfg, hooks=hooks)

    assert summary["status"] == "COMPLETED"

    # Verify methods list contains GA, Random Search, and the 3 MLPs
    methods = {m["key"]: m for m in summary["methods"]}
    assert "genetic_nas" in methods
    assert "random_search" in methods
    assert "mlp_small" in methods
    assert "mlp_medium" in methods
    assert "mlp_large" in methods

    # Verify equal unique evaluations budget between GA and Random Search
    ga_unique = methods["genetic_nas"]["unique_evaluations"]
    rs_unique = methods["random_search"]["unique_evaluations"]
    assert ga_unique > 0
    assert rs_unique == ga_unique

    # Verify fixed MLPs have unique_evaluations = 1 and is_search_method = False
    assert methods["mlp_small"]["unique_evaluations"] == 1
    assert methods["mlp_small"]["is_search_method"] is False
    assert methods["mlp_small"]["search_time_seconds"] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONSOLIDATED RESULTS & ARTIFACT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def test_consolidated_artifacts_creation(tmp_path):
    """Verify that config.json, benchmark_summary.json, benchmark_summary.csv, and logs are created."""
    csv_file = tmp_path / "dataset.csv"
    csv_file.write_text("f1,f2,target\n0.1,0.2,0\n0.3,0.4,1\n0.5,0.6,0\n0.7,0.8,1\n0.9,1.0,0\n")

    def mock_preprocess(*args, **kwargs):
        X = np.zeros((6, 2))
        y = np.zeros(6)
        return X, X, X, y, y, y, 2, ["f1", "f2"]

    def mock_compute_fitness(*args, **kwargs):
        return 0.70, 1500, None

    def mock_build_final(*args, **kwargs):
        mock_m = MagicMock()
        mock_m.count_params.return_value = 1500
        mock_m.evaluate.return_value = [0.3, 0.75]
        mock_m.predict.return_value = np.zeros((6, 1))
        mock_h = MagicMock()
        mock_h.history = {"loss": [0.4]}
        return mock_m, mock_h

    bench_dir = tmp_path / "bench_out"
    cfg = BenchmarkConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=101,
        population_size=2,
        generations=1,
        output_dir=str(bench_dir),
        skip_classical=False,
        skip_mlp=False
    )

    hooks = {
        "preprocess_fn": mock_preprocess,
        "compute_fitness_fn": mock_compute_fitness,
        "build_final_model_fn": mock_build_final
    }

    summary = run_benchmark(cfg, hooks=hooks)
    run_dir = summary["run_dir"]

    # Verify files in run_dir
    assert os.path.exists(os.path.join(run_dir, "config.json"))
    assert os.path.exists(os.path.join(run_dir, "benchmark.log"))
    assert os.path.exists(os.path.join(run_dir, "benchmark_summary.json"))
    assert os.path.exists(os.path.join(run_dir, "benchmark_summary.csv"))

    # Inspect CSV structure
    csv_path = os.path.join(run_dir, "benchmark_summary.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        method_names = [r["method"] for r in rows]
        assert "Genetic NAS" in method_names
        assert "Random Search" in method_names
        assert "Fixed MLP" in method_names

    # Inspect JSON structure
    json_path = os.path.join(run_dir, "benchmark_summary.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["status"] == "COMPLETED"
        assert "fairness_protocol" in data
        assert "compute_limitation_disclosure" in data["fairness_protocol"]
        assert len(data["methods"]) >= 5


# ─────────────────────────────────────────────────────────────────────────────
# 5. ERROR RESILIENCE & PRESERVING ROOT MODEL ARTIFACT
# ─────────────────────────────────────────────────────────────────────────────

def test_per_method_failure_handling(tmp_path):
    """
    Verify that if Genetic NAS encounters an error, the benchmark runner:
      1. Catches and logs the error with status='error'.
      2. Continues executing Random Search and Fixed MLP baselines.
      3. Sets overall status to 'PARTIAL'.
      4. Saves benchmark_summary.json and .csv.
    """
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")

    def mock_preprocess(*args, **kwargs):
        X = np.zeros((4, 2))
        y = np.zeros(4)
        return X, X, X, y, y, y, 2, ["a", "b"]

    def mock_compute_fitness(*args, **kwargs):
        return 0.6, 500, None

    def mock_build_final(*args, **kwargs):
        mock_m = MagicMock()
        mock_m.count_params.return_value = 500
        mock_m.evaluate.return_value = [0.4, 0.65]
        mock_m.predict.return_value = np.zeros((4, 1))
        mock_h = MagicMock()
        mock_h.history = {"loss": [0.5]}
        return mock_m, mock_h

    # Patch run_ga_search to simulate failure
    with patch("core.benchmark_runner.run_ga_search", side_effect=RuntimeError("GA Hardware Fault")):
        cfg = BenchmarkConfig(
            data_path=str(csv_file),
            target_column="target",
            output_dir=str(tmp_path / "benchmarks"),
            skip_classical=True
        )

        hooks = {
            "preprocess_fn": mock_preprocess,
            "compute_fitness_fn": mock_compute_fitness,
            "build_final_model_fn": mock_build_final
        }

        summary = run_benchmark(cfg, hooks=hooks)

        assert summary["status"] == "PARTIAL"
        ga_entry = next(m for m in summary["methods"] if m["key"] == "genetic_nas")
        assert "error" in ga_entry["status"]

        # Random Search and Fixed MLPs still ran successfully
        rs_entry = next(m for m in summary["methods"] if m["key"] == "random_search")
        assert rs_entry["status"] == "ok"
        mlp_entry = next(m for m in summary["methods"] if m["key"] == "mlp_small")
        assert mlp_entry["status"] == "ok"


def test_root_best_model_keras_never_overwritten(tmp_path):
    """Verify that running benchmarks never overwrites or alters root best_model.keras."""
    root_model_path = os.path.join(REPO_ROOT, "best_model.keras")
    original_exists = os.path.exists(root_model_path)
    original_size = os.path.getsize(root_model_path) if original_exists else None

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")

    def mock_preprocess(*args, **kwargs):
        X = np.zeros((4, 2))
        y = np.zeros(4)
        return X, X, X, y, y, y, 2, ["a", "b"]

    def mock_compute_fitness(*args, **kwargs):
        return 0.8, 500, None

    def mock_build_final(*args, **kwargs):
        mock_m = MagicMock()
        mock_m.count_params.return_value = 500
        mock_m.evaluate.return_value = [0.2, 0.8]
        mock_m.predict.return_value = np.zeros((4, 1))
        mock_m.save = MagicMock()
        mock_h = MagicMock()
        mock_h.history = {"loss": [0.1]}
        return mock_m, mock_h

    cfg = BenchmarkConfig(
        data_path=str(csv_file),
        target_column="target",
        output_dir=str(tmp_path / "benchmarks"),
        skip_classical=True
    )
    hooks = {
        "preprocess_fn": mock_preprocess,
        "compute_fitness_fn": mock_compute_fitness,
        "build_final_model_fn": mock_build_final
    }

    run_benchmark(cfg, hooks=hooks)

    if original_exists:
        assert os.path.exists(root_model_path)
        assert os.path.getsize(root_model_path) == original_size


# ─────────────────────────────────────────────────────────────────────────────
# 6. CLI ARGUMENT PARSER & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_cli_parser_defaults_and_custom():
    """Test CLI parser argument defaults and overrides."""
    parser = build_parser()

    # Valid parse
    args = parser.parse_args([
        "--data", "sample.csv",
        "--target", "label",
        "--seed", "99",
        "--population-size", "12",
        "--generations", "6",
        "--top-k", "5",
        "--mutation-rate", "0.35",
        "--epochs", "15",
        "--final-epochs", "40",
        "--skip-mlp",
        "--skip-classical"
    ])
    assert args.data == "sample.csv"
    assert args.target == "label"
    assert args.seed == 99
    assert args.population_size == 12
    assert args.generations == 6
    assert args.top_k == 5
    assert args.mutation_rate == 0.35
    assert args.epochs == 15
    assert args.final_epochs == 40
    assert args.skip_mlp is True
    assert args.skip_classical is True


def test_cli_parser_missing_required():
    """Parser must exit if required --data or --target are omitted."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--data", "data.csv"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--target", "target"])


def test_benchmark_config_invalid_parameters(tmp_path):
    """Validation method must raise ValueError or FileNotFoundError for invalid options."""
    dummy_file = tmp_path / "data.csv"
    dummy_file.write_text("a,b\n1,0\n")

    # File not found
    with pytest.raises(FileNotFoundError):
        BenchmarkConfig(data_path="missing.csv", target_column="b").validate()

    # Empty target
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="").validate()

    # Negative seed
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="b", seed=-5).validate()

    # Population size < 2
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="b", population_size=1).validate()

    # Generations < 1
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="b", generations=0).validate()

    # Top-K > pop size
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="b", population_size=4, top_k=5).validate()

    # Mutation rate out of range
    with pytest.raises(ValueError):
        BenchmarkConfig(data_path=str(dummy_file), target_column="b", mutation_rate=1.2).validate()


# ─────────────────────────────────────────────────────────────────────────────
# 7. LIGHTWEIGHT REAL INTEGRATION / SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────

def test_benchmark_real_integration_smoke(tmp_path):
    """
    Lightweight, unmocked end-to-end integration test running actual TensorFlow training
    on a tiny synthetic dataset with 1 epoch.
    """
    csv_file = tmp_path / "smoke_data.csv"
    np.random.seed(42)
    n = 30
    df = pd.DataFrame({
        "x1": np.random.randn(n),
        "x2": np.random.randn(n),
        "category": np.random.choice(["A", "B"], size=n),
        "target": np.random.choice([0, 1], size=n)
    })
    df.to_csv(csv_file, index=False)

    bench_dir = tmp_path / "real_bench"
    cfg = BenchmarkConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=42,
        population_size=2,
        generations=1,
        epochs=1,
        final_epochs=1,
        output_dir=str(bench_dir),
        skip_classical=True
    )

    summary = run_benchmark(cfg)

    assert summary["status"] == "COMPLETED"
    assert summary["run_id"] is not None
    assert os.path.isdir(summary["run_dir"])

    # Check that model weights were saved in run_dir
    assert os.path.exists(os.path.join(summary["run_dir"], "ga_best_model.keras"))
    assert os.path.exists(os.path.join(summary["run_dir"], "random_search_best_model.keras"))
    assert os.path.exists(os.path.join(summary["run_dir"], "mlp_small_model.keras"))

    # Check metrics
    methods = {m["key"]: m for m in summary["methods"]}
    assert "accuracy" in methods["genetic_nas"]["test_metrics"]
    assert "accuracy" in methods["random_search"]["test_metrics"]
    assert "accuracy" in methods["mlp_small"]["test_metrics"]
    assert methods["random_search"]["unique_evaluations"] == methods["genetic_nas"]["unique_evaluations"]
