"""
tests/test_experiment_runner.py
-------------------------------
Tests for Auto-NAS Phase 3: Headless Experiment Runner:
1. Configuration and CLI argument validation.
2. Error handling for non-existent datasets and invalid target columns.
3. Unique run directory generation without overwriting earlier experiments.
4. Complete artifact creation (config.json, results.json, generation_metrics.csv, run.log, best_model.keras).
5. Error handling and status recording for failed runs.
6. Data leakage prevention and train/val/test separation.
7. Lightweight end-to-end real integration test.
"""

import csv
import json
import os
import sys
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.experiment_runner import (
    ExperimentConfig,
    create_unique_run_dir,
    build_parser,
    run_experiment
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION & CLI ARGUMENT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_config_validation_valid(tmp_path):
    """Test that a valid configuration passes validation."""
    csv_file = tmp_path / "valid.csv"
    csv_file.write_text("a,b,target\n1,2,0\n3,4,1\n")

    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=42,
        population_size=10,
        generations=5,
        top_k=4,
        mutation_rate=0.25,
        epochs=15,
        final_epochs=50,
        output_dir=str(tmp_path / "runs")
    )
    # Should not raise
    cfg.validate()
    d = cfg.to_dict()
    assert d["population_size"] == 10
    assert d["target_column"] == "target"


def test_config_validation_invalid_dataset_path(tmp_path):
    """Non-existent dataset path should raise FileNotFoundError."""
    cfg = ExperimentConfig(
        data_path=str(tmp_path / "does_not_exist.csv"),
        target_column="target"
    )
    with pytest.raises(FileNotFoundError):
        cfg.validate()


def test_config_validation_invalid_parameters(tmp_path):
    """Invalid parameter values must raise ValueError."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,target\n1,0\n")

    # Empty target
    with pytest.raises(ValueError, match="Target column"):
        ExperimentConfig(data_path=str(csv_file), target_column="").validate()

    # Negative seed
    with pytest.raises(ValueError, match="Random seed"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", seed=-1).validate()

    # Population size too small
    with pytest.raises(ValueError, match="Population size"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", population_size=1).validate()

    # Generations < 1
    with pytest.raises(ValueError, match="Generations"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", generations=0).validate()

    # Top-k > population size
    with pytest.raises(ValueError, match="Top-K"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", population_size=5, top_k=6).validate()

    # Mutation rate out of bounds
    with pytest.raises(ValueError, match="Mutation rate"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", mutation_rate=1.5).validate()

    # Epochs < 1
    with pytest.raises(ValueError, match="Epochs per candidate"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", epochs=0).validate()

    # Final epochs < 1
    with pytest.raises(ValueError, match="Final training epochs"):
        ExperimentConfig(data_path=str(csv_file), target_column="target", final_epochs=0).validate()


def test_cli_parser_defaults_and_options(tmp_path):
    """Verify that CLI parser resolves options and requires required arguments."""
    parser = build_parser()

    # Missing required --data and --target
    with pytest.raises(SystemExit):
        parser.parse_args([])

    # Parse valid CLI args
    args = parser.parse_args([
        "--data", "data/test.csv",
        "--target", "class_col",
        "--seed", "123",
        "--population-size", "8",
        "--generations", "3",
        "--epochs", "10",
        "--final-epochs", "40",
        "--use-smote",
        "--skip-baselines",
        "--output-dir", "custom_runs",
        "--run-id", "my_custom_run"
    ])

    assert args.data == "data/test.csv"
    assert args.target == "class_col"
    assert args.seed == 123
    assert args.population_size == 8
    assert args.generations == 3
    assert args.epochs == 10
    assert args.final_epochs == 40
    assert args.use_smote is True
    assert args.skip_baselines is True
    assert args.output_dir == "custom_runs"
    assert args.run_id == "my_custom_run"


# ─────────────────────────────────────────────────────────────────────────────
# 2. UNIQUE RUN DIRECTORY & COLLISION PROTECTION
# ─────────────────────────────────────────────────────────────────────────────

def test_unique_run_directories(tmp_path):
    """Running multiple times with the same output dir and prefix creates non-colliding folders."""
    out_dir = str(tmp_path / "experiments")

    run_dir1 = create_unique_run_dir(out_dir, run_id="benchmark_run", seed=42)
    run_dir2 = create_unique_run_dir(out_dir, run_id="benchmark_run", seed=42)
    run_dir3 = create_unique_run_dir(out_dir, run_id="benchmark_run", seed=42)

    assert os.path.exists(run_dir1)
    assert os.path.exists(run_dir2)
    assert os.path.exists(run_dir3)

    assert run_dir1 != run_dir2
    assert run_dir2 != run_dir3
    assert run_dir1 != run_dir3
    assert os.path.basename(run_dir1) == "benchmark_run"
    assert os.path.basename(run_dir2) == "benchmark_run_1"
    assert os.path.basename(run_dir3) == "benchmark_run_2"


# ─────────────────────────────────────────────────────────────────────────────
# 3. FAILED RUN HANDLING
# ─────────────────────────────────────────────────────────────────────────────

def test_failed_run_invalid_target_column(tmp_path):
    """If target column does not exist in CSV, run fails cleanly and records FAILED status."""
    csv_file = tmp_path / "data.csv"
    df = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5, 6, 7, 8],
        "feature2": [10, 20, 30, 40, 50, 60, 70, 80],
        "label": [0, 1, 0, 1, 0, 1, 0, 1]
    })
    df.to_csv(csv_file, index=False)

    out_dir = tmp_path / "exp_fail"
    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="non_existent_column",
        output_dir=str(out_dir),
        run_id="test_missing_col"
    )

    with pytest.raises(ValueError, match="not found in dataframe"):
        run_experiment(cfg)

    run_dir = out_dir / "test_missing_col"
    assert run_dir.exists()

    # config.json should exist
    assert (run_dir / "config.json").exists()

    # results.json should exist and record status FAILED
    results_path = run_dir / "results.json"
    assert results_path.exists()
    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    assert res["status"] == "FAILED"
    assert res["error_type"] == "ValueError"
    assert "non_existent_column" in res["error"]

    # run.log should exist and contain error
    log_path = run_dir / "run.log"
    assert log_path.exists()
    log_content = log_path.read_text(encoding="utf-8")
    assert "ERROR" in log_content
    assert "non_existent_column" in log_content


def test_failed_run_insufficient_samples(tmp_path):
    """If dataset is too small to split safely, failure is cleanly captured."""
    csv_file = tmp_path / "tiny.csv"
    df = pd.DataFrame({
        "feature1": [1, 2],
        "target": [0, 1]
    })
    df.to_csv(csv_file, index=False)

    out_dir = tmp_path / "exp_tiny"
    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="target",
        output_dir=str(out_dir),
        run_id="test_tiny"
    )

    with pytest.raises(ValueError, match="insufficient samples"):
        run_experiment(cfg)

    run_dir = out_dir / "test_tiny"
    results_path = run_dir / "results.json"
    assert results_path.exists()
    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    assert res["status"] == "FAILED"


# ─────────────────────────────────────────────────────────────────────────────
# 4. ARTIFACT CREATION & MOCKED EXPENSIVE TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def test_successful_run_creates_all_artifacts_and_metrics(tmp_path):
    """
    Test successful execution with mocked expensive training:
    Verifies creation of config.json, results.json, generation_metrics.csv,
    run.log, and local best_model.keras, without touching root files.
    """
    # Create synthetic dataset with 30 rows
    np.random.seed(42)
    n = 30
    df = pd.DataFrame({
        "num1": np.random.randn(n),
        "num2": np.random.randn(n),
        "cat1": ["A" if i % 2 == 0 else "B" for i in range(n)],
        "target": [0 if i < 15 else 1 for i in range(n)]
    })
    csv_file = tmp_path / "synthetic.csv"
    df.to_csv(csv_file, index=False)

    out_dir = tmp_path / "experiments"
    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=42,
        population_size=4,
        generations=2,
        top_k=2,
        mutation_rate=0.2,
        epochs=5,
        final_epochs=10,
        ensemble_size=1,
        output_dir=str(out_dir),
        run_baselines=True,
        run_id="mock_success_run"
    )

    # Mock compute_fitness to avoid neural network training
    def mock_compute_fitness(genome, X_train, y_train, X_val, y_val, problem_type, num_classes, epochs=20):
        # Fake fitness deterministic on sum of layers
        fitness = 0.5 + (sum(genome["layers"]) % 100) / 200.0
        num_params = sum(genome["layers"]) * 10
        mock_history = MagicMock()
        mock_history.history = {"loss": [0.5, 0.4]}
        return round(float(fitness), 5), num_params, mock_history

    # Mock build_final_model
    mock_model = MagicMock()
    mock_model.count_params.return_value = 1234
    mock_model.predict.return_value = np.array([[0.2], [0.8], [0.3], [0.9], [0.1]])
    mock_history = MagicMock()
    mock_history.history = {"loss": [0.6, 0.5, 0.4]}

    def mock_build_final_model(genome, X_train, y_train, problem_type, num_classes, epochs=100, X_val=None, y_val=None):
        return mock_model, mock_history

    # Mock comparator baselines to be fast
    def mock_baselines(X_train, y_train, X_test, y_test, num_classes, **kwargs):
        return [
            {"model": "Logistic Regression", "accuracy": 0.8, "f1": 0.8, "roc_auc": 0.85, "predict_time": 0.001, "params": 4, "status": "ok"}
        ]

    # Verify root best_model.keras before run
    root_model_path = os.path.join(REPO_ROOT, "best_model.keras")
    root_exists_before = os.path.exists(root_model_path)
    root_mtime_before = os.path.getmtime(root_model_path) if root_exists_before else None

    with patch("core.model_builder.compute_fitness", side_effect=mock_compute_fitness), \
         patch("core.experiment_runner.build_final_model", side_effect=mock_build_final_model), \
         patch("core.experiment_runner.run_classification_baselines", side_effect=mock_baselines):

        results = run_experiment(cfg)

    run_dir = out_dir / "mock_success_run"
    assert run_dir.exists()

    # 1. config.json
    config_file = run_dir / "config.json"
    assert config_file.exists()
    with open(config_file, "r", encoding="utf-8") as f:
        loaded_cfg = json.load(f)
    assert loaded_cfg["population_size"] == 4
    assert loaded_cfg["generations"] == 2
    assert loaded_cfg["target_column"] == "target"

    # 2. results.json
    results_file = run_dir / "results.json"
    assert results_file.exists()
    with open(results_file, "r", encoding="utf-8") as f:
        loaded_res = json.load(f)
    assert loaded_res["status"] == "COMPLETED"
    assert loaded_res["search"]["generations"] == 2
    assert loaded_res["search"]["population_size"] == 4
    assert "best_genome" in loaded_res["search"]
    assert "cache_stats" in loaded_res["search"]
    assert loaded_res["final_model"]["parameters"] == 1234
    assert "accuracy" in loaded_res["final_model"]["test_metrics"]
    assert len(loaded_res["baselines"]) == 1

    # 3. generation_metrics.csv
    csv_metrics_file = run_dir / "generation_metrics.csv"
    assert csv_metrics_file.exists()
    metrics_df = pd.read_csv(csv_metrics_file)
    assert len(metrics_df) == 2
    assert list(metrics_df.columns) == [
        "generation", "best_fitness", "avg_fitness",
        "unique_genomes", "diversity_ratio", "cache_hits", "total_cache_hits"
    ]
    assert metrics_df["generation"].tolist() == [1, 2]

    # 4. run.log
    log_file = run_dir / "run.log"
    assert log_file.exists()
    log_text = log_file.read_text(encoding="utf-8")
    assert "Auto-NAS Headless Experiment Runner" in log_text
    assert "Gen 1/2 complete" in log_text
    assert "Gen 2/2 complete" in log_text
    assert "Experiment finished successfully" in log_text

    # 5. Check mock_model.save was called targeting run_dir/best_model.keras
    mock_model.save.assert_called_once()
    saved_path_arg = mock_model.save.call_args[0][0]
    assert saved_path_arg == str(run_dir / "best_model.keras")

    # 6. Verify root best_model.keras was NOT touched or overwritten
    if root_exists_before:
        assert os.path.exists(root_model_path)
        assert os.path.getmtime(root_model_path) == root_mtime_before


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAIN / VAL / TEST SEPARATION & LEAKAGE CHECK
# ─────────────────────────────────────────────────────────────────────────────

def test_train_val_test_isolation_during_run(tmp_path):
    """
    Ensure the test set is isolated from GA fitness evaluation and final model training,
    and is only evaluated at the end for reporting.
    """
    np.random.seed(42)
    n = 20
    df = pd.DataFrame({
        "x": np.arange(n, dtype=float),
        "target": [0] * 10 + [1] * 10
    })
    csv_file = tmp_path / "isolation.csv"
    df.to_csv(csv_file, index=False)

    out_dir = tmp_path / "exp_iso"
    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="target",
        population_size=2,
        generations=1,
        top_k=1,
        epochs=1,
        final_epochs=1,
        ensemble_size=1,
        output_dir=str(out_dir),
        skip_baselines=True,
        run_id="iso_test"
    )

    eval_data_passed = []

    def mock_compute_fitness(genome, X_train, y_train, X_val, y_val, problem_type, num_classes, epochs=20):
        # Record shapes passed to candidate fitness
        eval_data_passed.append((len(X_train), len(X_val)))
        return 0.75, 100, MagicMock(history={"loss": [0.5]})

    mock_model = MagicMock()
    mock_model.count_params.return_value = 100
    mock_model.predict.return_value = np.array([[0.5], [0.5], [0.5]])

    with patch("core.model_builder.compute_fitness", side_effect=mock_compute_fitness), \
         patch("core.experiment_runner.build_final_model", return_value=(mock_model, MagicMock(history={"loss": [0.5]}))):
        results = run_experiment(cfg)

    dataset_meta = results["dataset"]
    # 70% train (14), 15% val (3), 15% test (3)
    assert dataset_meta["train_rows"] == 14
    assert dataset_meta["val_rows"] == 3
    assert dataset_meta["test_rows"] == 3

    # Verify candidate fitness only ever saw train (14) and val (3)
    for train_len, val_len in eval_data_passed:
        assert train_len == 14
        assert val_len == 3


# ─────────────────────────────────────────────────────────────────────────────
# 6. LIGHTWEIGHT REAL INTEGRATION TEST
# ─────────────────────────────────────────────────────────────────────────────

def test_lightweight_real_pipeline_integration(tmp_path):
    """
    Unmocked, real lightweight integration test:
    Executes actual TensorFlow / Keras training for 1 generation with 2 candidate genomes and 1 epoch.
    Verifies true end-to-end integration without mocking.
    """
    # Create small synthetic classification dataset (2 classes, 20 rows)
    np.random.seed(123)
    n = 20
    df = pd.DataFrame({
        "feat1": np.random.randn(n),
        "feat2": np.random.randn(n),
        "target": [0] * 10 + [1] * 10
    })
    csv_file = tmp_path / "real_smoke.csv"
    df.to_csv(csv_file, index=False)

    out_dir = tmp_path / "real_runs"
    cfg = ExperimentConfig(
        data_path=str(csv_file),
        target_column="target",
        seed=42,
        population_size=2,
        generations=1,
        top_k=1,
        mutation_rate=0.1,
        epochs=1,
        final_epochs=1,
        ensemble_size=1,
        output_dir=str(out_dir),
        skip_baselines=True,
        run_id="real_smoke_run"
    )

    results = run_experiment(cfg)

    assert results["status"] == "COMPLETED"
    assert results["search"]["generations"] == 1
    assert results["search"]["population_size"] == 2
    assert "best_genome" in results["search"]
    assert results["final_model"]["model_saved"] is True
    assert os.path.exists(os.path.join(out_dir, "real_smoke_run", "best_model.keras"))
    assert os.path.exists(os.path.join(out_dir, "real_smoke_run", "results.json"))
    assert os.path.exists(os.path.join(out_dir, "real_smoke_run", "generation_metrics.csv"))
    assert os.path.exists(os.path.join(out_dir, "real_smoke_run", "run.log"))
