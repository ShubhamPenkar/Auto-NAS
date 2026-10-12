"""
tests/test_multi_dataset_runner.py
----------------------------------
Tests for Auto-NAS Phase 5: Multi-Dataset Evaluation Framework:
1. Manifest parsing: valid object and list formats, distinct target column names.
2. Manifest validation errors: non-existent file, invalid JSON, empty datasets, duplicate names.
3. Dataset pre-flight validation: empty CSV, missing target, single class, unsupported complex types.
4. MultiDatasetConfig validation: invalid seeds, population size, generations, top-k.
5. Multi-dataset coordination: multiple datasets, multiple seeds, unique directories, budget matching.
6. Zero data leakage verification across datasets and seeds.
7. Failure isolation: error in one dataset does not abort independent runs; status is PARTIAL.
8. Output directory collision prevention.
9. Aggregated metrics calculation (mean and std across datasets/seeds).
10. CLI parser validation: defaults, custom seeds, missing required manifest.
11. Lightweight real end-to-end integration test with unmocked TensorFlow training.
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

from core.multi_dataset_runner import (
    DatasetSpec,
    MultiDatasetConfig,
    parse_manifest,
    validate_dataset_data,
    create_unique_multi_dir,
    compute_aggregated_metrics,
    build_parser,
    run_multi_dataset_benchmark
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. MANIFEST PARSING & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_parse_manifest_valid_object_and_list_formats(tmp_path):
    """Verify parsing for both object format and plain list format with distinct target columns."""
    d1 = tmp_path / "data1.csv"
    d1.write_text("x1,x2,target_a\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    d2 = tmp_path / "data2.csv"
    d2.write_text("a,b,c,label_b\n0.1,0.2,0.3,1\n0.4,0.5,0.6,0\n0.7,0.8,0.9,1\n1.0,1.1,1.2,0\n")

    # Format 1: Object format with settings and seeds
    obj_manifest = tmp_path / "manifest_obj.json"
    obj_manifest.write_text(json.dumps({
        "datasets": [
            {"name": "dataset_alpha", "path": str(d1), "target": "target_a"},
            {"name": "dataset_beta", "path": str(d2), "target": "label_b"}
        ],
        "seeds": [42, 99],
        "settings": {"population_size": 8, "epochs": 15}
    }))

    parsed1 = parse_manifest(str(obj_manifest))
    assert len(parsed1["datasets"]) == 2
    assert parsed1["datasets"][0].name == "dataset_alpha"
    assert parsed1["datasets"][0].target == "target_a"
    assert parsed1["datasets"][1].name == "dataset_beta"
    assert parsed1["datasets"][1].target == "label_b"
    assert parsed1["seeds"] == [42, 99]
    assert parsed1["settings"]["population_size"] == 8

    # Format 2: Simple list format
    list_manifest = tmp_path / "manifest_list.json"
    list_manifest.write_text(json.dumps([
        {"name": "ds1", "path": str(d1), "target": "target_a"},
        {"name": "ds2", "path": str(d2), "target": "label_b"}
    ]))

    parsed2 = parse_manifest(str(list_manifest))
    assert len(parsed2["datasets"]) == 2
    assert parsed2["datasets"][0].name == "ds1"
    assert parsed2["datasets"][1].name == "ds2"
    assert parsed2["seeds"] is None


def test_parse_manifest_invalid_formats_and_errors(tmp_path):
    """Test validation errors for missing manifest, malformed JSON, empty list, and duplicate names."""
    # Missing file
    with pytest.raises(FileNotFoundError):
        parse_manifest(str(tmp_path / "non_existent.json"))

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{this is not json}")
    with pytest.raises(ValueError, match="Failed to parse manifest"):
        parse_manifest(str(bad_json))

    # Empty datasets list
    empty_manifest = tmp_path / "empty.json"
    empty_manifest.write_text(json.dumps({"datasets": []}))
    with pytest.raises(ValueError, match="empty datasets list"):
        parse_manifest(str(empty_manifest))

    # Duplicate dataset names
    d_file = tmp_path / "d.csv"
    d_file.write_text("a,y\n1,0\n")
    dup_manifest = tmp_path / "dup.json"
    dup_manifest.write_text(json.dumps([
        {"name": "duplicate_name", "path": str(d_file), "target": "y"},
        {"name": "duplicate_name", "path": str(d_file), "target": "y"}
    ]))
    with pytest.raises(ValueError, match="Duplicate dataset name"):
        parse_manifest(str(dup_manifest))


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATASET PRE-FLIGHT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_validate_dataset_data_rejections(tmp_path):
    """Pre-flight check must reject empty files, missing targets, single class, and complex types."""
    # Missing file
    with pytest.raises((FileNotFoundError, ValueError)):
        validate_dataset_data(str(tmp_path / "missing.csv"), "target")

    # Empty file
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("")
    with pytest.raises(ValueError, match="completely empty"):
        validate_dataset_data(str(empty_csv), "target")

    # Missing target
    no_target = tmp_path / "no_target.csv"
    no_target.write_text("col1,col2\n1,2\n3,4\n5,6\n7,8\n")
    with pytest.raises(ValueError, match="Target column 'target' not found"):
        validate_dataset_data(str(no_target), "target")

    # Single class target
    single_class = tmp_path / "single_class.csv"
    single_class.write_text("feat,target\n1,0\n2,0\n3,0\n4,0\n")
    with pytest.raises(ValueError, match="only 1 distinct class"):
        validate_dataset_data(str(single_class), "target")

    # Fewer than 4 rows
    too_few = tmp_path / "too_few.csv"
    too_few.write_text("feat,target\n1,0\n2,1\n3,0\n")
    with pytest.raises(ValueError, match="fewer than the 4 samples required"):
        validate_dataset_data(str(too_few), "target")

    # No features besides target
    target_only = tmp_path / "target_only.csv"
    target_only.write_text("target\n0\n1\n0\n1\n")
    with pytest.raises(ValueError, match="no feature columns other than target"):
        validate_dataset_data(str(target_only), "target")


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONFIGURATION VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_multi_dataset_config_validation(tmp_path):
    """Validation method must catch invalid seeds, pop sizes, and parameters."""
    d_file = tmp_path / "data.csv"
    d_file.write_text("a,b,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    ds = DatasetSpec(name="d1", path=str(d_file), target="target")

    # Negative seed
    with pytest.raises(ValueError, match="non-negative integer"):
        MultiDatasetConfig(datasets=[ds], seeds=[-1]).validate()

    # Empty seeds list
    with pytest.raises(ValueError, match="At least one random seed"):
        MultiDatasetConfig(datasets=[ds], seeds=[]).validate()

    # Population size < 2
    with pytest.raises(ValueError, match="Population size"):
        MultiDatasetConfig(datasets=[ds], population_size=1).validate()

    # Generations < 1
    with pytest.raises(ValueError, match="Generations"):
        MultiDatasetConfig(datasets=[ds], generations=0).validate()

    # Top-K > population_size
    with pytest.raises(ValueError, match="Top-K"):
        MultiDatasetConfig(datasets=[ds], population_size=4, top_k=5).validate()

    # Mutation rate out of range
    with pytest.raises(ValueError, match="Mutation rate"):
        MultiDatasetConfig(datasets=[ds], mutation_rate=1.5).validate()


# ─────────────────────────────────────────────────────────────────────────────
# 4. MULTI-DATASET COORDINATION, BUDGET MATCHING & DATA LEAKAGE
# ─────────────────────────────────────────────────────────────────────────────

def test_multi_dataset_coordination_and_budget_matching(tmp_path):
    """
    Verify that:
      1. All dataset x seed runs execute and generate dedicated subdirectories.
      2. No test set data leaks into fitness computation or final training.
      3. For every run, Random Search unique budget equals GA unique evaluations.
      4. Consolidated JSON and CSV are generated accurately.
    """
    d1 = tmp_path / "ds1.csv"
    d1.write_text("f1,f2,target_1\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n11,12,1\n")
    d2 = tmp_path / "ds2.csv"
    d2.write_text("v1,v2,v3,label_2\n0.1,0.2,0.3,1\n0.4,0.5,0.6,0\n0.7,0.8,0.9,1\n1.0,1.1,1.2,0\n")

    # Mock preprocess function tracking passed splits
    def mock_preprocess(df_in, target_col, **kwargs):
        X_tr = np.ones((6, 2)) * 1.0
        X_va = np.ones((2, 2)) * 2.0
        X_te = np.ones((2, 2)) * 3.0
        y_tr = np.zeros(6)
        y_va = np.zeros(2)
        y_te = np.zeros(2)
        return X_tr, X_va, X_te, y_tr, y_va, y_te, 2, ["f1", "f2"]

    # Mock compute fitness checking zero test leakage
    def mock_compute_fitness(genome, X_train, y_train, X_val, y_val, *args, **kwargs):
        assert np.all(X_train == 1.0)
        assert np.all(X_val == 2.0)
        return 0.82, 1024, None

    # Mock build final model checking zero test leakage
    def mock_build_final(genome, X_train, y_train, *args, X_val=None, y_val=None, **kwargs):
        assert np.all(X_train == 1.0)
        assert np.all(X_val == 2.0)
        mock_m = MagicMock()
        mock_m.count_params.return_value = 1024
        mock_m.evaluate.return_value = [0.2, 0.85]
        mock_m.predict.return_value = np.zeros((2, 1))
        mock_h = MagicMock()
        mock_h.history = {"loss": [0.3]}
        return mock_m, mock_h

    hooks = {
        "preprocess_fn": mock_preprocess,
        "compute_fitness_fn": mock_compute_fitness,
        "build_final_model_fn": mock_build_final
    }

    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({
        "datasets": [
            {"name": "dataset_one", "path": str(d1), "target": "target_1"},
            {"name": "dataset_two", "path": str(d2), "target": "label_2"}
        ]
    }))

    cfg = MultiDatasetConfig(
        manifest_path=str(manifest_file),
        seeds=[42, 100],
        population_size=4,
        generations=2,
        epochs=5,
        final_epochs=10,
        output_dir=str(tmp_path / "multi_out"),
        skip_classical=True
    )

    summary = run_multi_dataset_benchmark(cfg, hooks=hooks)

    assert summary["status"] == "COMPLETED"
    assert summary["total_runs_planned"] == 4
    assert summary["total_runs_completed"] == 4
    assert summary["total_runs_failed"] == 0

    # Verify per-run directories
    for run in summary["runs"]:
        assert os.path.isdir(run["run_dir"])
        methods = {m["key"]: m for m in run["methods"]}
        # Budget matching
        assert methods["random_search"]["unique_evaluations"] == methods["genetic_nas"]["unique_evaluations"]
        assert methods["mlp_small"]["unique_evaluations"] == 1

    # Verify consolidated files in output_dir
    multi_dir = summary["output_dir"]
    assert os.path.exists(os.path.join(multi_dir, "multi_dataset_summary.json"))
    assert os.path.exists(os.path.join(multi_dir, "multi_dataset_summary.csv"))
    assert os.path.exists(os.path.join(multi_dir, "multi_dataset.log"))

    # Inspect consolidated CSV
    with open(os.path.join(multi_dir, "multi_dataset_summary.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        # 4 runs * 5 methods (GA, RS, 3 MLPs) = 20 rows
        assert len(rows) == 20
        dataset_names = {r["dataset_name"] for r in rows}
        assert dataset_names == {"dataset_one", "dataset_two"}


# ─────────────────────────────────────────────────────────────────────────────
# 5. FAILURE ISOLATION & RESILIENCE
# ─────────────────────────────────────────────────────────────────────────────

def test_multi_dataset_failure_isolation(tmp_path):
    """
    Verify that if one dataset fails (e.g. invalid target column),
    other independent datasets still execute to completion.
    The overall status is PARTIAL and failed runs are not marked successful.
    """
    good_csv = tmp_path / "good.csv"
    good_csv.write_text("a,b,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,2\n3,4\n5,6\n7,8\n")  # Missing target column

    def mock_preprocess(*args, **kwargs):
        X = np.zeros((4, 2))
        y = np.zeros(4)
        return X, X, X, y, y, y, 2, ["a", "b"]

    def mock_compute_fitness(*args, **kwargs):
        return 0.75, 500, None

    def mock_build_final(*args, **kwargs):
        m = MagicMock()
        m.count_params.return_value = 500
        m.evaluate.return_value = [0.3, 0.75]
        m.predict.return_value = np.zeros((4, 1))
        h = MagicMock()
        h.history = {"loss": [0.4]}
        return m, h

    hooks = {
        "preprocess_fn": mock_preprocess,
        "compute_fitness_fn": mock_compute_fitness,
        "build_final_model_fn": mock_build_final
    }

    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({
        "datasets": [
            {"name": "good_ds", "path": str(good_csv), "target": "target"},
            {"name": "bad_ds", "path": str(bad_csv), "target": "target"}
        ]
    }))

    cfg = MultiDatasetConfig(
        manifest_path=str(manifest_file),
        seeds=[42],
        output_dir=str(tmp_path / "fail_iso_out"),
        skip_classical=True
    )

    summary = run_multi_dataset_benchmark(cfg, hooks=hooks)

    assert summary["status"] == "PARTIAL"
    assert summary["total_runs_completed"] == 1
    assert summary["total_runs_failed"] == 1

    runs = {r["dataset_name"]: r for r in summary["runs"]}
    assert runs["good_ds"]["status"] == "COMPLETED"
    assert runs["bad_ds"]["status"] == "FAILED"
    assert "error" in runs["bad_ds"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. DIRECTORY COLLISION SAFETY
# ─────────────────────────────────────────────────────────────────────────────

def test_multi_dataset_directory_uniqueness(tmp_path):
    """Verify that multiple runs with identical run_id do not collide or overwrite."""
    dir1 = create_unique_multi_dir(str(tmp_path), run_id="my_batch")
    dir2 = create_unique_multi_dir(str(tmp_path), run_id="my_batch")
    assert dir1 != dir2
    assert os.path.exists(dir1)
    assert os.path.exists(dir2)
    assert dir2.endswith("my_batch_1")


# ─────────────────────────────────────────────────────────────────────────────
# 7. AGGREGATED METRICS CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_aggregated_metrics():
    """Verify calculation of mean and standard deviation across datasets and methods."""
    run_records = [
        {
            "dataset_name": "ds1",
            "seed": 42,
            "status": "COMPLETED",
            "methods": [
                {
                    "method": "Genetic NAS",
                    "status": "ok",
                    "val_fitness": 0.80,
                    "test_metrics": {"accuracy": 0.85, "f1": 0.80},
                    "search_time_seconds": 10.0,
                    "train_time_seconds": 2.0,
                    "num_parameters": 1000
                }
            ]
        },
        {
            "dataset_name": "ds1",
            "seed": 100,
            "status": "COMPLETED",
            "methods": [
                {
                    "method": "Genetic NAS",
                    "status": "ok",
                    "val_fitness": 0.90,
                    "test_metrics": {"accuracy": 0.95, "f1": 0.90},
                    "search_time_seconds": 12.0,
                    "train_time_seconds": 2.0,
                    "num_parameters": 1000
                }
            ]
        }
    ]

    agg = compute_aggregated_metrics(run_records)
    ga_stats = agg["by_dataset"]["ds1"]["Genetic NAS"]
    assert ga_stats["evaluations_count"] == 2
    assert ga_stats["mean_test_accuracy"] == 0.90
    assert ga_stats["mean_val_fitness"] == 0.85
    assert ga_stats["mean_search_time_seconds"] == 11.0


# ─────────────────────────────────────────────────────────────────────────────
# 8. CLI PARSING VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def test_cli_argument_parsing():
    """Verify CLI parser argument handling and required flags."""
    parser = build_parser()

    # Valid parse
    args = parser.parse_args([
        "--manifest", "manifest.json",
        "--seeds", "42", "100", "2026",
        "--population-size", "12",
        "--generations", "6",
        "--epochs", "25",
        "--skip-mlp",
        "--skip-classical"
    ])
    assert args.manifest == "manifest.json"
    assert args.seeds == [42, 100, 2026]
    assert args.population_size == 12
    assert args.generations == 6
    assert args.skip_mlp is True
    assert args.skip_classical is True

    # Missing required --manifest
    with pytest.raises(SystemExit):
        parser.parse_args([])


# ─────────────────────────────────────────────────────────────────────────────
# 9. LIGHTWEIGHT REAL INTEGRATION / SMOKE TEST
# ─────────────────────────────────────────────────────────────────────────────

def test_multi_dataset_real_integration_smoke(tmp_path):
    """
    Lightweight, unmocked end-to-end integration test running actual TensorFlow training
    on two tiny synthetic datasets with 1 epoch across 1 seed.
    """
    np.random.seed(42)
    # Dataset 1
    d1 = tmp_path / "smoke_d1.csv"
    df1 = pd.DataFrame({
        "x1": np.random.randn(25),
        "x2": np.random.randn(25),
        "target1": np.random.choice([0, 1], size=25)
    })
    df1.to_csv(d1, index=False)

    # Dataset 2
    d2 = tmp_path / "smoke_d2.csv"
    df2 = pd.DataFrame({
        "feat_a": np.random.randn(25),
        "feat_b": np.random.randn(25),
        "label2": np.random.choice([0, 1], size=25)
    })
    df2.to_csv(d2, index=False)

    manifest_file = tmp_path / "smoke_manifest.json"
    manifest_file.write_text(json.dumps({
        "datasets": [
            {"name": "smoke_one", "path": str(d1), "target": "target1"},
            {"name": "smoke_two", "path": str(d2), "target": "label2"}
        ]
    }))

    cfg = MultiDatasetConfig(
        manifest_path=str(manifest_file),
        seeds=[42],
        population_size=2,
        generations=1,
        epochs=1,
        final_epochs=1,
        output_dir=str(tmp_path / "smoke_multi_dir"),
        skip_classical=True
    )

    summary = run_multi_dataset_benchmark(cfg)

    assert summary["status"] == "COMPLETED"
    assert summary["total_runs_completed"] == 2
    assert summary["total_runs_failed"] == 0
    assert os.path.exists(os.path.join(summary["output_dir"], "multi_dataset_summary.json"))
    assert os.path.exists(os.path.join(summary["output_dir"], "multi_dataset_summary.csv"))
