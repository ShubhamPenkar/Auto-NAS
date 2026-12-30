"""
core/multi_dataset_runner.py
----------------------------
Multi-Dataset Evaluation Framework for Auto-NAS (Phase 5).

Executes fair, reproducible benchmarking across multiple tabular datasets
and multiple random seeds in a single automated workflow.

Guarantees:
  - Configuration via JSON manifest with per-dataset target column mapping
  - Isolated unique run directory for every dataset and seed combination
  - Exact same train/val/test split and leakage-safe preprocessing across methods per seed
  - Budget matching between Genetic NAS and Random Architecture Search
  - Resilient execution: failure in one dataset/seed/method is recorded without
    aborting independent runs
  - Machine-readable consolidated JSON and CSV reporting with aggregated statistics
"""

import argparse
import csv
from dataclasses import dataclass, asdict, field
from datetime import datetime
import json
import logging
import os
import sys
import time
from typing import Optional, Dict, Any, List

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import pandas as pd

from core.genetic_algorithm import genome_to_label
from core.benchmark_runner import (
    BenchmarkConfig,
    run_benchmark,
    _json_serializable
)


@dataclass
class DatasetSpec:
    """Specification of a single dataset within a benchmark manifest."""
    name: str
    path: str
    target: str

    def validate(self):
        """Validate dataset specification values."""
        if not self.name or not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Dataset name must be a non-empty string, got {self.name!r}.")
        if not self.path or not isinstance(self.path, str) or not self.path.strip():
            raise ValueError(f"Dataset path must be a non-empty string, got {self.path!r}.")
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Dataset file not found at: {self.path}")
        if not os.path.isfile(self.path):
            raise ValueError(f"Dataset path is not a file: {self.path}")
        if not self.target or not isinstance(self.target, str) or not self.target.strip():
            raise ValueError(f"Target column must be a non-empty string, got {self.target!r}.")

    def to_dict(self) -> Dict[str, str]:
        return {
            "name": self.name.strip(),
            "path": os.path.abspath(self.path),
            "target": self.target.strip()
        }


def parse_manifest(manifest_path: str) -> Dict[str, Any]:
    """
    Parse and validate a multi-dataset benchmark manifest file.

    Supported formats:
      1. Object format:
         {
           "datasets": [
             {"name": "ds1", "path": "data/d1.csv", "target": "y1"},
             {"name": "ds2", "path": "data/d2.csv", "target": "y2"}
           ],
           "seeds": [42, 100],
           "settings": { ... }
         }
      2. List format:
         [
           {"name": "ds1", "path": "data/d1.csv", "target": "y1"},
           {"name": "ds2", "path": "data/d2.csv", "target": "y2"}
         ]

    Returns:
        Dictionary with 'datasets' (list of DatasetSpec), optional 'seeds', and 'settings'.
    """
    if not manifest_path or not isinstance(manifest_path, str):
        raise ValueError("Manifest path must be specified as a non-empty string.")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if not os.path.isfile(manifest_path):
        raise ValueError(f"Manifest path is not a file: {manifest_path}")

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse manifest JSON file at '{manifest_path}': {exc}") from exc

    if isinstance(raw, list):
        dataset_entries = raw
        seeds = None
        settings = {}
    elif isinstance(raw, dict):
        if "datasets" not in raw or not isinstance(raw["datasets"], list):
            raise ValueError("Manifest dictionary must contain a 'datasets' list.")
        dataset_entries = raw["datasets"]
        seeds = raw.get("seeds")
        settings = raw.get("settings", {})
    else:
        raise ValueError(f"Manifest must be a JSON array or object, got {type(raw).__name__}.")

    if not dataset_entries:
        raise ValueError("Manifest contains an empty datasets list. At least 1 dataset required.")

    specs = []
    seen_names = set()
    for idx, entry in enumerate(dataset_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset entry at index {idx} must be a dictionary, got {type(entry).__name__}.")

        name = entry.get("name")
        path = entry.get("path")
        target = entry.get("target")

        if not name:
            raise ValueError(f"Dataset entry at index {idx} is missing required 'name' field.")
        if not path:
            raise ValueError(f"Dataset '{name}' is missing required 'path' field.")
        if not target:
            raise ValueError(f"Dataset '{name}' is missing required 'target' field.")

        spec = DatasetSpec(name=str(name).strip(), path=str(path).strip(), target=str(target).strip())
        spec.validate()

        if spec.name in seen_names:
            raise ValueError(f"Duplicate dataset name '{spec.name}' detected in manifest. Names must be unique.")
        seen_names.add(spec.name)
        specs.append(spec)

    return {
        "datasets": specs,
        "seeds": seeds,
        "settings": settings
    }


def validate_dataset_data(path: str, target: str) -> Dict[str, Any]:
    """
    Perform pre-flight sanity checks on a dataset file.
    Validates CSV readability, target presence, sample counts, and feature types.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"Dataset file '{path}' is completely empty.")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read dataset CSV '{path}': {exc}") from exc

    if df.empty or len(df) == 0:
        raise ValueError(f"Dataset file '{path}' is completely empty.")

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found in '{path}'. "
            f"Available columns: {list(df.columns)}"
        )

    clean_target = df[target].dropna()
    if len(clean_target) == 0:
        raise ValueError(f"Target column '{target}' in '{path}' contains only missing values.")

    unique_targets = clean_target.unique()
    if len(unique_targets) < 2:
        raise ValueError(
            f"Target column '{target}' in '{path}' contains only {len(unique_targets)} distinct class "
            f"({list(unique_targets)}). Classification requires at least 2 distinct classes."
        )

    if len(df) < 4:
        raise ValueError(
            f"Dataset '{path}' has only {len(df)} rows, which is fewer than the 4 samples "
            f"required for train/val/test splitting."
        )

    features = [c for c in df.columns if c != target]
    if not features:
        raise ValueError(f"Dataset '{path}' contains no feature columns other than target '{target}'.")

    # Check for unsupported nested or complex types
    for col in features:
        sample_vals = df[col].dropna().head(10)
        for val in sample_vals:
            if isinstance(val, (dict, list, set, complex)):
                raise ValueError(
                    f"Column '{col}' in '{path}' contains unsupported nested/complex data "
                    f"type '{type(val).__name__}'."
                )

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "features": len(features),
        "classes": len(unique_targets)
    }


@dataclass
class MultiDatasetConfig:
    """Configuration for a multi-dataset Auto-NAS benchmark experiment."""
    manifest_path: Optional[str] = None
    datasets: List[DatasetSpec] = field(default_factory=list)
    seeds: List[int] = field(default_factory=lambda: [42])
    population_size: int = 10
    generations: int = 5
    top_k: int = 4
    mutation_rate: float = 0.25
    epochs: int = 20
    final_epochs: int = 100
    use_smote: bool = False
    class_weights: bool = True
    output_dir: str = "benchmarks"
    include_classical: bool = True
    skip_classical: Optional[bool] = None
    skip_mlp: bool = False
    run_id: Optional[str] = None

    def __post_init__(self):
        if self.skip_classical is not None:
            self.include_classical = not self.skip_classical
        if self.top_k > self.population_size and self.top_k == 4:
            self.top_k = max(1, self.population_size // 2)

    def validate(self):
        """Validate multi-dataset benchmark configuration."""
        if not self.datasets and not self.manifest_path:
            raise ValueError("Either manifest_path or a non-empty datasets list must be provided.")

        if self.manifest_path:
            if not os.path.exists(self.manifest_path):
                raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        if not self.datasets and self.manifest_path:
            parsed = parse_manifest(self.manifest_path)
            self.datasets = parsed["datasets"]
            if parsed.get("seeds") and (not self.seeds or self.seeds == [42]):
                self.seeds = [int(s) for s in parsed["seeds"]]

        if not self.datasets:
            raise ValueError("No datasets configured for multi-dataset benchmark.")

        for ds in self.datasets:
            ds.validate()

        if not self.seeds:
            raise ValueError("At least one random seed must be specified.")
        for s in self.seeds:
            if not isinstance(s, int) or s < 0:
                raise ValueError(f"Random seed must be a non-negative integer, got {s!r}.")

        if self.population_size < 2:
            raise ValueError(f"Population size must be at least 2, got {self.population_size}.")
        if self.generations < 1:
            raise ValueError(f"Generations must be at least 1, got {self.generations}.")
        if self.top_k < 1:
            raise ValueError(f"Top-K must be at least 1, got {self.top_k}.")
        if self.top_k > self.population_size:
            raise ValueError(
                f"Top-K ({self.top_k}) cannot exceed population size ({self.population_size})."
            )
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError(f"Mutation rate must be between 0.0 and 1.0, got {self.mutation_rate}.")
        if self.epochs < 1:
            raise ValueError(f"Epochs per candidate model must be at least 1, got {self.epochs}.")
        if self.final_epochs < 1:
            raise ValueError(f"Final training epochs must be at least 1, got {self.final_epochs}.")
        if not self.output_dir:
            raise ValueError("Output directory must be specified.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["datasets"] = [ds.to_dict() for ds in self.datasets]
        return d


def create_unique_multi_dir(base_output_dir: str, run_id: Optional[str] = None) -> str:
    """Create unique base output folder for the multi-dataset benchmark run."""
    os.makedirs(base_output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_id:
        candidate = str(run_id).strip()
    else:
        candidate = f"multi_dataset_{timestamp}"

    target = os.path.join(base_output_dir, candidate)
    counter = 1
    while os.path.exists(target):
        target = os.path.join(base_output_dir, f"{candidate}_{counter}")
        counter += 1

    os.makedirs(target, exist_ok=False)
    return os.path.abspath(target)


def _setup_multi_logger(run_dir: str) -> logging.Logger:
    """Set up dedicated file and console logger for the multi-dataset run."""
    logger_name = f"autonas_multi_{os.path.basename(run_dir)}_{id(run_dir)}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    log_file = os.path.join(run_dir, "multi_dataset.log")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def _close_multi_logger(logger: logging.Logger):
    """Safely flush and close logger handlers."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)


def compute_aggregated_metrics(run_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute mean and standard deviation metrics grouped by dataset and method,
    and across all datasets by method.
    """
    by_dataset: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    overall_by_method: Dict[str, List[Dict[str, Any]]] = {}

    for run in run_records:
        if run.get("status") not in ("COMPLETED", "PARTIAL"):
            continue
        ds_name = run.get("dataset_name", "unknown")
        if ds_name not in by_dataset:
            by_dataset[ds_name] = {}

        for method in run.get("methods", []):
            if method.get("status") != "ok":
                continue
            if method.get("method") in ("Fixed MLP", "Classical ML"):
                m_name = method.get("name") or method.get("method")
            else:
                m_name = method.get("method") or method.get("name")
            if not m_name:
                continue

            if m_name not in by_dataset[ds_name]:
                by_dataset[ds_name][m_name] = []
            by_dataset[ds_name][m_name].append(method)

            if m_name not in overall_by_method:
                overall_by_method[m_name] = []
            overall_by_method[m_name].append(method)

    def _calc_stats(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not entries:
            return {}

        accuracies = [
            e["test_metrics"]["accuracy"] for e in entries
            if e.get("test_metrics") and e["test_metrics"].get("accuracy") is not None
        ]
        f1s = [
            e["test_metrics"]["f1"] for e in entries
            if e.get("test_metrics") and e["test_metrics"].get("f1") is not None
        ]
        val_fits = [
            e["val_fitness"] for e in entries
            if e.get("val_fitness") is not None
        ]
        search_times = [
            e["search_time_seconds"] for e in entries
            if e.get("search_time_seconds") is not None
        ]
        train_times = [
            e["train_time_seconds"] for e in entries
            if e.get("train_time_seconds") is not None
        ]
        params = [
            e["num_parameters"] for e in entries
            if e.get("num_parameters") is not None
        ]

        return {
            "evaluations_count": len(entries),
            "mean_test_accuracy": round(float(np.mean(accuracies)), 5) if accuracies else None,
            "std_test_accuracy": round(float(np.std(accuracies)), 5) if accuracies else None,
            "mean_test_f1": round(float(np.mean(f1s)), 5) if f1s else None,
            "std_test_f1": round(float(np.std(f1s)), 5) if f1s else None,
            "mean_val_fitness": round(float(np.mean(val_fits)), 5) if val_fits else None,
            "std_val_fitness": round(float(np.std(val_fits)), 5) if val_fits else None,
            "mean_search_time_seconds": round(float(np.mean(search_times)), 4) if search_times else None,
            "mean_train_time_seconds": round(float(np.mean(train_times)), 4) if train_times else None,
            "mean_parameters": int(np.mean(params)) if params else None
        }

    agg_by_dataset = {}
    for ds_name, methods_dict in by_dataset.items():
        agg_by_dataset[ds_name] = {
            m_name: _calc_stats(m_list) for m_name, m_list in methods_dict.items()
        }

    agg_overall = {
        m_name: _calc_stats(m_list) for m_name, m_list in overall_by_method.items()
    }

    return {
        "by_dataset": agg_by_dataset,
        "overall_by_method": agg_overall
    }


def run_multi_dataset_benchmark(
    config: MultiDatasetConfig,
    hooks: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Execute multi-dataset benchmark across all configured datasets and random seeds.

    Args:
        config: MultiDatasetConfig instance
        hooks: Optional dictionary for dependency injection / test mocks

    Returns:
        Consolidated multi-dataset summary dictionary.
    """
    hooks = hooks or {}
    config.validate()

    multi_dir = create_unique_multi_dir(config.output_dir, config.run_id)
    logger = _setup_multi_logger(multi_dir)

    start_iso = datetime.now().isoformat()
    t_start = time.time()

    resolved_config = config.to_dict()
    resolved_config["output_dir"] = multi_dir
    resolved_config["run_id"] = os.path.basename(multi_dir)
    resolved_config["started_at"] = start_iso

    # Save multi_dataset_config.json
    cfg_file = os.path.join(multi_dir, "multi_dataset_config.json")
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(resolved_config, f, indent=2)

    logger.info("=" * 80)
    logger.info("Auto-NAS Multi-Dataset Evaluation Framework (Phase 5)")
    logger.info("=" * 80)
    logger.info(f"Run ID:            {resolved_config['run_id']}")
    logger.info(f"Output Directory:  {multi_dir}")
    logger.info(f"Datasets ({len(config.datasets)}):   {[d.name for d in config.datasets]}")
    logger.info(f"Seeds ({len(config.seeds)}):      {config.seeds}")
    logger.info(f"Population Size:   {config.population_size}")
    logger.info(f"Generations:       {config.generations}")
    logger.info(f"Epochs (Search):   {config.epochs}")
    logger.info(f"Epochs (Final):    {config.final_epochs}")
    logger.info("-" * 80)

    total_runs_planned = len(config.datasets) * len(config.seeds)
    run_records: List[Dict[str, Any]] = []
    flat_csv_rows: List[Dict[str, Any]] = []
    runs_completed = 0
    runs_failed = 0

    run_index = 0
    for ds_idx, ds in enumerate(config.datasets, start=1):
        # Pre-flight check on dataset file
        logger.info(f"\n[{ds_idx}/{len(config.datasets)}] Inspecting dataset '{ds.name}' ({ds.path})...")
        ds_valid = True
        ds_error_msg = None
        try:
            ds_stats = validate_dataset_data(ds.path, ds.target)
            logger.info(
                f"  Dataset verified: {ds_stats['rows']} rows, {ds_stats['features']} features, "
                f"{ds_stats['classes']} classes (Target: '{ds.target}')"
            )
        except Exception as e:
            ds_valid = False
            ds_error_msg = str(e)
            logger.error(f"  Dataset inspection failed for '{ds.name}': {ds_error_msg}")

        for seed_idx, seed in enumerate(config.seeds, start=1):
            run_index += 1
            run_prefix = f"Run [{run_index}/{total_runs_planned}] Dataset: '{ds.name}', Seed: {seed}"
            logger.info(f"\n>>> Starting {run_prefix}...")

            if not ds_valid:
                runs_failed += 1
                failed_record = {
                    "dataset_name": ds.name,
                    "seed": seed,
                    "status": "FAILED",
                    "error_type": "DatasetValidationError",
                    "error": ds_error_msg,
                    "run_dir": None,
                    "duration_seconds": 0.0,
                    "methods": []
                }
                run_records.append(failed_record)
                flat_csv_rows.append({
                    "dataset_name": ds.name,
                    "seed": seed,
                    "method": "N/A",
                    "category": "N/A",
                    "name": "N/A",
                    "status": f"error: {ds_error_msg}",
                    "val_fitness": None,
                    "test_accuracy": None,
                    "test_f1": None,
                    "test_roc_auc": None,
                    "num_parameters": None,
                    "unique_evaluations": None,
                    "total_evaluations": None,
                    "cache_hits": None,
                    "search_time_seconds": None,
                    "train_time_seconds": None,
                    "inference_time_seconds": None,
                    "total_time_seconds": None,
                    "architecture_summary": "N/A",
                    "run_dir": None
                })
                continue

            # Build single-dataset benchmark configuration
            sub_run_id = f"{ds.name}_seed{seed}"
            sub_output_dir = multi_dir

            bench_cfg = BenchmarkConfig(
                data_path=ds.path,
                target_column=ds.target,
                seed=seed,
                population_size=config.population_size,
                generations=config.generations,
                top_k=config.top_k,
                mutation_rate=config.mutation_rate,
                epochs=config.epochs,
                final_epochs=config.final_epochs,
                use_smote=config.use_smote,
                class_weights=config.class_weights,
                output_dir=sub_output_dir,
                include_classical=config.include_classical,
                skip_mlp=config.skip_mlp,
                run_id=sub_run_id
            )

            t_run_start = time.time()
            try:
                # Execute individual benchmark
                bench_summary = run_benchmark(bench_cfg, hooks=hooks)
                t_run_dur = round(time.time() - t_run_start, 2)
                runs_completed += 1

                run_status = bench_summary.get("status", "COMPLETED")
                logger.info(
                    f"<<< Completed {run_prefix} with status '{run_status}' in {t_run_dur}s. "
                    f"Artifacts saved to: {bench_summary.get('run_dir')}"
                )

                run_record = {
                    "dataset_name": ds.name,
                    "seed": seed,
                    "status": run_status,
                    "run_dir": bench_summary.get("run_dir"),
                    "duration_seconds": t_run_dur,
                    "dataset_info": bench_summary.get("dataset"),
                    "methods": bench_summary.get("methods", [])
                }
                run_records.append(run_record)

                # Populate flat CSV rows
                for m in bench_summary.get("methods", []):
                    t_metrics = m.get("test_metrics") or {}
                    flat_csv_rows.append({
                        "dataset_name": ds.name,
                        "seed": seed,
                        "method": m.get("method"),
                        "category": m.get("category"),
                        "name": m.get("name"),
                        "status": m.get("status"),
                        "val_fitness": m.get("val_fitness"),
                        "test_accuracy": t_metrics.get("accuracy"),
                        "test_f1": t_metrics.get("f1"),
                        "test_roc_auc": t_metrics.get("roc_auc"),
                        "num_parameters": m.get("num_parameters"),
                        "unique_evaluations": m.get("unique_evaluations"),
                        "total_evaluations": m.get("total_evaluations"),
                        "cache_hits": m.get("cache_hits"),
                        "search_time_seconds": m.get("search_time_seconds"),
                        "train_time_seconds": m.get("train_time_seconds"),
                        "inference_time_seconds": m.get("inference_time_seconds"),
                        "total_time_seconds": m.get("total_time_seconds"),
                        "architecture_summary": genome_to_label(m["genome"]) if m.get("genome") else (m.get("description") or "N/A"),
                        "run_dir": bench_summary.get("run_dir")
                    })

            except Exception as exc:
                t_run_dur = round(time.time() - t_run_start, 2)
                runs_failed += 1
                logger.error(f"<<< FAILED {run_prefix} after {t_run_dur}s: {exc}", exc_info=True)

                failed_record = {
                    "dataset_name": ds.name,
                    "seed": seed,
                    "status": "FAILED",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "run_dir": None,
                    "duration_seconds": t_run_dur,
                    "methods": []
                }
                run_records.append(failed_record)

                flat_csv_rows.append({
                    "dataset_name": ds.name,
                    "seed": seed,
                    "method": "N/A",
                    "category": "N/A",
                    "name": "N/A",
                    "status": f"error: {str(exc)}",
                    "val_fitness": None,
                    "test_accuracy": None,
                    "test_f1": None,
                    "test_roc_auc": None,
                    "num_parameters": None,
                    "unique_evaluations": None,
                    "total_evaluations": None,
                    "cache_hits": None,
                    "search_time_seconds": None,
                    "train_time_seconds": None,
                    "inference_time_seconds": None,
                    "total_time_seconds": None,
                    "architecture_summary": "N/A",
                    "run_dir": None
                })

    # Overall benchmark status
    if runs_failed == 0 and runs_completed > 0:
        overall_status = "COMPLETED"
    elif runs_completed > 0:
        overall_status = "PARTIAL"
    else:
        overall_status = "FAILED"

    t_end = time.time()
    total_duration = round(t_end - t_start, 2)
    end_iso = datetime.now().isoformat()

    # Compute aggregated metrics across runs
    aggregated = compute_aggregated_metrics(run_records)

    # ─────────────────────────────────────────────────────────────────────────
    # Write Consolidated CSV
    # ─────────────────────────────────────────────────────────────────────────
    csv_file = os.path.join(multi_dir, "multi_dataset_summary.csv")
    csv_fields = [
        "dataset_name", "seed", "method", "category", "name", "status",
        "val_fitness", "test_accuracy", "test_f1", "test_roc_auc",
        "num_parameters", "unique_evaluations", "total_evaluations", "cache_hits",
        "search_time_seconds", "train_time_seconds", "inference_time_seconds",
        "total_time_seconds", "architecture_summary", "run_dir"
    ]
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in flat_csv_rows:
            writer.writerow(row)

    logger.info(f"\nSaved consolidated multi-dataset CSV -> {csv_file}")

    # ─────────────────────────────────────────────────────────────────────────
    # Write Consolidated JSON
    # ─────────────────────────────────────────────────────────────────────────
    json_summary = {
        "status": overall_status,
        "run_id": resolved_config["run_id"],
        "output_dir": multi_dir,
        "start_time": start_iso,
        "end_time": end_iso,
        "duration_seconds": total_duration,
        "total_runs_planned": total_runs_planned,
        "total_runs_completed": runs_completed,
        "total_runs_failed": runs_failed,
        "seeds": config.seeds,
        "datasets": [ds.to_dict() for ds in config.datasets],
        "fairness_protocol": {
            "shared_split": "70/15/15 train/val/test split generated per dataset and seed",
            "leakage_safe": "Preprocessing transformations fit strictly on training partition per dataset and seed",
            "budget_matching": "Random search unique candidate evaluations matched to Genetic NAS unique candidate evaluations",
            "selection_metric": "exp(-log-loss) on held-out validation split (never test)",
            "test_isolation": "Test set insulated from search decisions, candidate evaluation, and early stopping"
        },
        "config": resolved_config,
        "runs": run_records,
        "aggregated_metrics": aggregated
    }

    json_file = os.path.join(multi_dir, "multi_dataset_summary.json")
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(_json_serializable(json_summary), f, indent=2)

    logger.info(f"Saved consolidated multi-dataset JSON -> {json_file}")
    logger.info("=" * 80)
    logger.info(
        f"Multi-Dataset Evaluation Finished! Status: {overall_status} "
        f"({runs_completed}/{total_runs_planned} runs completed, {runs_failed} failed) in {total_duration}s."
    )
    logger.info("=" * 80)

    _close_multi_logger(logger)
    return json_summary


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for multi-dataset CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m core.multi_dataset_runner",
        description="Auto-NAS Phase 5: Multi-Dataset Benchmark Evaluation Framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--manifest", "-m",
        required=True,
        type=str,
        help="Path to the JSON manifest file specifying datasets, paths, and target columns."
    )
    parser.add_argument(
        "--seeds", "-s",
        nargs="+",
        type=int,
        default=None,
        help="One or more random seeds for multi-seed evaluation (e.g. --seeds 42 100 2026)."
    )
    parser.add_argument(
        "--population-size", "-p", "--pop-size",
        type=int,
        default=10,
        dest="population_size",
        help="Population size per generation for Genetic NAS."
    )
    parser.add_argument(
        "--generations", "-g", "--num-generations",
        type=int,
        default=5,
        dest="generations",
        help="Number of generations for Genetic NAS."
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=4,
        dest="top_k",
        help="Survivor parents selected in tournament selection."
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.25,
        dest="mutation_rate",
        help="Mutation probability per offspring in Genetic NAS."
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=20,
        help="Training epochs per candidate during architecture search."
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=100,
        help="Maximum training epochs for final model evaluation."
    )
    parser.add_argument(
        "--use-smote",
        action="store_true",
        default=False,
        help="Apply SMOTE oversampling for class imbalance (fit strictly on train)."
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        default=False,
        help="Do not give rarer classes more weight in training."
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="benchmarks",
        help="Base directory to save multi-dataset benchmark runs."
    )
    parser.add_argument(
        "--skip-mlp",
        action="store_true",
        default=False,
        help="Skip predefined fixed MLP baselines (Small, Medium, Large)."
    )
    parser.add_argument(
        "--skip-classical",
        action="store_true",
        default=False,
        help="Skip scikit-learn classical machine learning baselines."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID prefix (collision-protected)."
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for Auto-NAS multi-dataset evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        manifest_data = parse_manifest(args.manifest)
        datasets = manifest_data["datasets"]

        seeds = args.seeds
        if seeds is None and manifest_data.get("seeds"):
            seeds = [int(s) for s in manifest_data["seeds"]]
        if seeds is None:
            seeds = [42]

        settings = manifest_data.get("settings", {})

        config = MultiDatasetConfig(
            manifest_path=args.manifest,
            datasets=datasets,
            seeds=seeds,
            population_size=args.population_size if args.population_size != 10 or "population_size" not in settings else int(settings["population_size"]),
            generations=args.generations if args.generations != 5 or "generations" not in settings else int(settings["generations"]),
            top_k=args.top_k if args.top_k != 4 or "top_k" not in settings else int(settings["top_k"]),
            mutation_rate=args.mutation_rate if args.mutation_rate != 0.25 or "mutation_rate" not in settings else float(settings["mutation_rate"]),
            epochs=args.epochs if args.epochs != 20 or "epochs" not in settings else int(settings["epochs"]),
            final_epochs=args.final_epochs if args.final_epochs != 100 or "final_epochs" not in settings else int(settings["final_epochs"]),
            use_smote=args.use_smote or bool(settings.get("use_smote", False)),
            class_weights=not args.no_class_weights and bool(settings.get("class_weights", True)),
            output_dir=args.output_dir if args.output_dir != "benchmarks" or "output_dir" not in settings else str(settings["output_dir"]),
            include_classical=not args.skip_classical and not bool(settings.get("skip_classical", False)),
            skip_mlp=args.skip_mlp or bool(settings.get("skip_mlp", False)),
            run_id=args.run_id
        )

        summary = run_multi_dataset_benchmark(config)
        if summary.get("status") == "FAILED":
            return 1
        return 0

    except Exception as exc:
        sys.stderr.write(f"\n[ERROR] Auto-NAS Multi-Dataset Evaluation Failed: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
