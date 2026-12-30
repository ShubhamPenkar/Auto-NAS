"""
core/benchmark_runner.py
------------------------
Fair Benchmarking Framework for Auto-NAS.

Executes a fair, controlled comparison across:
  1. Genetic NAS (canonical GA search)
  2. Random Architecture Search (uniform sampling from identical search space,
     matched to GA's unique-candidate evaluation count)
  3. Predefined Fixed MLP Baselines (Small, Medium, Large)
  4. (Optional) Classical ML Baselines (Random Forest, Logistic Regression, etc.)

Guarantees:
  - Exact same dataset split and leakage-safe preprocessing across all methods
  - Exact same candidate evaluation and early-stopping training protocol
  - Test set held out until final model reporting
  - Transparent candidate counts, cache hits, parameters, and runtime tracking
  - Non-colliding benchmark directories with consolidated JSON and CSV reporting
"""

import argparse
import csv
from dataclasses import dataclass, asdict
from functools import partial
from datetime import datetime
import json
import logging
import os
import sys
import time
from typing import Optional, Dict, Any, List, Callable

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import pandas as pd

from core.genetic_algorithm import (
    set_seed,
    FitnessCache,
    run_ga_search,
    genome_to_label
)
from core.random_search import run_random_search
from core.fixed_baselines import (
    get_fixed_mlp_configs,
    train_and_evaluate_fixed_mlp
)
from core.model_builder import balanced_class_weights, build_final_model, weighted_fitness
from core.comparator import (
    run_classification_baselines,
    evaluate_nas_model_classification,
    measure_model_inference_time
)
from core.inference import save_model_bundle
from utils.preprocessor import preprocess


def _json_serializable(obj: Any) -> Any:
    """Recursively convert NumPy and non-standard types to JSON-serializable types."""
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): _json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_json_serializable(x) for x in obj]
    return obj


@dataclass
class BenchmarkConfig:
    """Configuration for an Auto-NAS benchmark experiment."""
    data_path: str
    target_column: str
    seed: int = 42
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
        """Validate configuration values, raising ValueError or FileNotFoundError if invalid."""
        if not self.data_path or not isinstance(self.data_path, str):
            raise ValueError("Dataset path (--data) must be specified as a non-empty string.")
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset file not found at: {self.data_path}")
        if not os.path.isfile(self.data_path):
            raise ValueError(f"Dataset path is not a file: {self.data_path}")

        if not self.target_column or not isinstance(self.target_column, str):
            raise ValueError("Target column (--target) must be specified as a non-empty string.")

        if self.seed < 0:
            raise ValueError(f"Random seed must be non-negative, got {self.seed}.")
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
        """Convert configuration to dictionary."""
        return asdict(self)


def create_unique_benchmark_dir(base_output_dir: str, run_id: Optional[str] = None, seed: int = 42) -> str:
    """
    Create a unique, non-colliding benchmark directory under base_output_dir.
    Guarantees no existing benchmark run directory is ever overwritten.
    """
    os.makedirs(base_output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_id:
        candidate_name = str(run_id).strip()
    else:
        candidate_name = f"benchmark_{timestamp}_seed{seed}"

    target_dir = os.path.join(base_output_dir, candidate_name)
    counter = 1
    while os.path.exists(target_dir):
        target_dir = os.path.join(base_output_dir, f"{candidate_name}_{counter}")
        counter += 1

    os.makedirs(target_dir, exist_ok=False)
    return os.path.abspath(target_dir)


def _setup_logger(run_dir: str) -> logging.Logger:
    """Set up dedicated file and console logger for the benchmark run."""
    logger_name = f"autonas_bench_{os.path.basename(run_dir)}_{id(run_dir)}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    log_file_path = os.path.join(run_dir, "benchmark.log")
    file_handler = logging.FileHandler(log_file_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def _close_logger(logger: logging.Logger):
    """Safely flush, close, and remove all handlers from logger."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)


def run_benchmark(
    config: BenchmarkConfig,
    hooks: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Execute a full Auto-NAS benchmark comparison across Genetic NAS,
    Random Architecture Search, Fixed MLP baselines, and Classical ML models.

    Args:
        config: BenchmarkConfig instance
        hooks: Optional dictionary for dependency injection / mock testing
               (e.g. custom compute_fitness_fn, build_final_model_fn, preprocessor_fn)

    Returns:
        Dictionary containing resolved benchmark results and summary comparison.
    """
    hooks = hooks or {}
    config.validate()

    run_dir = create_unique_benchmark_dir(config.output_dir, config.run_id, config.seed)
    logger = _setup_logger(run_dir)

    start_time_iso = datetime.now().isoformat()
    t_start = time.time()

    resolved_config = config.to_dict()
    resolved_config["run_dir"] = run_dir
    resolved_config["run_id"] = os.path.basename(run_dir)
    resolved_config["started_at"] = start_time_iso

    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(resolved_config, f, indent=2)

    logger.info("=" * 75)
    logger.info("Auto-NAS Fair Benchmarking Framework (Phase 4)")
    logger.info("=" * 75)
    logger.info(f"Run ID:            {resolved_config['run_id']}")
    logger.info(f"Run Directory:     {run_dir}")
    logger.info(f"Dataset:           {config.data_path}")
    logger.info(f"Target Column:     {config.target_column}")
    logger.info(f"Random Seed:       {config.seed}")
    logger.info(f"Population Size:   {config.population_size}")
    logger.info(f"Generations:       {config.generations}")
    logger.info(f"Epochs (Search):   {config.epochs}")
    logger.info(f"Epochs (Final):    {config.final_epochs}")
    logger.info(f"Include MLPs:      {not config.skip_mlp}")
    logger.info(f"Include Classical: {config.include_classical}")
    logger.info("-" * 75)

    benchmark_methods_results = []
    overall_status = "COMPLETED"

    try:
        # Step 1: Set seed for global determinism
        set_seed(config.seed)

        # Step 2: Load dataset
        logger.info("Loading dataset...")
        try:
            df = pd.read_csv(config.data_path)
        except Exception as e:
            raise ValueError(f"Failed to read CSV dataset from '{config.data_path}': {e}") from e

        if config.target_column not in df.columns:
            raise ValueError(
                f"Target column '{config.target_column}' not found in dataframe. "
                f"Available columns: {list(df.columns)}"
            )

        logger.info(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns.")

        # Step 3: Leakage-safe Preprocessing (Executed ONCE per seed)
        logger.info("Applying leakage-safe preprocessing (70/15/15 train/val/test split)...")
        preprocess_fn = hooks.get("preprocess_fn", preprocess)
        X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names, *extra = preprocess_fn(
            df,
            config.target_column,
            problem_type="classification",
            use_smote=config.use_smote,
            random_state=config.seed,
            return_preprocessor=True
        )
        # Injected test hooks may return only the eight data values
        preprocessor = extra[0] if extra else None
        if preprocessor is not None:
            logger.info(f"Preprocessing report: {preprocessor.report_}")

        logger.info(
            f"Preprocessed split: Train={len(X_train)}, Val={len(X_val)}, "
            f"Test={len(X_test)}, Features={X_train.shape[1]}, Classes={num_classes}"
        )

        build_final_fn = hooks.get("build_final_model_fn", build_final_model)
        compute_fitness_fn = hooks.get("compute_fitness_fn", None)

        # Uneven classes: every method below trains with the same class weights
        # (unless SMOTE already balanced the data). Injected test hooks are left alone.
        class_weight = None
        if config.class_weights and not config.use_smote:
            class_weight = balanced_class_weights(y_train)
        logger.info(f"Class weights: {class_weight or 'not used'}")
        weight_kwargs = {"class_weight": class_weight} if class_weight else {}
        if class_weight and "build_final_model_fn" not in hooks:
            build_final_fn = partial(build_final_model, **weight_kwargs)
        if class_weight and compute_fitness_fn is None:
            compute_fitness_fn = weighted_fitness(class_weight)

        # ─────────────────────────────────────────────────────────────────────
        # Method A: Genetic NAS
        # ─────────────────────────────────────────────────────────────────────
        logger.info("\n" + "=" * 50)
        logger.info("Executing Method 1: Genetic NAS")
        logger.info("=" * 50)

        ga_unique_evaluations = 0
        ga_total_evaluations = 0
        ga_cache_hits = 0

        try:
            ga_cache = FitnessCache()
            t_ga_search_start = time.time()

            ga_search_res = run_ga_search(
                X_train, y_train, X_val, y_val, num_classes,
                pop_size=config.population_size,
                generations=config.generations,
                top_k=config.top_k,
                mutation_rate=config.mutation_rate,
                epochs=config.epochs,
                fitness_cache=ga_cache,
                compute_fitness_fn=compute_fitness_fn
            )
            ga_search_time = round(time.time() - t_ga_search_start, 4)

            ga_best_genome = ga_search_res["best_genome"]
            ga_val_fitness = ga_search_res["best_fitness"]
            ga_unique_evaluations = ga_cache.size
            ga_total_evaluations = ga_cache.hits + ga_cache.misses
            ga_cache_hits = ga_cache.hits

            logger.info(
                f"GA Search complete in {ga_search_time}s | Best Val Fitness: {ga_val_fitness:.5f} | "
                f"Unique Models: {ga_unique_evaluations} | Cache Hits: {ga_cache_hits}"
            )
            logger.info(f"GA Best Architecture: {genome_to_label(ga_best_genome)}")

            # Train final model with early stopping on validation split
            logger.info(f"Training final GA model up to {config.final_epochs} epochs...")
            t_ga_train_start = time.time()
            ga_final_model, ga_history = build_final_fn(
                ga_best_genome,
                X_train, y_train,
                problem_type="classification",
                num_classes=num_classes,
                epochs=config.final_epochs,
                X_val=X_val,
                y_val=y_val
            )
            ga_train_time = round(time.time() - t_ga_train_start, 4)
            ga_actual_epochs = len(ga_history.history.get("loss", [])) if hasattr(ga_history, "history") else 0
            ga_params = int(ga_final_model.count_params()) if hasattr(ga_final_model, "count_params") else 0

            # Evaluate on held-out test set
            ga_test_metrics = evaluate_nas_model_classification(ga_final_model, X_test, y_test, num_classes)
            ga_pred_time = measure_model_inference_time(ga_final_model, X_test)

            # Save isolated artifact
            ga_model_saved = False
            ga_model_filename = "ga_best_model.keras"
            ga_model_path = os.path.join(run_dir, ga_model_filename)
            try:
                if hasattr(ga_final_model, "save"):
                    save_model_bundle(ga_final_model, preprocessor, ga_model_path)
                    ga_model_saved = True
            except Exception as e:
                logger.warning(f"Could not save GA model artifact: {e}")

            ga_entry = {
                "method": "Genetic NAS",
                "key": "genetic_nas",
                "category": "Search",
                "name": "Genetic Neural Architecture Search",
                "description": "Evolutionary architecture search with tournament selection, crossover, and mutation",
                "genome": ga_best_genome,
                "num_parameters": ga_params,
                "search_time_seconds": ga_search_time,
                "train_time_seconds": ga_train_time,
                "inference_time_seconds": ga_pred_time,
                "total_time_seconds": round(ga_search_time + ga_train_time + ga_pred_time, 4),
                "actual_epochs": ga_actual_epochs,
                "val_fitness": ga_val_fitness,
                "test_metrics": ga_test_metrics,
                "total_evaluations": ga_total_evaluations,
                "unique_evaluations": ga_unique_evaluations,
                "cache_hits": ga_cache_hits,
                "is_search_method": True,
                "model_saved": ga_model_saved,
                "model_artifact": ga_model_filename if ga_model_saved else None,
                "status": "ok"
            }
            benchmark_methods_results.append(ga_entry)
            logger.info(
                f"GA Test Results -> Accuracy: {ga_test_metrics['accuracy']:.5f}, "
                f"F1: {ga_test_metrics['f1']:.5f}, "
                f"ROC-AUC: {ga_test_metrics['roc_auc'] if ga_test_metrics['roc_auc'] is not None else 'N/A'}"
            )

        except Exception as e:
            logger.error(f"Genetic NAS failed: {e}", exc_info=True)
            overall_status = "PARTIAL"
            benchmark_methods_results.append({
                "method": "Genetic NAS",
                "key": "genetic_nas",
                "category": "Search",
                "name": "Genetic Neural Architecture Search",
                "status": f"error: {str(e)}",
                "is_search_method": True,
                "unique_evaluations": 0,
                "total_evaluations": 0,
                "cache_hits": 0,
                "val_fitness": None,
                "test_metrics": None
            })

        # ─────────────────────────────────────────────────────────────────────
        # Method B: Random Architecture Search (Matched Unique Budget)
        # ─────────────────────────────────────────────────────────────────────
        logger.info("\n" + "=" * 50)
        logger.info("Executing Method 2: Random Architecture Search")
        logger.info("=" * 50)

        # Match unique candidate evaluation budget to Genetic NAS
        target_unique = ga_unique_evaluations if ga_unique_evaluations > 0 else (config.population_size * config.generations)
        logger.info(f"Targeting {target_unique} unique candidate evaluations to match Genetic NAS budget...")

        try:
            rs_cache = FitnessCache()
            # Dedicated RNG for random search seeded deterministically from config.seed
            import random
            rs_rng = random.Random(config.seed + 1000)

            t_rs_search_start = time.time()
            rs_search_res = run_random_search(
                X_train, y_train, X_val, y_val, num_classes,
                target_unique_evaluations=target_unique,
                epochs=config.epochs,
                fitness_cache=rs_cache,
                compute_fitness_fn=compute_fitness_fn,
                rng=rs_rng
            )
            rs_search_time = round(time.time() - t_rs_search_start, 4)

            rs_best_genome = rs_search_res["best_genome"]
            rs_val_fitness = rs_search_res["best_fitness"]
            rs_unique_evaluations = rs_search_res["unique_evaluations"]
            rs_total_evaluations = rs_search_res["total_evaluations"]
            rs_cache_hits = rs_search_res["cache_hits"]

            logger.info(
                f"Random Search complete in {rs_search_time}s | Best Val Fitness: {rs_val_fitness:.5f} | "
                f"Unique Models: {rs_unique_evaluations} | Total Attempts: {rs_total_evaluations} | "
                f"Cache Hits: {rs_cache_hits}"
            )
            logger.info(f"Random Search Best Architecture: {genome_to_label(rs_best_genome)}")

            # Train final model with early stopping on validation split
            logger.info(f"Training final Random Search model up to {config.final_epochs} epochs...")
            t_rs_train_start = time.time()
            rs_final_model, rs_history = build_final_fn(
                rs_best_genome,
                X_train, y_train,
                problem_type="classification",
                num_classes=num_classes,
                epochs=config.final_epochs,
                X_val=X_val,
                y_val=y_val
            )
            rs_train_time = round(time.time() - t_rs_train_start, 4)
            rs_actual_epochs = len(rs_history.history.get("loss", [])) if hasattr(rs_history, "history") else 0
            rs_params = int(rs_final_model.count_params()) if hasattr(rs_final_model, "count_params") else 0

            # Evaluate on held-out test set
            rs_test_metrics = evaluate_nas_model_classification(rs_final_model, X_test, y_test, num_classes)
            rs_pred_time = measure_model_inference_time(rs_final_model, X_test)

            # Save isolated artifact
            rs_model_saved = False
            rs_model_filename = "random_search_best_model.keras"
            rs_model_path = os.path.join(run_dir, rs_model_filename)
            try:
                if hasattr(rs_final_model, "save"):
                    save_model_bundle(rs_final_model, preprocessor, rs_model_path)
                    rs_model_saved = True
            except Exception as e:
                logger.warning(f"Could not save Random Search model artifact: {e}")

            rs_entry = {
                "method": "Random Search",
                "key": "random_search",
                "category": "Search",
                "name": "Random Architecture Search",
                "description": "Uniform random architecture sampling without evolutionary operators",
                "genome": rs_best_genome,
                "num_parameters": rs_params,
                "search_time_seconds": rs_search_time,
                "train_time_seconds": rs_train_time,
                "inference_time_seconds": rs_pred_time,
                "total_time_seconds": round(rs_search_time + rs_train_time + rs_pred_time, 4),
                "actual_epochs": rs_actual_epochs,
                "val_fitness": rs_val_fitness,
                "test_metrics": rs_test_metrics,
                "total_evaluations": rs_total_evaluations,
                "unique_evaluations": rs_unique_evaluations,
                "cache_hits": rs_cache_hits,
                "is_search_method": True,
                "model_saved": rs_model_saved,
                "model_artifact": rs_model_filename if rs_model_saved else None,
                "status": "ok"
            }
            benchmark_methods_results.append(rs_entry)
            logger.info(
                f"Random Search Test Results -> Accuracy: {rs_test_metrics['accuracy']:.5f}, "
                f"F1: {rs_test_metrics['f1']:.5f}, "
                f"ROC-AUC: {rs_test_metrics['roc_auc'] if rs_test_metrics['roc_auc'] is not None else 'N/A'}"
            )

        except Exception as e:
            logger.error(f"Random Search failed: {e}", exc_info=True)
            overall_status = "PARTIAL"
            benchmark_methods_results.append({
                "method": "Random Search",
                "key": "random_search",
                "category": "Search",
                "name": "Random Architecture Search",
                "status": f"error: {str(e)}",
                "is_search_method": True,
                "unique_evaluations": 0,
                "total_evaluations": 0,
                "cache_hits": 0,
                "val_fitness": None,
                "test_metrics": None
            })

        # ─────────────────────────────────────────────────────────────────────
        # Method C: Predefined Fixed MLP Baselines
        # ─────────────────────────────────────────────────────────────────────
        if not config.skip_mlp:
            logger.info("\n" + "=" * 50)
            logger.info("Executing Method 3: Predefined Fixed MLP Baselines")
            logger.info("=" * 50)

            mlp_configs = get_fixed_mlp_configs()
            for mlp_key, mlp_cfg in mlp_configs.items():
                logger.info(f"Evaluating {mlp_cfg['name']} ({genome_to_label(mlp_cfg['genome'])})...")
                try:
                    mlp_res, mlp_model = train_and_evaluate_fixed_mlp(
                        key=mlp_key,
                        mlp_config=mlp_cfg,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        y_test=y_test,
                        num_classes=num_classes,
                        epochs=config.final_epochs,
                        **weight_kwargs
                    )

                    # Save isolated artifact
                    mlp_saved = False
                    mlp_filename = f"{mlp_key}_model.keras"
                    mlp_path = os.path.join(run_dir, mlp_filename)
                    try:
                        if hasattr(mlp_model, "save"):
                            save_model_bundle(mlp_model, preprocessor, mlp_path)
                            mlp_saved = True
                    except Exception as e:
                        logger.warning(f"Could not save {mlp_key} model artifact: {e}")

                    mlp_res["category"] = "Predefined Neural"
                    mlp_res["total_time_seconds"] = round(
                        mlp_res["train_time_seconds"] + mlp_res["inference_time_seconds"], 4
                    )
                    mlp_res["model_saved"] = mlp_saved
                    mlp_res["model_artifact"] = mlp_filename if mlp_saved else None

                    benchmark_methods_results.append(mlp_res)
                    logger.info(
                        f"  -> {mlp_cfg['name']}: Val Fitness={mlp_res['val_fitness']:.5f}, "
                        f"Test Acc={mlp_res['test_metrics']['accuracy']:.5f}, "
                        f"F1={mlp_res['test_metrics']['f1']:.5f}, "
                        f"Params={mlp_res['num_parameters']:,}, "
                        f"Train Time={mlp_res['train_time_seconds']}s"
                    )

                except Exception as e:
                    logger.error(f"Fixed baseline {mlp_key} failed: {e}", exc_info=True)
                    overall_status = "PARTIAL"
                    benchmark_methods_results.append({
                        "method": "Fixed MLP",
                        "key": mlp_key,
                        "category": "Predefined Neural",
                        "name": mlp_cfg["name"],
                        "status": f"error: {str(e)}",
                        "is_search_method": False,
                        "unique_evaluations": 1,
                        "total_evaluations": 1,
                        "cache_hits": 0,
                        "val_fitness": None,
                        "test_metrics": None
                    })

        # ─────────────────────────────────────────────────────────────────────
        # Method D: Classical ML Baselines (Optional context)
        # ─────────────────────────────────────────────────────────────────────
        classical_results = []
        if config.include_classical:
            logger.info("\n" + "=" * 50)
            logger.info("Executing Classical ML Baselines (Comparison)")
            logger.info("=" * 50)
            try:
                classical_results = run_classification_baselines(
                    X_train, y_train, X_test, y_test, num_classes, seed=config.seed, **weight_kwargs
                )
                for c in classical_results:
                    if c.get("status") == "ok":
                        c_train_time = c.get("train_time")
                        c_pred_time = c.get("predict_time")
                        c_total_time = round((c_train_time or 0.0) + (c_pred_time or 0.0), 6) if (c_train_time is not None or c_pred_time is not None) else None
                        c_entry = {
                            "method": "Classical ML",
                            "key": c["model"].lower().replace(" ", "_").replace("(", "").replace(")", ""),
                            "category": "Classical ML",
                            "name": c["model"],
                            "description": f"Standard scikit-learn {c['model']}",
                            "genome": None,
                            "num_parameters": c.get("params"),
                            "search_time_seconds": 0.0,
                            "train_time_seconds": c_train_time,
                            "inference_time_seconds": c_pred_time,
                            "total_time_seconds": c_total_time,
                            "actual_epochs": None,
                            "val_fitness": None,
                            "test_metrics": {
                                "accuracy": c.get("accuracy"),
                                "f1": c.get("f1"),
                                "roc_auc": c.get("roc_auc")
                            },
                            "total_evaluations": 1,
                            "unique_evaluations": 1,
                            "cache_hits": 0,
                            "is_search_method": False,
                            "model_saved": False,
                            "model_artifact": None,
                            "status": "ok"
                        }
                        benchmark_methods_results.append(c_entry)
                        logger.info(
                            f"  -> {c['model']}: Test Acc={c['accuracy']:.5f}, "
                            f"F1={c['f1']:.5f}, "
                            f"Inference Time={c['predict_time']}s"
                        )
                    else:
                        benchmark_methods_results.append({
                            "method": "Classical ML",
                            "key": c["model"].lower().replace(" ", "_"),
                            "category": "Classical ML",
                            "name": c["model"],
                            "status": c.get("status", "error"),
                            "is_search_method": False,
                            "unique_evaluations": 1,
                            "total_evaluations": 1,
                            "cache_hits": 0,
                            "val_fitness": None,
                            "test_metrics": None
                        })
            except Exception as e:
                logger.error(f"Classical baselines failed: {e}", exc_info=True)

        # ─────────────────────────────────────────────────────────────────────
        # Consolidated Output Generation
        # ─────────────────────────────────────────────────────────────────────
        t_end = time.time()
        duration_seconds = round(t_end - t_start, 2)
        end_time_iso = datetime.now().isoformat()

        # Build CSV Summary
        csv_path = os.path.join(run_dir, "benchmark_summary.csv")
        csv_headers = [
            "method", "category", "name", "status",
            "val_fitness", "test_accuracy", "test_f1", "test_roc_auc",
            "num_parameters", "unique_evaluations", "total_evaluations", "cache_hits",
            "search_time_seconds", "train_time_seconds", "inference_time_seconds",
            "total_time_seconds", "architecture_summary"
        ]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_headers)
            writer.writeheader()
            for m in benchmark_methods_results:
                t_metrics = m.get("test_metrics") or {}
                arch_str = genome_to_label(m["genome"]) if m.get("genome") else (m.get("description") or "N/A")
                writer.writerow({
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
                    "architecture_summary": arch_str
                })

        logger.info(f"\nSaved consolidated benchmark CSV -> {csv_path}")

        # Build JSON Summary
        summary_data = {
            "status": overall_status,
            "run_id": resolved_config["run_id"],
            "run_dir": run_dir,
            "seed": config.seed,
            "start_time": start_time_iso,
            "end_time": end_time_iso,
            "duration_seconds": duration_seconds,
            "dataset": {
                "path": config.data_path,
                "target_column": config.target_column,
                "total_rows": int(len(df)),
                "train_rows": int(len(X_train)),
                "val_rows": int(len(X_val)),
                "test_rows": int(len(X_test)),
                "num_features": int(X_train.shape[1]),
                "num_classes": int(num_classes),
                "feature_names": list(feature_names),
                "preprocessing": preprocessor.report_ if preprocessor is not None else None,
                "class_weight": class_weight
            },
            "fairness_protocol": {
                "shared_split": "70/15/15 train/val/test with random_state=seed",
                "leakage_safe": "Preprocessing fit strictly on train split; test set held out until final reporting",
                "budget_rule": "Random search unique candidate evaluations matched to Genetic NAS unique candidate evaluations",
                "selection_metric": "exp(-log-loss) on held-out validation split (never test)",
                "compute_limitation_disclosure": (
                    "Equal unique candidate count does not imply identical wall-clock time or FLOPs. "
                    "Wider/deeper architectures naturally consume more training compute. "
                    "Fixed MLP baselines are predefined models evaluated without search cost."
                )
            },
            "config": resolved_config,
            "methods": benchmark_methods_results
        }

        json_path = os.path.join(run_dir, "benchmark_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(_json_serializable(summary_data), f, indent=2)

        logger.info(f"Saved consolidated benchmark JSON -> {json_path}")
        logger.info(f"Benchmark finished with status: {overall_status} in {duration_seconds}s.")
        logger.info("=" * 75)

        return summary_data

    except Exception as exc:
        t_end = time.time()
        duration_seconds = round(t_end - t_start, 2)
        end_time_iso = datetime.now().isoformat()

        logger.error(f"Benchmark fatal failure after {duration_seconds}s: {exc}", exc_info=True)

        failed_summary = {
            "status": "FAILED",
            "run_id": resolved_config["run_id"],
            "run_dir": run_dir,
            "seed": config.seed,
            "start_time": start_time_iso,
            "end_time": end_time_iso,
            "duration_seconds": duration_seconds,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "config": resolved_config,
            "methods": benchmark_methods_results
        }
        try:
            json_path = os.path.join(run_dir, "benchmark_summary.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(_json_serializable(failed_summary), f, indent=2)
            logger.info(f"Saved failure report -> {json_path}")
        except Exception:
            pass

        raise exc

    finally:
        _close_logger(logger)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the benchmark CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m core.benchmark_runner",
        description="Auto-NAS: Fair Benchmarking Framework (Genetic NAS vs Random Search vs MLP Baselines)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        "--data", "-d",
        required=True,
        type=str,
        help="Path to the tabular dataset CSV file."
    )
    parser.add_argument(
        "--target", "-t",
        required=True,
        type=str,
        help="Name of the classification target column."
    )

    # Reproducibility & Search configuration
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Random seed for shared split, initialization, and reproducibility."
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
        "--mutation-rate", "-m",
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

    # Preprocessing & Output options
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
        help="Directory to save benchmark run folders."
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
        help="Skip sklearn classical machine learning baselines."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID prefix (collision-protected)."
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for Auto-NAS benchmark runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = BenchmarkConfig(
            data_path=args.data,
            target_column=args.target,
            seed=args.seed,
            population_size=args.population_size,
            generations=args.generations,
            top_k=args.top_k,
            mutation_rate=args.mutation_rate,
            epochs=args.epochs,
            final_epochs=args.final_epochs,
            use_smote=args.use_smote,
            class_weights=not args.no_class_weights,
            output_dir=args.output_dir,
            include_classical=not args.skip_classical,
            skip_mlp=args.skip_mlp,
            run_id=args.run_id
        )
        run_benchmark(config)
        return 0
    except Exception as exc:
        sys.stderr.write(f"\n[ERROR] Auto-NAS Benchmark Failed: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
