"""
core/experiment_runner.py
-------------------------
Headless experiment runner for Auto-NAS.
Executes the genetic architecture search, final model training,
and classical ML baseline comparison completely from the terminal.

Usage:
    python -m core.experiment_runner --data data/dataset.csv --target target_col [OPTIONS]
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
from typing import Optional, Dict, Any, List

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
from core.model_builder import balanced_class_weights, build_final_model, compute_fitness
from core.comparator import (
    run_classification_baselines,
    evaluate_nas_model_classification,
    measure_model_inference_time
)
from core.ensemble import build_final_ensemble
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
class ExperimentConfig:
    """Configuration for an Auto-NAS experiment run."""
    data_path: str
    target_column: str
    seed: int = 42
    population_size: int = 10
    generations: int = 5
    top_k: int = 4
    mutation_rate: float = 0.25
    epochs: int = 20
    final_epochs: int = 100
    ensemble_size: int = 3
    use_smote: bool = False
    class_weights: bool = True
    output_dir: str = "experiments"
    run_baselines: bool = True
    skip_baselines: Optional[bool] = None
    run_id: Optional[str] = None

    def __post_init__(self):
        if self.skip_baselines is not None:
            self.run_baselines = not self.skip_baselines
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
        if self.ensemble_size < 1:
            raise ValueError(f"Ensemble size must be at least 1, got {self.ensemble_size}.")
        if not self.output_dir:
            raise ValueError("Output directory must be specified.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


def create_unique_run_dir(base_output_dir: str, run_id: Optional[str] = None, seed: int = 42) -> str:
    """
    Create a unique, non-colliding run directory under base_output_dir.
    Guarantees no existing experiment run directory is ever overwritten.
    """
    os.makedirs(base_output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_id:
        candidate_name = str(run_id).strip()
    else:
        candidate_name = f"run_{timestamp}_seed{seed}"

    target_dir = os.path.join(base_output_dir, candidate_name)
    counter = 1
    while os.path.exists(target_dir):
        target_dir = os.path.join(base_output_dir, f"{candidate_name}_{counter}")
        counter += 1

    os.makedirs(target_dir, exist_ok=False)
    return os.path.abspath(target_dir)


def _setup_logger(run_dir: str) -> logging.Logger:
    """Set up dedicated file and console logger for the experiment run."""
    logger_name = f"autonas_run_{os.path.basename(run_dir)}_{id(run_dir)}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear any preexisting handlers
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # File handler
    log_file_path = os.path.join(run_dir, "run.log")
    file_handler = logging.FileHandler(log_file_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler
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


def run_experiment(config: ExperimentConfig, callbacks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Execute a full Auto-NAS experiment from start to finish.

    Steps:
      1. Validates configuration.
      2. Creates a unique run directory under config.output_dir.
      3. Saves config.json immediately.
      4. Sets random seed across Python, NumPy, TensorFlow.
      5. Loads dataset and applies leakage-free preprocessing.
      6. Executes genetic architecture search with fitness caching and diversity tracking.
      7. Saves generation_metrics.csv.
      8. Fully trains the best few discovered architectures with early stopping on the
         validation split, and averages them if that scores better on validation.
      9. Evaluates final model on held-out test set.
      10. Benchmarks against classical ML baselines (if enabled).
      11. Saves best model artifact within the run directory (preserves root best_model.keras).
      12. Saves results.json with execution summary and cache statistics.

    Returns:
        Dictionary containing resolved results.

    Raises:
        Exception: If any pipeline step fails, with details written to run.log and results.json.
    """
    config.validate()

    run_dir = create_unique_run_dir(config.output_dir, config.run_id, config.seed)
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

    logger.info("=" * 70)
    logger.info("Auto-NAS Headless Experiment Runner")
    logger.info("=" * 70)
    logger.info(f"Run ID:        {resolved_config['run_id']}")
    logger.info(f"Run Directory: {run_dir}")
    logger.info(f"Dataset Path:  {config.data_path}")
    logger.info(f"Target Column: {config.target_column}")
    logger.info(f"Random Seed:   {config.seed}")
    logger.info(f"Population:    {config.population_size}")
    logger.info(f"Generations:   {config.generations}")
    logger.info(f"Epochs (GA):   {config.epochs}")
    logger.info(f"Epochs (Final):{config.final_epochs}")
    logger.info(f"SMOTE:         {config.use_smote}")
    logger.info(f"Baselines:     {config.run_baselines}")
    logger.info("-" * 70)

    try:
        # Step 1: Set seed for reproducibility
        set_seed(config.seed)

        # Step 2: Load dataset
        logger.info("Loading dataset CSV...")
        try:
            df = pd.read_csv(config.data_path)
        except Exception as e:
            raise ValueError(f"Failed to read CSV dataset from '{config.data_path}': {e}") from e

        logger.info(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns.")
        if config.target_column not in df.columns:
            raise ValueError(
                f"Target column '{config.target_column}' not found in dataframe. "
                f"Available columns: {list(df.columns)}"
            )

        # Step 3: Leakage-safe Preprocessing
        logger.info("Applying leakage-safe preprocessing (70/15/15 train/val/test split)...")
        X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names, preprocessor = preprocess(
            df,
            config.target_column,
            problem_type="classification",
            use_smote=config.use_smote,
            random_state=config.seed,
            return_preprocessor=True
        )
        logger.info(f"Preprocessing report: {preprocessor.report_}")

        logger.info(
            f"Preprocessing complete: Train={len(X_train)}, Val={len(X_val)}, "
            f"Test={len(X_test)}, Features={X_train.shape[1]}, Classes={num_classes}"
        )

        # Imbalanced two-class data: weight the classes (unless SMOTE already balanced them)
        class_weight = None
        if config.class_weights and not config.use_smote:
            class_weight = balanced_class_weights(y_train)
        logger.info(f"Class weights: {class_weight or 'not used'}")
        fitness_fn, build_fn, baseline_kwargs = None, build_final_model, {}
        if class_weight:
            fitness_fn = partial(compute_fitness, class_weight=class_weight)
            build_fn = partial(build_final_model, class_weight=class_weight)
            baseline_kwargs = {"class_weight": class_weight}

        # Step 4: GA Evolution Search
        logger.info("Starting Genetic Algorithm architecture search...")
        fitness_cache = FitnessCache()

        def _log_genome_eval(gen, idx, total, genome, label, fitness, num_params, was_cached):
            cached_str = " (CACHED)" if was_cached else ""
            logger.debug(
                f"Gen {gen}/{config.generations} [{idx+1}/{total}]: "
                f"fitness={fitness:.5f}, params={num_params:,}{cached_str} | {label}"
            )

        def _log_gen_done(gen, gen_results, gen_stat, unique_stats, gen_cache_hits, best_score, best_genome, stats_so_far):
            logger.info(
                f"Gen {gen}/{config.generations} complete -> "
                f"Best: {gen_stat['best_fitness']:.5f} | "
                f"Avg: {gen_stat['avg_fitness']:.5f} | "
                f"Diversity: {unique_stats['unique_count']}/{len(gen_results)} ({unique_stats['diversity_ratio']*100:.1f}%) | "
                f"Cache Hits: {gen_cache_hits} (Total Hits: {gen_stat['total_cache_hits']})"
            )

        ga_results = run_ga_search(
            X_train, y_train, X_val, y_val, num_classes,
            pop_size=config.population_size,
            generations=config.generations,
            top_k=config.top_k,
            mutation_rate=config.mutation_rate,
            epochs=config.epochs,
            fitness_cache=fitness_cache,
            compute_fitness_fn=fitness_fn,
            on_genome_evaluated=_log_genome_eval,
            on_generation_completed=_log_gen_done
        )

        global_best_genome = ga_results["best_genome"]
        global_best_score = ga_results["best_fitness"]
        generation_stats = ga_results["generation_stats"]

        # Step 5: Save generation_metrics.csv
        metrics_csv_path = os.path.join(run_dir, "generation_metrics.csv")
        fieldnames = [
            "generation", "best_fitness", "avg_fitness",
            "unique_genomes", "diversity_ratio", "cache_hits", "total_cache_hits"
        ]
        with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for stat in generation_stats:
                writer.writerow(stat)
        logger.info(f"Saved generation metrics -> {metrics_csv_path}")

        best_label = genome_to_label(global_best_genome)
        logger.info(f"Search complete! Best Architecture: {best_label}")
        logger.info(f"Best Validation Fitness: {global_best_score:.5f}")

        # Step 6: Final Model Training
        logger.info(f"Training final NAS model (up to {config.final_epochs} epochs with EarlyStopping)...")
        nas_train_t0 = time.time()
        final = build_final_ensemble(
            fitness_cache.top_genomes(config.ensemble_size),
            X_train, y_train, num_classes, X_val, y_val,
            epochs=config.final_epochs,
            build_fn=build_fn
        )
        final_model, final_history = final["model"], final["history"]
        logger.info(f"Final model averages {len(final['genomes'])} network(s).")
        nas_train_time = round(time.time() - nas_train_t0, 4)
        actual_epochs = len(final_history.history.get("loss", []))
        num_parameters = final_model.count_params()
        logger.info(f"Final training finished in {nas_train_time}s across {actual_epochs} epochs. Params: {num_parameters:,}")

        # Step 7: Final Test Set Evaluation
        logger.info("Evaluating final model on held-out test set...")
        nas_metrics = evaluate_nas_model_classification(
            final_model, X_test, y_test, num_classes
        )
        nas_predict_time = measure_model_inference_time(final_model, X_test)

        logger.info(
            f"Final Test Results -> Accuracy: {nas_metrics['accuracy']:.5f}, "
            f"F1: {nas_metrics['f1']:.5f}, "
            f"ROC-AUC: {nas_metrics['roc_auc'] if nas_metrics['roc_auc'] is not None else 'N/A'}"
        )

        # Step 8: Save Model Artifact (Inside run_dir ONLY)
        model_artifact_path = os.path.join(run_dir, "best_model.keras")
        try:
            save_model_bundle(final_model, preprocessor, model_artifact_path)
            logger.info(f"Saved best model artifact -> {model_artifact_path}")
            model_saved = True
        except Exception as e:
            logger.warning(f"Could not save model artifact to Keras format: {e}")
            model_saved = False

        # Step 9: Baseline Comparison (Optional)
        baseline_results = []
        if config.run_baselines:
            logger.info("Running classical ML baseline comparisons...")
            try:
                baseline_results = run_classification_baselines(
                    X_train, y_train, X_test, y_test, num_classes, seed=config.seed, **baseline_kwargs
                )
            except TypeError as te:
                if "unexpected keyword argument 'seed'" in str(te):
                    baseline_results = run_classification_baselines(
                        X_train, y_train, X_test, y_test, num_classes
                    )
                else:
                    raise
            ok_baselines = [b for b in baseline_results if b.get("status") == "ok"]
            logger.info(f"Evaluated {len(ok_baselines)} classical baseline models.")
            for b in ok_baselines:
                logger.info(f"  - {b['model']}: Acc={b['accuracy']:.5f}, F1={b['f1']:.5f}, Time={b['predict_time']}s")

        # Step 10: Compile results.json
        t_end = time.time()
        duration_seconds = round(t_end - t_start, 2)
        end_time_iso = datetime.now().isoformat()

        total_evals = fitness_cache.hits + fitness_cache.misses
        hit_rate = round(fitness_cache.hits / total_evals, 4) if total_evals > 0 else 0.0

        cache_stats = {
            "hits": fitness_cache.hits,
            "misses": fitness_cache.misses,
            "total_evaluations": total_evals,
            "cache_hit_rate": hit_rate,
            "unique_models_cached": fitness_cache.size
        }

        results_data = {
            "status": "COMPLETED",
            "run_id": resolved_config["run_id"],
            "run_dir": run_dir,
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
                "preprocessing": preprocessor.report_,
                "class_weight": class_weight
            },
            "search": {
                "generations": config.generations,
                "population_size": config.population_size,
                "best_fitness": float(global_best_score),
                "best_genome": global_best_genome,
                "cache_stats": cache_stats
            },
            "final_model": {
                "model_saved": model_saved,
                "model_path": "best_model.keras" if model_saved else None,
                "ensemble_genomes": final["genomes"],
                "parameters": int(num_parameters),
                "epochs_trained": int(actual_epochs),
                "train_time_seconds": float(nas_train_time),
                "inference_time_seconds": float(nas_predict_time),
                "test_metrics": nas_metrics
            },
            "baselines": baseline_results
        }

        results_path = os.path.join(run_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(_json_serializable(results_data), f, indent=2)
        logger.info(f"Saved complete run results -> {results_path}")
        logger.info(f"Experiment finished successfully in {duration_seconds}s.")
        logger.info("=" * 70)

        return results_data

    except Exception as exc:
        t_end = time.time()
        duration_seconds = round(t_end - t_start, 2)
        end_time_iso = datetime.now().isoformat()

        logger.error(f"Experiment failed after {duration_seconds}s: {exc}", exc_info=True)

        failed_results = {
            "status": "FAILED",
            "run_id": resolved_config["run_id"],
            "run_dir": run_dir,
            "start_time": start_time_iso,
            "end_time": end_time_iso,
            "duration_seconds": duration_seconds,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "config": resolved_config
        }
        try:
            results_path = os.path.join(run_dir, "results.json")
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(_json_serializable(failed_results), f, indent=2)
            logger.info(f"Saved failure report -> {results_path}")
        except Exception:
            pass

        raise exc

    finally:
        _close_logger(logger)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the headless CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m core.experiment_runner",
        description="Auto-NAS: Headless Neural Architecture Search Experiment Runner",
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

    # Search & Reproducibility parameters
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Random seed for Python, NumPy, and TensorFlow reproducibility."
    )
    parser.add_argument(
        "--population-size", "-p", "--pop-size",
        type=int,
        default=10,
        dest="population_size",
        help="Number of candidate architectures per GA generation."
    )
    parser.add_argument(
        "--generations", "-g", "--num-generations",
        type=int,
        default=5,
        dest="generations",
        help="Number of evolutionary generations."
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=4,
        dest="top_k",
        help="Number of survivor parents chosen in tournament selection."
    )
    parser.add_argument(
        "--mutation-rate", "-m",
        type=float,
        default=0.25,
        dest="mutation_rate",
        help="Mutation probability per offspring."
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=20,
        help="Epochs per candidate model during GA search."
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=100,
        help="Maximum training epochs for the final selected NAS model."
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=3,
        help="Fully train this many of the best architectures and average them (1 = single model)."
    )

    # Advanced & Preprocessing options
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
        help="Do not weight the classes when a two-class target is imbalanced."
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="experiments",
        help="Base directory where unique experiment run folders will be saved."
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        default=False,
        help="Skip training and evaluating classical ML baseline models."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID prefix (guaranteed unique; suffixes will be added if exists)."
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for Auto-NAS experiment runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = ExperimentConfig(
            data_path=args.data,
            target_column=args.target,
            seed=args.seed,
            population_size=args.population_size,
            generations=args.generations,
            top_k=args.top_k,
            mutation_rate=args.mutation_rate,
            epochs=args.epochs,
            final_epochs=args.final_epochs,
            ensemble_size=args.ensemble_size,
            use_smote=args.use_smote,
            class_weights=not args.no_class_weights,
            output_dir=args.output_dir,
            run_baselines=not args.skip_baselines,
            run_id=args.run_id
        )
        run_experiment(config)
        return 0
    except Exception as exc:
        sys.stderr.write(f"\n[ERROR] Auto-NAS Experiment Failed: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
