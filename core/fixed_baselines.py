"""
core/fixed_baselines.py
-----------------------
Predefined conventional MLP architectures for Auto-NAS benchmarking.
Provides standard Small (1 layer), Medium (2 layers), and Large (3 layers)
MLP baselines that conform to the Auto-NAS search space and model builder.

These architectures are fixed a priori and are never tuned using test data.
"""

import time
from typing import Dict, Any, Tuple
import numpy as np
from tensorflow import keras

from core.model_builder import build_final_model, log_loss_score
from core.comparator import evaluate_nas_model_classification, measure_model_inference_time


# Standard, conventional MLP baseline configurations
FIXED_MLP_CONFIGS: Dict[str, Dict[str, Any]] = {
    "mlp_small": {
        "name": "MLP (Small - 1 Layer)",
        "key": "mlp_small",
        "description": "Predefined single-layer MLP (64 units, ReLU, 0.1 dropout, Adam)",
        "genome": {
            "layers": [64],
            "activation": "relu",
            "dropout": 0.1,
            "optimizer": "adam"
        }
    },
    "mlp_medium": {
        "name": "MLP (Medium - 2 Layers)",
        "key": "mlp_medium",
        "description": "Predefined two-layer MLP (128 -> 64 units, ReLU, 0.2 dropout, Adam)",
        "genome": {
            "layers": [128, 64],
            "activation": "relu",
            "dropout": 0.2,
            "optimizer": "adam"
        }
    },
    "mlp_large": {
        "name": "MLP (Large - 3 Layers)",
        "key": "mlp_large",
        "description": "Predefined three-layer MLP (256 -> 128 -> 64 units, ReLU, 0.2 dropout, Adam)",
        "genome": {
            "layers": [256, 128, 64],
            "activation": "relu",
            "dropout": 0.2,
            "optimizer": "adam"
        }
    }
}


def get_fixed_mlp_configs() -> Dict[str, Dict[str, Any]]:
    """Return a dictionary of fixed MLP baseline configurations."""
    return {k: dict(v) for k, v in FIXED_MLP_CONFIGS.items()}


def train_and_evaluate_fixed_mlp(
    key: str,
    mlp_config: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    epochs: int = 100,
    class_weight: Dict[int, float] = None
) -> Tuple[Dict[str, Any], keras.Model]:
    """
    Train a fixed MLP baseline using the identical early-stopping training protocol
    and evaluate it on validation (fitness) and held-out test data.

    Args:
        key: Baseline identifier (e.g. 'mlp_small')
        mlp_config: Config dict containing 'genome', 'name', 'description'
        X_train, y_train: Training split
        X_val, y_val: Validation split (used strictly for early stopping and validation fitness)
        X_test, y_test: Test split (held-out, used strictly for final test evaluation)
        num_classes: Number of classification targets
        epochs: Maximum training epochs for final training
        class_weight: Optional class weights for the training loss

    Returns:
        tuple of (result_dict, trained_model)
    """
    genome = mlp_config["genome"]
    name = mlp_config.get("name", key)

    t_train_start = time.time()
    model, history = build_final_model(
        genome=genome,
        X_train=X_train,
        y_train=y_train,
        problem_type="classification",
        num_classes=num_classes,
        epochs=epochs,
        X_val=X_val,
        y_val=y_val,
        class_weight=class_weight
    )
    train_time = round(time.time() - t_train_start, 4)

    # Evaluate validation score (same metric as search fitness)
    val_fitness = round(log_loss_score(model, X_val, y_val), 5)

    # Evaluate held-out test score
    test_metrics = evaluate_nas_model_classification(model, X_test, y_test, num_classes)
    predict_time = measure_model_inference_time(model, X_test)

    actual_epochs = len(history.history.get("loss", []))
    num_params = int(model.count_params())

    result = {
        "method": "Fixed MLP",
        "key": key,
        "name": name,
        "description": mlp_config.get("description", ""),
        "genome": genome,
        "num_parameters": num_params,
        "search_time_seconds": 0.0,
        "train_time_seconds": train_time,
        "inference_time_seconds": predict_time,
        "actual_epochs": actual_epochs,
        "val_fitness": val_fitness,
        "test_metrics": test_metrics,
        "total_evaluations": 1,
        "unique_evaluations": 1,
        "cache_hits": 0,
        "is_search_method": False,
        "status": "ok"
    }

    return result, model
