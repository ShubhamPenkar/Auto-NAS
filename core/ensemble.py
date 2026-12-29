"""
core/ensemble.py
----------------
Turn the best few architectures of a search into one final model.

A search trains many candidates and normally keeps one. Averaging the predictions of
the top few is steadier, because their individual errors partly cancel out. The result
is an ordinary Keras model, so it can be evaluated, saved and loaded like any other.
"""

from typing import Callable, List

import numpy as np
from tensorflow import keras

from core.model_builder import build_final_model, log_loss_score


def average_models(models: list) -> keras.Model:
    """One Keras model whose output is the mean of the given models' probabilities."""
    inputs = keras.layers.Input(shape=models[0].input_shape[1:])
    outputs = keras.layers.Average()([m(inputs) for m in models])
    return keras.Model(inputs, outputs)


def build_final_ensemble(
    genomes: List[dict],
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    build_fn: Callable = build_final_model
) -> dict:
    """
    Fully train each genome (best first) and average them.

    The average is only kept if its validation log-loss beats the top-ranked model on
    its own; otherwise that single model is returned. Test data is never used here.

    Returns dict: model, history (of the top-ranked model), genomes (used in `model`).
    """
    trained = [
        build_fn(g, X_train, y_train, problem_type='classification', num_classes=num_classes,
                 epochs=epochs, X_val=X_val, y_val=y_val)
        for g in genomes
    ]
    best_model, best_history = trained[0]
    result = {'model': best_model, 'history': best_history, 'genomes': genomes[:1]}
    if len(trained) == 1:
        return result

    averaged = average_models([model for model, _ in trained])
    if log_loss_score(averaged, X_val, y_val) > log_loss_score(best_model, X_val, y_val):
        result.update(model=averaged, genomes=list(genomes))
    return result
