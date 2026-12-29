"""
core/inference.py
-----------------
Save and reload a trained model together with its fitted preprocessor, so the
model can be used on raw rows (unscaled numbers, text categories).

    from core.inference import load_predictor
    predictor = load_predictor("experiments/<run_id>/best_model.keras")
    labels = predictor.predict(pd.read_csv("new_rows.csv"))
"""

import os

import numpy as np
import pandas as pd

from utils.preprocessor import TabularPreprocessor


def preprocessor_path_for(model_path: str) -> str:
    """best_model.keras -> best_model_preprocessor.joblib, in the same folder."""
    return os.path.splitext(model_path)[0] + "_preprocessor.joblib"


def save_model_bundle(model, preprocessor, model_path: str):
    """Save a model and, when available, the preprocessor it was trained with."""
    model.save(model_path)
    if preprocessor is not None:
        preprocessor.save(preprocessor_path_for(model_path))


class Predictor:
    """A trained model plus the preprocessing it needs."""

    def __init__(self, model, preprocessor: TabularPreprocessor):
        self.model = model
        self.preprocessor = preprocessor

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probabilities, one column per entry of preprocessor.classes_."""
        probs = np.asarray(self.model.predict(self.preprocessor.transform(X), verbose=0))
        if probs.shape[1] == 1:
            probs = np.hstack([1.0 - probs, probs])
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the original target labels, as strings."""
        return np.asarray(self.preprocessor.classes_)[self.predict_proba(X).argmax(axis=1)]


def load_predictor(model_path: str) -> Predictor:
    """Load a model saved with save_model_bundle. Only open files you trust."""
    prep_path = preprocessor_path_for(model_path)
    if not os.path.exists(prep_path):
        raise FileNotFoundError(
            f"No preprocessor found at {prep_path}. Models saved before preprocessors were "
            "bundled cannot be used on raw data; train the model again."
        )
    from tensorflow import keras
    return Predictor(keras.models.load_model(model_path), TabularPreprocessor.load(prep_path))
