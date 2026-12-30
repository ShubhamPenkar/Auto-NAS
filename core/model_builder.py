"""
model_builder.py
----------------
Builds and trains Keras neural networks from genomes.
Classification only.

Architecture per hidden layer:
    Dense(units, activation, L2) → BatchNormalization → Dropout(rate)

Improvements:
  - Evolved optimizer (adam / rmsprop / adamw) used per genome
  - L2 regularization on all Dense layers (reduces overfitting)
  - Early stopping patience increased 4 → 7 (fairer evaluation)
  - Complexity penalty removed from fitness (was biasing against NAS)
  - Fitness is based on validation log-loss, not accuracy (far fewer ties)
  - Learning rate and L2 strength are part of the genome
"""

from functools import partial

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

from utils.preprocessor import auto_smote_applies


def _get_optimizer(genome: dict):
    """Return the Keras optimizer specified by the genome."""
    name = genome.get('optimizer', 'adam')
    lr   = genome.get('learning_rate', 0.001)
    if name == 'rmsprop':
        return keras.optimizers.RMSprop(learning_rate=lr)
    elif name == 'adamw':
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    else:  # default: adam
        return keras.optimizers.Adam(learning_rate=lr)


def build_model(genome: dict, input_dim: int, num_classes: int) -> keras.Model:
    """
    Dynamically build a Keras classifier from a genome dict.

    Args:
        genome:      dict with 'layers', 'activation', 'dropout', 'optimizer', and
                     optionally 'learning_rate' (default 0.001) and 'l2' (default 1e-4)
        input_dim:   number of input features
        num_classes: number of target classes
    Returns:
        Compiled Keras model
    """
    tf.get_logger().setLevel('ERROR')

    layers     = genome['layers']
    activation = genome['activation']
    dropout    = genome['dropout']
    l2         = genome.get('l2', 1e-4)

    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    for units in layers:
        model.add(keras.layers.Dense(
            units, activation=activation,
            kernel_regularizer=regularizers.l2(l2)
        ))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Dropout(dropout))

    optimizer = _get_optimizer(genome)

    if num_classes == 2:
        model.add(keras.layers.Dense(1, activation='sigmoid'))
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    else:
        model.add(keras.layers.Dense(num_classes, activation='softmax'))
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    return model


def balanced_class_weights(y: np.ndarray) -> dict:
    """
    Training-loss weights that make rarer classes count more, or None if the classes
    are already close to balanced. Unlike SMOTE this adds no synthetic rows.

    Strongly imbalanced two-class targets (see auto_smote_applies) get full weights, so
    both classes count equally. All other targets get the square root of that: full
    weights there buy rare-class recall with a large loss of overall accuracy,
    especially with several classes of which some have only a handful of rows.
    """
    classes, counts = np.unique(y, return_counts=True)
    if counts.max() < 1.25 * counts.min():
        return None
    weights = len(y) / (len(classes) * counts)
    if not auto_smote_applies(y):
        weights = np.sqrt(weights)
        weights *= len(y) / np.sum(weights * counts)      # average weight per row stays 1
    return {int(c): float(w) for c, w in zip(classes, weights)}


def weighted_fitness(class_weight: dict = None):
    """compute_fitness with class weights, for run_ga_search and run_random_search."""
    return partial(compute_fitness, class_weight=class_weight)


def log_loss_score(model, X: np.ndarray, y: np.ndarray) -> float:
    """
    exp(-log-loss) of the model's predictions: 1.0 is perfect, higher is better.

    This is the typical (geometric mean) probability given to the correct class. Unlike
    accuracy it changes with every small improvement, so it can rank candidates that
    get the same number of validation rows right.
    """
    probs = np.asarray(model.predict(X, batch_size=1024, verbose=0), dtype=float)
    y = np.asarray(y).astype(int)
    if probs.shape[1] == 1:
        true_probs = np.where(y == 1, probs[:, 0], 1.0 - probs[:, 0])
    else:
        true_probs = probs[np.arange(len(y)), y]
    return float(np.exp(np.mean(np.log(np.clip(true_probs, 1e-7, 1.0)))))


def compute_fitness(
    genome:      dict,
    X_train:     np.ndarray,
    y_train:     np.ndarray,
    X_val:       np.ndarray,
    y_val:       np.ndarray,
    problem_type: str,          # kept for API compatibility, always classification
    num_classes:  int   = None,
    epochs:       int   = 20,
    complexity_penalty: float = 0.0,  # kept for API compatibility, not used
    class_weight: dict = None         # e.g. from balanced_class_weights
) -> tuple:
    """
    Train a model from a genome and return its fitness (see log_loss_score).

    Returns:
        (fitness_score, num_parameters, history)
    """
    if num_classes is None:
        unique_y = np.unique(y_train)
        num_classes = len(unique_y) if len(unique_y) > 2 else 2

    input_dim = X_train.shape[1]
    model     = build_model(genome, input_dim, num_classes)

    # Dynamic batch sizing: scale with data volume while ensuring at least 4 updates/epoch
    n_samples = len(X_train)
    effective_batch_size = max(16, min(64, n_samples // 4)) if n_samples >= 32 else max(8, n_samples)

    # Fast-pruning early stopping during architecture exploration
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=0
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=effective_batch_size,
        verbose=0,
        class_weight=class_weight,
        callbacks=[early_stop]
    )

    num_params = model.count_params()

    # The model now holds the weights of its best epoch (restore_best_weights)
    fitness = round(log_loss_score(model, X_val, y_val), 5)

    keras.backend.clear_session()
    del model

    return fitness, num_params, history


def build_final_model(
    genome:       dict,
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    problem_type: str,          # kept for API compatibility
    num_classes:  int = None,
    epochs:       int = 100,
    X_val:        np.ndarray = None,
    y_val:        np.ndarray = None,
    class_weight: dict = None         # e.g. from balanced_class_weights
) -> tuple:
    """
    Build and fully train the best model with early stopping + LR scheduling.

    Returns:
        (trained Keras model, history object)
    """
    if num_classes is None:
        unique_y = np.unique(y_train)
        num_classes = len(unique_y) if len(unique_y) > 2 else 2

    input_dim = X_train.shape[1]
    model     = build_model(genome, input_dim, num_classes)

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=0
    )

    lr_scheduler = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=0
    )

    if X_val is not None and y_val is not None:
        validation_kwargs = {'validation_data': (X_val, y_val)}
    else:
        validation_kwargs = {'validation_split': 0.15}

    n_samples = len(X_train)
    effective_batch_size = max(16, min(64, n_samples // 4)) if n_samples >= 32 else max(8, n_samples)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=effective_batch_size,
        verbose=0,
        class_weight=class_weight,
        callbacks=[early_stop, lr_scheduler],
        **validation_kwargs
    )

    return model, history
