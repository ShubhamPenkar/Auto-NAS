"""
comparator.py
-------------
Trains classical ML baseline classifiers and evaluates them
against the NAS-discovered neural network.
"""

import time
import numpy as np

from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import (RandomForestClassifier, GradientBoostingClassifier,
                                   ExtraTreesClassifier)
from sklearn.svm           import SVC
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.tree          import DecisionTreeClassifier
from sklearn.naive_bayes   import GaussianNB
from sklearn.utils.validation import has_fit_parameter
from sklearn.metrics       import accuracy_score, f1_score, roc_auc_score


def measure_inference_time(predict, X, repeats: int = 5) -> float:
    """
    Median seconds for predict(X), after one untimed warm-up call.

    The first call can include one-off costs (TensorFlow graph tracing, thread pool
    start-up) that say nothing about steady-state speed.
    """
    predict(X)
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict(X)
        timings.append(time.perf_counter() - t0)
    return round(float(np.median(timings)), 6)


def measure_model_inference_time(model, X) -> float:
    """Inference time of a Keras model, given the whole array at once like scikit-learn."""
    batch_size = max(1, min(len(X), 1024))
    return measure_inference_time(
        lambda data: model.predict(data, batch_size=batch_size, verbose=0), X
    )


def _get_classification_models(seed: int = 42, num_classes: int = 2):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=seed),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=seed),
        "Extra Trees":         ExtraTreesClassifier(n_estimators=100, random_state=seed),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=seed),
        "SVM (RBF)":           SVC(kernel='rbf', probability=True, random_state=seed),
        "KNN":                 KNeighborsClassifier(n_neighbors=5),
        "Decision Tree":       DecisionTreeClassifier(random_state=seed),
        "Naive Bayes":         GaussianNB(),
    }
    try:
        from xgboost import XGBClassifier
        xgb_metric = 'mlogloss' if num_classes and num_classes > 2 else 'logloss'
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, random_state=seed,
            eval_metric=xgb_metric, verbosity=0
        )
    except ImportError:
        pass
    return models


def run_classification_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    num_classes: int,
    seed: int = 42,
    class_weight: dict = None
) -> list:
    """
    Train and evaluate all classification baselines.

    class_weight is applied to every model that supports sample weights (all but KNN),
    so they get the same class balancing as the neural networks.

    Returns list of result dicts:
        model, accuracy, f1, roc_auc, predict_time, train_time, params, status
    """
    results   = []
    is_binary = (num_classes == 2)

    for name, clf in _get_classification_models(seed=seed, num_classes=num_classes).items():
        try:
            t_train = time.time()
            if class_weight and has_fit_parameter(clf, 'sample_weight'):
                clf.fit(X_train, y_train, sample_weight=np.array([class_weight[int(c)] for c in y_train]))
            else:
                clf.fit(X_train, y_train)
            train_time = round(time.time() - t_train, 6)

            y_pred  = clf.predict(X_test)
            # Same warmed-up measurement as the neural models
            elapsed = measure_inference_time(clf.predict, X_test)

            acc = round(accuracy_score(y_test, y_pred), 5)
            f1  = round(f1_score(y_test, y_pred,
                                 average='binary' if is_binary else 'weighted',
                                 zero_division=0), 5)

            roc = None
            if is_binary and hasattr(clf, 'predict_proba'):
                try:
                    if len(np.unique(y_test)) == 2:
                        y_prob = clf.predict_proba(X_test)[:, 1]
                        roc    = round(roc_auc_score(y_test, y_prob), 5)
                except Exception:
                    roc = None

            # Estimate parameter count for sklearn models
            try:
                if hasattr(clf, 'coef_'):
                    params = int(clf.coef_.size + (clf.intercept_.size if hasattr(clf, 'intercept_') else 0))
                elif hasattr(clf, 'estimators_'):
                    # Flatten in case estimators_ is 2D (e.g. multiclass GradientBoosting)
                    est_list = np.asarray(clf.estimators_).ravel()
                    params = sum(
                        e.tree_.node_count for e in est_list
                        if hasattr(e, 'tree_')
                    )
                elif hasattr(clf, 'tree_'):
                    params = int(clf.tree_.node_count)
                elif hasattr(clf, 'support_vectors_'):
                    params = int(clf.support_vectors_.size)
                else:
                    params = None
            except Exception:
                params = None

            results.append({
                'model':      name,
                'accuracy':   acc,
                'f1':         f1,
                'roc_auc':    roc,
                'predict_time': elapsed,
                'train_time': train_time,
                'params':     params,
                'status':     'ok'
            })

        except Exception as e:
            results.append({
                'model':      name,
                'accuracy':   None,
                'f1':         None,
                'roc_auc':    None,
                'predict_time': None,
                'train_time': None,
                'params':     None,
                'status':     f'error: {str(e)[:60]}'
            })

    return results


def evaluate_nas_model_classification(model, X_test, y_test, num_classes):
    """
    Compute classification metrics for the final Keras NAS model.
    Returns dict: accuracy, f1, roc_auc
    """
    is_binary = (num_classes == 2)

    if is_binary:
        y_prob = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_prob > 0.5).astype(int)
        try:
            roc = round(roc_auc_score(y_test, y_prob), 5) if len(np.unique(y_test)) == 2 else None
        except Exception:
            roc = None
    else:
        y_probs = model.predict(X_test, verbose=0)
        y_pred  = np.argmax(y_probs, axis=1)
        roc     = None

    acc = round(accuracy_score(y_test, y_pred), 5)
    f1  = round(f1_score(y_test, y_pred,
                         average='binary' if is_binary else 'weighted',
                         zero_division=0), 5)

    return {'accuracy': acc, 'f1': f1, 'roc_auc': roc}