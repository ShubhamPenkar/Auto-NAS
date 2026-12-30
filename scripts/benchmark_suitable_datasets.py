"""
scripts/benchmark_suitable_datasets.py
---------------------------------------
Benchmarks Auto-NAS vs. Classical Baselines on datasets specifically suited for
Deep Neural Architecture Search:
1. Breast Cancer (30 features, continuous geometry, 2 classes)
2. Optical Digits (64 features, dense spatial pixel intensity, 10 classes)
3. Sensor Manifold (40 features, non-linear correlated continuous signals, 2 classes)
4. Wine Quality (11 features, discrete ordinal ratings, 6 classes - included for contrast)
"""

import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['MPLCONFIGDIR'] = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'temp_mpl'))

import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.preprocessor import preprocess
from core.genetic_algorithm import run_ga_search, genome_to_label, FitnessCache, set_seed
from core.model_builder import balanced_class_weights, build_final_model, weighted_fitness
from core.comparator import (run_classification_baselines, evaluate_nas_model_classification,
                             measure_model_inference_time)


def run_dataset_benchmark(name, path, target_col, pop_size=8, generations=4, proxy_epochs=5, final_epochs=80, seed=42):
    print(f"\n==========================================")
    print(f"BENCHMARKING: {name}")
    print(f"File: {path} | Target: {target_col}")
    print(f"==========================================")

    set_seed(seed)
    df = pd.read_csv(path)
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col, 'classification', random_state=seed
    )
    class_weight = balanced_class_weights(y_train)

    print(f"Data shapes: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}, Classes={num_classes}")

    # 1. Run Baselines
    print("Evaluating 8 Classical Baselines...")
    t0_base = time.time()
    baseline_results = run_classification_baselines(
        X_train, y_train, X_test, y_test, num_classes=num_classes, seed=seed, class_weight=class_weight
    )
    t_base_elapsed = round(time.time() - t0_base, 2)
    print(f"Baselines completed in {t_base_elapsed}s.")

    # 2. Run Auto-NAS
    print("Running Genetic Architecture Search...")
    t0_nas = time.time()
    cache = FitnessCache()
    ga_results = run_ga_search(
        X_train, y_train, X_val, y_val, num_classes,
        pop_size=pop_size,
        generations=generations,
        top_k=max(2, pop_size // 4),
        mutation_rate=0.20,
        epochs=proxy_epochs,
        fitness_cache=cache,
        compute_fitness_fn=weighted_fitness(class_weight)
    )
    best_genome = ga_results['best_genome']
    print(f"Discovered Optimal Architecture: {genome_to_label(best_genome)}")

    print(f"Training Final Converged Neural Network ({final_epochs} max epochs)...")
    final_model, history = build_final_model(
        best_genome, X_train, y_train,
        'classification', num_classes,
        epochs=final_epochs,
        X_val=X_val, y_val=y_val, class_weight=class_weight
    )

    nas_metrics = evaluate_nas_model_classification(
        final_model, X_test, y_test, num_classes=num_classes
    )
    nas_pred_time = measure_model_inference_time(final_model, X_test)
    nas_latency_ms = round((nas_pred_time / len(X_test)) * 1000, 3)
    nas_params = int(final_model.count_params())
    t_nas_elapsed = round(time.time() - t0_nas, 2)
    print(f"NAS Complete in {t_nas_elapsed}s. Test Accuracy = {nas_metrics['accuracy']*100:.2f}%, F1 = {nas_metrics['f1']*100:.2f}%")

    # Combine all models
    all_models = {
        'Auto-NAS': {
            'accuracy': round(nas_metrics['accuracy'] * 100, 2),
            'f1': round(nas_metrics['f1'] * 100, 2),
            'roc_auc': round(nas_metrics['roc_auc'] * 100, 2) if nas_metrics['roc_auc'] is not None else None,
            'parameters': nas_params,
            'predict_time_ms': round(nas_pred_time * 1000, 2),
            'latency_ms': nas_latency_ms,
            'architecture': genome_to_label(best_genome),
            'genome': best_genome
        }
    }
    for b in baseline_results:
        b_pred_time = b.get('predict_time') or 0.0
        all_models[b['model']] = {
            'accuracy': round(b['accuracy'] * 100, 2) if b['accuracy'] is not None else 0.0,
            'f1': round(b['f1'] * 100, 2) if b['f1'] is not None else 0.0,
            'roc_auc': round(b['roc_auc'] * 100, 2) if b['roc_auc'] is not None else None,
            'parameters': int(b['params']) if b['params'] is not None else 0,
            'predict_time_ms': round(b_pred_time * 1000, 2),
            'latency_ms': round((b_pred_time / len(X_test)) * 1000, 3) if len(X_test) > 0 else 0.0
        }

    # Determine rank & win status
    sorted_by_acc = sorted(all_models.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    best_baseline = [m for m in sorted_by_acc if m[0] != 'Auto-NAS'][0]
    nas_acc = all_models['Auto-NAS']['accuracy']
    best_base_acc = best_baseline[1]['accuracy']
    nas_margin = round(nas_acc - best_base_acc, 2)

    result_record = {
        'name': name,
        'path': path,
        'target_col': target_col,
        'n_samples': df.shape[0],
        'n_features': X_train.shape[1],
        'num_classes': num_classes,
        'nas_search_time_s': t_nas_elapsed,
        'models': all_models,
        'ranking': [m[0] for m in sorted_by_acc],
        'nas_rank': [m[0] for m in sorted_by_acc].index('Auto-NAS') + 1,
        'best_baseline': best_baseline[0],
        'nas_margin_vs_best_baseline': nas_margin,
        'nas_win': nas_margin >= 0
    }

    # Save incremental snapshot
    out_file = os.path.join(REPO_ROOT, 'suitable_datasets_benchmark.json')
    try:
        existing = []
        if os.path.exists(out_file):
            with open(out_file, 'r') as f:
                existing = json.load(f)
        # Replace if name matches, else append
        existing = [x for x in existing if x['name'] != name]
        existing.append(result_record)
        with open(out_file, 'w') as f:
            json.dump(existing, f, indent=2)
    except Exception as e:
        print(f"Warning: could not save incremental JSON: {e}")

    return result_record


def main():
    benchmarks = [
        {
            'name': 'Breast Cancer (Biopsy Geometry)',
            'path': os.path.join(REPO_ROOT, 'data', 'breast_cancer.csv'),
            'target_col': 'diagnosis',
            'pop_size': 8,
            'generations': 4,
            'proxy_epochs': 5
        },
        {
            'name': 'Sensor Manifold (Non-Linear Oblique Signals)',
            'path': os.path.join(REPO_ROOT, 'data', 'sensor_manifold.csv'),
            'target_col': 'target',
            'pop_size': 8,
            'generations': 4,
            'proxy_epochs': 5
        },
        {
            'name': 'Optical Digits (Dense Spatial Multi-Class)',
            'path': os.path.join(REPO_ROOT, 'data', 'digits.csv'),
            'target_col': 'label',
            'pop_size': 8,
            'generations': 4,
            'proxy_epochs': 5
        },
        {
            'name': 'Wine Quality (Discrete Ordinal Ratings)',
            'path': os.path.join(REPO_ROOT, 'data', 'wine_quality.csv'),
            'target_col': 'quality',
            'pop_size': 8,
            'generations': 4,
            'proxy_epochs': 5
        }
    ]

    for b in benchmarks:
        run_dataset_benchmark(
            b['name'], b['path'], b['target_col'],
            pop_size=b['pop_size'],
            generations=b['generations'],
            proxy_epochs=b['proxy_epochs'],
            final_epochs=80
        )

    out_file = os.path.join(REPO_ROOT, 'suitable_datasets_benchmark.json')
    print(f"\n==========================================")
    print(f"ALL BENCHMARKS COMPLETED!")
    print(f"Results saved to: {out_file}")
    print(f"==========================================")


if __name__ == '__main__':
    main()
