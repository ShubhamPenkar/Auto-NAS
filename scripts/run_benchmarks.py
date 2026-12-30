"""
scripts/run_benchmarks.py
-------------------------
Automated benchmark runner for:
1. Systematic Parameter Scaling on complex datasets (Breast Cancer & Wine Quality)
2. Multi-Dataset Cross-Domain Benchmark (Breast Cancer, Wine Quality, Telco Churn)
Outputs structured results to benchmarks_output.json
"""

import os
import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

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


def run_single_experiment(data_path, target_col, pop_size, generations, epochs, top_k, mutation_rate, seed=42, use_smote=False):
    set_seed(seed)
    t_start = time.time()
    df = pd.read_csv(data_path)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, feature_names = preprocess(
        df, target_col, 'classification', use_smote=use_smote, random_state=seed
    )

    class_weight = None if use_smote else balanced_class_weights(y_train)
    fitness_cache = FitnessCache()

    ga_results = run_ga_search(
        X_train, y_train, X_val, y_val, num_classes,
        pop_size=pop_size,
        generations=generations,
        top_k=top_k,
        mutation_rate=mutation_rate,
        epochs=epochs,
        fitness_cache=fitness_cache,
        compute_fitness_fn=weighted_fitness(class_weight)
    )

    best_genome = ga_results['best_genome']
    best_fitness = ga_results['best_fitness']

    final_model, history = build_final_model(
        best_genome, X_train, y_train,
        'classification', num_classes,
        epochs=80,
        X_val=X_val, y_val=y_val, class_weight=class_weight
    )

    nas_inference_time = measure_model_inference_time(final_model, X_test)

    nas_metrics = evaluate_nas_model_classification(final_model, X_test, y_test, num_classes)
    nas_params = int(final_model.count_params())

    # Run classical baselines
    baseline_results = run_classification_baselines(
        X_train, y_train, X_test, y_test, num_classes, seed=seed, class_weight=class_weight
    )
    ok_baselines = [b for b in baseline_results if b.get('status') == 'ok']
    top_baseline = max(ok_baselines, key=lambda x: x.get('accuracy', 0)) if ok_baselines else {}

    total_time = round(time.time() - t_start, 2)

    return {
        "pop_size": pop_size,
        "generations": generations,
        "epochs": epochs,
        "top_k": top_k,
        "mutation_rate": mutation_rate,
        "best_genome": best_genome,
        "best_genome_label": genome_to_label(best_genome),
        "parameters": nas_params,
        "val_fitness": best_fitness,
        "test_accuracy": round(float(nas_metrics['accuracy']), 5),
        "test_f1": round(float(nas_metrics['f1']), 5),
        "test_roc_auc": round(float(nas_metrics['roc_auc']), 5) if nas_metrics.get('roc_auc') is not None else None,
        "inference_time": nas_inference_time,
        "search_time_seconds": total_time,
        "cache_hits": fitness_cache.hits,
        "top_baseline_model": top_baseline.get('model'),
        "top_baseline_accuracy": round(float(top_baseline.get('accuracy', 0)), 5),
        "top_baseline_f1": round(float(top_baseline.get('f1', 0)), 5),
        "win_margin": round(float(nas_metrics['accuracy']) - float(top_baseline.get('accuracy', 0)), 5)
    }


def main():
    print("=" * 70)
    print("STARTING COMPREHENSIVE EMPIRICAL AUTO-NAS BENCHMARK SUITE")
    print("=" * 70)

    results = {
        "test_1_parameter_scaling": {},
        "test_2_multi_dataset": {}
    }

    # -------------------------------------------------------------
    # TEST 1: SYSTEMATIC PARAMETER SCALING ON COMPLEX DATASETS
    # -------------------------------------------------------------
    tiers = [
        {"tier": "Tier 1: Low Budget",    "pop": 6,  "gen": 2, "epochs": 8,  "top_k": 2, "mutation": 0.25},
        {"tier": "Tier 2: Medium Budget", "pop": 10, "gen": 4, "epochs": 12, "top_k": 3, "mutation": 0.22},
        {"tier": "Tier 3: High Budget",   "pop": 14, "gen": 6, "epochs": 15, "top_k": 4, "mutation": 0.20}
    ]

    complex_datasets = [
        {"name": "Breast Cancer (Continuous Diagnostic)", "path": "data/breast_cancer.csv", "target": "diagnosis"},
        {"name": "Wine Quality (Multi-Class Chemical)",   "path": "data/wine_quality.csv",  "target": "quality"}
    ]

    for d in complex_datasets:
        dname = d["name"]
        print(f"\n>>> Running Systematic Parameter Scaling on: {dname}")
        results["test_1_parameter_scaling"][dname] = []

        for t in tiers:
            print(f"  * Testing {t['tier']} (Pop={t['pop']}, Gen={t['gen']}, Epochs={t['epochs']})...")
            res = run_single_experiment(
                data_path=d["path"],
                target_col=d["target"],
                pop_size=t["pop"],
                generations=t["gen"],
                epochs=t["epochs"],
                top_k=t["top_k"],
                mutation_rate=t["mutation"],
                seed=42
            )
            res["tier_name"] = t["tier"]
            results["test_1_parameter_scaling"][dname].append(res)
            print(f"    -> Acc: {res['test_accuracy']:.4f} | F1: {res['test_f1']:.4f} | Time: {res['search_time_seconds']}s | Winner vs {res['top_baseline_model']}: {res['win_margin']:+.4f}")

    # -------------------------------------------------------------
    # TEST 2: MULTI-DATASET CROSS-DOMAIN BENCHMARK
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print(">>> Running Multi-Dataset Cross-Domain Benchmark (Standardized Config)")
    print("=" * 70)

    multi_datasets = [
        {
            "domain": "Medical / Diagnostic (Continuous)",
            "name": "Breast Cancer",
            "path": "data/breast_cancer.csv",
            "target": "diagnosis",
            "rows": 569,
            "classes": 2
        },
        {
            "domain": "Chemical / Physico-Chemical (Multi-Class)",
            "name": "Wine Quality",
            "path": "data/wine_quality.csv",
            "target": "quality",
            "rows": 1143,
            "classes": 6
        },
        {
            "domain": "Customer Retention (Mixed / Imbalanced)",
            "name": "Telco Customer Churn",
            "path": "data/telco_churn.csv",
            "target": "Churn",
            "rows": 7043,
            "classes": 2
        }
    ]

    for md in multi_datasets:
        mname = md["name"]
        print(f"  * Benchmarking {mname} ({md['rows']} rows, {md['classes']} classes)...")
        mres = run_single_experiment(
            data_path=md["path"],
            target_col=md["target"],
            pop_size=12,
            generations=4,
            epochs=12,
            top_k=3,
            mutation_rate=0.22,
            seed=42,
            use_smote=False
        )
        mres["domain"] = md["domain"]
        mres["dataset_name"] = mname
        mres["rows"] = md["rows"]
        mres["classes"] = md["classes"]
        results["test_2_multi_dataset"][mname] = mres
        print(f"    -> NAS Acc: {mres['test_accuracy']:.4f} vs Top Baseline ({mres['top_baseline_model']}): {mres['top_baseline_accuracy']:.4f} (Margin: {mres['win_margin']:+.4f})")

    out_file = "benchmarks_output.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] All experiments completed. Results saved to {out_file}")


if __name__ == "__main__":
    main()

