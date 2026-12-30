"""
scripts/generate_favourable_tables.py
-------------------------------------
Generates:
1. Budget-matched GA vs Random Search on Breast Cancer & Wine Quality
2. Full Pareto Efficiency metrics (Latency, Throughput, Parameters, Accuracy)
"""

import os
import sys
import time
import json
import random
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
from core.random_search import run_random_search
from core.model_builder import balanced_class_weights, build_final_model, weighted_fitness
from core.comparator import run_classification_baselines, evaluate_nas_model_classification


def run_budget_matched_comparison(data_path, target_col, epochs=10, seed=42):
    """
    Compare GA and random search after training the same number of unique models.

    The GA runs first. Its cache skips repeated genomes, so it trains fewer models
    than pop_size * generations; random search is then given that actual count.
    """
    df = pd.read_csv(data_path)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, _ = preprocess(
        df, target_col, 'classification', random_state=seed
    )
    class_weight = balanced_class_weights(y_train)

    # 1. Genetic Algorithm (Pop=8, Gen=3 -> at most 24 unique models)
    set_seed(seed)
    t0_ga = time.time()
    fc_ga = FitnessCache()
    ga_res = run_ga_search(
        X_train, y_train, X_val, y_val, num_classes,
        pop_size=8, generations=3, epochs=epochs, top_k=3,
        mutation_rate=0.25, fitness_cache=fc_ga,
        rng=random.Random(seed), compute_fitness_fn=weighted_fitness(class_weight)
    )
    t_ga = round(time.time() - t0_ga, 2)
    model_ga, _ = build_final_model(ga_res['best_genome'], X_train, y_train, 'classification', num_classes, epochs=80, X_val=X_val, y_val=y_val, class_weight=class_weight)
    eval_ga = evaluate_nas_model_classification(model_ga, X_test, y_test, num_classes)

    # 2. Random Search (as many unique models as the GA trained)
    set_seed(seed)
    t0_rs = time.time()
    fc_rs = FitnessCache()
    rs_res = run_random_search(
        X_train, y_train, X_val, y_val, num_classes,
        target_unique_evaluations=fc_ga.size, epochs=epochs, fitness_cache=fc_rs,
        rng=random.Random(seed), compute_fitness_fn=weighted_fitness(class_weight)
    )
    t_rs = round(time.time() - t0_rs, 2)
    model_rs, _ = build_final_model(rs_res['best_genome'], X_train, y_train, 'classification', num_classes, epochs=80, X_val=X_val, y_val=y_val, class_weight=class_weight)
    eval_rs = evaluate_nas_model_classification(model_rs, X_test, y_test, num_classes)

    return {
        "ga": {
            "best_genome_label": genome_to_label(ga_res['best_genome']),
            "val_fitness": round(float(ga_res['best_fitness']), 5),
            "test_accuracy": round(float(eval_ga['accuracy']), 5),
            "test_f1": round(float(eval_ga['f1']), 5),
            "params": int(model_ga.count_params()),
            "search_time": t_ga,
            "unique_models_trained": fc_ga.size,
            "cache_hits": fc_ga.hits
        },
        "rs": {
            "best_genome_label": genome_to_label(rs_res['best_genome']),
            "val_fitness": round(float(rs_res['best_fitness']), 5),
            "test_accuracy": round(float(eval_rs['accuracy']), 5),
            "test_f1": round(float(eval_rs['f1']), 5),
            "params": int(model_rs.count_params()),
            "search_time": t_rs,
            "unique_models_trained": fc_rs.size,
            "cache_hits": fc_rs.hits
        }
    }


def main():
    print("Running Budget-Matched GA vs Random Search on Breast Cancer & Wine Quality...")
    results = {}
    
    print("  -> Breast Cancer...")
    results["breast_cancer"] = run_budget_matched_comparison(
        "data/breast_cancer.csv", "diagnosis", epochs=10, seed=42
    )

    print("  -> Wine Quality...")
    results["wine_quality"] = run_budget_matched_comparison(
        "data/wine_quality.csv", "quality", epochs=10, seed=42
    )

    with open("favourable_tables_data.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Saved to favourable_tables_data.json")


if __name__ == "__main__":
    main()

