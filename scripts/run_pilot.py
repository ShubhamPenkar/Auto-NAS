"""
scripts/run_pilot.py
--------------------
Pilot study: does architecture search help on small tables?

The six tables are public OpenML datasets, saved as data/pilot/<name>.csv. They are not
included in the repository.

    python scripts/run_pilot.py --smoke              # one table, one epoch, checks the plumbing
    python scripts/run_pilot.py                      # full pilot (hours)
    python scripts/run_pilot.py --report             # summarise whatever has finished

Every task runs in its own process and saves one JSON file, so an interrupted pilot
continues where it stopped when the same command is run again.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np

TABLES = {   # name: target column
    'vehicle': 'Class', 'credit-g': 'class', 'qsar-biodeg': 'Class',
    'car': 'class', 'kc1': 'defects', 'phoneme': 'Class',
}
SEARCH_METHODS = ['genetic', 'random', 'fixed']
FIXED_GENOME = {'layers': [128, 64], 'activation': 'relu', 'dropout': 0.2,
                'optimizer': 'adam', 'learning_rate': 0.001, 'l2': 0.0001}

FULL = {'tables': list(TABLES), 'noise_splits': 3, 'noise_archs': 10, 'noise_repeats': 3,
        'splits': 5, 'pop_size': 6, 'generations': 5, 'top_k': 3, 'mutation_rate': 0.25,
        'epochs': 15, 'final_epochs': 100, 'ensemble': 3}
SMOKE = {**FULL, 'tables': ['vehicle'], 'noise_splits': 1, 'noise_archs': 2, 'noise_repeats': 2,
         'splits': 1, 'epochs': 1, 'final_epochs': 2}


def model_budget(cfg):
    """Distinct models a genetic search trains: the first generation, then all but the elite."""
    return cfg['pop_size'] + (cfg['generations'] - 1) * (cfg['pop_size'] - 1)


def task_list(cfg):
    noise = [('noise', t, s) for t in cfg['tables'] for s in range(1, cfg['noise_splits'] + 1)]
    search = [(m, t, s) for t in cfg['tables'] for s in range(1, cfg['splits'] + 1)
              for m in SEARCH_METHODS + ['trees']]
    return noise + search


# Workers ---------------------------------------------------------------------

def load_split(table, split):
    import pandas as pd
    from core.model_builder import balanced_class_weights
    from utils.preprocessor import preprocess
    df = pd.read_csv(os.path.join(REPO_ROOT, 'data', 'pilot', f'{table}.csv'))
    X_train, X_val, X_test, y_train, y_val, y_test, k, _ = preprocess(df, TABLES[table], random_state=split)
    return X_train, X_val, X_test, y_train, y_val, y_test, k, balanced_class_weights(y_train)


def test_metrics(probs, y_test, num_classes):
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    probs = np.asarray(probs, dtype=float)
    if probs.shape[1] == 1:
        probs = np.hstack([1 - probs, probs])
    probs = np.clip(probs, 1e-7, 1)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    return {'log_loss': float(log_loss(y_test, probs, labels=range(num_classes))),
            'accuracy': float(accuracy_score(y_test, pred)),
            'macro_f1': float(f1_score(y_test, pred, average='macro', zero_division=0))}


def run_noise(table, split, cfg):
    """Part A: train the same architectures several times and score each on validation and test."""
    import core.model_builder as mb
    from core.genetic_algorithm import FitnessCache, random_genome, set_seed
    X_train, X_val, X_test, y_train, y_val, y_test, k, weights = load_split(table, split)

    rng = random.Random(f'noise-{table}')       # the same architectures on every split
    seen, genomes = FitnessCache(), []
    while len(genomes) < cfg['noise_archs']:
        genome = random_genome(rng=rng)
        if genome not in seen:
            seen.set(genome, 0.0, 0)
            genomes.append(genome)

    # compute_fitness discards its model, so read the test score while it is being scored on
    # validation. Test scores are only recorded; nothing is selected with them.
    score, test = mb.log_loss_score, {}

    def score_and_record(model, X, y):
        test.update(test_metrics(model.predict(X_test, batch_size=1024, verbose=0), y_test, k))
        return score(model, X, y)

    rows = []
    mb.log_loss_score = score_and_record
    try:
        for a, genome in enumerate(genomes):
            for r in range(cfg['noise_repeats']):
                set_seed(split * 1000 + r)
                val, params, _ = mb.compute_fitness(genome, X_train, y_train, X_val, y_val, 'classification',
                                                    k, epochs=cfg['epochs'], class_weight=weights)
                rows.append({'arch': a, 'repeat': r, 'val_fitness': val, 'params': params, 'test': dict(test)})
    finally:
        mb.log_loss_score = score
    return {'genomes': genomes, 'rows': rows}


def run_search(method, table, split, cfg):
    """Part B: one method with a fixed number of candidate trainings, then the shared final step."""
    import core.model_builder as mb
    from core.ensemble import build_final_ensemble
    from core.genetic_algorithm import run_ga_search, set_seed
    from core.random_search import run_random_search
    X_train, X_val, X_test, y_train, y_val, y_test, k, weights = load_split(table, split)
    budget, candidates = model_budget(cfg), []

    def fitness(genome, *args, **kwargs):
        # The i-th candidate has the same training seed in every method
        seed = split * 1000 + len(candidates)
        set_seed(seed)
        t0 = time.time()
        val, params, history = mb.compute_fitness(genome, *args, class_weight=weights, **kwargs)
        candidates.append({'genome': genome, 'seed': seed, 'val_fitness': val, 'params': params,
                           'seconds': round(time.time() - t0, 2)})
        return val, params, history

    data = (X_train, y_train, X_val, y_val)
    t0 = time.time()
    if method == 'genetic':
        run_ga_search(*data, k, pop_size=cfg['pop_size'], generations=cfg['generations'], top_k=cfg['top_k'],
                      mutation_rate=cfg['mutation_rate'], epochs=cfg['epochs'], compute_fitness_fn=fitness,
                      rng=random.Random(split))
    elif method == 'random':
        run_random_search(*data, k, target_unique_evaluations=budget, epochs=cfg['epochs'],
                          compute_fitness_fn=fitness, rng=random.Random(split + 1000))
    else:
        for _ in range(budget):
            fitness(FIXED_GENOME, *data, 'classification', k, epochs=cfg['epochs'])
    search_seconds = time.time() - t0
    if len(candidates) != budget:
        raise RuntimeError(f'{method} trained {len(candidates)} models instead of {budget}')

    # Final step: fully train the best candidates again, each from its own seed. Without that,
    # the fixed network's luck on validation would not carry over to its final models.
    top = sorted(candidates, key=lambda c: c['val_fitness'], reverse=True)[:cfg['ensemble']]
    seeds, trained = iter([c['seed'] for c in top]), []

    def build(*args, **kwargs):
        set_seed(next(seeds))
        trained.append(mb.build_final_model(*args, class_weight=weights, **kwargs))
        return trained[-1]

    t0 = time.time()
    final = build_final_ensemble([c['genome'] for c in top], X_train, y_train, k, X_val, y_val,
                                 epochs=cfg['final_epochs'], build_fn=build)

    def on_test(model):
        return test_metrics(model.predict(X_test, batch_size=1024, verbose=0), y_test, k)

    return {'candidates': candidates, 'final_genomes': [c['genome'] for c in top],
            'averaged': len(final['genomes']), 'params': int(final['model'].count_params()),
            'search_seconds': round(search_seconds, 1), 'final_seconds': round(time.time() - t0, 1),
            'val_fitness': mb.log_loss_score(final['model'], X_val, y_val),
            'test': on_test(final['model']), 'test_single': on_test(trained[0][0])}


def run_trees(table, split):
    """Default tree models, for context only."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    X_train, _, X_test, y_train, _, y_test, k, weights = load_split(table, split)
    row_weights = np.array([weights[int(c)] for c in y_train]) if weights else None
    out = {}
    for name, model in (('random_forest', RandomForestClassifier(random_state=split)),
                        ('hist_gradient_boosting', HistGradientBoostingClassifier(random_state=split))):
        model.fit(X_train, y_train, sample_weight=row_weights)
        out[name] = test_metrics(model.predict_proba(X_test), y_test, k)
    return {'test': out}


def run_task(kind, table, split, cfg):
    if kind == 'noise':
        return run_noise(table, split, cfg)
    if kind == 'trees':
        return run_trees(table, split)
    return run_search(kind, table, split, cfg)


# Runner ----------------------------------------------------------------------

def result_path(out, task):
    return os.path.join(out, '{}__{}__{}.json'.format(*task))


def write_json(path, data):
    """Write through a temporary file, so an interruption cannot leave half a result."""
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    os.replace(path + '.tmp', path)


def code_version():
    """Last commit that touched the model code, and whether that code has uncommitted changes."""
    def git(*args):
        return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    changed = bool(git('status', '--porcelain', '--', 'core', 'utils'))
    return git('log', '-1', '--format=%h', '--', 'core', 'utils') + ('+changes' if changed else '')


def prepare(out, cfg):
    """Save the settings, or refuse to continue a run made with different settings or code."""
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'config.json')
    current = {'config': cfg, 'budget': model_budget(cfg), 'code': code_version()}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            if json.load(f) != current:
                raise SystemExit(f'{out} was started with different settings or code. Use another --out folder.')
    else:
        write_json(path, current)
    return current


def run_all(out, cfg, jobs):
    prepare(out, cfg)
    todo = [t for t in task_list(cfg) if not os.path.exists(result_path(out, t))]
    print(f'{len(todo)} of {len(task_list(cfg))} tasks to run, {jobs} at a time', flush=True)

    def launch(task):
        t0 = time.time()
        with open(result_path(out, task)[:-5] + '.log', 'w', encoding='utf-8') as log:
            code = subprocess.run([sys.executable, os.path.abspath(__file__), '--out', out, '--task', *map(str, task)],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        ok = code == 0 and os.path.exists(result_path(out, task))
        print(f"{'done  ' if ok else 'FAILED'} {' '.join(map(str, task))} ({time.time() - t0:.0f}s)", flush=True)
        return ok

    with ThreadPoolExecutor(jobs) as pool:
        failed = list(pool.map(launch, todo)).count(False)
    if failed:
        print(f'{failed} task(s) failed. See the .log files in {out}; run the same command again to retry them.')
    return failed


def run_worker(out, task):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    with open(os.path.join(out, 'config.json'), encoding='utf-8') as f:
        cfg = json.load(f)['config']
    kind, table, split = task[0], task[1], int(task[2])
    t0 = time.time()
    result = run_task(kind, table, split, cfg)
    write_json(result_path(out, task), {'kind': kind, 'table': table, 'split': split,
                                        'seconds': round(time.time() - t0, 1), **result})


# Report ----------------------------------------------------------------------

def noise_summary(rows):
    """Part A numbers for one table and split. Scores are exp(-log-loss), higher is better."""
    from scipy.stats import spearmanr
    archs, repeats = max(r['arch'] for r in rows) + 1, max(r['repeat'] for r in rows) + 1
    val, test = np.zeros((archs, repeats)), np.zeros((archs, repeats))
    for r in rows:
        val[r['arch'], r['repeat']] = r['val_fitness']
        test[r['arch'], r['repeat']] = np.exp(-r['test']['log_loss'])
    within = test.var(axis=1, ddof=1).mean()
    between = max(0.0, test.mean(axis=1).var(ddof=1) - within / repeats)   # without the repeat noise
    mean_test = test.mean(axis=1)
    return {'sd_architectures': float(np.sqrt(between)), 'sd_repeats': float(np.sqrt(within)),
            'val_test_rank_corr': float(np.nanmean([spearmanr(val[:, r], test[:, r]).statistic
                                                    for r in range(repeats)])),
            'loss_from_picking': float(np.mean([mean_test.max() - mean_test[val[:, r].argmax()]
                                                for r in range(repeats)]))}


def paired(a, b):
    """Mean of b - a, its standard error, and whether it is 'clear' (more than 2 standard errors)."""
    diff = np.asarray(b) - np.asarray(a)
    if len(diff) < 2:
        return float(diff.mean()), None, None
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    return float(diff.mean()), se, bool(abs(diff.mean()) > 2 * se)


def report(out):
    with open(os.path.join(out, 'config.json'), encoding='utf-8') as f:
        info = json.load(f)
    cfg, res = info['config'], {}
    for task in task_list(cfg):
        if os.path.exists(result_path(out, task)):
            with open(result_path(out, task), encoding='utf-8') as f:
                res[task] = json.load(f)
    print(f"{len(res)} of {len(task_list(cfg))} tasks finished | code {info['code']} | "
          f"{info['budget']} candidate models per method, {cfg['epochs']} epoch(s) each")

    print('\nPart A: spread of test scores (exp of -log-loss)')
    print(f"{'table':12}{'architectures':>15}{'repeats':>10}{'val-test corr':>15}{'loss from pick':>16}")
    for t in cfg['tables']:
        parts = [noise_summary(r['rows']) for (kind, table, _), r in res.items() if kind == 'noise' and table == t]
        if parts:
            m = {key: np.mean([p[key] for p in parts]) for key in parts[0]}
            print(f"{t:12}{m['sd_architectures']:15.4f}{m['sd_repeats']:10.4f}"
                  f"{m['val_test_rank_corr']:15.2f}{m['loss_from_picking']:16.4f}")

    print('\nPart B: test results, average over finished splits')
    print(f"{'table':12}{'method':24}{'splits':>7}{'log-loss':>10}{'accuracy':>10}{'macro F1':>10}{'minutes':>9}")
    for t in cfg['tables']:
        splits = [s for s in range(1, cfg['splits'] + 1) if all((m, t, s) in res for m in SEARCH_METHODS)]
        if not splits:
            continue
        lines = [(m, [res[m, t, s]['test'] for s in splits],
                  np.mean([res[m, t, s]['search_seconds'] + res[m, t, s]['final_seconds'] for s in splits]) / 60)
                 for m in SEARCH_METHODS]
        if all(('trees', t, s) in res for s in splits):
            lines += [(m, [res['trees', t, s]['test'][m] for s in splits], None)
                      for m in ('random_forest', 'hist_gradient_boosting')]
        for name, tests, minutes in lines:
            print(f"{t:12}{name:24}{len(splits):7}" + ''.join(
                f'{np.mean([x[key] for x in tests]):10.4f}' for key in ('log_loss', 'accuracy', 'macro_f1'))
                + (f'{minutes:9.1f}' if minutes is not None else ''))
        loss = {m: [res[m, t, s]['test']['log_loss'] for s in splits] for m in SEARCH_METHODS}
        for a, b in (('random', 'genetic'), ('fixed', 'genetic'), ('fixed', 'random')):
            mean, se, clear = paired(loss[a], loss[b])
            verdict = 'needs 2+ splits' if se is None else f"SE {se:.4f}, {'CLEAR' if clear else 'not clear'}"
            print(f"{'':12}{b} minus {a}: log-loss {mean:+.4f} ({verdict}; negative favours {b})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--smoke', action='store_true', help='One table, one epoch: checks that everything works.')
    parser.add_argument('--out', help='Results folder (default: experiments/pilot or experiments/pilot_smoke).')
    parser.add_argument('--jobs', type=int, default=2, help='Tasks to run at the same time.')
    parser.add_argument('--report', action='store_true', help='Only summarise finished tasks.')
    parser.add_argument('--task', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = os.path.abspath(args.out or os.path.join(REPO_ROOT, 'experiments', 'pilot_smoke' if args.smoke else 'pilot'))
    if args.task:
        run_worker(out, tuple(args.task))
        return 0
    failed = 0 if args.report else run_all(out, SMOKE if args.smoke else FULL, args.jobs)
    report(out)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
