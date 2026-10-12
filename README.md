# 🧬 Auto Neural Network Designer
## Neural Architecture Search via Genetic Algorithms

A mini AutoML system that automatically discovers the best neural network
architecture for your dataset using evolutionary computation.

---

## 📁 Folder Structure

```
auto_nas/
│
├── app.py                         ← Main Streamlit application (web UI)
│
├── core/
│   ├── __init__.py
│   ├── benchmark_runner.py        ← Fair benchmark runner (GA vs Random Search vs MLPs)
│   ├── comparator.py              ← Classical ML baselines & evaluation
│   ├── experiment_runner.py       ← Headless CLI experiment runner
│   ├── fixed_baselines.py         ← Conventional predefined MLP baselines (Small, Med, Large)
│   ├── genetic_algorithm.py       ← GA logic: search loop, selection, crossover, mutation, caching
│   ├── model_builder.py           ← Keras model builder + fitness function
│   └── random_search.py           ← Random architecture search baseline (matched budget)
│
├── utils/
│   ├── __init__.py
│   ├── nn_visualizer.py           ← Neural network structure visualization helpers
│   ├── plotter.py                 ← Matplotlib charts for fitness & architecture
│   └── preprocessor.py            ← Data cleaning, encoding, scaling, splitting
│
├── tests/
│   ├── test_benchmark_runner.py   ← Fair benchmarking, budget matching, and test isolation
│   ├── test_correctness.py        ← Leakage, split safety, and fitness consistency
│   ├── test_experiment_runner.py  ← Headless runner CLI, artifacts, and integration
│   └── test_ga_stability.py       ← Reproducibility, hashing, caching, and diversity
│
├── sample_dataset.csv             ← Demo dataset (employee promotion prediction)
├── requirements.txt               ← Python dependencies
└── README.md                      ← Project documentation
```

---

## 🚀 How to Run

### 1. Create and activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the test suite
```bash
python -m pytest -v
```

### 4. Execute a Headless Experiment (Terminal)
Run full Auto-NAS experiments without starting a browser or UI server:
```bash
python -m core.experiment_runner --data sample_dataset.csv --target promoted --seed 42 --population-size 10 --generations 5 --epochs 20 --output-dir experiments
```

### 5. Execute Fair Benchmarking (Terminal)
Run a controlled, fair benchmark comparing Genetic NAS, Random Search, and Fixed MLPs:
```bash
python -m core.benchmark_runner --data sample_dataset.csv --target promoted --seed 42 --population-size 10 --generations 5 --epochs 20 --output-dir benchmarks
```

### 6. Launch the Streamlit Web Application (Interactive UI)
```bash
streamlit run app.py
```
The app will open at `http://localhost:8501`.

---

## 💻 Headless Experiment Runner

The headless experiment runner (`core.experiment_runner`) executes the complete Auto-NAS pipeline directly from your shell. It performs data loading, leakage-free preprocessing, genetic architecture search with fitness caching and diversity tracking, final model training, test set evaluation, and classical ML benchmarking without requiring Streamlit.

### CLI Arguments & Options

| Option | Short | Description | Default |
|---|---|---|---|
| `--data` | `-d` | Path to dataset CSV file (**required**) | *None* |
| `--target` | `-t` | Name of classification target column (**required**) | *None* |
| `--seed` | `-s` | Random seed for Python, NumPy, and TensorFlow | `42` |
| `--population-size` | `-p` | Number of candidate architectures per generation | `10` |
| `--generations` | `-g` | Number of GA evolutionary generations | `5` |
| `--top-k` | `-k` | Number of tournament selection survivors | `4` |
| `--mutation-rate` | `-m` | Mutation probability per offspring | `0.25` |
| `--epochs` | `-e` | Training epochs per candidate model during search | `20` |
| `--final-epochs` | | Training epochs for the selected NAS model | `100` |
| `--use-smote` | | Apply SMOTE oversampling (fit on train only) | `False` |
| `--output-dir` | `-o` | Base directory for experiment outputs | `experiments` |
| `--skip-baselines`| | Skip training classical ML baselines | `False` |
| `--run-id` | | Custom prefix for unique run folder | *Auto timestamp* |

### Reproducible Run Directory & Artifacts

Each experiment run creates its own unique, collision-proof directory under `--output-dir` (e.g. `experiments/run_20261012_222529_seed42/`). Existing runs are never overwritten.

Each run folder contains:
1. `config.json` — Fully resolved run parameters, dataset path, target column, random seed, and timestamps.
2. `results.json` — Machine-readable summary: run status (`COMPLETED` or `FAILED`), dataset dimensions, best architecture genome, test set accuracy, F1 score, ROC-AUC, parameter count, fitness cache statistics (`hits`, `misses`, `hit_rate`), and baseline model rankings.
3. `generation_metrics.csv` — Epoch-by-epoch GA trajectory with columns: `generation`, `best_fitness`, `avg_fitness`, `unique_genomes`, `diversity_ratio`, `cache_hits`, `total_cache_hits`.
4. `run.log` — Timestamped execution log detailing preprocessing, generation milestones, training curves, early stopping events, and error diagnostics.
5. `best_model.keras` — Trained Keras weights and architecture for the winning model (strictly saved inside the run directory; does not touch root files).

### Interpreting Experiment Results

- **Run Status**: Check `"status"` in `results.json`. On errors, `"status": "FAILED"` details the exception type and message.
- **Search Dynamics**: Inspect `generation_metrics.csv` to evaluate fitness convergence and population diversity across generations.
- **Fair Test Evaluation**: The held-out test set is never seen during GA search; test accuracy and F1 in `results.json` represent unbiased generalization performance.
- **Loading Saved Model**:
  ```python
  from tensorflow import keras
  model = keras.models.load_model("experiments/<run_id>/best_model.keras")
  ```

---

## ⚖️ Fair Benchmarking Framework (Phase 4)

The Fair Benchmarking Framework (`core.benchmark_runner`) provides a controlled, empirical comparison across multiple architecture design strategies on identical data:
1. **Genetic NAS** — Evolutionary architecture search with tournament selection, layer-by-layer crossover, hyperparameter mutation, and in-memory fitness caching.
2. **Random Architecture Search** — Uniform random architecture sampling from the exact same search space without evolutionary operators, matched directly to Genetic NAS's unique-candidate evaluation budget ($N_{\text{unique}}$).
3. **Predefined Fixed MLP Baselines** — Conventional architectures spanning depth and width, fixed a priori without test-set tuning:
   - **Small (1 Layer)**: `Dense(64, relu) → BN → Dropout(0.1)`, Adam optimizer
   - **Medium (2 Layers)**: `Dense(128) → Dense(64)`, ReLU, 0.2 dropout, Adam optimizer
   - **Large (3 Layers)**: `Dense(256) → Dense(128) → Dense(64)`, ReLU, 0.2 dropout, Adam optimizer
4. **Classical ML Baselines** *(Optional)* — Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, SVM, KNN, Naive Bayes.

### Fairness Guarantees & Protocol

To eliminate experimental bias and methodological leaks:
- **Shared Preprocessing & Split**: Data is split (70% train / 15% validation / 15% test) once per seed. Preprocessing transformations (imputation, encoding, outlier clipping, scaling) are fit strictly on the training partition and applied identically across all methods.
- **Equal Unique Evaluation Budget**: Random Architecture Search evaluates the exact number of unique candidate architectures discovered by Genetic NAS. Cached duplicates are tracked transparently.
- **Strict Test-Set Isolation**: The test split is held out and completely insulated from search decisions, candidate evaluation, and early stopping. Test evaluation occurs only once after all models are finalized.
- **Identical Training Protocol**: Winning NAS and Random Search architectures, as well as the fixed MLPs, are trained using the exact same `build_final_model` pipeline with validation-monitored early stopping (`patience=10`) and learning rate reduction (`ReduceLROnPlateau`).
- **Predefined Baseline Integrity**: Fixed MLPs are evaluated as reference points without search cost (reported as 1 candidate evaluation, 0 search time).
- **Compute Limitation Disclosure**: Candidate-count equality does not imply identical wall-clock time or FLOPs. Wider/deeper networks naturally take longer to train. The framework records and reports wall-clock search time, final training time, inference time, and parameter counts transparently.

### Benchmark CLI Usage

```bash
python -m core.benchmark_runner --data sample_dataset.csv --target promoted [OPTIONS]
```

#### CLI Arguments & Options

| Option | Short | Description | Default |
|---|---|---|---|
| `--data` | `-d` | Path to dataset CSV file (**required**) | *None* |
| `--target` | `-t` | Name of classification target column (**required**) | *None* |
| `--seed` | `-s` | Random seed for shared split and reproducibility | `42` |
| `--population-size` | `-p` | Population size per generation for Genetic NAS | `10` |
| `--generations` | `-g` | Number of evolutionary generations for Genetic NAS | `5` |
| `--top-k` | `-k` | Survivor parents selected in tournament selection | `4` |
| `--mutation-rate` | `-m` | Mutation probability per offspring | `0.25` |
| `--epochs` | `-e` | Training epochs per candidate during search | `20` |
| `--final-epochs` | | Maximum training epochs for final model evaluation | `100` |
| `--use-smote` | | Apply SMOTE oversampling (fit strictly on train) | `False` |
| `--output-dir` | `-o` | Base directory for benchmark outputs | `benchmarks` |
| `--skip-mlp` | | Skip predefined fixed MLP baselines | `False` |
| `--skip-classical` | | Skip scikit-learn classical ML baselines | `False` |
| `--run-id` | | Custom run ID prefix (collision-protected) | *Auto timestamp* |

### Benchmark Outputs & Artifacts

Each benchmark run creates a unique, non-colliding directory under `--output-dir` (e.g. `benchmarks/benchmark_20261012_230000_seed42/`):
- `benchmark_summary.json` — Consolidated machine-readable report containing overall status (`COMPLETED`, `PARTIAL`, `FAILED`), execution metadata, fairness protocol disclosure, dataset split details, and per-method metrics (validation fitness, test accuracy, F1, ROC-AUC, parameters, search time, train time, prediction time, candidate counts, and cache hits).
- `benchmark_summary.csv` — Tabular summary comparing all methods side-by-side with columns:
  `method`, `category`, `name`, `status`, `val_fitness`, `test_accuracy`, `test_f1`, `test_roc_auc`, `num_parameters`, `unique_evaluations`, `total_evaluations`, `cache_hits`, `search_time_seconds`, `train_time_seconds`, `inference_time_seconds`, `total_time_seconds`, `architecture_summary`.
- `benchmark.log` — Timestamped execution log covering preprocessing, GA generations, random search sampling, baseline training, and evaluation results.
- Model Artifacts (saved locally inside the run folder, preserving the root `best_model.keras`):
  - `ga_best_model.keras`
  - `random_search_best_model.keras`
  - `mlp_small_model.keras`, `mlp_medium_model.keras`, `mlp_large_model.keras`

---

## 🧠 How It Works

```
Upload CSV → Preprocess (Zero Leakage) → Initialize Population → [Evaluate Checkpoint → Tournament Selection → Crossover → Mutate] × N generations → Final Model vs Baselines
```

1. **Upload** your CSV and select the target column.
2. **Preprocessing** validates class distributions, performs train/val/test split prior to fitting, imputes missing values, encodes categories, clips outliers, and scales features on training data only.
3. **Genetic Algorithm** evolves neural network architectures:
   - Each genome is a configuration dictionary: `layers` (neuron counts), `activation` ('relu', 'tanh', 'elu', 'selu'), `dropout` (0.0 to 0.3), and `optimizer` ('adam', 'rmsprop', 'adamw').
   - Fitness = validation accuracy evaluated on the restored early-stopping checkpoint (`monitor='val_loss'`, `restore_best_weights=True`).
   - Elitism preserves the best individual; tournament selection picks diverse parents.
   - Offspring generated via layer-by-layer crossover and structured mutation.
4. **Final Model & Benchmarking**:
   - Best architecture trained with early stopping and learning rate scheduling on training data.
   - Evaluated alongside 8+ classical ML baselines (Random Forest, Gradient Boosting, SVM, etc.) on the held-out test set.

---

## 🎛️ GA Parameters Explained

| Parameter       | What it does                                      |
|-----------------|---------------------------------------------------|
| Random Seed     | Controls pseudo-random generation for reproducibility |
| Population Size | Number of architectures per generation            |
| Generations     | How many evolution cycles to run                  |
| Top-K           | How many best models survive each generation      |
| Mutation Rate   | Probability of random architecture change         |
| Epochs/Model    | Training epochs per candidate during search       |

---

## 📊 Sample Dataset

`sample_dataset.csv` contains employee data with features:
- age, salary, experience, department, performance_score
- Target: `promoted` (0 or 1) — binary classification

---

## 🎓 Academic Relevance

This project implements:
- **Neural Architecture Search (NAS)** — Active research area in AutoML
- **Evolutionary Computation / Soft Computing** — Genetic Algorithms
- **AutoML** — End-to-end automated machine learning pipeline
- **Keras & TensorFlow** — Dynamic neural network construction and training

Suitable for: Final Year Project, Soft Computing course, AI/ML portfolio

---

## 📦 Dependencies

- `streamlit` — Web UI
- `tensorflow` — Neural network training
- `scikit-learn` — Preprocessing, splitting & baselines
- `pandas` / `numpy` — Data handling
- `matplotlib` — Visualization
- `pytest` — Test suite execution
