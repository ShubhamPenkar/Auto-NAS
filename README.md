# 🧬 Auto Neural Network Designer
## Neural Architecture Search via Genetic Algorithms

A mini AutoML system that automatically discovers the best neural network
architecture for your dataset using evolutionary computation.

---

## 📁 Folder Structure

```
auto_nas/
│
├── app.py                    ← Main Streamlit application (entry point)
│
├── core/
│   ├── __init__.py
│   ├── comparator.py         ← Classical ML baselines & evaluation
│   ├── genetic_algorithm.py  ← GA logic: init, selection, crossover, mutation
│   └── model_builder.py      ← Keras model builder + fitness function
│
├── utils/
│   ├── __init__.py
│   ├── nn_visualizer.py      ← Neural network structure visualization helpers
│   ├── plotter.py            ← Matplotlib charts for fitness & architecture
│   └── preprocessor.py       ← Data cleaning, encoding, scaling, splitting
│
├── tests/
│   └── test_correctness.py   ← Verification suite (data leakage, splits, fitness)
│
├── sample_dataset.csv        ← Demo dataset (employee promotion prediction)
├── requirements.txt          ← Python dependencies
└── README.md                 ← Project documentation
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

### 4. Launch the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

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
