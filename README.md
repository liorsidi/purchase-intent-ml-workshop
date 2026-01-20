# Customer Purchase Intent - End-to-End ML Workshop

A hands-on workshop repository for Data Scientists demonstrating real-world ML practices using an e-commerce dataset. The workshop progressively builds from naive solutions to production-ready code.

## Workshop Structure

| Version | Focus | Description |
|---------|-------|-------------|
| **v0/** | Naive Approach | Initial notebook with common issues for students to identify and discuss |
| **v1/** | Complete Solution | Full working solution covering EDA, feature engineering, and modeling |
| **v2/** | Reusable Code | Refactored code with proper modules, functions, and separation of concerns |
| **v3/** | Advanced Models | Ensemble methods including Rotation Forest, Stacked Models, and custom classifiers |
| **experiments/** | Experiment Framework | Configurable experiment configs and runner scripts |
| **app.py** | Streamlit App | Interactive dashboard for model performance and error analysis |

### 📖 V0 Issues Analysis & V1 Improvements

**[V0_ISSUES_AND_IMPROVEMENTS.md](V0_ISSUES_AND_IMPROVEMENTS.md)** - Comprehensive documentation of:
- Critical, Major, and Important issues found in V0 with code examples
- Exploratory Data Analysis (EDA) process that revealed the issues
- How V1 systematically addresses each problem

This document is essential reading for understanding the progression from naive implementation (v0) to production-ready solution (v1).

## Slides

Workshop presentation slides are available at: [slides/End 2 End ML - 2024-5.pdf](slides/End%202%20End%20ML%20-%202024-5.pdf)

## Dataset Setup

This project uses the [eCommerce Events History in Electronics Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store) dataset from Kaggle.

### Download and Placement

1. Download the dataset from Kaggle
2. Place the `events.csv` file in the `artifacts/data/` directory:

```
artifacts/
└── data/
    └── events.csv   <-- place the file here
```

The preprocessed file `events_prep1.csv` will be generated automatically on first run.

## Environment Setup

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd customer_purchase_intent
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv

# On macOS/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. (Optional) Install dev dependencies for running tests:

```bash
pip install -r requirements-dev.txt
```

## How to Run

### Notebooks (v0, v1)

Open and run the Jupyter notebooks in order:

```bash
jupyter notebook v0/customer_purchase_intent_v0.ipynb
jupyter notebook v1/customer_purchase_intent_v1.ipynb
```

### Running Experiments

The `experiments/` folder contains a configurable framework for running ML experiments.

#### Run a single experiment:

```bash
# Run default experiment
python experiments/run_experiment.py default

# Run baseline (quick) experiment
python experiments/run_experiment.py baseline

# Run feature comparison experiment
python experiments/run_experiment.py feature_comparison

# Force rerun an existing experiment
python experiments/run_experiment.py default --force

# List available configurations
python experiments/run_experiment.py --list
```

#### Run all experiments:

```bash
# Run all experiments (skip existing results)
./experiments/run_all.sh

# Force rerun all experiments
./experiments/run_all.sh --force
```

#### Create custom experiment configs:

Create a new file in `experiments/configs/` (e.g., `my_experiment.py`):

```python
from sklearn.ensemble import RandomForestClassifier
from v2.features import FeatureExtractorV1

EXPERIMENT_NAME = "my_experiment"

MODEL_PACKS = {
    "RandomForest": {
        "class": RandomForestClassifier,
        "args": {"n_estimators": [100, 200]}
    }
}

FEATURE_EXTRACTORS_PACK = {
    "V1": {"class": FeatureExtractorV1, "args": {"session_size": 3}}
}

EVAL_PARAMS = {
    "days_train": 30,
    "days_val": 7,
    "days_test": 7,
    "days_slide": 14,
    "limit_folds": 2
}
```

Results are saved to `experiments/results/`.

### Streamlit App

Launch the interactive dashboard:

```bash
streamlit run app.py
```

**Note:** Run at least one experiment first to generate results for the app.

The app provides:
- **Home**: Welcome page
- **Performance Analysis**: Model comparison across batches with F1 score visualization
- **Error Analysis**: False positive/negative inspection for debugging models
- **Experiment Selector**: Switch between different experiment results

### Programmatic Evaluation (v2)

```python
from v2.evaluate import evaluate, get_data

# Load data
events_df = get_data("artifacts/data", "events")

# Define your models and feature extractors
from sklearn.ensemble import RandomForestClassifier
from v2.features import FeatureExtractorV1

model_packs = {
    "RandomForest": {"class": RandomForestClassifier, "args": {"n_estimators": [100]}}
}
feature_extractors = {
    "V1": {"class": FeatureExtractorV1, "args": {"session_size": 3}}
}

# Run evaluation
results, batch_datasets, batch_models = evaluate(
    events_df,
    model_packs,
    feature_extractors,
    days_train=30,
    days_val=7,
    days_test=7,
    days_slide=14
)
```

### Running Tests

```bash
pytest -q
```

## Project Structure

```
customer_purchase_intent/
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Production dependencies
├── requirements-dev.txt    # Development/test dependencies
├── artifacts/
│   └── data/               # Dataset files (events.csv)
├── experiments/
│   ├── configs/            # Experiment configuration files
│   │   ├── default.py      # Full experiment with all models
│   │   ├── baseline.py     # Quick baseline experiment
│   │   └── feature_comparison.py
│   ├── results/            # Experiment results and saved models
│   ├── run_experiment.py   # Python script to run single experiment
│   └── run_all.sh          # Bash script to run all experiments
├── slides/                 # Workshop presentation
├── tests/                  # Unit tests
├── v0/                     # Naive approach notebook
├── v1/                     # Complete solution notebook
├── v2/                     # Reusable modules
│   ├── features.py         # Feature extraction classes
│   └── evaluate.py         # Evaluation pipeline
└── v3/                     # Advanced ensemble models
    └── ensemble_models.py  # RotationForest, StackedModel, etc.
```

## Troubleshooting

### Missing `events.csv`

If you see a `FileNotFoundError`, ensure you have downloaded the dataset and placed it at `artifacts/data/events.csv`.

### Slow GridSearchCV

The evaluation runs GridSearchCV across multiple models and time windows. For faster iteration during development:
- Reduce `days_train` or increase `days_slide`
- Use `limit_folds` parameter in `evaluate()` to limit cross-validation folds

### scikit-learn Compatibility

This project was developed with scikit-learn 1.0.x. Some internal APIs used in `v3/ensemble_models.py` may change in newer versions. If you encounter issues, try:

```bash
pip install scikit-learn>=1.0.1,<1.3
```

### Memory Issues

The full dataset is large. If you run into memory constraints:
- Use a subset of the data for development
- Increase available RAM or use a machine with more memory

## License

Copyright © 2026 Lior Sidi

This work is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](http://creativecommons.org/licenses/by-nc/4.0/).

**You are free to:**
- Use this material for educational purposes
- Share and redistribute the material
- Adapt and build upon the material

**Under the following terms:**
- **Attribution** — You must give appropriate credit to the original author
- **NonCommercial** — Commercial use requires explicit written permission from the copyright holder

For commercial use or licensing inquiries, please contact Lior Sidi.
