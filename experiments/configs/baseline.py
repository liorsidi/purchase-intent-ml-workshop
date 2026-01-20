"""
Baseline experiment configuration.
Uses simple models for quick iteration and testing.
"""
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.features import FeatureExtractorV1

# Experiment name (used for results file naming)
EXPERIMENT_NAME = "baseline"

# Model configurations - simpler set for quick runs
MODEL_PACKS = {
    "BernoulliNB": {
        "class": BernoulliNB,
        "args": {'fit_prior': [True], 'alpha': [1.0]}
    },
    "DecisionTreeClassifier": {
        "class": DecisionTreeClassifier,
        "args": {"criterion": ["gini"], "min_samples_leaf": [10]}
    }
}

# Feature extractor configurations - only V1 for baseline
FEATURE_EXTRACTORS_PACK = {
    "V1": {"class": FeatureExtractorV1, "args": {"session_size": 3}}
}

# Evaluation parameters - faster with limited folds
EVAL_PARAMS = {
    "days_train": 30,
    "days_val": 7,
    "days_test": 7,
    "days_slide": 14,
    "limit_folds": 2  # Limit to 2 folds for quick testing
}
