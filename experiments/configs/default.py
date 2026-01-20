"""
Default experiment configuration.
Uses all available models and feature extractors.
"""
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.features import FeatureExtractorV1, FeatureExtractorV2

# Experiment name (used for results file naming)
EXPERIMENT_NAME = "default"

# Model configurations for GridSearchCV
MODEL_PACKS = {
    "BernoulliNB": {
        "class": BernoulliNB,
        "args": {'fit_prior': [True, False], 'alpha': [0.1, 0.5, 1.0]}
    },
    "LogisticRegression": {
        "class": LogisticRegression,
        "args": {'penalty': ['l2'], 'C': [0.1, 1.0, 10.0]}
    },
    "DecisionTreeClassifier": {
        "class": DecisionTreeClassifier,
        "args": {"criterion": ["entropy", "gini"], "min_samples_leaf": [5, 15, 20]}
    },
    "RandomForestClassifier": {
        "class": RandomForestClassifier,
        "args": {"criterion": ["entropy", "gini"], "n_estimators": [50, 100], "max_depth": [None, 10]}
    }
}

# Feature extractor configurations
FEATURE_EXTRACTORS_PACK = {
    "V1": {"class": FeatureExtractorV1, "args": {"session_size": 3}},
    "V2": {"class": FeatureExtractorV2, "args": {"session_size": 3}}
}

# Evaluation parameters
EVAL_PARAMS = {
    "days_train": 30,
    "days_val": 7,
    "days_test": 7,
    "days_slide": 14,
    "limit_folds": 0  # 0 means no limit
}
