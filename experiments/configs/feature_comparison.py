"""
Feature comparison experiment.
Compares V1 vs V2 feature extractors with a single model.
"""
from sklearn.ensemble import RandomForestClassifier

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from v2.features import FeatureExtractorV1, FeatureExtractorV2

# Experiment name (used for results file naming)
EXPERIMENT_NAME = "feature_comparison"

# Model configurations - single model for fair comparison
MODEL_PACKS = {
    "RandomForestClassifier": {
        "class": RandomForestClassifier,
        "args": {"criterion": ["gini"], "n_estimators": [100], "max_depth": [10]}
    }
}

# Feature extractor configurations - both V1 and V2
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
    "limit_folds": 0
}
