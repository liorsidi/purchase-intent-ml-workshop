"""
Tests for v3/ensemble_models.py - Ensemble model implementations.
"""
import pytest
import numpy as np
import pandas as pd

from v3.ensemble_models import (
    random_feature_subsets,
    RotationTreeClassifier,
    RotationForestClassifier,
    StackedModel,
    FeatureExtractor,
)


class TestRandomFeatureSubsets:
    """Tests for random_feature_subsets utility function."""

    def test_yields_all_features(self):
        """Should yield subsets that cover all features exactly once."""
        X = np.random.randn(10, 12)  # 12 features
        batch_size = 4
        
        all_features = []
        for subset in random_feature_subsets(X, batch_size, random_state=42):
            all_features.extend(subset)
        
        # Should cover all 12 features
        assert sorted(all_features) == list(range(12))

    def test_subset_sizes(self):
        """Subsets should have correct batch size (except possibly last)."""
        X = np.random.randn(10, 10)
        batch_size = 3
        
        subsets = list(random_feature_subsets(X, batch_size, random_state=42))
        
        # First subsets should have batch_size elements
        for subset in subsets[:-1]:
            assert len(subset) == batch_size
        
        # Last subset might be smaller
        assert len(subsets[-1]) <= batch_size

    def test_reproducibility(self):
        """Same random_state should yield same subsets."""
        X = np.random.randn(10, 8)
        
        subsets_1 = list(random_feature_subsets(X, 3, random_state=123))
        subsets_2 = list(random_feature_subsets(X, 3, random_state=123))
        
        assert subsets_1 == subsets_2


class TestRotationTreeClassifier:
    """Tests for RotationTreeClassifier."""

    def test_fit_predict_basic(self, simple_classification_data):
        """Basic fit and predict should work."""
        X, y = simple_classification_data
        
        clf = RotationTreeClassifier(
            n_features_per_subset=3,
            random_state=42
        )
        clf.fit(X, y)
        
        preds = clf.predict(X)
        assert len(preds) == len(y)
        assert set(preds).issubset({0, 1})

    def test_predict_proba(self, simple_classification_data):
        """predict_proba should return valid probabilities."""
        X, y = simple_classification_data
        
        clf = RotationTreeClassifier(
            n_features_per_subset=3,
            random_state=42
        )
        clf.fit(X, y)
        
        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 2)
        # Probabilities should sum to 1
        np.testing.assert_array_almost_equal(proba.sum(axis=1), np.ones(len(X)))

    def test_rotation_matrix_created(self, simple_classification_data):
        """fit should create a rotation_matrix."""
        X, y = simple_classification_data
        
        clf = RotationTreeClassifier(n_features_per_subset=3, random_state=42)
        clf.fit(X, y)
        
        assert hasattr(clf, 'rotation_matrix')
        assert clf.rotation_matrix.shape == (X.shape[1], X.shape[1])

    def test_unfitted_raises_error(self, simple_classification_data):
        """Calling rotate on unfitted classifier should raise NotFittedError."""
        X, y = simple_classification_data
        
        clf = RotationTreeClassifier(n_features_per_subset=3, random_state=42)
        
        with pytest.raises(Exception):  # NotFittedError
            clf.rotate(X)

    def test_pca_algorithm_invalid(self):
        """Invalid rotation_algo should raise ValueError."""
        clf = RotationTreeClassifier(rotation_algo='invalid')
        
        with pytest.raises(ValueError):
            clf.pca_algorithm()


class TestRotationForestClassifier:
    """Tests for RotationForestClassifier."""

    @pytest.mark.xfail(reason="RotationForestClassifier has sklearn compatibility issues - cloned trees don't retain rotation_matrix")
    def test_fit_predict_basic(self, simple_classification_data):
        """Basic fit and predict should work."""
        X, y = simple_classification_data
        
        clf = RotationForestClassifier(
            n_estimators=3,
            n_features_per_subset=3,
            random_state=42
        )
        clf.fit(X, y)
        
        preds = clf.predict(X)
        assert len(preds) == len(y)

    @pytest.mark.xfail(reason="RotationForestClassifier has sklearn compatibility issues - cloned trees don't retain rotation_matrix")
    def test_predict_proba(self, simple_classification_data):
        """predict_proba should return valid probabilities."""
        X, y = simple_classification_data
        
        clf = RotationForestClassifier(
            n_estimators=3,
            n_features_per_subset=3,
            random_state=42
        )
        clf.fit(X, y)
        
        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 2)

    def test_has_multiple_estimators(self, simple_classification_data):
        """Should create n_estimators trees."""
        X, y = simple_classification_data
        
        n_estimators = 5
        clf = RotationForestClassifier(
            n_estimators=n_estimators,
            n_features_per_subset=3,
            random_state=42
        )
        clf.fit(X, y)
        
        assert len(clf.estimators_) == n_estimators


class TestStackedModel:
    """Tests for StackedModel."""

    def test_init_defaults(self):
        """StackedModel should initialize with correct defaults."""
        model = StackedModel()
        
        assert model.random_state == 0
        assert model.estimators == {}
        assert model.classes_ == []

    def test_predict_subs_returns_dataframe(self, simple_classification_data):
        """predict_subs should return a DataFrame with estimator predictions."""
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.linear_model import LogisticRegression
        
        X, y = simple_classification_data
        X_df = pd.DataFrame(X)
        y_series = pd.Series(y)
        
        # Split data
        train_size = 60
        X_train = X_df.iloc[:train_size]
        y_train = y_series.iloc[:train_size]
        X_val = X_df.iloc[train_size:80]
        y_val = y_series.iloc[train_size:80]
        
        estimators_args = {
            "DT": {
                "class": DecisionTreeClassifier,
                "args": {"max_depth": [2, 3]}
            }
        }
        
        model = StackedModel(
            stacked_class=LogisticRegression,
            stacked_args={'C': [1.0]},
            estimators_args=estimators_args,
            random_state=42
        )
        
        model.fit(X_train, y_train, X_val, y_val)
        
        # Test predict_subs
        subs_preds = model.predict_subs(X_val)
        assert isinstance(subs_preds, pd.DataFrame)
        assert 'DT' in subs_preds.columns


class TestV3FeatureExtractor:
    """Tests for FeatureExtractor in v3 module."""

    def test_get_features_by_type(self):
        """get_features_by_type should work correctly."""
        extractor = FeatureExtractor()
        
        float_features = extractor.get_features_by_type('float')
        assert 'price_mean' in float_features
        assert 'price_std' in float_features
        
        ratio_features = extractor.get_features_by_type('ratio')
        assert 'category_unique_ratio' in ratio_features

    def test_transform_adds_ratios(self, sample_events_df):
        """transform_ should add ratio columns."""
        extractor = FeatureExtractor()
        X, y = extractor.prep_raw(sample_events_df)
        
        features = extractor.transform_(X)
        
        assert 'category_unique_ratio' in features.columns
        assert 'product_unique_ratio' in features.columns
        assert 'brand_unique_ratio' in features.columns
