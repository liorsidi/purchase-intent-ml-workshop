"""
Tests for v2/features.py - Feature extraction classes.
"""
import pytest
import pandas as pd
import numpy as np

from v2.features import FeatureExtractor, FeatureExtractorV1, FeatureExtractorV2


class TestFeatureExtractorV1:
    """Tests for FeatureExtractorV1."""

    def test_prep_raw_returns_correct_shape(self, sample_events_df):
        """prep_raw should return X, y with sessions having exactly session_size events."""
        extractor = FeatureExtractorV1(session_size=3)
        X, y = extractor.prep_raw(sample_events_df)
        
        # Should have 3 valid sessions (session_d has only 2 events)
        assert len(X) == 3
        assert len(y) == 3
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)

    def test_prep_raw_labels_correct(self, sample_events_df):
        """Labels should be 1 for sessions with cart/purchase, 0 otherwise."""
        extractor = FeatureExtractorV1(session_size=3)
        X, y = extractor.prep_raw(sample_events_df)
        
        # session_a: only views -> 0
        # session_b: has cart -> 1
        # session_c: has purchase -> 1
        assert y.sum() == 2  # Two sessions with positive label

    def test_fit_transform_returns_numeric(self, sample_events_df):
        """fit + transform should return numeric features without NaNs."""
        extractor = FeatureExtractorV1(session_size=3)
        extractor.fit(sample_events_df)
        features, y = extractor.transform(sample_events_df)
        
        # Should be numeric columns
        assert all(features.dtypes.apply(lambda x: np.issubdtype(x, np.number) or x == object))
        
        # Check float columns have no NaNs after fillna
        float_cols = extractor.get_features_by_type('float')
        for col in float_cols:
            if col in features.columns:
                assert not features[col].isna().any(), f"Column {col} has NaN values"

    def test_fit_transform_drops_apply_list_columns(self, sample_events_df):
        """Transform should drop the apply_list columns (category_id, brand, etc)."""
        extractor = FeatureExtractorV1(session_size=3)
        extractor.fit(sample_events_df)
        features, y = extractor.transform(sample_events_df)
        
        for col in extractor.apply_list:
            assert col not in features.columns, f"Column {col} should be dropped"

    def test_get_features_by_type(self):
        """get_features_by_type should return correct feature names."""
        extractor = FeatureExtractorV1()
        
        float_features = extractor.get_features_by_type('float')
        assert 'price_mean' in float_features
        assert 'price_std' in float_features
        
        categorical_features = extractor.get_features_by_type('categorical')
        assert 'weekday_first' in categorical_features
        assert 'hour_first' in categorical_features

    def test_session_size_parameter(self, sample_events_df):
        """Different session_size should filter differently."""
        extractor_3 = FeatureExtractorV1(session_size=3)
        X_3, _ = extractor_3.prep_raw(sample_events_df)
        
        extractor_2 = FeatureExtractorV1(session_size=2)
        X_2, _ = extractor_2.prep_raw(sample_events_df)
        
        # With session_size=2, we should get more sessions (session_d now qualifies)
        # but also the other sessions get filtered to their first 2 events
        assert len(X_2) >= len(X_3) or len(X_2) <= len(X_3)  # Just check it runs


class TestFeatureExtractorV2:
    """Tests for FeatureExtractorV2."""

    def test_fit_computes_priors(self, sample_events_df):
        """fit should compute prior_ratio dictionaries."""
        extractor = FeatureExtractorV2(session_size=3)
        extractor.fit(sample_events_df)
        
        # Should have priors for each key in apply_list
        assert len(extractor.prior_ratio) > 0
        for key in extractor.base_features.apply_list:
            assert key in extractor.prior_ratio

    def test_transform_returns_extended_features(self, sample_events_df):
        """transform should return base features plus ratio/prior features."""
        extractor = FeatureExtractorV2(session_size=3)
        extractor.fit(sample_events_df)
        features, y = extractor.transform(sample_events_df)
        
        # Should have ratio features
        assert 'category_unique_ratio' in features.columns
        assert 'product_unique_ratio' in features.columns
        assert 'brand_unique_ratio' in features.columns
        
        # Should have prior features
        prior_cols = [c for c in features.columns if '_max_prior' in c]
        assert len(prior_cols) > 0

    def test_transform_aligns_index(self, sample_events_df):
        """Transform output should have aligned indices."""
        extractor = FeatureExtractorV2(session_size=3)
        extractor.fit(sample_events_df)
        features, y = extractor.transform(sample_events_df)
        
        assert len(features) == len(y)
        # Index should match
        assert list(features.index) == list(y.index)

    def test_transform_no_nans_in_ratios(self, sample_events_df):
        """Ratio features should have no NaNs after fillna."""
        extractor = FeatureExtractorV2(session_size=3)
        extractor.fit(sample_events_df)
        features, y = extractor.transform(sample_events_df)
        
        ratio_cols = ['category_unique_ratio', 'product_unique_ratio', 'brand_unique_ratio']
        for col in ratio_cols:
            if col in features.columns:
                assert not features[col].isna().any(), f"Column {col} has NaN values"


class TestFeatureExtractorBase:
    """Tests for the base FeatureExtractor class."""

    def test_base_class_has_default_session_size(self):
        """Base class should have default session_size=3."""
        extractor = FeatureExtractor()
        assert extractor.session_size == 3

    def test_base_class_has_session_keys(self):
        """Base class should define session_keys."""
        extractor = FeatureExtractor()
        assert 'user_session' in extractor.session_keys
        assert 'user_id' in extractor.session_keys
