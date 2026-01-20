import pandas as pd
from sklearn.preprocessing import StandardScaler


class FeatureExtractor(object):
    def __init__(self, session_size=3):
        self.session_size = session_size
        self.apply_list = ['category_id', 'brand', 'category_code', 'product_id']
        self.session_keys = ['user_session', 'user_id']

    def prep_raw(self, df) -> (pd.DataFrame, pd.Series):
        pass

    def fit(self, df, y=None, is_prep=False):
        pass

    def transform(self, df, y=None) -> (pd.DataFrame, pd.Series):
        pass


class FeatureExtractorV1(FeatureExtractor):
    def __init__(self, session_size=3):
        super().__init__(session_size)

        self.features_aggs = {'user_session': ['count'],
                              'weekday': ['first'],
                              'hour': ['first'],
                              'price': ['mean', 'std'],
                              'category_code': ['nunique', 'count'],
                              'category_id': ['nunique', 'count'],
                              'product_id': ['nunique'],
                              'brand': ['nunique', 'count']
                              }
        self.features_types = {
            'price_mean': 'float',
            'price_std': 'float',
            'category_id': 'list',
            'brand': 'list',
            'product_id': 'list',
            'weekday_first': 'categorical',
            'hour_first': 'categorical'}

        self.scaler = StandardScaler()

    def prep_raw(self, df):
        df = df.copy()
        first_sessions = df.sort_values('datetime').groupby(self.session_keys).head(self.session_size)

        first_sessions_features = first_sessions.groupby(self.session_keys).agg(self.features_aggs)
        first_sessions_features.columns = ['_'.join(col).strip() for col in first_sessions_features.columns.values]

        for c in self.apply_list:
            first_sessions_features[c] = first_sessions.groupby(self.session_keys)[c].apply(list)

        first_sessions_features['label'] = first_sessions.groupby(self.session_keys)['event_type'].apply(
            lambda x: x.eq('cart').any() | x.eq('purchase').any()).astype(int)
        first_sessions_features = first_sessions_features[first_sessions_features['user_session_count'] == self.session_size]
        X = first_sessions_features.drop('label', axis=1)
        y = first_sessions_features['label']
        return X, y

    def get_features_by_type(self, f_type):
        return [f for f, t in self.features_types.items() if t == f_type]

    def fit(self, df, y=None, is_prep=False):
        df = df.copy()
        if not is_prep:
            df, y = self.prep_raw(df)
        features, y = self.transform(df, is_prep=True)
        self.scaler.fit(features[self.get_features_by_type('float')])

    def transform(self, df, y=None, is_prep=False):
        df = df.copy()
        if not is_prep:
            df, y = self.prep_raw(df)
        float_f = self.get_features_by_type('float')
        try:
            df[float_f] = self.scaler.transform(df[float_f])
        except Exception as e:
            print(f"Error in transform scaler, continue without scaling: {e}")
        df[float_f] = df[float_f].fillna(0)
        df = df.drop(self.apply_list, axis=1)
        return df, y


class FeatureExtractorV2(FeatureExtractor):
    def __init__(self, session_size=3):
        super().__init__(session_size)
        self.base_features = FeatureExtractorV1(session_size)
        self.prior_ratio = {}

    def prep_raw(self, df):
        return self.base_features.prep_raw(df)

    def fit(self, df, is_prep=False):
        for agg_key in self.base_features.apply_list:
            view_full = df[df['event_type'] == 'view'].groupby(agg_key)['user_session'].count()
            cart_full = df[df['event_type'] == 'cart'].groupby(agg_key)['user_session'].count()
            cart_ratio = cart_full / view_full
            cart_ratio = cart_ratio.fillna(0)
            self.prior_ratio[agg_key] = cart_ratio.to_dict()
        X, y = self.prep_raw(df)
        self.base_features.fit(X, y, is_prep=True)

    def transform(self, df, is_prep=False):
        X_prep, y = self.prep_raw(df)
        base_features, _ = self.base_features.transform(X_prep, is_prep=True)
        self_features = self.transform_(X_prep)
        features = pd.concat([base_features, self_features], axis=1)
        return features, y

    def transform_(self, X, y=None):
        features = X.copy()
        features['category_unique_ratio'] = features['category_code_nunique'] / features['category_code_count']
        features['product_unique_ratio'] = features['product_id_nunique'] / features['user_session_count']
        features['brand_unique_ratio'] = features['brand_nunique'] / features['brand_count']
        features = features.fillna(0)
        for feature, priors in self.prior_ratio.items():
            features[f'{feature}_max_prior'] = features[feature].apply(
                lambda x: max([priors[val] for val in x if val in priors] + [0.0]))
        features = features.drop(self.apply_list, axis=1)
        return features

