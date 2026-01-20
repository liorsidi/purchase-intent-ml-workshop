"""
Pytest configuration and fixtures for customer_purchase_intent tests.
"""
import sys
from pathlib import Path

# Add the repo root to sys.path so we can import v2 and v3 modules
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_events_df():
    """
    Create a minimal synthetic events DataFrame for testing feature extraction.
    Includes multiple sessions with view/cart/purchase events.
    """
    np.random.seed(42)
    
    # Create sessions with exactly 3 events each (to match session_size=3)
    data = []
    
    # Session 1: user_1, session_a - 3 views (label=0)
    for i in range(3):
        data.append({
            'event_time': f'2020-01-01 10:0{i}:00 UTC',
            'event_type': 'view',
            'product_id': 1000 + i,
            'category_id': 100,
            'category_code': 'electronics.smartphone',
            'brand': 'apple',
            'price': 999.0 + i * 10,
            'user_id': 'user_1',
            'user_session': 'session_a'
        })
    
    # Session 2: user_2, session_b - 2 views + 1 cart (label=1)
    for i in range(2):
        data.append({
            'event_time': f'2020-01-01 11:0{i}:00 UTC',
            'event_type': 'view',
            'product_id': 2000 + i,
            'category_id': 200,
            'category_code': 'electronics.tablet',
            'brand': 'samsung',
            'price': 500.0 + i * 50,
            'user_id': 'user_2',
            'user_session': 'session_b'
        })
    data.append({
        'event_time': '2020-01-01 11:02:00 UTC',
        'event_type': 'cart',
        'product_id': 2001,
        'category_id': 200,
        'category_code': 'electronics.tablet',
        'brand': 'samsung',
        'price': 550.0,
        'user_id': 'user_2',
        'user_session': 'session_b'
    })
    
    # Session 3: user_3, session_c - 2 views + 1 purchase (label=1)
    for i in range(2):
        data.append({
            'event_time': f'2020-01-02 09:0{i}:00 UTC',
            'event_type': 'view',
            'product_id': 3000,
            'category_id': 300,
            'category_code': 'electronics.laptop',
            'brand': 'dell',
            'price': 1200.0,
            'user_id': 'user_3',
            'user_session': 'session_c'
        })
    data.append({
        'event_time': '2020-01-02 09:02:00 UTC',
        'event_type': 'purchase',
        'product_id': 3000,
        'category_id': 300,
        'category_code': 'electronics.laptop',
        'brand': 'dell',
        'price': 1200.0,
        'user_id': 'user_3',
        'user_session': 'session_c'
    })
    
    # Session 4: user_4, session_d - only 2 events (should be filtered out)
    for i in range(2):
        data.append({
            'event_time': f'2020-01-02 10:0{i}:00 UTC',
            'event_type': 'view',
            'product_id': 4000 + i,
            'category_id': 400,
            'category_code': 'electronics.audio',
            'brand': 'sony',
            'price': 200.0,
            'user_id': 'user_4',
            'user_session': 'session_d'
        })
    
    df = pd.DataFrame(data)
    df['datetime'] = pd.to_datetime(df['event_time'])
    df['date'] = df['datetime'].dt.date
    df['weekday'] = df['datetime'].dt.weekday
    df['hour'] = df['datetime'].dt.hour
    
    return df


@pytest.fixture
def simple_classification_data():
    """
    Create simple numpy arrays for testing classifiers.
    """
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y
