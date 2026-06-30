import pandas as pd
import numpy as np
import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from data_processing import DatetimeExtractor, CustomerLevelAggregator

def test_datetime_extractor():
    df = pd.DataFrame({
        'TransactionStartTime': ['2023-01-01 10:15:00', '2023-02-15 14:30:00']
    })
    extractor = DatetimeExtractor()
    transformed = extractor.transform(df)
    
    assert 'TransactionHour' in transformed.columns
    assert 'TransactionMonth' in transformed.columns
    assert transformed.loc[0, 'TransactionHour'] == 10
    assert transformed.loc[1, 'TransactionMonth'] == 2

def test_customer_level_aggregator():
    df = pd.DataFrame({
        'CustomerId': ['C1', 'C1', 'C2'],
        'ProductCategory': ['A', 'A', 'B'],
        'ChannelId': ['X', 'Y', 'Z'],
        'PricingStrategy': [1, 1, 2]
    })
    
    agg = CustomerLevelAggregator()
    transformed = agg.transform(df)
    
    assert len(transformed) == 2
    assert transformed[transformed['CustomerId'] == 'C1']['ProductCategory'].values[0] == 'A'
    assert transformed[transformed['CustomerId'] == 'C2']['PricingStrategy'].values[0] == 2
