import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xverse.transformer import WOE
import datetime

class DatetimeExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, col_name='TransactionStartTime'):
        self.col_name = col_name
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X = X.copy()
        # Ensure datetime format
        X[self.col_name] = pd.to_datetime(X[self.col_name])
        X['TransactionHour'] = X[self.col_name].dt.hour
        X['TransactionDay'] = X[self.col_name].dt.day
        X['TransactionMonth'] = X[self.col_name].dt.month
        X['TransactionYear'] = X[self.col_name].dt.year
        return X

class RFMAggregatorTarget(BaseEstimator, TransformerMixin):
    def __init__(self, id_col='CustomerId', date_col='TransactionStartTime', amount_col='TransactionAmount'):
        self.id_col = id_col
        self.date_col = date_col
        self.amount_col = amount_col
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # We need to compute RFM and assign target, and merge back or aggregate to customer level.
        # However, for predictive modelling, standard is to train on customer level or transaction level.
        # Assuming we are building a customer-level model
        X_copy = X.copy()
        X_copy[self.date_col] = pd.to_datetime(X_copy[self.date_col])
        max_date = X_copy[self.date_col].max() + pd.Timedelta(days=1)
        
        rfm = X_copy.groupby(self.id_col).agg({
            self.date_col: lambda x: (max_date - x.max()).days,
            self.id_col: 'count',
            self.amount_col: ['sum', 'mean', 'std']
        })
        
        rfm.columns = ['Recency', 'Frequency', 'Monetary', 'AvgAmount', 'StdAmount']
        rfm['StdAmount'] = rfm['StdAmount'].fillna(0)
        
        # Proxy Target Variable: 
        # High Frequency + High Monetary + Low Recency = Good Customer (1)
        # We define a simple threshold (e.g. median)
        r_median = rfm['Recency'].median()
        f_median = rfm['Frequency'].median()
        m_median = rfm['Monetary'].median()
        
        rfm['Target'] = ((rfm['Recency'] <= r_median) & (rfm['Frequency'] >= f_median) & (rfm['Monetary'] >= m_median)).astype(int)
        
        return rfm.reset_index()

class CustomerLevelAggregator(BaseEstimator, TransformerMixin):
    """
    Transforms transaction level data to customer level by taking mode of categorical variables
    and aggregating numerical ones.
    """
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_copy = X.copy()
        
        # Get categorical columns
        cat_cols = ['ProductCategory', 'ChannelId', 'PricingStrategy']
        
        # Customer level static features (taking the most frequent for simplicity)
        def mode_agg(x):
            return x.mode()[0] if not x.empty and len(x.mode()) > 0 else np.nan
            
        static_features = X_copy.groupby('CustomerId')[cat_cols].agg(mode_agg).reset_index()
        return static_features

def get_data_processing_pipeline(cat_features):
    # Pipeline for categorical encoding, imputation, scaling, and WoE
    numeric_features = ['Recency', 'Frequency', 'Monetary', 'AvgAmount', 'StdAmount']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, cat_features)
        ],
        remainder='passthrough'
    )
    
    return preprocessor

def prepare_data(df):
    # Extract datetime features (Task 3.2)
    dt_extractor = DatetimeExtractor()
    df_dt = dt_extractor.transform(df)
    
    # Calculate RFM and aggregate features (Task 3.1 & 4)
    rfm_agg = RFMAggregatorTarget()
    df_rfm = rfm_agg.transform(df_dt)
    
    # Get categorical features at customer level
    cust_agg = CustomerLevelAggregator()
    df_cat = cust_agg.transform(df_dt)
    
    # Merge
    final_df = df_rfm.merge(df_cat, on='CustomerId')
    
    # WoE Transformation setup
    cat_features = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    woe_transformer = WOE(cat_features)
    final_df[cat_features] = final_df[cat_features].astype(str)
    
    # Fit WoE
    woe_transformer.fit(final_df, final_df['Target'])
    final_df_woe = woe_transformer.transform(final_df)
    
    return final_df_woe, woe_transformer

