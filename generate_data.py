import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_mock_data(num_records=5000):
    np.random.seed(42)
    
    # Generate random customer IDs
    customer_ids = [f'Customer_{np.random.randint(1, 1000)}' for _ in range(num_records)]
    
    # Generate random dates
    start_date = datetime(2023, 1, 1)
    transaction_times = [start_date + timedelta(days=np.random.randint(0, 365), hours=np.random.randint(0, 24)) for _ in range(num_records)]
    
    # Generate categorical features
    product_categories = np.random.choice(['financial_services', 'airtime', 'utility_bill', 'data_bundles', 'tv'], num_records)
    channel_ids = np.random.choice(['ChannelId_1', 'ChannelId_2', 'ChannelId_3'], num_records)
    pricing_strategies = np.random.choice([1, 2, 3, 4], num_records)
    
    # Generate numeric features
    # Let's make financial services higher amount
    transaction_amounts = []
    for cat in product_categories:
        if cat == 'financial_services':
            amount = np.random.lognormal(mean=10, sigma=1)
        else:
            amount = np.random.lognormal(mean=7, sigma=1)
        transaction_amounts.append(amount)
        
    df = pd.DataFrame({
        'CustomerId': customer_ids,
        'TransactionStartTime': transaction_times,
        'ProductCategory': product_categories,
        'ChannelId': channel_ids,
        'PricingStrategy': pricing_strategies,
        'TransactionAmount': transaction_amounts
    })
    
    # Inject some missing values
    mask = np.random.rand(num_records) < 0.05
    df.loc[mask, 'ChannelId'] = np.nan
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/xente_data.csv', index=False)
    print("Mock data generated at data/xente_data.csv")

if __name__ == '__main__':
    generate_mock_data()
