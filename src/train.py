import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

from data_processing import prepare_data, get_data_processing_pipeline

def evaluate_metrics(y_true, y_pred, y_prob):
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }
    return metrics

def run_training():
    df = pd.read_csv('../data/xente_data.csv')
    df_prepared, woe_transformer = prepare_data(df)
    
    # Feature matrix and target
    X = df_prepared.drop(columns=['CustomerId', 'Target', 'TransactionHour', 'TransactionDay', 'TransactionMonth', 'TransactionYear'], errors='ignore')
    y = df_prepared['Target']
    
    cat_features = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessor
    preprocessor = get_data_processing_pipeline(cat_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # MLflow Setup
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Credit_Scoring_Models")
    
    # 1. Logistic Regression with GridSearchCV
    with mlflow.start_run(run_name="Logistic_Regression"):
        lr = LogisticRegression(max_iter=1000)
        param_grid = {'C': [0.1, 1.0, 10.0]}
        grid_lr = GridSearchCV(lr, param_grid, cv=3, scoring='roc_auc')
        grid_lr.fit(X_train_processed, y_train)
        
        best_lr = grid_lr.best_estimator_
        y_pred = best_lr.predict(X_test_processed)
        y_prob = best_lr.predict_proba(X_test_processed)[:, 1]
        
        metrics = evaluate_metrics(y_test, y_pred, y_prob)
        
        mlflow.log_params(grid_lr.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_lr, "logistic_regression_model", registered_model_name="CreditScoring_LR")
        print("Logistic Regression trained and logged.")
        
    # 2. Random Forest with GridSearchCV
    with mlflow.start_run(run_name="Random_Forest"):
        rf = RandomForestClassifier(random_state=42)
        param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]}
        grid_rf = GridSearchCV(rf, param_grid, cv=3, scoring='roc_auc')
        grid_rf.fit(X_train_processed, y_train)
        
        best_rf = grid_rf.best_estimator_
        y_pred = best_rf.predict(X_test_processed)
        y_prob = best_rf.predict_proba(X_test_processed)[:, 1]
        
        metrics = evaluate_metrics(y_test, y_pred, y_prob)
        
        mlflow.log_params(grid_rf.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_rf, "random_forest_model", registered_model_name="CreditScoring_RF")
        print("Random Forest trained and logged.")

if __name__ == '__main__':
    run_training()
