# Bati Bank Credit Scoring: Building a Robust Buy-Now-Pay-Later Risk Engine

In the fast-paced world of eCommerce, Bati Bank has identified a massive opportunity: enabling a **Buy-Now-Pay-Later (BNPL)** service for an eCommerce partner. In a BNPL ecosystem, consumers are given micro-credit at checkout, meaning the bank assumes the financial risk. To scale this successfully and sustainably, **credit scoring** is the foundational pillar. This scoring system acts as the real-time gatekeeper, qualifying customers, determining their risk probability, and defining their credit limits and loan duration terms.

This report documents the end-to-end development of Bati Bank's new credit risk engine, from defining the business rules under strict banking regulations to deploying a real-time risk API.

---

## 1. Understanding and Defining the Business Objective

### The Strategic Business Case
Bati Bank's goal is to score new applicants in real time to approve or reject BNPL financing requests seamlessly at checkout. However, moving into credit risk requires adhering to strict regulatory standards, most notably **Basel II**. 

### Basel II Regulatory Expectations
Under Basel II, financial institutions must maintain transparent, explainable models. The regulations focus heavily on:
1. **Interpretability:** Regulators must understand *why* a customer was denied credit. Black-box models (like complex neural networks) are heavily scrutinized. 
2. **Documentation & Monitoring:** The methodology and variables used must be clearly documented, and model drift must be continually monitored.
These expectations heavily influenced our modeling choices, prioritizing models that offer feature importance and clear decision paths (like Logistic Regression with Weight of Evidence transformations and Random Forests).

### The Proxy Variable Design
The biggest data challenge we faced was the absence of historical default labels in the provided Xente transaction dataset. We only had raw transaction history. To train a supervised machine learning model, we needed a target variable. 
Therefore, we engineered a **proxy target variable (`is_high_risk`)** using the Recency, Frequency, and Monetary (RFM) framework. By calculating how recently, how often, and how much a customer spends, we utilized K-Means clustering to segment customers into 'Good' and 'Bad' risk profiles.
**Business Risks:** Using a proxy introduces a key modeling assumption. If the RFM behavior does not perfectly correlate with true credit defaults, the model could reject genuinely creditworthy customers (lost revenue) or approve risky ones (increased default rates).

### End-to-End Product Goal
The final deliverable is not just a model, but a **deployed model service**. Through a real-time FastAPI endpoint (`/predict`), Bati Bank's origination system can send a customer's transaction history payload and instantly receive a risk probability score to inform immediate lending decisions.

---

## 2. Discussion of Completed Work and Analysis

We executed this project across six comprehensive tasks. 

### Exploratory Data Analysis (EDA) Findings
Our EDA of the Xente dataset (which includes `TransactionId`, `AccountId`, `Amount`, etc.) revealed:
- **Heavily Skewed Transactions:** Most transaction amounts were small, but extreme outliers existed, necessitating robust scaling.
- **Categorical Imbalance:** The vast majority of transactions fell into specific categories like 'financial_services' or 'airtime'. 
- **Missing Values:** `ChannelId` contained missing values which were imputed with the most frequent category.

*![Distribution of Transaction Amounts](assets/transaction_distribution.png "Fig 1: Right-skewed distribution of Transaction Amount requiring log scaling")*

### Feature Engineering Pipeline
To make the raw data predictive, we built a robust pipeline in `src/data_processing.py`:
1. **Aggregate Features:** We calculated the total, average, count, and standard deviation of transaction amounts per customer.
2. **Datetime Extractions:** We extracted hour, day, month, and year to capture temporal spending habits.
3. **Weight of Evidence (WoE) & IV:** Categorical variables were transformed using WoE, which is highly preferred in banking for its interpretability and ability to handle non-linear relationships with the target variable.

### Proxy Target Variable via K-Means Clustering
We calculated the RFM metrics per `CustomerId`. We then applied **K-Means clustering (k=3, random_state=42)** on the standardized RFM data. 
- Cluster analysis revealed a clear segment of users with very low frequency and monetary values, combined with high recency (inactive). This cluster was labeled as the `is_high_risk` group (1), while the others were marked as low-risk (0).

### Model Training, Tracking, and Comparison
We trained multiple models, primarily focusing on **Logistic Regression** and **Random Forest Classifier**. We utilized `GridSearchCV` for hyperparameter tuning. 
- **Metrics Evaluated:** Accuracy, Precision, Recall, F1-Score, and ROC-AUC. 
- **Tracking:** Every experiment was logged using **MLflow**. The Random Forest model achieved a superior ROC-AUC score, effectively balancing False Positives and False Negatives, and was selected as the champion model in the MLflow Model Registry.

*![MLflow Tracking UI](assets/mlflow_ui.png "Fig 2: MLflow UI showing model comparisons and hyperparameter tracking")*

### API Demonstration
The best model was wrapped in a **FastAPI** application (`src/api/main.py`). The `/predict` endpoint accepts a JSON payload of transaction details and returns the predicted class and risk probability.

*![FastAPI Swagger UI](assets/fastapi_swagger.png "Fig 3: FastAPI Swagger documentation showing the /predict endpoint")*

---

## 3. Business Recommendations and Strategic Insights

For Bati Bank's loan origination team to successfully operationalize this engine, we recommend the following:

1. **Threshold Selection:** The model outputs a probability between 0 and 1. Do not simply use 0.5 as the cutoff. Bati Bank should adjust this threshold based on its **risk tolerance**. A higher threshold for approval minimizes defaults (prioritizing high Precision) but rejects more applicants, while a lower threshold maximizes loan volume (prioritizing high Recall).
2. **Credit Limit Sizing:** Customers who score a very low risk probability (e.g., < 0.10) and belong to the high-Frequency/high-Monetary RFM cluster should automatically be offered higher credit limits and longer loan terms.
3. **Behavioral Monitoring:** Bati Bank should closely monitor customers whose spending Frequency drops abruptly, as our K-Means analysis showed this is a leading indicator of migrating into the high-risk segment.

---

## 4. Limitations and Future Work

While this system provides a strong foundation, we must be transparent about its current limitations:

- **The Proxy Assumption:** The `is_high_risk` label is derived from RFM behavior, not actual loan defaults. This is a significant assumption. It risks misclassifying customers whose eCommerce spending habits don't perfectly align with their credit repayment discipline.
- **Lack of External Data:** The model relies solely on a single eCommerce platform's data. It lacks visibility into external credit bureau data (e.g., existing debts, late payments on other loans).
- **Clustering Bias:** K-Means clustering is highly sensitive to outliers and the choice of 'k'. The proxy labels could shift depending on scaling methods.

### Future Work
1. **Incorporate Ground Truth Data:** As soon as Bati Bank issues actual BNPL loans, the repayment data must be fed back into the system to replace the RFM proxy with actual default labels.
2. **Alternative Data Sources:** Integrate mobile money usage or telecom data to enrich the customer profiles.
3. **Model Drift Monitoring:** Deploy monitoring tools (like Evidently AI) alongside the Docker container to detect when real-world transaction patterns drift away from the data the model was trained on.

---
*Note: To run the CI/CD pipeline and Docker containers locally, refer to the `README.md` instructions and the provided `Dockerfile` and `.github/workflows/ci.yml`.*
