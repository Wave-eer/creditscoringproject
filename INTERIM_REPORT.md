# Interim Report: Bati Bank Credit Scoring & Buy-Now-Pay-Later (BNPL) Project

## 1. Understanding and Defining the Business Objective

Bati Bank aims to enable a **buy-now-pay-later (BNPL)** service for an eCommerce partner. In BNPL models, customers are extended micro-credit at checkout. Therefore, effective **credit scoring** is the cornerstone of this initiative, as it acts as the primary gatekeeper for qualifying customers—determining who is eligible for credit, estimating the risk probability, and defining loan limits and terms.

### The Necessity of a Proxy Target Variable
The provided Xente transaction dataset consists of raw transactional behavior (e.g., `TransactionId`, `AccountId`, `Amount`, `FraudResult`) but lacks a direct, historical "default" or "non-default" label. In the absence of this ground-truth data, it is necessary to construct a **proxy target variable**. We achieve this by transforming behavioral patterns (Recency, Frequency, and Monetary value—RFM) into a predictive credit risk signal. Customers displaying high frequency and monetary value with low recency are classified as low risk ("Good"), while irregular, low-volume behavior indicates higher risk ("Bad").

### Basel II Compliance and Modeling Choices
Under the **Basel II framework**, financial institutions are required to maintain robust, transparent, and interpretable models (Internal Ratings-Based approach) for measuring credit risk. This regulatory requirement significantly shapes our modeling choices. While advanced models like Gradient Boosting may offer superior raw accuracy (high-performance), they are often "black boxes." To satisfy Basel II's interpretability and documentation standards, the primary focus must include transparent models (like Logistic Regression combined with Weight of Evidence - WoE transformations) that provide easily explainable decision paths for credit approvals.

---

## 2. Discussion of Completed Work and Initial Analysis

### Task 1: Business Understanding and Setup
The initial phase involved setting up a standardized project repository with dedicated directories (`src/`, `notebooks/`, `tests/`, `data/`). A literature review on credit scoring highlighted the critical trade-offs between interpretable models (Logistic Regression + WoE) and complex, high-performance models (Gradient Boosting). For a regulated banking environment, the consensus leans towards models that balance predictive power with the ability to explain adverse actions to consumers and regulators.

### Task 2: Exploratory Data Analysis (EDA)
An extensive EDA was conducted on the Xente dataset. The dataset includes categorical and numerical attributes such as `ProductCategory`, `ChannelId`, `PricingStrategy`, and `Amount`. 

*Note: Visualizations referenced below are generated and visible in `notebooks/01_eda.ipynb`.*

- **Summary Statistics:** A review of numerical features like `Amount` revealed heavily right-skewed distributions. 
- **Distributions:** The distribution analysis of categorical features showed heavy dominance by specific `ProductCategory` types (e.g., financial services and airtime) and specific `ChannelId`s.
- **Missing Value Assessment:** Missing values were evaluated across all columns. Categorical gaps will be addressed via mode imputation or treated as a separate 'Missing' category.
- **Correlation & Outliers:** A correlation heatmap indicated weak linear relationships among the raw numeric variables, necessitating aggregate feature engineering. Box plots of the `Amount` variable highlighted significant outliers.

#### Top 5 Key EDA Insights for Feature Engineering:
1. **Right-Skewed Monetary Values:** The transaction amounts are highly skewed; applying log transformations or robust scaling will be critical for linear models.
2. **Categorical Imbalance:** The dominance of a few product categories means we must apply robust categorical encoding (like WoE or Target Encoding) to prevent the model from becoming biased.
3. **Outlier Impact:** The severe outliers identified in the box plots require capping or robust scaling to prevent distortion of our K-Means clustering and predictive models.
4. **Weak Raw Correlations:** Raw transactional features are not highly correlated with risk; therefore, deriving aggregate behavioral features (total spend, average spend, standard deviation of spend) per `AccountId` is essential.
5. **Time-based Patterns:** Transaction volume varies significantly. Extracting `TransactionHour` and `TransactionDay` will help capture behavioral consistency, a strong proxy for financial stability.

---

## 3. Next Steps and Key Areas of Focus

The upcoming roadmap focuses on transforming these insights into a deployment-ready system:

- **Task 3: Feature Engineering Pipeline:** We will build modular pipelines in `src/data_processing.py`. This includes aggregating features per customer, datetime extraction, missing value imputation, scaling, and most importantly, applying **Weight of Evidence (WoE) and Information Value (IV)** transformations using `xverse` to ensure categorical variables are optimized for interpretability.
- **Task 4: Proxy Target Variable Construction:** We will formally construct the `is_high_risk` proxy target variable. This will be achieved by calculating RFM metrics and utilizing **K-Means clustering** to logically segment customers into 'Good' and 'Bad' risk profiles based on data-driven behavioral groupings.
- **Task 5: Model Training & Tracking:** We will train interpretable models (Logistic Regression, Decision Trees) and high-performance models (Random Forest, Gradient Boosting). Experiments, hyperparameter tuning (GridSearchCV), and evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC) will be strictly tracked and registered using **MLflow**.
- **Task 6: Deployment & CI/CD:** The best-performing model will be served via a **FastAPI** application with a defined `/predict` endpoint. The service will be containerized using a **Dockerfile**, and we will establish an automated CI/CD pipeline using **GitHub Actions** for linting and testing.
