# Credit Scoring Project

## Credit Scoring Business Understanding

This project aims to build a credit scoring model using transaction data (e.g., from the Xente dataset) to evaluate the creditworthiness of customers. In credit scoring, several business and regulatory factors must be considered:

### Basel II Interpretability Requirements
The Basel II accord mandates that financial institutions use robust, transparent, and interpretable models for assessing credit risk (Internal Ratings-Based approach). Complex "black box" models are often unacceptable to regulators because they cannot easily explain why a specific applicant was denied credit. Therefore, the chosen model must offer clear feature importance and decision paths, ensuring compliance with fairness and transparency standards.

### Proxy Variable Necessity and Business Risks
In many transactional datasets (like Xente), a direct "default" or "non-default" label is not present. Instead, we must construct a **proxy target variable** (e.g., based on Recency, Frequency, and Monetary (RFM) metrics or payment behavior). 
**Business Risks:** Using a proxy variable introduces the risk that the proxy does not perfectly align with true credit default risk. If the proxy is poorly defined, the model may approve high-risk customers (increasing default rates) or reject good customers (loss of revenue and customer dissatisfaction).

### Interpretable vs. High-Performance Model Trade-off
There is a well-known trade-off in machine learning between model interpretability and predictive performance.
- **Interpretable Models** (e.g., Logistic Regression, Decision Trees) are easier to explain, satisfying Basel II requirements and allowing business stakeholders to understand the drivers of risk. However, they may struggle to capture complex non-linear patterns.
- **High-Performance Models** (e.g., XGBoost, Random Forest, Deep Learning) often yield higher Accuracy, ROC-AUC, and F1 scores, but are difficult to explain.
In this project, we explore multiple models. While an advanced model might be used internally for benchmarking, a simpler, transparent model (or an advanced model augmented with explainability tools like SHAP/WoE) is typically preferred for production deployment in a regulated environment.

---

## Project Structure
- `data/`: Raw and processed data.
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Source code for data processing, model training, and API.
- `tests/`: Unit tests.
- `.github/workflows/`: CI/CD pipelines.
