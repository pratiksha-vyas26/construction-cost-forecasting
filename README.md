# 📊 Construction Cost Overrun Forecasting System

An operational machine learning pipeline engineered to proactively identify financial risk layers and project budget deviations in large-scale infrastructure developments.

## 🧠 Project Architecture & Core Logic
Predicting project cost overruns is an asymmetric risk evaluation problem. Capital misallocation often happens due to a combination of compounding delays, resource constraints, and materials price volatility. This project builds a predictive regression pipeline that trains an optimized ensemble model to flag high-risk project logs before budgetary escalation occurs.

### Engineering Highlights:
* **Synthetic Data Simulation:** Includes a robust generation script (`synthetic_data_generator.py`) that models realistic covariance matrices between project sizes, resource optimization behaviors, and labor index constraints, ensuring clean development workflows without exposing sensitive proprietary client parameters.
* **Ensemble Learning Framework:** Utilizes an aggressively regularized `RandomForestRegressor` setup (`max_depth=6`, `n_estimators=150`) to maintain a highly stable variance baseline and mitigate data noise across disparate historical project rows.

## 🛠️ Tech Stack & Dependencies
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning Framework:** Scikit-Learn (`RandomForestRegressor`, `train_test_split`)

## 🖥️ Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/pratiksha-vyas26/construction-cost-forecasting.git](https://github.com/pratiksha-vyas26/construction-cost-forecasting.git)
   cd construction-cost-forecasting