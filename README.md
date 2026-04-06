# 5102 Roommate Compatibility Prediction

## Project Idea
Finding a good roommate is difficult when students have different budgets, lifestyles, and preferences.
Our idea is to build a data-driven roommate matching system that predicts whether two students are compatible and explains why.

The project has 2 main outputs:
- A machine learning + XAI notebook for analysis, model training, evaluation, and explainability.
- A Streamlit app for an easy demo interface where users enter Person A and Person B profiles and see compatibility insights.

## What This Project Includes
- `data_cleaning_AJ_v2.ipynb` (main notebook for submission)
- `data_cleaning_AJ.ipynb` (earlier notebook version)
- `clean_dataset_AJ.csv` (processed dataset)
- `app.py` (Streamlit innovation UI)
- `ui_requirements.txt` (UI dependencies)

## What the Main Notebook Does
`data_cleaning_AJ_v2.ipynb` covers the full workflow:

1. Loads and checks data.
2. Handles both modes:
   - raw dataset mode: performs feature engineering.
   - cleaned dataset mode: skips raw-only engineering.
3. Builds features for compatibility signals (budget, lifestyle, region, etc.).
4. Defines classification target (`target`) and regression target (`compatibility_score` fallback logic).
5. Trains baseline and advanced models:
   - Classification: Logistic Regression, Random Forest, optional XGBoost.
   - Regression: Linear Regression, Random Forest Regressor, optional XGBoost Regressor.
6. Evaluates model performance:
   - Classification: Accuracy, F1-score.
   - Regression: RMSE, R2.
7. Runs explainability (XAI):
   - Global importance (feature importance and permutation importance)
   - SHAP (global and local)
   - Partial Dependence Plots (PDP)
   - LIME local explanations
8. Prints business insights from top drivers.

## Setup and Run (WSL)
Run these commands in WSL terminal:

```bash
cd /home/swathika/5102-capstone
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install pandas numpy matplotlib seaborn scikit-learn jupyter streamlit shap lime xgboost
```

## Run the Notebook
```bash
cd /home/swathika/5102-capstone
source .venv/bin/activate
jupyter notebook
```
Then open `data_cleaning_AJ_v2.ipynb` and run cells from top to bottom.

## Run the Streamlit App
```bash
cd /home/swathika/5102-capstone
source .venv/bin/activate
pip install -r ui_requirements.txt
streamlit run app.py --server.port 8501
```
Open the local URL shown in terminal (usually `http://localhost:8501`).

## Expected App Behavior
- Input two student profiles (Person A and Person B).
- Get compatibility prediction and confidence.
- View plain-English reasons and optional technical explanation.
- See visual comparisons and model insight charts.

## Suggested Repository Description
"ML-powered roommate compatibility prediction with explainable AI (SHAP, PDP, LIME) and an interactive Streamlit demo for pairwise student matching."
