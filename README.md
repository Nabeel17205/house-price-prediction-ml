# 🏡 House Price Prediction — HomeValue AI

A complete Machine Learning Week 1 project that predicts **median house prices** using a Linear Regression model and a polished Streamlit frontend.

## ✅ Assignment requirements covered

- Load a real housing dataset
- Clean and explore the data/features
- Select useful features
- Split data into training and testing sets
- Train a **Linear Regression** model
- Evaluate using **RMSE** and **R²**
- Interpret Linear Regression coefficients
- Save the trained model with `joblib`
- Show example predictions
- Provide a stylish interactive frontend

## 📊 Dataset

This project includes the `txhousing` dataset originally distributed with the R/ggplot2 ecosystem and bundled here as `data/housing.csv`. It contains monthly Texas housing-market observations with city, year, month, sales, volume, median price, listings and inventory.

**Target:** `median` (median house price)

**Selected features:**
- `city`
- `year`
- `month`
- `sales`
- `listings`
- `inventory`

`volume` is intentionally excluded because it is strongly related to total transaction value and can create target leakage-like behavior for a price-prediction exercise.

## 🧠 Model pipeline

- Numeric missing values → median imputation
- Numeric features → StandardScaler
- City → most-frequent imputation + OneHotEncoder
- Estimator → LinearRegression

Current saved model performance (80/20 split, `random_state=42`):

- **RMSE:** about **$14,163**
- **MAE:** about **$10,016**
- **R²:** about **0.850**

## 📁 Project structure

```text
house_price_prediction_project/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── housing.csv
├── models/
│   └── house_price_model.joblib
├── notebooks/
│   └── house_price_prediction.ipynb
├── results/
│   ├── coefficients.csv
│   ├── example_predictions.csv
│   └── metrics.json
└── src/
    └── train.py
```

## ▶️ Run the project

### 1. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Re-train the model (optional)

```bash
python src/train.py
```

### 4. Launch the frontend

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in your terminal.

## 📌 Coefficient interpretation

Numeric inputs are standardized before training, so their coefficients indicate the expected dollar change in predicted median price for a **one-standard-deviation increase** in that variable, while holding other variables fixed. City is one-hot encoded; each city coefficient is interpreted relative to the dropped reference city.

Positive coefficients increase the model's predicted price; negative coefficients decrease it. Because this is an observational market dataset, coefficients should be interpreted as model associations rather than causal effects.

## 🎯 Submission tip

Upload the **entire folder** to GitHub. Keep the notebook outputs visible so the reviewer can see EDA, metrics, coefficients and example predictions without re-running every cell.
