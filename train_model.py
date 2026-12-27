import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("retail_sales_data.csv")

# ---- Clean ----
df["Order_Date"] = pd.to_datetime(df["Order_Date"])
df["Region"] = df["Region"].str.title()
df = df.drop_duplicates()
df["Discount"] = df["Discount"].fillna(df["Discount"].median())
df["Profit"] = df["Profit"].fillna(df.groupby("Category")["Profit"].transform("median"))
df["YearMonth"] = df["Order_Date"].dt.to_period("M").astype(str)

df.to_csv("retail_sales_clean.csv", index=False)

# ---- Monthly aggregation + feature engineering ----
monthly = df.groupby("YearMonth").agg(Sales=("Sales", "sum")).reset_index()
monthly["t"] = range(len(monthly))
monthly["month_num"] = pd.to_datetime(monthly["YearMonth"]).dt.month
monthly_enc = pd.get_dummies(monthly, columns=["month_num"], drop_first=False)

feature_cols = ["t"] + [c for c in monthly_enc.columns if c.startswith("month_num_")]
X = monthly_enc[feature_cols]
y = monthly_enc["Sales"]

split = int(len(X) * 0.85)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

eval_model = LinearRegression().fit(X_train, y_train)
pred_test = eval_model.predict(X_test)
mae = mean_absolute_error(y_test, pred_test)
r2 = r2_score(y_test, pred_test)
print(f"MAE: {mae:.2f}  R2: {r2:.3f}")

# refit on full history for production model
model = LinearRegression().fit(X, y)

bundle = {
    "model": model,
    "feature_cols": feature_cols,
    "n_months_history": len(monthly),
    "last_period": monthly["YearMonth"].max(),
    "mae": mae,
    "r2": r2,
}
joblib.dump(bundle, "sales_forecast_model.pkl")
monthly.to_csv("monthly_summary.csv", index=False)
print("Saved model bundle. Last historical period:", bundle["last_period"])
