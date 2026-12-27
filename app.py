import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Sales Forecasting & BI Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- Load Data & Model ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("retail_sales_clean.csv", parse_dates=["Order_Date"])
    return df

@st.cache_resource
def load_model():
    return joblib.load("sales_forecast_model.pkl")

df = load_data()
bundle = load_model()
model = bundle["model"]
feature_cols = bundle["feature_cols"]
n_months_history = bundle["n_months_history"]
last_period = pd.Period(bundle["last_period"], freq="M")

# ---------------- Title ----------------
st.title("📊 Sales Forecasting & Business Intelligence Dashboard")
st.caption("Interactive KPI monitoring, regional performance & demand forecasting")

# ---------------- Sidebar Filters ----------------
with st.sidebar:
    st.header("🔎 Filters")
    min_date, max_date = df["Order_Date"].min(), df["Order_Date"].max()
    date_range = st.date_input("Order Date Range", [min_date, max_date],
                                min_value=min_date, max_value=max_date)
    region_filter = st.multiselect("Region", options=sorted(df["Region"].unique()),
                                    default=sorted(df["Region"].unique()))
    category_filter = st.multiselect("Category", options=sorted(df["Category"].unique()),
                                      default=sorted(df["Category"].unique()))
    segment_filter = st.multiselect("Segment", options=sorted(df["Segment"].unique()),
                                     default=sorted(df["Segment"].unique()))

mask = (
    (df["Order_Date"] >= pd.to_datetime(date_range[0])) &
    (df["Order_Date"] <= pd.to_datetime(date_range[1])) &
    (df["Region"].isin(region_filter)) &
    (df["Category"].isin(category_filter)) &
    (df["Segment"].isin(segment_filter))
)
fdf = df[mask]

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# ---------------- KPI Cards ----------------
total_sales = fdf["Sales"].sum()
total_profit = fdf["Profit"].sum()
avg_order_value = fdf["Sales"].mean()
profit_margin = total_profit / total_sales * 100 if total_sales else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Sales", f"${total_sales:,.0f}")
c2.metric("Total Profit", f"${total_profit:,.0f}")
c3.metric("Avg Order Value", f"${avg_order_value:,.0f}")
c4.metric("Profit Margin", f"{profit_margin:.1f}%")

st.divider()

# ---------------- Revenue Trend ----------------
monthly = fdf.groupby(fdf["Order_Date"].dt.to_period("M").astype(str))["Sales"].sum().reset_index()
monthly.columns = ["YearMonth", "Sales"]
fig_trend = px.line(monthly, x="YearMonth", y="Sales", markers=True,
                     title="Monthly Revenue Trend")
fig_trend.update_layout(xaxis_tickangle=-90, height=380)
st.plotly_chart(fig_trend, use_container_width=True)

# ---------------- Region & Category Views ----------------
col1, col2 = st.columns(2)
with col1:
    region_sales = fdf.groupby("Region")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)
    fig_region = px.bar(region_sales, x="Region", y="Sales", title="Sales by Region", color="Region")
    st.plotly_chart(fig_region, use_container_width=True)
with col2:
    cat_sales = fdf.groupby("Category")["Sales"].sum().reset_index()
    fig_cat = px.pie(cat_sales, names="Category", values="Sales", hole=0.45,
                      title="Sales Share by Category")
    st.plotly_chart(fig_cat, use_container_width=True)

# ---------------- Category Profit Margin ----------------
cat_margin = fdf.groupby("Category").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum")).reset_index()
cat_margin["Margin %"] = cat_margin["Profit"] / cat_margin["Sales"] * 100
fig_margin = px.bar(cat_margin, x="Category", y="Margin %", title="Profit Margin % by Category",
                     color="Category")
st.plotly_chart(fig_margin, use_container_width=True)

st.divider()

# ---------------- Forecast Section ----------------
st.subheader("🔮 Forecast Future Monthly Sales")
st.write("Select a future month to predict total sales using the trained regression forecasting engine.")

fc1, fc2, fc3 = st.columns([1, 1, 1])
with fc1:
    target_year = st.selectbox("Year", options=[last_period.year, last_period.year + 1, last_period.year + 2])
with fc2:
    target_month = st.selectbox("Month", options=list(range(1, 13)),
                                 format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B"))
with fc3:
    st.write("")
    st.write("")
    predict_clicked = st.button("Predict Sales", type="primary")

if predict_clicked:
    target_period = pd.Period(f"{target_year}-{target_month:02d}", freq="M")
    months_ahead = (target_period.year - last_period.year) * 12 + (target_period.month - last_period.month)

    if months_ahead <= 0:
        st.error("Please choose a month after the historical data range "
                  f"(latest available month: {last_period}).")
    else:
        t_value = n_months_history - 1 + months_ahead
        row = {"t": t_value}
        for c in feature_cols:
            if c.startswith("month_num_"):
                row[c] = 1 if c == f"month_num_{target_month}" else 0
        X_future = pd.DataFrame([row])[feature_cols]
        forecast_value = model.predict(X_future)[0]

        st.success(f"📈 Forecasted Sales for {target_period.strftime('%B %Y')}: "
                   f"**${forecast_value:,.2f}**")
        st.caption(f"Model performance on historical hold-out: "
                   f"MAE = ${bundle['mae']:,.0f}, R² = {bundle['r2']:.3f}")

# ---------------- Download Report ----------------
st.divider()
st.download_button(
    "⬇️ Download Filtered Report (CSV)",
    fdf.to_csv(index=False),
    file_name="sales_report.csv",
    mime="text/csv"
)
