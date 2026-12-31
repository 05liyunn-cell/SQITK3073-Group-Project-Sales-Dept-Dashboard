#Member 4: Promotion Optimization Model

import pandas as pd
import sqlite3
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from datetime import datetime
import hashlib
import json

#Database Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "sales_analytics.db"
PROMOTION_OUTPUT_DIR = BASE_DIR / "05_Promotion_Optimisation" / "Promotion_Output"

#Check Database Path
if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

#Connect to SQLite Database
with sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True) as conn:
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'",
        conn
    )

#Display Database Information
print("Database connected successful!")
print(f"\nDatabase Path: {DB_PATH}")
print("\nAvailable Tables:")
print(tables)

#Load Promotion Dataset
with sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True) as conn:
    promo_df = pd.read_sql_query(
        "SELECT * FROM promo_roi_clean",
        conn
    )

#Inspect Promotion Dataset
print("\n===== PROMOTION DATASET =====")

print("\nDataset Shape:")
print(promo_df.shape)

print("\nFirst 5 Rows:")
print(promo_df.head())

print("\nData Types:")
print(promo_df.dtypes)

print("\nMissing Values:")
print(promo_df.isnull().sum())

print("\nDuplicate Rows:")
print(promo_df.duplicated().sum())

#Data Preparation
print("\n===== DATA PREPARATION =====")

#Create a working copy
model_df = promo_df.copy()

#Convert week_start to datatime
model_df["week_start"] = pd.to_datetime(
    model_df["week_start"],
    errors="coerce"
)

#Check date range
print("\nData Range:")
print("Start Date:", model_df["week_start"].min())
print("End Date:", model_df["week_start"].max())

#Check invalid dates
print("\nInvalid Dates:")
print(model_df["week_start"].isnull().sum())

#Check promotion distribution
print("\nPromotion Types:")
print(model_df["promo_type"].value_counts())

#Check available discounts levels
print("\nAvailable Discount Levels:")
print(sorted(model_df["discount_pct"].unique()))

#Check product categories
print("\nProduct Categories:")
print(model_df["category"].value_counts())

#Check number of unique products
print("\nNumber of Unique Products:")
print(model_df["product"].nunique())

#Check numerical variables
numeric_columns = [
    "baseline_units",
    "actual_units",
    "uplift_pct",
    "regular_price",
    "promo_price",
    "discount_pct",
    "promo_cost",
    "promo_roi"
]

print("\nNumerical Summary:")
print(model_df[numeric_columns].describe().T)

#Check baseline units
print("\nNon-positive Baseline Units:")
print((model_df["baseline_units"] <= 0).sum())

#Exploratory Data Analysis (EDA)
print("\n===== EXPLORATORY DATA ANALYSIS =====")

#Select promotional records
promo_only = model_df[model_df["promo_flag"] == 1].copy()

print("\nTotal Promotional Records:")
print(len(promo_only))

#Promotion Type Performance
promo_type_summary = promo_only.groupby("promo_type").agg(
    total_records=("promo_id", "count"),
    avg_discount=("discount_pct", "mean"),
    avg_uplift=("uplift_pct", "mean"),
    avg_roi=("promo_roi", "mean"),
    avg_profit=("incremental_profit_after_promo_cost", "mean")
).round(4)

print("\nPromotion Type Performance:")
print(promo_type_summary.to_string())

#Discount Level Performance
discount_summary = promo_only.groupby("discount_pct").agg(
    total_records=("promo_id", "count"),
    avg_uplift=("uplift_pct", "mean"),
    avg_roi=("promo_roi", "mean"),
    avg_profit=("incremental_profit_after_promo_cost", "mean")
).round(4)

print("\nDiscount Level Performance:")
print(discount_summary.to_string())

#Monthly Promotion Performance
promo_only["month_number"] = promo_only["week_start"].dt.month

monthly_summary = promo_only.groupby("month_number").agg(
    total_records=("promo_id", "count"),
    avg_uplift=("uplift_pct", "mean"),
    avg_roi=("promo_roi", "mean"),
    avg_profit=("incremental_profit_after_promo_cost", "mean")
).round(4)

print("\nMonthly Promotion Performance:")
print(monthly_summary.to_string())

#Product Category Performance
category_summary = promo_only.groupby("category").agg(
    total_records=("promo_id", "count"),
    avg_uplift=("uplift_pct", "mean"),
    avg_roi=("promo_roi", "mean"),
    avg_profit=("incremental_profit_after_promo_cost", "mean")
).round(4)

print("\nProduct Category Performance:")
print(category_summary.to_string())

#Correlation Analysis
correlation_columns = [
    "discount_pct",
    "baseline_units",
    "actual_units",
    "uplift_pct",
    "promo_cost",
    "incremental_profit_after_promo_cost",
    "promo_roi"
]

correlation_matirx = promo_only[correlation_columns].corr()

print("\nCorrelation Matrix:")
print(correlation_matirx.round(4).to_string())

#Promotion Type and Discount Combinations
print("\nPromotion Type and Discount Combination:")
print(pd.crosstab(
    promo_only["promo_type"],
    promo_only["discount_pct"]
).to_string())

#Regression Model Development
print("\n===== REGRESSION MODEL DEVELOPMENT =====")

#Prepare regression dataset
regression_df = promo_only.copy()
regression_df = regression_df.sort_values(
    "week_start"
).reset_index(drop=True)

#Cyclical encoding for promotion timing
regression_df["month_sin"] = np.sin(
    2 * np.pi * regression_df["month_number"] / 12
)
regression_df["month_cos"] = np.cos(
    2 * np.pi * regression_df["month_number"] / 12
)

#Define independent variables
numeric_features = [
    "discount_pct",
    "baseline_units",
    "store_count",
    "regular_price",
    "month_sin",
    "month_cos"
]

categorical_features = [
    "promo_type",
    "product",
    "region",
    "account"
]

features = numeric_features + categorical_features
target = "uplift_pct"

# Define chronological training and testing sets
regression_df = regression_df.dropna(
    subset=["week_start", "uplift_pct"]
).copy()

unique_weeks = sorted(regression_df["week_start"].unique())

print("Total regression records:", len(regression_df))
print("Unique weeks:", len(unique_weeks))

if len(unique_weeks) < 2:
    raise ValueError(
        "Not enough unique weeks for regression. "
        "Check the week_start dates and promotion records."
    )

split_index = int(len(unique_weeks) * 0.8)
split_index = max(1, min(split_index, len(unique_weeks) - 1))

split_date = unique_weeks[split_index]

train_df = regression_df[
    regression_df["week_start"] < split_date
].copy()

test_df = regression_df[
    regression_df["week_start"] >= split_date
].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Split date:", split_date)

#Verify that there is no overlap
assert len(train_df) + len(test_df) == len(regression_df)
assert train_df["week_start"].max() < test_df["week_start"].min()

x_train = train_df[features]
y_train = train_df[target]

x_test = test_df[features]
y_test = test_df[target]

#Preprocess catogorical variables
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            "passthrough",
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ]
)

#Build regression pipeline
regression_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

#Train regression model
regression_model.fit(x_train, y_train)

#Generate predictions
y_pred = regression_model.predict(x_test)

#Display model information
print("\nTotal Regression Records:")
print(len(regression_df))

print("\nTraining Records:")
print(len(x_train))

print("\nTesting Records:")
print(len(x_test))

print("\nSplit Date:")
print(split_date)

print("\nTraining Period:")
print(train_df["week_start"].min())
print(train_df["week_start"].max())

print("\nTesting Period:")
print(test_df["week_start"].min())
print(test_df["week_start"].max())

print("\nData Split Validation Passed")
print("\nRegression Model Trained Successfully!")

#Compare actual and predicted uplift
prediction_results = pd.DataFrame({
    "actual_uplift": y_test.to_numpy(),
    "predicted_uplift": y_pred
})

print("\nActual vs Predicted Uplift:")
print(prediction_results.head(10).round(4))

#Model Evaluation
print("\n===== MODEL EVALUATION =====")

#Evaluate regression model
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

print("\nMultiple Linaer Regression Performance:")

print(f"R-squared (R2): {r2:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

print(f"MAE (Percentage Points): {mae * 100:.2f}")
print(f"RMSE (Percentage Points): {rmse * 100:.2f}")

#Baseline model
baseline_pred = np.full(
    len(y_test),
    y_train.mean()
)

baseline_r2 = r2_score(y_test, baseline_pred)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_pred)
)

#Compare model performance
model_comparison = pd.DataFrame({
    "Model": [
        "Baseline Model",
        "Multiple Linear Regressiom"
    ],
    "R2":[
        baseline_r2,
        r2
    ],
    "MAE":[
        baseline_mae,
        mae
    ],
    "RMSE":[
        baseline_rmse,
        rmse
    ]
})

print("\nModel Performance Comparison:")
print(model_comparison.round(4).to_string(index=False))

#Calculate model improvement
mae_improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

rmse_improvement = (
    (baseline_rmse - rmse) / baseline_rmse
) * 100

print("\nModel Improvement over Baseline:")

print(f"MAE Improvement: {mae_improvement:.2f}%")
print(f"RMSE Improvement: {rmse_improvement:.2f}%")

#Regression coefficient analysis
features_names = (regression_model.named_steps["preprocessor"].get_feature_names_out())
coefficients = (regression_model.named_steps["model"].coef_)
coefficients_df = pd.DataFrame({
    "Feature": features_names,
    "Coefficient": coefficients
})

coefficients_df = coefficients_df.sort_values(
    "Coefficient",
    ascending=False
)

print("\nRegression Coefficients:")
print(coefficients_df.round(4).to_string(index=False))

#Residual analysis
residuals = y_test.to_numpy() - y_pred

print("\nResidual Analysis:")

print(f"Mean Residual: {residuals.mean():.4f}")
print(f"Minimum Residual: {residuals.min():.4f}")
print(f"Maximum Residual: {residuals.max():.4f}")

print("\nModel Evaluation Completed!")

#Multicollinearity Check
print("\n===== MULTICOLLINEARITY CHECK=====")
print("\nPromotion Type vs Retailer Support:")
print(pd.crosstab(
    regression_df["promo_type"],
    regression_df["retailer_support"]
).to_string())

#Discount Level Optimization
print("\n===== FINANCIAL FORMULA VALIDATION =====")

#Create validation dataset
financial_df = promo_only.copy()

#Validation sales uplift
financial_df["calculated_uplift"] = (
    financial_df["actual_units"] - financial_df["baseline_units"]) / financial_df["baseline_units"]

#Validate promotion price
financial_df["calculated_promo_price"] = (
    financial_df["regular_price"] * (1 - financial_df["discount_pct"])
)

#Validate actual revenue
financial_df["calculated_revenue"] = (
    financial_df["actual_units"] * financial_df["promo_price"]
)

#Validate baseline gross profit
financial_df["calculated_baseline_profit"] = (
    financial_df["baseline_units"] * (financial_df["regular_price"] - financial_df["unit_cost"])
)

#Validate promotion gross profit
financial_df["calculated_promo_profit"] = (
    financial_df["actual_units"] * (financial_df["promo_price"] - financial_df["unit_cost"])
)

#Validate incremental profit
financial_df["calculated_incremental_profit"] = (
    financial_df["calculated_promo_profit"] - financial_df["calculated_baseline_profit"] - financial_df["promo_cost"]
)

#Validate promotion ROI
financial_df["calculated_roi"] = (
    financial_df["calculated_incremental_profit"] / financial_df["promo_cost"].replace(0, np.nan)
)

#Compare calculated and original values
validation_pairs = {
    "Sales Uplift": (
        "calculated_uplift",
        "uplift_pct"
    ),
    "Promotion Price": (
        "calculated_promo_price",
        "promo_price"
    ),
    "Actual Revenue": (
        "calculated_revenue",
        "actual_revenue"
    ),
    "Baseline Gross Profit": (
        "calculated_baseline_profit",
        "baseline_gross_profit"
    ),
    "Promotion Gross Profit": (
        "calculated_promo_profit",
        "gross_profit_before_promo_cost"
    ),
    "Incremental Profit": (
        "calculated_incremental_profit",
        "incremental_profit_after_promo_cost"
    ),
    "Promotion ROI": (
        "calculated_roi",
        "promo_roi"
    )
}

validation_results = []

for metric, columns in validation_pairs.items():
    calculated_column, original_column = columns
    difference = (financial_df[calculated_column] - financial_df[original_column]).abs()
    validation_results.append({
        "Metric": metric,
        "Mean Difference": difference.mean(),
        "Max Difference": difference.max(),
        "Valid Records": difference.count()
    })

validation_summary = pd.DataFrame(validation_results)

print("\nFinancial Formula Validation Results:")
print(validation_summary.round(6).to_string(index=False))

#Analyse promotion costs
promo_cost_summary = financial_df.groupby("promo_type")["promo_cost"].agg(["count","mean","median","min","max"])

print("\nPromotion Cost Summary:")
print(promo_cost_summary.round(4).to_string())

#Check non-positive promotion costs
print("\nNon-positive Promotion Costs:")
print((financial_df["promo_cost"] <= 0).sum())

#Analyse product-level scenario availability
print("\nProduct-Level Promotion Combinations:")
scenario_counts = financial_df.groupby(["product", "promo_type", "discount_pct"]).size().reset_index(name="records")

print("\nTotal Observed Combinations:")
print(len(scenario_counts))

print("\nRecords per Combination:")
print(scenario_counts["records"].describe())

print("\nSample Promotion Combinations:")
print(scenario_counts.head(15).to_string(index=False))

#Inspect promotion cost relationships
print("\nPromotion Cost Correlations:")

cost_columns = [
    "promo_cost",
    "store_count",
    "baseline_units",
    "actual_units",
    "discount_pct",
    "regular_price"
]

print(financial_df[cost_columns].corr()["promo_cost"].round(4).to_string())
print("\nFinancial Formula Validation Completed!")

#Promotion Scenario Generation
print("\n===== PROMOTION SCENARIO GENERATION =====")

#Define optimization settings
MIN_HISTORY_RECORDS = 3
DISCOUNT_LEVELS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30
]

#Use training data for scenario development
optimization_df = train_df.copy()

#Create representative product profiles

#Select the historical record closet to each product's median baseline demand
median_baseline = optimization_df.groupby("product")["baseline_units"].transform("median")
optimization_df["baseline_distance"] = (optimization_df["baseline_units"] - median_baseline).abs()
profile_indices = optimization_df.groupby("product")["baseline_distance"].idxmin()
product_profiles = optimization_df.loc[
    profile_indices,
    [
        "product",
        "category",
        "baseline_units",
        "store_count",
        "regular_price",
        "unit_cost",
        "region",
        "account"
    ]
].reset_index(drop=True)

print(product_profiles.round(4).to_string(index=False))

#Calculate historical promotion costs
historical_scenarios = optimization_df.groupby(
    ["product", "promo_type", "discount_pct"]
).agg(
    historical_records=("promo_cost", "count"),
    estimated_promo_cost=("promo_cost", "median"),
    historical_avg_uplift=("uplift_pct", "mean"),
    historical_avg_roi=("promo_roi", "mean")
).reset_index()

print("\nObserced Training Combinations:")
print(len(historical_scenarios))

#Filter eligible promotion scenarios
eligible_scenarios = historical_scenarios[
    (historical_scenarios["historical_records"] >= MIN_HISTORY_RECORDS)
    &
    (historical_scenarios["discount_pct"].isin(DISCOUNT_LEVELS))
].copy()

print("\nEligible Promotion Combinations:")
print(len(eligible_scenarios))
print("\nExcluded Promotion Combinations:")
print(len(historical_scenarios) - len(eligible_scenarios))

#Merge product and promotion profiles
scenario_df = eligible_scenarios.merge(
    product_profiles,
    on="product",
    how="inner",
    validate="many_to_one"
)

#Defie a common planning 
#Use October as an illustrative planning month
PLANNING_MONTH = 10
scenario_df["month_number"] = PLANNING_MONTH
scenario_df["month_sin"] = np.sin(2 * np.pi * scenario_df["month_number"] / 12)
scenario_df["month_cos"] = np.cos(2 * np.pi * scenario_df["month_number"] / 12)

#Predict expected sales uplift
scenario_df["expected_uplift"] = (regression_model.predict(scenario_df[features]))

#Validate predicted uplift
#Prevent negative expected sales quantities
scenario_df["expected_uplift"] = (scenario_df["expected_uplift"].clip(lower=-1))

#Calculate expected sales units
scenario_df["expected_units"] = (scenario_df["baseline_units"] * (1 + scenario_df["expected_uplift"]))

#Display scenario results
print("\nTotal Generated Scenarios:")
print(len(scenario_df))
print("\nProduct Covered:")
print(scenario_df["product"].nunique())
print("\nScenarios per Product:")
print(scenario_df.groupby("product").size().to_string())
print("\nExpected Uplift Summary:")
print(scenario_df["expected_uplift"].describe().round(4))
print("\nSample Promotion Scenarios:")

scenario_display_columns = [
    "product",
    "promo_type",
    "discount_pct",
    "historical_records",
    "baseline_units",
    "estimated_promo_cost",
    "expected_uplift",
    "expected_units"
]

print(scenario_df[scenario_display_columns].head(20).round(4).to_string(index=False))
print("\nPromotion Scenario Generation Completed!")

#Financial Performance Calculation
print("\n===== FINANCIAL PERFORMANCE CALCULATION =====")

#Calculatye expected promotion price
scenario_df["expected_promo_price"] = (scenario_df["regular_price"] * (1 - scenario_df["discount_pct"])).round(2)

#Calculate baseline revenue
scenario_df["baseline_revenue"] = (scenario_df["baseline_units"] * scenario_df["regular_price"])

#Calculated expected promotion revenue
scenario_df["expected_revenue"] = (scenario_df["expected_units"] * scenario_df["expected_promo_price"])

#Calculate incremental revenue
scenario_df["incremental_revenue"] = (scenario_df["expected_revenue"] - scenario_df["baseline_revenue"])

#Calculated baseline gross profit
scenario_df["baseline_gross_profit"] = (scenario_df["baseline_units"] * (scenario_df["regular_price"] - scenario_df["unit_cost"]))

#Calculate expected gross profit
scenario_df["expected_gross_profit"] = (scenario_df["expected_units"] * (scenario_df["expected_promo_price"] - scenario_df["unit_cost"]))

#Calculate expected incremental profit
scenario_df["expected_incremental_profit"] = (scenario_df["expected_gross_profit"] - scenario_df["baseline_gross_profit"] - scenario_df["estimated_promo_cost"])

#Calculate projected promotion ROI
scenario_df["projected_roi"] = (scenario_df["expected_incremental_profit"] / scenario_df["estimated_promo_cost"].replace(0, np.nan))

#Calculate expected gross margin
scenario_df["expected_gross_margin"] = (scenario_df["expected_gross_profit"] / scenario_df["expected_revenue"].replace(0, np.nan))

#Calculate revenue growth percentage
scenario_df["expected_revenue_growth"] = (scenario_df["incremental_revenue"] / scenario_df["baseline_revenue"].replace(0, np.nan))

#Classify promotion profitability
scenario_df["profitability_status"] = np.select(
    [
        scenario_df["expected_incremental_profit"] > 0,
        scenario_df["expected_incremental_profit"] < 0
    ],
    [
        "Profitable",
        "Unprofitable"
    ],
    default="Break-even"
)

#Display financial performance summary
financial_columns = [
    "expected_revenue",
    "incremental_revenue",
    "expected_incremental_profit",
    "projected_roi",
    "expected_gross_margin",
    "expected_revenue_growth"
]

print("\nFinancial Performance Summary:")
print(scenario_df[financial_columns].describe().round(4).to_string())

#Display profitability distribution
print("\nProfitability Distribution:")
print(scenario_df["profitability_status"].value_counts().to_string())

#Compare discount levels
discount_financial_summary = scenario_df.groupby(
    "discount_pct"
).agg(
    scenario=("product", "count"),
    avg_expected_uplift=("expected_uplift", "mean"),
    avg_incremental_revenue=("incremental_revenue", "mean"),
    avg_incremental_profit=("expected_incremental_profit", "mean"),
    avg_projected_roi=("projected_roi", "mean")
)

print("\nFinancial Performance by Diccount Level:")
print(discount_financial_summary.round(4).to_string())

#Compare promotion types
type_financial_summary = scenario_df.groupby(
    "promo_type"
).agg(
    scenarios=("product", "count"),
    avg_expected_uplift=("expected_uplift", "mean"),
    avg_incremental_revenue=("incremental_revenue", "mean"),
    avg_incremental_profit=("expected_incremental_profit", "mean"),
    avg_projected_roi=("projected_roi", "mean")
)

print(type_financial_summary.round(4).to_string())

#Display top 10 promotion scenarios
financial_display_columns = [
    "product",
    "promo_type",
    "discount_pct",
    "expected_uplift",
    "expected_revenue",
    "estimated_promo_cost",
    "expected_incremental_profit",
    "projected_roi"
]

top_scenarios = scenario_df.sort_values(
    "expected_incremental_profit",
    ascending=False
).head(10)

print("\nTop 10 Scenarios by Incremental Profit:")
print(top_scenarios[financial_display_columns].round(4).to_string(index=False))

#Check invalid financial values
print("\nMissing Financial Values:")
print(scenario_df[financial_columns].isnull().sum().to_string())
print("\nFinancial Performance Calculation Completed!")

#Optimal Promotion Selection
print("\n===== OPTIMAL PROMOTION SELECTION =====")

#Identify profitable promotion scenarios
profitable_scenarios = scenario_df[
    scenario_df["expected_incremental_profit"] > 0
].copy()

print("\nTotal Profitable Scenarios:")
print(len(profitable_scenarios))

#Select maximum profit strategy
profit_ranked = profitable_scenarios.sort_values(
    [
        "product",
        "expected_incremental_profit",
        "projected_roi",
        "discount_pct"
    ],
    ascending=[True, False, False, True]
)

best_profit = profit_ranked.drop_duplicates(
    subset="product",
    keep="first"
).copy()

#Select maximum ROI strategy
roi_ranked = profitable_scenarios.sort_values(
    [
        "product",
        "projected_roi",
        "expected_incremental_profit",
        "discount_pct"
    ],
    ascending=[True, False, False, True]
)

best_roi = roi_ranked.drop_duplicates(
    subset="product",
    keep="first"
).copy()

#Identify products without profitable promotions
all_products = set(product_profiles["product"])
profitable_products = set(best_profit["product"])
no_promotion_products = sorted(all_products - profitable_products)

print("\nProducts with Profitable Promotions:")
print(len(profitable_products))
print("\nProducts without Profitable Promotions:")
print(len(no_promotion_products))
print("\nNo Promotion Products:")
print(no_promotion_products)

#Create No Promotion alternatives
no_promotion = product_profiles[
    product_profiles["product"].isin(
        no_promotion_products
    )
].copy()

no_promotion["promo_type"] = "No Promotion"
no_promotion["discount_pct"] = 0.0
no_promotion["expected_uplift"] = 0.0
no_promotion["expected_units"] = (no_promotion["baseline_units"])
no_promotion["expected_promo_price"] = (no_promotion["regular_price"])
no_promotion["baseline_revenue"] = (no_promotion["baseline_units"] * no_promotion["regular_price"])
no_promotion["expected_revenue"] = (no_promotion["baseline_revenue"])
no_promotion["incremental_revenue"] = 0.0
no_promotion["baseline_gross_profit"] = (no_promotion["baseline_units"] * (no_promotion["regular_price"] - no_promotion["unit_cost"]))
no_promotion["expected_gross_profit"] = (no_promotion["baseline_gross_profit"])
no_promotion["estimated_promo_cost"] = 0.0
no_promotion["expected_incremental_profit"] = 0.0

#ROI is undefined when promotion cost is zero
no_promotion["projected_roi"] = np.nan
no_promotion["expected_revenue_growth"] = 0.0
no_promotion["expected_gross_margin"] = (no_promotion["expected_gross_profit"] / no_promotion["expected_revenue"])
no_promotion["historical_records"] = 0
no_promotion["month_number"] = PLANNING_MONTH
no_promotion["profitability_status"] = "No Promotion"

#Create final profit recommendations
profit_recommendations = pd.concat(
    [best_profit, no_promotion],
    ignore_index=True
).sort_values("product").reset_index(drop=True)

profit_recommendations["optimization_objective"] = ("Maximum Incremental Profit")

#Create final ROI recommendations
roi_recommendations = pd.concat(
    [best_roi, no_promotion],
    ignore_index=True
).sort_values("product").reset_index(drop=True)

roi_recommendations["optimization_objective"] = ("Maximum Promotion ROI")

#Display recommendation results
recommendation_columns = [
    "product",
    "category",
    "promo_type",
    "discount_pct",
    "historical_records",
    "expected_uplift",
    "expected_revenue",
    "estimated_promo_cost",
    "expected_incremental_profit",
    "projected_roi"
]

print("\nMaximum Profit Recommendations:")
print(profit_recommendations[recommendation_columns].round(4).to_string(index=False))
print("\nMaximum ROI Recommendations:")
print(roi_recommendations[recommendation_columns].round(4).to_string(index=False))

#Compare both optimization objectives
strategy_comparison = profit_recommendations[
    [
        "product",
        "promo_type",
        "discount_pct",
        "expected_incremental_profit",
        "projected_roi"
    ]
].merge(
    roi_recommendations[
        [
            "product",
            "promo_type",
            "discount_pct",
            "expected_incremental_profit",
            "projected_roi"
        ]
    ],
    on="product",
    suffixes=("_max_profit", "_max_roi"),
    validate="one_to_one"
)

strategy_comparison["same_strategy"] = (
    (
        strategy_comparison["promo_type_max_profit"]
        == strategy_comparison["promo_type_max_roi"]
    )
    &
    (
        strategy_comparison["discount_pct_max_profit"]
        == strategy_comparison["discount_pct_max_roi"]
    )
)

print("\nOptimization Strategy Comparison:")
print(strategy_comparison.round(4).to_string(index=False))
print("\nProducts with Identical Strategies:")
print(strategy_comparison["same_strategy"].sum())

#Summarize portfolio performance
portfolio_results = []

for objective, recommendations in [
    ("Maximum Profit", profit_recommendations),
    ("Maximum ROI", roi_recommendations)
]:
    total_baseline_revenue = (recommendations["baseline_revenue"].sum())
    total_expected_revenue = (recommendations["expected_revenue"].sum())
    total_incremental_profit = (recommendations["expected_incremental_profit"].sum())
    total_promo_cost = (recommendations["estimated_promo_cost"].sum())
    portfolio_roi = (
        total_incremental_profit / total_promo_cost
        if total_promo_cost > 0
        else np.nan
    )

    portfolio_results.append({
        "Objective": objective,
        "Products": len(recommendations),
        "Baseline Revenue": total_baseline_revenue,
        "Expected Revenue": total_expected_revenue,
        "Incremental Revenue": (total_expected_revenue - total_baseline_revenue),
        "Revenue Growth": ((total_expected_revenue - total_baseline_revenue) / total_baseline_revenue),
        "Promotion Cost": total_promo_cost,
        "Incremental Profit": total_incremental_profit,
        "Portfolio ROI": portfolio_roi
    })

portfolio_summary = pd.DataFrame(portfolio_results)

print("\nPortfolio Performance Summary:")
print(portfolio_summary.round(4).to_string(index=False))

#Validate final recommendations
assert len(profit_recommendations) == len(all_products)
assert len(roi_recommendations) == len(all_products)
assert profit_recommendations["product"].is_unique
assert roi_recommendations["product"].is_unique
assert (profit_recommendations["expected_incremental_profit"] >= 0).all()
assert (roi_recommendations["expected_incremental_profit"] >= 0).all()

print("\nRecommendation Validation: Passed")
print("\nOptimal Promotion Selection Completed!")

#Historical Monthly Promotion Analysis
print("\n===== HISTORICAL MONTHLY PROMOTION ANALYSIS =====")

#Prepare timing analysis dataset
timing_history = train_df.copy()
timing_history["month_number"] = (timing_history["week_start"].dt.month)
timing_history["month_name"] = (timing_history["week_start"].dt.month_name())

#Define month names
MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
}

#Analyze historical monthly performance
monthly_timing_summary = timing_history.groupby(
    ["month_number", "month_name"]
).agg(
    promotion_records=("promo_id", "count"),
    avg_discount=("discount_pct", "mean"),
    avg_uplift=("uplift_pct", "mean"),
    avg_promo_cost=("promo_cost", "mean"),
    avg_incremental_profit=("incremental_profit_after_promo_cost", "mean"),
    avg_roi=("promo_roi", "mean"),
    total_promo_cost=("promo_cost", "sum"),
    total_incremental_profit=("incremental_profit_after_promo_cost", "sum")
).reset_index()

#Calculate monthly aggregate ROI
monthly_timing_summary["aggregate_roi"] = (monthly_timing_summary["total_incremental_profit"] / monthly_timing_summary["total_promo_cost"])

print("\nHistorical Monthly Promotion Performance:")
print(monthly_timing_summary.round(4).to_string(index=False))

#Analyze monthly performance by product
product_month_summary = timing_history.groupby(
    ["product", "month_number", "month_name"]
).agg(
    historical_records=("promo_id", "count"),
    avg_uplift=("uplift_pct", "mean"),
    avg_incremental_profit=("incremental_profit_after_promo_cost", "mean"),
    avg_roi=("promo_roi", "mean")
).reset_index()

print("\nSample Product-Month Performance:")
print(product_month_summary.head(20).round(4).to_string(index=False))

#Check monthly data availability
available_months = sorted(timing_history["month_number"].unique())
unavailable_months = sorted(set(range(1, 13)) - set(available_months))
print("\nAvailable Training Months:")
print([MONTH_NAMES[m]for m in available_months])
print("\nUnavailable Training Months:")
print([MONTH_NAMES[m]for m in unavailable_months])

#Check product-month historical support
product_month_counts = timing_history.groupby(["product", "month_number"]).size().unstack(fill_value=0)
product_month_counts = product_month_counts.reindex(columns=range(1, 13),fill_value=0)
product_month_counts.columns = [MONTH_NAMES[m][:3]for m in product_month_counts.columns]

print("\nProduct Month Historical Records:")
print(product_month_counts.to_string())

#Extract monthly regression coefficients
model_feature_names = (regression_model.named_steps["preprocessor"].get_feature_names_out())
model_coefficients = (regression_model.named_steps["model"].coef_)
timing_coefficients = pd.DataFrame({
    "feature": model_feature_names,
    "coefficient": model_coefficients
})

timing_coefficients = timing_coefficients[
    timing_coefficients["feature"].str.contains(
        "month_sin|month_cos"
    )
]

print("\nMonthly Regression Coefficients:")
print(timing_coefficients.round(6).to_string(index=False))

#Calculate theoretical monthly uplift effect
month_effect_df = pd.DataFrame({
    "month_number": range(1, 13)
})

month_effect_df["month_name"] = (month_effect_df["month_number"].map(MONTH_NAMES))
month_effect_df["month_sin"] = np.sin(2 * np.pi * month_effect_df["month_number"] / 12)
month_effect_df["month_cos"] = np.cos(2 * np.pi * month_effect_df["month_number"] / 12)
sin_coefficient = timing_coefficients.loc[timing_coefficients["feature"].str.endswith("month_sin"), "coefficient"].iloc[0]
cos_coefficient = timing_coefficients.loc[timing_coefficients["feature"].str.endswith("month_cos"), "coefficient"].iloc[0]
month_effect_df["estimated_month_effect"] = (
    sin_coefficient * month_effect_df["month_sin"]
    + cos_coefficient * month_effect_df["month_cos"]
)

month_effect_df["training_month_available"] = (month_effect_df["month_number"].isin(available_months))

print("\nEstimated Monthly Uplift Effect:")
print(
    month_effect_df[
        [
            "month_number",
            "month_name",
            "estimated_month_effect",
            "training_month_available"
        ]
    ].round(6).to_string(index=False)
)

#Measure monthly effect variation
monthly_effect_range = (
    month_effect_df["estimated_month_effect"].max()
    - month_effect_df["estimated_month_effect"].min()
)

print("\nMaximum Estimated Monthly Uplift Difference:")
print(round(monthly_effect_range, 6))
print("\nHistorical Monthly Promotion Analysis Completed!")

#Monthly Promotion Scenario Simulation
print("\n===== MONTHLY PROMOTION SCENARIO SIMULATION =====")

#Define timing optimization settings
MIN_MONTH_RECORDS = 5
MIN_COMBINATION_MONTH_RECORDS = 1
TIMING_MONTHS = available_months

#Create monthly planning scenarios
monthly_candidates = []
for month in TIMING_MONTHS:
    monthly_scenario = scenario_df.copy()
    monthly_scenario["month_number"] = month
    monthly_scenario["month_name"] = MONTH_NAMES[month]
    monthly_candidates.append(monthly_scenario)

timing_scenario_df = pd.concat(
    monthly_candidates,
    ignore_index=True
)

print("\nTotal Monthly Candidate Scenarios:")
print(len(timing_scenario_df))

#Calculate product-month historical support
monthly_support = timing_history.groupby(
    ["product", "month_number"]
).size().reset_index(name="product_month_records")

timing_scenario_df = timing_scenario_df.merge(
    monthly_support,
    on=["product", "month_number"],
    how="left",
    validate="many_to_one"
)

timing_scenario_df["product_month_records"] = (
    timing_scenario_df["product_month_records"].fillna(0).astype(int)
)

#Calculate combination-month historical support
combination_month_support = timing_history.groupby(
    [
        "product",
        "promo_type",
        "discount_pct",
        "month_number"
    ]
).size().reset_index(
    name="combination_month_records"
)

timing_scenario_df = timing_scenario_df.merge(
    combination_month_support,
    on=[
        "product",
        "promo_type",
        "discount_pct",
        "month_number"
    ],
    how="left",
    validate="many_to_one"
)

timing_scenario_df["combination_month_records"] = (
    timing_scenario_df["combination_month_records"].fillna(0).astype(int)
)

#FIlter supported monthly scenarios
total_monthly_candidates = len(timing_scenario_df)

timing_scenario_df = timing_scenario_df[
    (
        timing_scenario_df["product_month_records"] >= MIN_MONTH_RECORDS
    )
    &
    (
        timing_scenario_df["combination_month_records"] >= MIN_COMBINATION_MONTH_RECORDS
    )
].copy().reset_index(drop=True)

print("\nEligible Monthly Scenarios:")
print(len(timing_scenario_df))
print("\nExcluded Monthly Scenarios:")
print(total_monthly_candidates - len(timing_scenario_df))
print("\nProducts Covered:")
print(timing_scenario_df["product"].nunique())

#Update cyclical month features
timing_scenario_df["month_sin"] = np.sin(2 * np.pi * timing_scenario_df["month_number"] / 12)
timing_scenario_df["month_cos"] = np.cos(2 * np.pi * timing_scenario_df["month_number"] / 12)

#Predict monthly sales uplift
timing_scenario_df["expected_uplift"] = (regression_model.predict(timing_scenario_df[features]))
timing_scenario_df["expected_uplift"] = (timing_scenario_df["expected_uplift"].clip(lower=-1))

#Calculate expected sales units
timing_scenario_df["expected_units"] = (timing_scenario_df["baseline_units"] * (1 + timing_scenario_df["expected_uplift"]))

#Calculate expected revenue
timing_scenario_df["expected_revenue"] = (timing_scenario_df["expected_units"] * timing_scenario_df["expected_promo_price"])
timing_scenario_df["incremental_revenue"] = (timing_scenario_df["expected_revenue"] - timing_scenario_df["baseline_revenue"])

#Calculate expected gross profit
timing_scenario_df["expected_gross_profit"] = (
    timing_scenario_df["expected_units"] * (
        timing_scenario_df["expected_promo_price"]
        - timing_scenario_df["unit_cost"]
    )
)

#Calculate expected incremental profit
timing_scenario_df["expected_incremental_profit"] = (
    timing_scenario_df["expected_gross_profit"]
    - timing_scenario_df["baseline_gross_profit"]
    - timing_scenario_df["estimated_promo_cost"]
)

#Calculate projected ROI
timing_scenario_df["projected_roi"] = (
    timing_scenario_df["expected_incremental_profit"]
    / timing_scenario_df["estimated_promo_cost"].replace(0, np.nan)
)

#Calculate revenue growth and gross margin
timing_scenario_df["expected_revenue_growth"] = (
    timing_scenario_df["incremental_revenue"]
    / timing_scenario_df["baseline_revenue"].replace(0, np.nan)
)

timing_scenario_df["expected_gross_margin"] = (
    timing_scenario_df["expected_gross_profit"]
    / timing_scenario_df["expected_revenue"].replace(0, np.nan)
)

#Classift monthly profitability
timing_scenario_df["profitability_status"] = np.select(
    [
        timing_scenario_df["expected_incremental_profit"] > 0,
        timing_scenario_df["expected_incremental_profit"] < 0
    ],
    ["Profitable",
     "Unprofitable"
    ],
    default="Break-even"
)

print("\nMonthly Scenario Profitability Distribution:")
print(
    timing_scenario_df["profitability_status"].value_counts().to_string()
)

#Summarize monthly scenario performance
monthly_simulation_summary = timing_scenario_df.groupby(
    ["month_number", "month_name"]
).agg(
    scenario=("product", "count"),
    products_covered=("product", "nunique"),
    avg_expected_uplift=("expected_uplift", "mean"),
    avg_incremental_revenue=("incremental_revenue", "mean"),
    avg_incremental_profit=("expected_incremental_profit", "mean"),
    avg_projected_roi=("projected_roi", "mean")
).reset_index()

print("\nMonthly Simulation Performance:")
print(monthly_simulation_summary.round(4).to_string(index=False))

#Display top 10 monthly scenario
timing_display_colums = [
    "product",
    "month_name",
    "promo_type",
    "discount_pct",
    "product_month_records",
    "combination_month_records",
    "expected_uplift",
    "expected_revenue",
    "expected_incremental_profit",
    "projected_roi"
]

top_monthly_scenarios = timing_scenario_df.sort_values(
    "expected_incremental_profit",
    ascending=False
).head(10)

print("\nTop 10 Monthly Promotion Scenarios:")
print(top_monthly_scenarios[timing_display_colums].round(4).to_string(index=False))

#Check missing financial values
print("\nMissing Monthly Financial Values:")
print(
    timing_scenario_df[financial_columns].isnull().sum().to_string()
)

#Validate monthly scenarios
assert not timing_scenario_df.empty
assert timing_scenario_df["month_number"].isin(TIMING_MONTHS).all()
assert (timing_scenario_df["product_month_records"] >= MIN_MONTH_RECORDS).all()
assert (timing_scenario_df["combination_month_records"] >= MIN_COMBINATION_MONTH_RECORDS).all()
assert np.isfinite(timing_scenario_df[financial_columns].to_numpy()).all()
assert not timing_scenario_df.duplicated(
    subset=[
        "product",
        "promo_type",
        "discount_pct",
        "month_number"
    ]
).any()

print("\nMonthly Scenario Validation: Passed")
print("\nMonthly Promotion Scenario Simulation Completed!")

#Optimal Promotion Timing Selection
print("\n===== OPTIMAL PROMOTION TIMING SELECTION =====")

#Select profitable monthly scenarios
profitable_timing = timing_scenario_df[timing_scenario_df["expected_incremental_profit"] > 0].copy()

print("\nProfitable Monthly Scenarios:")
print(len(profitable_timing))
print("\nProducts with Profitable Monthly Scenarios:")
print(profitable_timing["product"].nunique())

#Select maximum profit strategy
best_timing_profit = profitable_timing.sort_values(
    by=[
        "product",
        "expected_incremental_profit",
        "projected_roi",
        "combination_month_records",
        "discount_pct",
        "month_number"
    ],
    ascending=[
        True,
        False,
        False,
        False,
        True,
        True
    ]
).drop_duplicates(
    subset = "product",
    keep = "first"
).copy()

#Select maximum ROI strategy
best_timing_roi = profitable_timing.sort_values(
    by=[
        "product",
        "projected_roi",
        "expected_incremental_profit",
        "combination_month_records",
        "discount_pct",
        "month_number"
    ],
    ascending=[
        True,
        False,
        False,
        False,
        True,
        True
    ]
).drop_duplicates(
    subset = "product",
    keep = "first"
).copy()

#Identify products without profitable promotions
no_timing_products = sorted(
    set(product_profiles["product"])
    - set(best_timing_profit["product"])
)

print("\nProducts Without Profitable Monthly Promotions:")

print(no_timing_products)

#Create no-promotion recommendations
timing_no_promotion = product_profiles[
    product_profiles["product"].isin(no_timing_products)
].copy()

timing_no_promotion["month_number"] = np.nan
timing_no_promotion["month_name"] = "Not Applicable"
timing_no_promotion["promo_type"] = "No Promotion"
timing_no_promotion["discount_pct"] = 0.0
timing_no_promotion["expected_uplift"] = 0.0
timing_no_promotion["expected_units"] = (timing_no_promotion["baseline_units"])
timing_no_promotion["expected_promo_price"] = (timing_no_promotion["regular_price"])
timing_no_promotion["baseline_revenue"] = (timing_no_promotion["baseline_units"] * timing_no_promotion["regular_price"])
timing_no_promotion["expected_revenue"] = (timing_no_promotion["baseline_revenue"])
timing_no_promotion["incremental_revenue"] = 0.0
timing_no_promotion["baseline_gross_profit"] = (
    timing_no_promotion["baseline_units"]
    * (
        timing_no_promotion["regular_price"]
        - timing_no_promotion["unit_cost"]
    )
)
timing_no_promotion["expected_gross_profit"] = (timing_no_promotion["baseline_gross_profit"])
timing_no_promotion["estimated_promo_cost"] = 0.0
timing_no_promotion["expected_incremental_profit"] = 0.0
timing_no_promotion["projected_roi"] = np.nan
timing_no_promotion["expected_revenue_growth"] = 0.0
timing_no_promotion["expected_gross_margin"] = (timing_no_promotion["expected_gross_profit"] / timing_no_promotion["expected_revenue"])
timing_no_promotion["historical_records"] = 0
timing_no_promotion["product_month_records"] = 0
timing_no_promotion["combination_month_records"] = 0
timing_no_promotion["profitability_status"] = ("No Promotion")

#Create final timing recommendations
timing_profit_recommendations = pd.concat(
    [
        best_timing_profit,
        timing_no_promotion
    ],
    ignore_index=True
).sort_values("product").reset_index(drop=True)
timing_profit_recommendations["optimization_objective"] = "Maximum Incremental Profit"

timing_roi_recommendations = pd.concat(
    [
        best_timing_roi,
        timing_no_promotion
    ],
    ignore_index=True
).sort_values("product").reset_index(drop=True)
timing_roi_recommendations["optimization_objective"] = "Maximum Promotion ROI"

#Display final recommendations
final_timing_columns = [
    "product",
    "month_name",
    "promo_type",
    "discount_pct",
    "expected_uplift",
    "expected_revenue",
    "estimated_promo_cost",
    "expected_incremental_profit",
    "projected_roi",
    "combination_month_records"
]

print("\nMaximum Profit Timing Recommendations:")
print(timing_profit_recommendations[final_timing_columns].round(4).to_string(index=False))
print("\nMaximum ROI Timing Recommendations:")
print(timing_roi_recommendations[final_timing_columns].round(4).to_string(index=False))

#Compare both optimization strategies
timing_comparison_columns = [
    "product",
    "month_name",
    "promo_type",
    "discount_pct",
    "expected_incremental_profit",
    "projected_roi"
]

timing_strategy_comparison = (
    timing_profit_recommendations[
        timing_comparison_columns
    ].merge(
        timing_roi_recommendations[
            timing_comparison_columns
        ],
        on="product",
        suffixes=("_profit", "_roi"),
        validate="one_to_one"
    )
)

timing_strategy_comparison["same_strategy"] = (
    (
        timing_strategy_comparison["month_name_profit"]
        == timing_strategy_comparison["month_name_roi"]
    )
    &
    (
        timing_strategy_comparison["promo_type_profit"]
        == timing_strategy_comparison["promo_type_roi"]
    )
    &
    np.isclose(
        timing_strategy_comparison["discount_pct_profit"],
        timing_strategy_comparison["discount_pct_roi"]
    )
)

print("\nTiming Strategy Comparison:")
print(timing_strategy_comparison.round(4).to_string(index=False))
print("\nIdentical Timing Strategies:")
print(timing_strategy_comparison["same_strategy"].sum())
print("\nDifferent Timing Strategies:")
print((~timing_strategy_comparison["same_strategy"]).sum())

#Analyze timing sensitivity
timing_sensitivity = timing_scenario_df.groupby(
    [
        "product",
        "promo_type",
        "discount_pct"
    ]
).agg(
    eligible_months=("month_number", "nunique"),
    minimum_uplift=("expected_uplift", "min"),
    maximum_uplift=("expected_uplift", "max"),
    minimum_profit=("expected_incremental_profit", "min"),
    maximum_profit=("expected_incremental_profit", "max")
).reset_index()

timing_sensitivity["uplift_difference"] = (
    timing_sensitivity["maximum_uplift"]
    - timing_sensitivity["minimum_uplift"]
)

timing_sensitivity["profit_difference"] = (
    timing_sensitivity["maximum_profit"]
    - timing_sensitivity["minimum_profit"]
)

timing_sensitivity = timing_sensitivity[
    timing_sensitivity["eligible_months"] >= 2
].copy()

print("\nTiming Sensitivity Summary:")
print(
    timing_sensitivity[
        [
            "eligible_months",
            "uplift_difference",
            "profit_difference"
        ]
    ].describe().round(4).to_string()
)

#Indentify alternative promotion months
alternative_months = []

for _, recommendation in best_timing_profit.iterrows():

    alternatives = profitable_timing[
        (
            profitable_timing["product"]
            == recommendation["product"]
        )
        &
        (
            profitable_timing["promo_type"]
            == recommendation["promo_type"]
        )
        &
        np.isclose(
            profitable_timing["discount_pct"],
            recommendation["discount_pct"]
        )
        &
        (
            profitable_timing["month_number"]
            != recommendation["month_number"]
        )
    ].copy()

    if not alternatives.empty:

        alternative = alternatives.sort_values(
            "expected_incremental_profit",
            ascending=False
        ).iloc[0]

        alternative_months.append({
            "product": recommendation["product"],
            "recommended_month": recommendation["month_name"],
            "alternative_month": alternative["month_name"],
            "recommended_profit":
                recommendation["expected_incremental_profit"],
            "alternative_profit":
                alternative["expected_incremental_profit"],
            "profit_difference":
                recommendation["expected_incremental_profit"]
                - alternative["expected_incremental_profit"]
        })

    else:

        alternative_months.append({
            "product": recommendation["product"],
            "recommended_month": recommendation["month_name"],
            "alternative_month": "No Supported Alternative",
            "recommended_profit":
                recommendation["expected_incremental_profit"],
            "alternative_profit": np.nan,
            "profit_difference": np.nan
        })

alternative_months_df = pd.DataFrame(
    alternative_months
)

print("\nAlternative Promotion Months:")
print(alternative_months_df.round(4).to_string(index=False))

#Calculate portfolio performance
timing_portfolio_records = []

for recommendations in [
    timing_profit_recommendations,
    timing_roi_recommendations
]:

    total_baseline_revenue = (
        recommendations["baseline_revenue"].sum()
    )

    total_expected_revenue = (
        recommendations["expected_revenue"].sum()
    )

    total_incremental_revenue = (
        recommendations["incremental_revenue"].sum()
    )

    total_promotion_cost = (
        recommendations["estimated_promo_cost"].sum()
    )

    total_incremental_profit = (
        recommendations["expected_incremental_profit"].sum()
    )

    portfolio_roi = (
        total_incremental_profit / total_promotion_cost
        if total_promotion_cost > 0
        else np.nan
    )

    portfolio_revenue_growth = (
        total_incremental_revenue / total_baseline_revenue
        if total_baseline_revenue > 0
        else np.nan
    )

    timing_portfolio_records.append({
        "objective":
            recommendations["optimization_objective"].iloc[0],
        "products":
            recommendations["product"].nunique(),
        "promoted_products":
            (recommendations["promo_type"] != "No Promotion").sum(),
        "baseline_revenue":
            total_baseline_revenue,
        "expected_revenue":
            total_expected_revenue,
        "incremental_revenue":
            total_incremental_revenue,
        "revenue_growth":
            portfolio_revenue_growth,
        "promotion_cost":
            total_promotion_cost,
        "incremental_profit":
            total_incremental_profit,
        "portfolio_roi":
            portfolio_roi
    })

timing_portfolio_summary = pd.DataFrame(
    timing_portfolio_records
)

print("\nTiming Optimization Portfolio Summary:")
print(timing_portfolio_summary.round(4).to_string(index=False))

#Validate final timing recommendations
for recommendations in [
    timing_profit_recommendations,
    timing_roi_recommendations
]:

    assert len(recommendations) == len(product_profiles)

    assert recommendations["product"].is_unique

    assert set(recommendations["product"]) == set(
        product_profiles["product"]
    )

    assert (
        recommendations["expected_incremental_profit"] >= 0
    ).all()

    promoted = recommendations[
        recommendations["promo_type"] != "No Promotion"
    ]

    not_promoted = recommendations[
        recommendations["promo_type"] == "No Promotion"
    ]

    assert promoted["month_number"].isin(
        TIMING_MONTHS
    ).all()

    assert promoted["discount_pct"].isin(
        DISCOUNT_LEVELS
    ).all()

    assert (
        promoted["product_month_records"]
        >= MIN_MONTH_RECORDS
    ).all()

    assert (
        promoted["combination_month_records"]
        >= MIN_COMBINATION_MONTH_RECORDS
    ).all()

    assert (
        promoted["expected_incremental_profit"] > 0
    ).all()

    assert np.isfinite(
        promoted[financial_columns].to_numpy()
    ).all()

    assert (
        not_promoted["discount_pct"] == 0
    ).all()

    assert (
        not_promoted["estimated_promo_cost"] == 0
    ).all()

    assert not_promoted["projected_roi"].isna().all()

print("\nFinal Timing Recommendation Validation: Passed")
print("\nOptimal Promotion Timing Selection Completed!")

#SQLite Database Integration
print("\n===== SQLITE DATABASE INTEGRATION =====")

#Inspect existing database structure
with sqlite3.connect(
    DB_PATH.as_uri() + "?mode=ro",
    uri=True
) as conn:

    existing_tables = pd.read_sql_query(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
        """,
        conn
    )

    print("\nExisting Database Tables:")
    print(existing_tables.to_string(index=False))

    recommendation_schema = pd.read_sql_query(
        "PRAGMA table_info(promo_recommendations)",
        conn
    )

    print("\nExisting Promotion Recommendation Schema:")
    print(recommendation_schema.to_string(index=False))
    
    existing_recommendations = pd.read_sql_query(
        """
        SELECT COUNT(*) AS total_records
        FROM promo_recommendations
        """,
        conn
    )

    print("\nExisting Promotion Recommendation Records:")
    print(existing_recommendations.to_string(index=False))

print("\nDatabase Structure Inspection Completed!")

#Prepare database output tables
print("\n===== PREPARE DATABASE OUTPUT TABLES =====")

#Define recommendation output columns
recommendation_output_columns = [
    "product",
    "category",
    "month_number",
    "month_name",
    "promo_type",
    "discount_pct",
    "baseline_units",
    "expected_uplift",
    "expected_units",
    "regular_price",
    "expected_promo_price",
    "unit_cost",
    "baseline_revenue",
    "expected_revenue",
    "incremental_revenue",
    "estimated_promo_cost",
    "expected_incremental_profit",
    "projected_roi",
    "expected_revenue_growth",
    "expected_gross_margin",
    "historical_records",
    "product_month_records",
    "combination_month_records",
    "profitability_status",
    "optimization_objective"
]

#Prepare maximum profit recommendations
db_profit_recommendations = (timing_profit_recommendations[recommendation_output_columns].copy())

#Prepare maximum ROI recommendations
db_roi_recommendations = (timing_roi_recommendations[recommendation_output_columns].copy())

#Prepare existing schema recommendations
db_legacy_recommendations = db_profit_recommendations[
    db_profit_recommendations["promo_type"]
    != "No Promotion"
][
    [
        "product",
        "category",
        "promo_type",
        "discount_pct",
        "expected_uplift",
        "projected_roi"
    ]
].copy()

db_legacy_recommendations = (
    db_legacy_recommendations.rename(
        columns={
            "promo_type": "optimal_promo_type",
            "discount_pct": "optimal_discount_pct",
            "expected_uplift": "expected_uplift_pct"
        }
    )
)

#Prepare regression model metrics
db_model_metrics = pd.DataFrame({
    "model": [
        "Multiple Linear Regression"
    ],
    "total_records": [
        len(regression_df)
    ],
    "training_records": [
        len(train_df)
    ],
    "testing_records": [
        len(test_df)
    ],
    "split_date": [
        pd.Timestamp(split_date).strftime("%Y-%m-%d")
    ],
    "r2": [
        r2_score(y_test, y_pred)
    ],
    "mae": [
        mean_absolute_error(y_test, y_pred)
    ],
    "rmse": [
        np.sqrt(
            mean_squared_error(y_test, y_pred)
        )
    ]
})

#Organize database output tables
database_outputs = {
    "promo_profit_recommendations":
        db_profit_recommendations,

    "promo_roi_recommendations":
        db_roi_recommendations,

    "promo_monthly_scenarios":
        timing_scenario_df.copy(),

    "promo_portfolio_summary":
        timing_portfolio_summary.copy(),

    "promo_alternative_months":
        alternative_months_df.copy(),

    "promo_model_metrics":
        db_model_metrics,

    "promo_historical_monthly":
        monthly_timing_summary.copy(),

    "promo_monthly_summary":
        monthly_simulation_summary.copy()
}

#Summarize prepared database outputs
database_output_summary = pd.DataFrame([
    {
        "table_name": table_name,
        "records": len(dataframe),
        "columns": len(dataframe.columns)
    }
    for table_name, dataframe
    in database_outputs.items()
])

print("\nPrepared Database Output Tables:")
print(database_output_summary.to_string(index=False))

#Display legacy recommendations
print("\nExisting Schema Compatible Recommendations:")
print(db_legacy_recommendations.round(4).to_string(index=False))

#Display model metris
print("\nDatabase Model Metrics:")
print(db_model_metrics.round(4).to_string(index=False))

#Validate prepared output tables
assert len(db_profit_recommendations) == 12
assert len(db_roi_recommendations) == 12
assert len(db_legacy_recommendations) == 11
assert len(timing_scenario_df) == 967
assert len(timing_portfolio_summary) == 2
assert not db_legacy_recommendations.isnull().any().any()

for table_name, dataframe in database_outputs.items():

    assert not dataframe.empty

    assert dataframe.columns.is_unique

print("\nDatabase Output Preparation Validation: Passed")
print("\nDatabase Output Preparation Completed!")

print("\n===== SAVING PROMOTION OUTPUTS =====")

PROMOTION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB_PATH) as conn:
    for table_name, dataframe in database_outputs.items():
        dataframe.to_sql(
            table_name,
            conn,
            if_exists="replace",
            index=False
        )
        dataframe.to_csv(PROMOTION_OUTPUT_DIR / f"{table_name}.csv", index=False)
        print(f"{table_name}: {len(dataframe)} records saved")

print("\nAll output tables and CSV files saved successfully!")