
import pandas as pd
from pathlib import Path
from database import init_db, overwrite_table_safely, get_connection, CLEAN_DIR

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "01_Dataset" / "Original_Dataset"


def clean_store_sales() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean Dataset 1 (Store Sales, Stores, Oil, Holidays) for forecasting."""
    train = pd.read_csv(RAW_DIR / "Dataset_1_Store_Sales" / "train.csv")
    stores = pd.read_csv(RAW_DIR / "Dataset_1_Store_Sales" / "stores.csv")
    oil = pd.read_csv(RAW_DIR / "Dataset_1_Store_Sales" / "oil.csv")
    holidays = pd.read_csv(RAW_DIR / "Dataset_1_Store_Sales" / "holidays_events.csv")

    # Fill missing weekend/holiday oil prices (43 nulls) via linear interpolation
    oil["date"] = pd.to_datetime(oil["date"])
    full_dates = pd.DataFrame(
        {"date": pd.date_range(train["date"].min(), train["date"].max(), freq="D")}
    )
    oil_clean = pd.merge(full_dates, oil, on="date", how="left")
    oil_clean["oil_price"] = (
        oil_clean["dcoilwtico"].interpolate(method="linear").bfill().ffill().round(2)
    )
    oil_clean["date"] = oil_clean["date"].dt.strftime("%Y-%m-%d")
    oil_clean = oil_clean[["date", "oil_price"]]

    # Keep active holidays only (exclude 12 transferred holidays and Work Days)
    active_holidays = holidays[
        (~holidays["transferred"]) & (holidays["type"] != "Work Day")
    ].copy()
    holiday_dates = active_holidays.groupby("date", as_index=False).agg(
        holiday_type=("type", "first"),
        is_holiday=("date", lambda _: 1),
    )

    # Aggregate 3,000,888 store-family-day rows to daily product-family level
    daily_sales = train.groupby(["date", "family"], as_index=False).agg(
        total_sales=("sales", "sum"),
        avg_store_sales=("sales", "mean"),
        promo_store_count=("onpromotion", "sum"),
    )
    daily_sales["total_sales"] = daily_sales["total_sales"].round(2)
    daily_sales["avg_store_sales"] = daily_sales["avg_store_sales"].round(2)

    daily_sales = pd.merge(daily_sales, oil_clean, on="date", how="left")
    daily_sales = pd.merge(daily_sales, holiday_dates, on="date", how="left")
    daily_sales["is_holiday"] = daily_sales["is_holiday"].fillna(0).astype(int)
    daily_sales["holiday_type"] = daily_sales["holiday_type"].fillna("None")

    return stores, daily_sales


def clean_inventory() -> pd.DataFrame:
    """Clean Dataset 2 (Inventory) and fix negative Demand Forecast values."""
    inv = pd.read_csv(
        RAW_DIR / "Dataset_2_Inventory" / "retail_store_inventory.csv"
    ).drop_duplicates()

    # Clip 673 negative Demand Forecast entries to 0.0
    inv["Demand Forecast"] = inv["Demand Forecast"].clip(lower=0.0).round(2)
    inv["discount_pct"] = (inv["Discount"] / 100.0).round(2)
    inv["effective_price"] = (inv["Price"] * (1.0 - inv["discount_pct"])).round(2)
    inv["revenue"] = (inv["Units Sold"] * inv["effective_price"]).round(2)
    inv["stock_gap"] = inv["Inventory Level"] - inv["Units Sold"]

    inv_clean = inv.rename(
        columns={
            "Date": "date",
            "Store ID": "store_id",
            "Product ID": "product_id",
            "Category": "category",
            "Region": "region",
            "Inventory Level": "inventory_level",
            "Units Sold": "units_sold",
            "Units Ordered": "units_ordered",
            "Demand Forecast": "demand_forecast",
            "Price": "price",
            "Weather Condition": "weather_condition",
            "Holiday/Promotion": "holiday_promotion",
            "Competitor Pricing": "competitor_pricing",
            "Seasonality": "seasonality",
        }
    )

    return inv_clean[
        [
            "date",
            "store_id",
            "product_id",
            "category",
            "region",
            "inventory_level",
            "units_sold",
            "units_ordered",
            "demand_forecast",
            "price",
            "discount_pct",
            "effective_price",
            "revenue",
            "stock_gap",
            "weather_condition",
            "holiday_promotion",
            "competitor_pricing",
            "seasonality",
        ]
    ]


def clean_promo_roi() -> pd.DataFrame:
    """Clean Dataset 3 (FMCG Promotion ROI)."""

    promo = pd.read_csv(
        RAW_DIR / "Dataset_3_Promotion_ROI" /
        "fmcg_promo_roi_synthetic_dataset_v2.csv"
    ).drop_duplicates()

    promo["Retailer_Support"] = promo["Retailer_Support"].fillna("None")
    promo["Cannibalisation_Risk"] = promo["Cannibalisation_Risk"].fillna("None")
    promo["Promo_ROI"] = promo["Promo_ROI"].fillna(0.0)

    promo.columns = [c.lower() for c in promo.columns]

    if promo.isnull().any().any():
        print("Warning: Missing values remain in promotion data.")
        print(promo.isnull().sum()[promo.isnull().sum() > 0])

    return promo

def clean_opendosm() -> pd.DataFrame:
    """Pivot OpenDOSM IOWRT long series into wide monthly market indicators."""
    dosm = pd.read_csv(RAW_DIR / "API" / "opendosm_iowrt.csv")

    dosm_abs = dosm[dosm["series"] == "abs"][
        ["date", "sales", "volume", "volume_sa"]
    ].rename(
        columns={
            "sales": "retail_sales_rm_mil",
            "volume": "volume_index",
            "volume_sa": "volume_index_sa",
        }
    )
    dosm_mom = dosm[dosm["series"] == "growth_mom"][["date", "volume"]].rename(
        columns={"volume": "growth_mom_pct"}
    )
    dosm_yoy = dosm[dosm["series"] == "growth_yoy"][["date", "volume"]].rename(
        columns={"volume": "growth_yoy_pct"}
    )

    dosm_clean = (
        dosm_abs.merge(dosm_mom, on="date", how="left")
        .merge(dosm_yoy, on="date", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return dosm_clean


def run_pipeline() -> None:
    init_db()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    stores_df, daily_sales_df = clean_store_sales()
    inventory_df = clean_inventory()
    promo_df = clean_promo_roi()
    dosm_df = clean_opendosm()

    datasets = {
        "stores": (stores_df, "Dataset_1_Store_Sales/clean_stores.csv"),
        "store_sales_daily": (daily_sales_df, "Dataset_1_Store_Sales/clean_store_sales_daily.csv"),
        "inventory_clean": (inventory_df, "Dataset_2_Inventory/clean_inventory.csv"),
        "promo_roi_clean": (promo_df, "Dataset_3_Promotion_ROI/clean_promo_roi.csv"),
        "opendosm_market": (dosm_df, "API/clean_opendosm_iowrt.csv"),
    }

    for table_name, (df, csv_name) in datasets.items():
        if df is None:
            raise ValueError(f"{table_name} returned None")

        output_path = CLEAN_DIR / csv_name
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False)
        overwrite_table_safely(df, table_name)

    print("\n=== SQLITE & CLEANED CSV SUMMARY ===")

    with get_connection() as conn:
        for table_name in datasets:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]

            print(f"{table_name:<20} -> {count:,} rows saved")


if __name__ == "__main__":
    run_pipeline()