import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "01_Dataset" / "Cleaned_Dataset"
DB_PATH = BASE_DIR / "sales_analytics.db"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

VALID_TABLES = {
    "stores",
    "store_sales_daily",
    "inventory_clean",
    "promo_roi_clean",
    "opendosm_market",
    "demand_forecasts",
    "promo_recommendations",
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with foreign keys enabled."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize all project tables in SQLite."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS stores (
        store_nbr INTEGER PRIMARY KEY,
        city TEXT NOT NULL,
        state TEXT NOT NULL,
        type TEXT NOT NULL,
        cluster INTEGER NOT NULL
    );

    CREATE TABLE IF NOT EXISTS store_sales_daily (
        sales_id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        family TEXT NOT NULL,
        total_sales REAL NOT NULL,
        avg_store_sales REAL NOT NULL,
        promo_store_count INTEGER NOT NULL,
        oil_price REAL NOT NULL,
        is_holiday INTEGER NOT NULL,
        holiday_type TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS inventory_clean (
        inv_id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        store_id TEXT NOT NULL,
        product_id TEXT NOT NULL,
        category TEXT NOT NULL,
        region TEXT NOT NULL,
        inventory_level INTEGER NOT NULL,
        units_sold INTEGER NOT NULL,
        units_ordered INTEGER NOT NULL,
        demand_forecast REAL NOT NULL,
        price REAL NOT NULL,
        discount_pct REAL NOT NULL,
        effective_price REAL NOT NULL,
        revenue REAL NOT NULL,
        stock_gap INTEGER NOT NULL,
        weather_condition TEXT NOT NULL,
        holiday_promotion INTEGER NOT NULL,
        competitor_pricing REAL NOT NULL,
        seasonality TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS promo_roi_clean (
        promo_id INTEGER PRIMARY KEY AUTOINCREMENT,
        week_start TEXT NOT NULL,
        week_number INTEGER NOT NULL,
        month TEXT NOT NULL,
        quarter TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        product TEXT NOT NULL,
        category TEXT NOT NULL,
        brand TEXT NOT NULL,
        region TEXT NOT NULL,
        account TEXT NOT NULL,
        store_count INTEGER NOT NULL,
        promo_flag INTEGER NOT NULL,
        promo_type TEXT NOT NULL,
        promo_depth_band TEXT NOT NULL,
        promo_objective TEXT NOT NULL,
        retailer_support TEXT NOT NULL,
        baseline_units INTEGER NOT NULL,
        actual_units INTEGER NOT NULL,
        uplift_units INTEGER NOT NULL,
        uplift_pct REAL NOT NULL,
        regular_price REAL NOT NULL,
        promo_price REAL NOT NULL,
        discount_pct REAL NOT NULL,
        unit_cost REAL NOT NULL,
        selling_price REAL NOT NULL,
        baseline_revenue REAL NOT NULL,
        actual_revenue REAL NOT NULL,
        incremental_revenue_from_uplift REAL NOT NULL,
        revenue_impact_vs_baseline REAL NOT NULL,
        baseline_gross_profit REAL NOT NULL,
        gross_profit_before_promo_cost REAL NOT NULL,
        incremental_gross_profit_before_cost REAL NOT NULL,
        promo_cost REAL NOT NULL,
        incremental_profit_after_promo_cost REAL NOT NULL,
        promo_roi REAL NOT NULL,
        baseline_gross_margin_pct REAL NOT NULL,
        actual_gross_margin_pct REAL NOT NULL,
        margin_impact_pp REAL NOT NULL,
        rate_of_sale_units_per_store_per_week REAL NOT NULL,
        cannibalisation_rate_estimate REAL NOT NULL,
        cannibalised_units_estimate REAL NOT NULL,
        cannibalisation_risk TEXT NOT NULL,
        recommendation TEXT NOT NULL,
        sales_action TEXT NOT NULL,
        buyer_message TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS opendosm_market (
        date TEXT PRIMARY KEY,
        retail_sales_rm_mil REAL NOT NULL,
        volume_index REAL NOT NULL,
        volume_index_sa REAL NOT NULL,
        growth_mom_pct REAL,
        growth_yoy_pct REAL
    );

    CREATE TABLE IF NOT EXISTS demand_forecasts (
        forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
        family TEXT NOT NULL,
        forecast_date TEXT NOT NULL,
        predicted_sales REAL NOT NULL,
        lower_ci REAL,
        upper_ci REAL,
        model_name TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS promo_recommendations (
        rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
        product TEXT NOT NULL,
        category TEXT NOT NULL,
        optimal_promo_type TEXT NOT NULL,
        optimal_discount_pct REAL NOT NULL,
        expected_uplift_pct REAL NOT NULL,
        projected_roi REAL NOT NULL
    );
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def overwrite_table_safely(
    df: pd.DataFrame, table_name: str, db_path: Path = DB_PATH
) -> None:
    """Clear existing rows and append DataFrame while preserving table schema."""
    if table_name not in VALID_TABLES:
        raise ValueError(f"Invalid table name: {table_name}")
    with get_connection(db_path) as conn:
        conn.execute(f"DELETE FROM {table_name};")
        df.to_sql(table_name, conn, if_exists="append", index=False)


def load_table_to_df(table_name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Read an entire SQLite table into a Pandas DataFrame."""
    if table_name not in VALID_TABLES:
        raise ValueError(f"Invalid table name: {table_name}")
    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name};", conn)


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at: {DB_PATH}")