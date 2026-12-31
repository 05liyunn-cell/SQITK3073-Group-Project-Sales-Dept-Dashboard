from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Sales Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 10px;
            padding: 14px 16px;
            background-color: rgba(148, 163, 184, 0.06);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            opacity: 0.85;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.6rem;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
            width: 100%;
        }
        .section-note {
            font-size: 0.92rem;
            opacity: 0.85;
            margin: 0.25rem 0 0.9rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BLUE = "#2E6FBE"
TEAL = "#19A996"
ORANGE = "#E57A54"
AMBER = "#E0A82E"
RED = "#DC4C4C"
SLATE = "#7A869A"
GRID_COLOR = "rgba(148, 163, 184, 0.16)"


# ---------------------------------------------------------------------------
# Path Resolution (works with SQITK3073_Group_Project_Completed layout)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "06_Dashboard" else HERE


def find_file(candidates, glob_name=None):
    for rel in candidates:
        p = PROJECT_ROOT / rel
        if p.exists():
            return p
    if glob_name:
        for base in [PROJECT_ROOT, HERE.parent]:
            matches = sorted(base.rglob(glob_name))
            if matches:
                return matches[0]
    return None


DB_PATH = find_file(
    [
        "sales_analytics.db",
        "06_Dashboard/sales_analytics.db",
        "Cleaned Datasets (member 2)/sales_analytics.db",
    ],
    glob_name="sales_analytics.db",
)
FORECAST_CSV = find_file(
    [
        "04_Sales_Forecasting/Sales_Forecasting_Output/demand_forecasts.csv",
        "member 3 Python Code/outputs/demand_forecasts.csv",
    ],
    glob_name="demand_forecasts.csv",
)
METRICS_CSV = find_file(
    [
        "04_Sales_Forecasting/Sales_Forecasting_Output/forecast_metrics.csv",
        "member 3 Python Code/outputs/forecast_metrics.csv",
    ],
    glob_name="forecast_metrics.csv",
)
ALERTS_CSV = find_file(
    [
        "04_Sales_Forecasting/Sales_Forecasting_Output/stockout_alerts.csv",
        "member 3 Python Code/outputs/stockout_alerts.csv",
    ],
    glob_name="stockout_alerts.csv",
)
CLEAN_INVENTORY_CSV = find_file(
    ["01_Dataset/Cleaned_Dataset/clean_inventory.csv"],
    glob_name="clean_inventory.csv",
)
CLEAN_PROMO_CSV = find_file(
    ["01_Dataset/Cleaned_Dataset/clean_promo_roi.csv"],
    glob_name="clean_promo_roi.csv",
)
CLEAN_SALES_CSV = find_file(
    ["01_Dataset/Cleaned_Dataset/clean_store_sales_daily.csv"],
    glob_name="clean_store_sales_daily.csv",
)
CLEAN_STORES_CSV = find_file(
    ["01_Dataset/Cleaned_Dataset/clean_stores.csv"],
    glob_name="clean_stores.csv",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_num(series):
    return pd.to_numeric(series, errors="coerce")


def safe_div(num, den, default=0.0):
    if pd.isna(num) or pd.isna(den) or den == 0:
        return default
    return float(num) / float(den)


def fmt_money(value, compact=True):
    if value is None or pd.isna(value):
        return "$0"
    v = float(value)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if compact:
        if av >= 1e9:
            return f"{sign}${av / 1e9:.2f}B"
        if av >= 1e6:
            return f"{sign}${av / 1e6:.2f}M"
        if av >= 1e3:
            return f"{sign}${av / 1e3:.1f}K"
    return f"{sign}${av:,.2f}" if av < 100_000 else f"{sign}${av:,.0f}"


def fmt_units(value, compact=True):
    if value is None or pd.isna(value):
        return "0"
    v = float(value)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if compact:
        if av >= 1e6:
            return f"{sign}{av / 1e6:.2f}M"
        if av >= 1e3:
            return f"{sign}{av / 1e3:.1f}K"
    return f"{sign}{av:,.0f}"


def norm_key(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def pick_col(df, candidates, contains=None):
    if df is None or df.empty:
        return None
    lookup = {norm_key(c): c for c in df.columns}
    for cand in candidates:
        k = norm_key(cand)
        if k in lookup:
            return lookup[k]
    if contains:
        for col in df.columns:
            nk = norm_key(col)
            if all(term in nk for term in contains):
                return col
    return None


def style_fig(fig, height=340, xaxis_title=None, yaxis_title=None, show_legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=22, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title=None,
        ),
        font=dict(size=12),
    )
    fig.update_xaxes(title_text=xaxis_title, showgrid=False, zeroline=False, linecolor=GRID_COLOR)
    fig.update_yaxes(title_text=yaxis_title, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def clean_headers(df):
    out = df.copy()
    out.columns = [str(c).replace("_", " ").title() for c in out.columns]
    return out


# ---------------------------------------------------------------------------
# Cached Data Loaders (auto-refresh when DB or CSV changes)
# ---------------------------------------------------------------------------
def get_mtime(path):
    return path.stat().st_mtime if path and path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _load_sql_table(db_path_str, mtime, table_name):
    conn = sqlite3.connect(db_path_str)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        if not exists:
            return pd.DataFrame()
        return pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    finally:
        conn.close()


@st.cache_data(show_spinner=False)
def _load_csv(csv_path_str, mtime):
    return pd.read_csv(csv_path_str, keep_default_na=True)


def load_table(table_name, fallback_csv=None):
    if DB_PATH and DB_PATH.exists():
        df = _load_sql_table(str(DB_PATH), get_mtime(DB_PATH), table_name)
        if not df.empty:
            return df
    if fallback_csv and fallback_csv.exists():
        return _load_csv(str(fallback_csv), get_mtime(fallback_csv))
    return pd.DataFrame()


def load_csv_only(csv_path):
    if csv_path and csv_path.exists():
        return _load_csv(str(csv_path), get_mtime(csv_path))
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Page 1: Sales Performance
# ---------------------------------------------------------------------------
def prepare_sales_df(raw):
    df = raw.copy()
    date_col = pick_col(
        df,
        ["week_start_date", "week_start", "week_date", "date", "promo_date", "start_date"],
        contains=["date"],
    )
    if date_col:
        df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
        df["_month_period"] = df["_date"].dt.to_period("M")
        df["_month_label"] = df["_date"].dt.strftime("%b %Y")
        df["_quarter_label"] = np.where(
            df["_date"].notna(),
            "Q" + df["_date"].dt.quarter.fillna(0).astype(int).astype(str)
            + " "
            + df["_date"].dt.year.fillna(0).astype(int).astype(str),
            None,
        )
    else:
        month_col = pick_col(df, ["month", "month_name"])
        df["_date"] = pd.NaT
        df["_month_period"] = pd.NaT
        df["_month_label"] = df[month_col].astype(str) if month_col else "All"
        df["_quarter_label"] = "All"

    cat_col = pick_col(df, ["category", "product_category", "department"], contains=["category"])
    ret_col = pick_col(df, ["retailer_account", "retailer", "account", "account_name", "chain"], contains=["retailer"])
    reg_col = pick_col(df, ["region", "state", "market"], contains=["region"])
    promo_type_col = pick_col(df, ["promo_type", "promotion_type", "mechanic"], contains=["promo", "type"])
    promo_flag_col = pick_col(df, ["promo_flag", "is_promo", "promotion_flag"])
    roi_col = pick_col(df, ["promo_roi", "roi"], contains=["roi"])

    df["_category"] = df[cat_col].fillna("Other").astype(str) if cat_col else "All"
    df["_retailer"] = df[ret_col].fillna("Other").astype(str) if ret_col else "All"
    df["_region"] = df[reg_col].fillna("Other").astype(str) if reg_col else "All"
    df["_promo_type"] = df[promo_type_col].fillna("None").astype(str) if promo_type_col else "None"
    df["_promo_flag"] = to_num(df[promo_flag_col]).fillna(0) if promo_flag_col else 0
    df["_roi"] = to_num(df[roi_col]) if roi_col else np.nan

    rev_col = pick_col(
        df,
        ["actual_revenue", "revenue", "total_revenue", "actual_sales_value", "actual_sales_revenue", "sales_revenue", "sales_value", "actual_sales"],
    )
    price_col = pick_col(df, ["unit_price", "effective_price", "selling_price", "price", "rrp"])
    units_col = pick_col(df, ["actual_units", "units_sold", "actual_sales_units", "actual_qty"])

    if rev_col:
        rev_vals = to_num(df[rev_col]).fillna(0.0)
        if ("unit" in norm_key(rev_col) or rev_col == "actual_sales") and price_col and rev_vals.mean() < 500:
            rev_vals = rev_vals * to_num(df[price_col]).fillna(0.0)
    elif units_col and price_col:
        rev_vals = to_num(df[units_col]).fillna(0.0) * to_num(df[price_col]).fillna(0.0)
    else:
        rev_vals = pd.Series(0.0, index=df.index)
    df["_revenue"] = rev_vals

    base_rev_col = pick_col(df, ["baseline_revenue", "baseline_sales_value", "baseline_sales_revenue", "baseline_sales"])
    if base_rev_col:
        base_rev = to_num(df[base_rev_col]).fillna(0.0)
        if ("unit" in norm_key(base_rev_col) or base_rev_col == "baseline_sales") and price_col and base_rev.mean() < 500:
            base_rev = base_rev * to_num(df[price_col]).fillna(0.0)
    else:
        base_rev = pd.Series(np.nan, index=df.index)
    df["_baseline_revenue"] = base_rev

    prod_cost_col = pick_col(df, ["cogs", "product_cost", "total_cogs", "actual_cogs", "cost_of_goods", "goods_cost"])
    promo_cost_col = pick_col(df, ["promo_cost", "promotion_cost", "promo_spend", "total_promo_cost", "total_promotion_cost", "campaign_cost", "trade_spend"])
    total_cost_col = pick_col(df, ["total_cost", "actual_cost", "actual_total_cost"])
    unit_cost_col = pick_col(df, ["unit_cost", "cogs_per_unit", "cost_per_unit"])
    profit_col = pick_col(df, ["net_profit", "actual_profit", "profit", "total_profit", "gross_profit"])
    base_profit_col = pick_col(df, ["baseline_profit", "baseline_gross_profit", "baseline_net_profit"])

    df["_promo_cost"] = to_num(df[promo_cost_col]).fillna(0.0) if promo_cost_col else 0.0

    if prod_cost_col:
        df["_product_cost"] = to_num(df[prod_cost_col]).fillna(0.0)
    elif unit_cost_col and units_col:
        df["_product_cost"] = to_num(df[unit_cost_col]).fillna(0.0) * to_num(df[units_col]).fillna(0.0)
    elif total_cost_col:
        df["_product_cost"] = (to_num(df[total_cost_col]).fillna(0.0) - df["_promo_cost"]).clip(lower=0.0)
    elif profit_col:
        df["_product_cost"] = (df["_revenue"] - to_num(df[profit_col]).fillna(0.0) - df["_promo_cost"]).clip(lower=0.0)
    else:
        df["_product_cost"] = 0.0

    if total_cost_col:
        tc_raw = to_num(df[total_cost_col]).fillna(0.0)
        if df["_product_cost"].sum() > 0 and abs(tc_raw.sum() - (df["_product_cost"].sum() + df["_promo_cost"].sum())) < abs(tc_raw.sum() - df["_product_cost"].sum()):
            df["_total_cost"] = tc_raw
        else:
            df["_total_cost"] = df["_product_cost"] + df["_promo_cost"]
    else:
        df["_total_cost"] = df["_product_cost"] + df["_promo_cost"]

    if profit_col:
        p_raw = to_num(df[profit_col]).fillna(0.0)
        calc_profit = df["_revenue"] - df["_total_cost"]
        if "gross" in norm_key(profit_col) and df["_promo_cost"].sum() > 0 and abs((p_raw - df["_promo_cost"]).sum() - calc_profit.sum()) < abs(p_raw.sum() - calc_profit.sum()):
            df["_net_profit"] = p_raw - df["_promo_cost"]
        else:
            df["_net_profit"] = p_raw if p_raw.sum() != 0 else calc_profit
    else:
        df["_net_profit"] = df["_revenue"] - df["_total_cost"]

    df["_baseline_profit"] = to_num(df[base_profit_col]) if base_profit_col else np.nan
    return df


def get_sales_period_options(df):
    has_dates = df["_date"].notna().any()
    if not has_dates:
        return False, "All Periods", ["All Periods"]
    valid_dates = df.loc[df["_date"].notna(), ["_date", "_quarter_label", "_month_period", "_month_label"]]
    years = sorted(valid_dates["_date"].dt.year.astype(int).unique().tolist())
    all_label = f"All {years[0]}" if len(years) == 1 else "All Periods"
    q_df = valid_dates[["_date", "_quarter_label"]].drop_duplicates("_quarter_label").copy()
    q_df["_q_sort"] = q_df["_date"].dt.to_period("Q")
    quarters = q_df.sort_values("_q_sort")["_quarter_label"].tolist()
    months = (
        valid_dates[["_month_period", "_month_label"]]
        .dropna()
        .drop_duplicates()
        .sort_values("_month_period")["_month_label"]
        .tolist()
    )
    return True, all_label, [all_label] + quarters + months


def render_sales_performance(sales_df=None, filters=None):
    st.title("Sales Performance")
    if sales_df is None:
        raw = load_table("promo_roi_clean", CLEAN_PROMO_CSV)
        if raw.empty:
            st.info("Sales data could not be found.")
            return
        df = prepare_sales_df(raw)
    else:
        df = sales_df

    has_dates, all_label, _ = get_sales_period_options(df)
    if filters is None:
        selected_period, selected_cat, selected_ret, selected_reg = all_label, "All", "All", "All"
    else:
        selected_period, selected_cat, selected_ret, selected_reg = filters

    fdf = df.copy()
    if has_dates and selected_period != all_label:
        if selected_period.startswith("Q"):
            fdf = fdf[fdf["_quarter_label"] == selected_period]
        else:
            fdf = fdf[fdf["_month_label"] == selected_period]
    if selected_cat != "All":
        fdf = fdf[fdf["_category"] == selected_cat]
    if selected_ret != "All":
        fdf = fdf[fdf["_retailer"] == selected_ret]
    if selected_reg != "All":
        fdf = fdf[fdf["_region"] == selected_reg]

    if fdf.empty:
        st.warning("No records match the selected filters.")
        return

    total_rev = fdf["_revenue"].sum()
    total_cost = fdf["_total_cost"].sum()
    prod_cost = fdf["_product_cost"].sum()
    promo_spend = fdf["_promo_cost"].sum()
    net_profit = fdf["_net_profit"].sum()
    margin_pct = safe_div(net_profit, total_rev) * 100.0
    cost_pct = safe_div(total_cost, total_rev) * 100.0

    base_rev = fdf["_baseline_revenue"].sum(min_count=1)
    rev_delta = f"{(safe_div(total_rev - base_rev, base_rev) * 100):+.1f}% vs baseline" if pd.notna(base_rev) and base_rev > 0 else None
    base_prof = fdf["_baseline_profit"].sum(min_count=1)
    prof_delta = f"{(safe_div(net_profit - base_prof, base_prof) * 100):+.1f}% vs baseline" if pd.notna(base_prof) and base_prof > 0 else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Revenue", fmt_money(total_rev), delta=rev_delta)
    k2.metric("Net Profit", fmt_money(net_profit), delta=prof_delta)
    k3.metric("Total Cost", fmt_money(total_cost), delta=f"{cost_pct:.1f}% of revenue", delta_color="off")
    k4.metric("Profit Margin", f"{margin_pct:.1f}%")
    k5.metric("Promo Spend", fmt_money(promo_spend), delta=f"Product cost: {fmt_money(prod_cost)}", delta_color="off")

    st.subheader("Monthly Revenue, Cost, and Profit")
    if has_dates:
        monthly = (
            fdf.groupby(["_month_period", "_month_label"], as_index=False)
            .agg(Revenue=("_revenue", "sum"), Total_Cost=("_total_cost", "sum"), Net_Profit=("_net_profit", "sum"))
            .sort_values("_month_period")
        )
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=monthly["_month_label"], y=monthly["Revenue"], name="Revenue", mode="lines+markers", line=dict(color=BLUE, width=2.5)))
        fig_m.add_trace(go.Scatter(x=monthly["_month_label"], y=monthly["Net_Profit"], name="Net Profit", mode="lines+markers", line=dict(color=TEAL, width=2.5)))
        fig_m.add_trace(go.Scatter(x=monthly["_month_label"], y=monthly["Total_Cost"], name="Total Cost", mode="lines+markers", line=dict(color=ORANGE, width=2.2)))
        fig_m.update_yaxes(tickprefix="$")
        st.plotly_chart(style_fig(fig_m, height=340, yaxis_title="Amount ($)"), use_container_width=True)

    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.subheader("Sales by Category")
        cat_df = (
            fdf.groupby("_category", as_index=False)
            .agg(Revenue=("_revenue", "sum"))
            .sort_values("Revenue", ascending=True)
        )
        cat_df["Share"] = cat_df["Revenue"].apply(lambda x: safe_div(x, total_rev) * 100.0)
        fig_cat = px.bar(cat_df, x="Revenue", y="_category", orientation="h", text=cat_df["Share"].map(lambda v: f"{v:.1f}%"), color_discrete_sequence=[BLUE])
        fig_cat.update_traces(textposition="outside", cliponaxis=False)
        fig_cat.update_xaxes(tickprefix="$")
        st.plotly_chart(style_fig(fig_cat, height=320, xaxis_title="Revenue ($)", show_legend=False), use_container_width=True)

    with c2:
        st.subheader("Cost Breakdown")
        cost_parts = pd.DataFrame({"Type": ["Product Cost", "Promo Spend"], "Amount": [prod_cost, promo_spend]})
        fig_cost = px.pie(cost_parts, names="Type", values="Amount", hole=0.58, color="Type", color_discrete_map={"Product Cost": BLUE, "Promo Spend": ORANGE})
        fig_cost.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_cost, height=320, show_legend=False), use_container_width=True)

    r1, r2 = st.columns(2)
    with r1:
        st.subheader("Sales by Retailer")
        ret_df = fdf.groupby("_retailer", as_index=False).agg(Revenue=("_revenue", "sum"), Net_Profit=("_net_profit", "sum")).sort_values("Revenue", ascending=False)
        fig_ret = go.Figure()
        fig_ret.add_bar(x=ret_df["_retailer"], y=ret_df["Revenue"], name="Revenue", marker_color=BLUE)
        fig_ret.add_bar(x=ret_df["_retailer"], y=ret_df["Net_Profit"], name="Net Profit", marker_color=TEAL)
        fig_ret.update_layout(barmode="group")
        fig_ret.update_yaxes(tickprefix="$")
        st.plotly_chart(style_fig(fig_ret, height=320, yaxis_title="Amount ($)"), use_container_width=True)

    with r2:
        st.subheader("Sales by Region")
        reg_df = fdf.groupby("_region", as_index=False).agg(Revenue=("_revenue", "sum"), Net_Profit=("_net_profit", "sum")).sort_values("Revenue", ascending=False)
        fig_reg = go.Figure()
        fig_reg.add_bar(x=reg_df["_region"], y=reg_df["Revenue"], name="Revenue", marker_color=BLUE)
        fig_reg.add_bar(x=reg_df["_region"], y=reg_df["Net_Profit"], name="Net Profit", marker_color=TEAL)
        fig_reg.update_layout(barmode="group")
        fig_reg.update_yaxes(tickprefix="$")
        st.plotly_chart(style_fig(fig_reg, height=320, yaxis_title="Amount ($)"), use_container_width=True)

    st.subheader("Category Summary")
    summary = (
        fdf.groupby("_category", as_index=False)
        .agg(Revenue=("_revenue", "sum"), **{"Total Cost": ("_total_cost", "sum"), "Net Profit": ("_net_profit", "sum")})
        .sort_values("Revenue", ascending=False)
    )
    summary["Margin %"] = summary.apply(lambda r: safe_div(r["Net Profit"], r["Revenue"]) * 100.0, axis=1)
    summary = summary.rename(columns={"_category": "Category"})
    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Revenue": st.column_config.NumberColumn(format="$%,.0f"),
            "Total Cost": st.column_config.NumberColumn(format="$%,.0f"),
            "Net Profit": st.column_config.NumberColumn(format="$%,.0f"),
            "Margin %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    st.caption("All dollar figures are from 2025 retail trading data.")


# ---------------------------------------------------------------------------
# Page 2: Inventory Analysis
# ---------------------------------------------------------------------------
def render_inventory_analysis():
    st.title("Inventory Analysis")
    inv = load_table("inventory_clean", CLEAN_INVENTORY_CSV)
    alerts = load_csv_only(ALERTS_CSV)

    if inv.empty and alerts.empty:
        st.info("Inventory and stock alert data could not be found.")
        return

    inv_rev_col = pick_col(inv, ["revenue", "sales_value", "total_sales"])
    inv_units_col = pick_col(inv, ["units_sold", "qty_sold", "sales_units"])
    inv_cat_col = pick_col(inv, ["category", "product_category"])
    inv_reg_col = pick_col(inv, ["region", "state"])
    inv_season_col = pick_col(inv, ["seasonality", "season"])
    inv_price_col = pick_col(inv, ["effective_price", "price", "unit_price"])
    inv_prod_col = pick_col(inv, ["product_id", "product", "sku"])
    inv_store_col = pick_col(inv, ["store_id", "store", "store_nbr"])
    inv_date_col = pick_col(inv, ["date"])

    total_inv_sales = to_num(inv[inv_rev_col]).sum() if inv_rev_col else 0.0
    total_units_sold = to_num(inv[inv_units_col]).sum() if inv_units_col else 0.0

    status_col = pick_col(alerts, ["status", "risk_level", "alert_status", "stock_status"])
    order_col = pick_col(alerts, ["suggested_order_qty", "suggested_order", "order_qty", "reorder_qty", "suggested_units"], contains=["order"])
    cover_col = pick_col(alerts, ["days_of_cover", "cover_days", "days_cover"], contains=["cover"])
    cat_alert_col = pick_col(alerts, ["category", "product_category"])
    val_col = pick_col(alerts, ["order_value", "estimated_value", "est_value", "retail_value"])
    alert_prod_col = pick_col(alerts, ["product_id", "product", "sku"])
    alert_store_col = pick_col(alerts, ["store_id", "store", "store_nbr"])

    alerts_df = alerts.copy()
    if (
        not alerts_df.empty
        and not cat_alert_col
        and not inv.empty
        and inv_cat_col
        and alert_prod_col
        and inv_prod_col
    ):
        inv_sorted = inv.copy()
        if inv_date_col:
            inv_sorted["_d"] = pd.to_datetime(inv_sorted[inv_date_col], errors="coerce")
            inv_sorted = inv_sorted.sort_values("_d", na_position="first")

        prod_map = (
            inv_sorted.dropna(subset=[inv_prod_col, inv_cat_col])
            .assign(_k_prod=lambda d: d[inv_prod_col].astype(str).str.strip().str.upper())
            .drop_duplicates(subset=["_k_prod"], keep="last")
            .set_index("_k_prod")[inv_cat_col]
        )

        if alert_store_col and inv_store_col:
            cat_lookup = (
                inv_sorted.dropna(subset=[inv_store_col, inv_prod_col, inv_cat_col])
                .assign(
                    _k_store=lambda d: d[inv_store_col].astype(str).str.strip().str.upper(),
                    _k_prod=lambda d: d[inv_prod_col].astype(str).str.strip().str.upper(),
                )
                .drop_duplicates(subset=["_k_store", "_k_prod"], keep="last")[
                    ["_k_store", "_k_prod", inv_cat_col]
                ]
                .rename(columns={inv_cat_col: "_cat_mapped"})
            )
            alerts_df["_k_store"] = alerts_df[alert_store_col].astype(str).str.strip().str.upper()
            alerts_df["_k_prod"] = alerts_df[alert_prod_col].astype(str).str.strip().str.upper()
            alerts_df = alerts_df.merge(cat_lookup, on=["_k_store", "_k_prod"], how="left")
            alerts_df["category"] = (
                alerts_df["_cat_mapped"]
                .fillna(alerts_df["_k_prod"].map(prod_map))
                .fillna("Unknown")
            )
            alerts_df = alerts_df.drop(columns=["_k_store", "_k_prod", "_cat_mapped"])
        else:
            alerts_df["category"] = (
                alerts_df[alert_prod_col]
                .astype(str)
                .str.strip()
                .str.upper()
                .map(prod_map)
                .fillna("Unknown")
            )

        cat_alert_col = "category"
        if alert_prod_col in alerts_df.columns:
            cols = [c for c in alerts_df.columns if c != "category"]
            cols.insert(cols.index(alert_prod_col) + 1, "category")
            alerts_df = alerts_df[cols]

    if not alerts_df.empty:
        alerts_df["_order_qty"] = to_num(alerts_df[order_col]).fillna(0.0) if order_col else 0.0
        if val_col:
            alerts_df["_order_value"] = to_num(alerts_df[val_col]).fillna(0.0)
        elif alert_prod_col and inv_prod_col and inv_price_col:
            price_map = inv.assign(_p=to_num(inv[inv_price_col])).groupby(inv_prod_col)["_p"].mean()
            alerts_df["_order_value"] = alerts_df[alert_prod_col].map(price_map).fillna(0.0) * alerts_df["_order_qty"]
        else:
            alerts_df["_order_value"] = 0.0

        alerts_df["_status"] = alerts_df[status_col].astype(str).str.upper().str.strip() if status_col else "ALERT"
        active_mask = alerts_df["_status"].isin(["CRITICAL", "REORDER", "ALERT"])
        active_alerts = int(active_mask.sum())
        critical_count = int((alerts_df["_status"] == "CRITICAL").sum())
        restock_units = float(alerts_df.loc[active_mask, "_order_qty"].sum())
        restock_value = float(alerts_df.loc[active_mask, "_order_value"].sum())
    else:
        active_alerts = critical_count = 0
        restock_units = restock_value = 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sales", fmt_money(total_inv_sales), delta=f"{fmt_units(total_units_sold)} units sold", delta_color="off")
    k2.metric("Low-Stock Alerts", f"{active_alerts:,}")
    k3.metric("Critical Items", f"{critical_count:,}")
    k4.metric("Restock Units", fmt_units(restock_units), delta=f"Est. value: {fmt_money(restock_value)}" if restock_value > 0 else None, delta_color="off")

    if not alerts_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Stock Alerts by Status")
            st_counts = alerts_df["_status"].value_counts().rename_axis("Status").reset_index(name="Items")
            fig_st = px.bar(
                st_counts,
                x="Status",
                y="Items",
                text="Items",
                color="Status",
                color_discrete_map={"CRITICAL": RED, "REORDER": TEAL, "OK": SLATE, "ALERT": AMBER},
            )
            fig_st.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(style_fig(fig_st, height=320, yaxis_title="Items", show_legend=False), use_container_width=True)

        with c2:
            st.subheader("Restock Units by Category")
            if cat_alert_col:
                rc = alerts_df.groupby(cat_alert_col, as_index=False)["_order_qty"].sum().sort_values("_order_qty", ascending=True)
                fig_rc = px.bar(rc, x="_order_qty", y=cat_alert_col, orientation="h", color_discrete_sequence=[BLUE])
                st.plotly_chart(style_fig(fig_rc, height=320, xaxis_title="Units", show_legend=False), use_container_width=True)
            else:
                st.info("Category column is unavailable in the stock alerts file.")

        st.subheader("Priority Restock List")
        display_df = alerts_df.drop(columns=[c for c in ["_order_qty", "_order_value", "_status"] if c in alerts_df.columns]).copy()
        if cover_col and cover_col in display_df.columns:
            display_df[cover_col] = to_num(display_df[cover_col])
            display_df = display_df.sort_values(cover_col, ascending=True)
        st.dataframe(clean_headers(display_df), use_container_width=True, hide_index=True, height=320)

    if not inv.empty:
        b1, b2, b3 = st.columns(3)
        with b1:
            st.subheader("Sales by Category")
            if inv_cat_col and inv_rev_col:
                g = inv.assign(_v=to_num(inv[inv_rev_col])).groupby(inv_cat_col, as_index=False)["_v"].sum().sort_values("_v", ascending=True)
                fig = px.bar(g, x="_v", y=inv_cat_col, orientation="h", color_discrete_sequence=[BLUE])
                fig.update_xaxes(tickprefix="$")
                st.plotly_chart(style_fig(fig, height=290, xaxis_title="Sales ($)", show_legend=False), use_container_width=True)
        with b2:
            st.subheader("Sales by Region")
            if inv_reg_col and inv_rev_col:
                g = inv.assign(_v=to_num(inv[inv_rev_col])).groupby(inv_reg_col, as_index=False)["_v"].sum().sort_values("_v", ascending=True)
                fig = px.bar(g, x="_v", y=inv_reg_col, orientation="h", color_discrete_sequence=[TEAL])
                fig.update_xaxes(tickprefix="$")
                st.plotly_chart(style_fig(fig, height=290, xaxis_title="Sales ($)", show_legend=False), use_container_width=True)
        with b3:
            st.subheader("Units Sold by Season")
            if inv_season_col and inv_units_col:
                g = inv.assign(_v=to_num(inv[inv_units_col])).groupby(inv_season_col, as_index=False)["_v"].sum().sort_values("_v", ascending=False)
                fig = px.bar(g, x=inv_season_col, y="_v", color_discrete_sequence=[ORANGE])
                st.plotly_chart(style_fig(fig, height=290, yaxis_title="Units", show_legend=False), use_container_width=True)

    st.caption("Dollar figures reflect 2022–2024 store inventory records. Restock value uses selling price.")


# ---------------------------------------------------------------------------
# Page 3: Promotion ROI
# ---------------------------------------------------------------------------
def _pick_summary_row(summary_df, is_profit_goal):
    if summary_df.empty:
        return None
    label_col = pick_col(summary_df, ["strategy", "objective", "goal", "scenario", "optimization_goal"])
    if label_col:
        mask = summary_df[label_col].astype(str).str.lower().str.contains("profit" if is_profit_goal else "roi")
        if mask.any():
            return summary_df[mask].iloc[0]
    return summary_df.iloc[0] if is_profit_goal else summary_df.iloc[-1]


def render_promotion_roi():
    st.title("Promotion ROI")

    portfolio = load_table("promo_portfolio_summary")
    rec_profit = load_table("promo_profit_recommendations")
    rec_roi = load_table("promo_roi_recommendations")
    scenarios = load_table("promo_monthly_scenarios")
    alt_months = load_table("promo_alternative_months")
    monthly_sum = load_table("promo_monthly_summary")
    hist_sales = load_table("promo_roi_clean", CLEAN_PROMO_CSV)

    if portfolio.empty and rec_profit.empty and hist_sales.empty:
        st.info("Promotion model data could not be found.")
        return

    goal = st.radio("Goal", ["Maximize Profit", "Maximize ROI"], horizontal=True)
    is_profit = goal == "Maximize Profit"
    recs = (rec_profit if is_profit else rec_roi).copy()
    if recs.empty:
        recs = rec_profit.copy() if not rec_profit.empty else rec_roi.copy()

    row = _pick_summary_row(portfolio, is_profit)
    rev_col = pick_col(portfolio, ["incremental_revenue", "extra_revenue", "total_incremental_revenue"], contains=["revenue"])
    cost_col = pick_col(portfolio, ["promotion_cost", "promo_cost", "total_promo_cost", "expected_promo_cost"], contains=["cost"])
    prof_col = pick_col(portfolio, ["incremental_profit", "extra_profit", "total_incremental_profit", "net_profit"], contains=["profit"])
    roi_col = pick_col(portfolio, ["portfolio_roi", "overall_roi", "roi"], contains=["roi"])
    cnt_col = pick_col(portfolio, ["promoted_products", "products_promoted", "num_promoted", "n_promoted"])
    tot_cnt_col = pick_col(portfolio, ["total_products", "num_products", "n_products"])

    if row is not None:
        extra_rev = float(to_num(pd.Series([row[rev_col]])).iloc[0]) if rev_col else 0.0
        promo_cost = float(to_num(pd.Series([row[cost_col]])).iloc[0]) if cost_col else 0.0
        extra_prof = float(to_num(pd.Series([row[prof_col]])).iloc[0]) if prof_col else 0.0
        roi_val = float(to_num(pd.Series([row[roi_col]])).iloc[0]) if roi_col else safe_div(extra_prof, promo_cost)
        roi_mult = roi_val / 100.0 if abs(roi_val) > 10 else roi_val
        n_promoted = int(to_num(pd.Series([row[cnt_col]])).iloc[0]) if cnt_col else max(len(recs) - 1, 0)
        n_total = int(to_num(pd.Series([row[tot_cnt_col]])).iloc[0]) if tot_cnt_col else len(recs)
    else:
        r_rev = pick_col(recs, ["incremental_revenue", "extra_revenue"], contains=["revenue"])
        r_cost = pick_col(recs, ["promo_cost", "promotion_cost"], contains=["cost"])
        r_prof = pick_col(recs, ["incremental_profit", "extra_profit", "expected_profit"], contains=["profit"])
        extra_rev = to_num(recs[r_rev]).sum() if r_rev else 0.0
        promo_cost = to_num(recs[r_cost]).sum() if r_cost else 0.0
        extra_prof = to_num(recs[r_prof]).sum() if r_prof else 0.0
        roi_mult = safe_div(extra_prof, promo_cost)
        n_total = len(recs)
        n_promoted = n_total

    prod_col = pick_col(recs, ["product", "product_name", "sku"], contains=["product"])
    type_col = pick_col(recs, ["recommended_promo_type", "promo_type", "promotion_type", "mechanic"])
    disc_col = pick_col(recs, ["recommended_discount_pct", "discount_pct", "discount"])
    month_col = pick_col(recs, ["best_month", "optimal_month", "recommended_month", "month"])
    rec_prof_col = pick_col(recs, ["incremental_profit", "extra_profit", "expected_profit"], contains=["profit"])

    if not recs.empty and prod_col and type_col:
        no_promo_mask = recs[type_col].astype(str).str.lower().str.contains("no promo|none|regular")
        active_recs = recs[~no_promo_mask].copy()
        if not active_recs.empty and rec_prof_col:
            active_recs["_p"] = to_num(active_recs[rec_prof_col]).fillna(-1e9)
            top = active_recs.sort_values("_p", ascending=False).iloc[0]
            disc_txt = ""
            if disc_col and pd.notna(top[disc_col]):
                dv = float(top[disc_col])
                dv = dv * 100 if 0 < dv <= 1 else dv
                disc_txt = f" ({dv:.0f}% off)"
            month_txt = f" in {top[month_col]}" if month_col and pd.notna(top[month_col]) else ""
            held = recs[no_promo_mask][prod_col].tolist()
            held_txt = f" Hold back {', '.join(map(str, held))} at regular price." if held else ""
            st.markdown(
                f"<div class='section-note'>Top pick: <b>{top[type_col]}{disc_txt}</b> on <b>{top[prod_col]}</b>{month_txt}.{held_txt}</div>",
                unsafe_allow_html=True,
            )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Extra Revenue", fmt_money(extra_rev, compact=False))
    k2.metric("Promo Cost", fmt_money(promo_cost, compact=False))
    k3.metric("Extra Profit", fmt_money(extra_prof, compact=False))
    k4.metric("ROI", f"{roi_mult:.2f}x", delta=f"{roi_mult * 100:.1f}% return", delta_color="off")
    k5.metric("Products Promoted", f"{n_promoted} of {n_total}", delta=f"{max(n_total - n_promoted, 0)} at regular price", delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Profit vs ROI Goals")
        if not portfolio.empty and rev_col and cost_col and prof_col:
            lbl_col = pick_col(portfolio, ["strategy", "objective", "goal", "scenario", "optimization_goal"])
            p_plot = portfolio.copy()
            p_plot["_goal"] = p_plot[lbl_col].astype(str) if lbl_col else [f"Goal {i + 1}" for i in range(len(p_plot))]
            fig_g = go.Figure()
            fig_g.add_bar(x=p_plot["_goal"], y=to_num(p_plot[rev_col]), name="Extra Revenue", marker_color=BLUE)
            fig_g.add_bar(x=p_plot["_goal"], y=to_num(p_plot[cost_col]), name="Promo Cost", marker_color=ORANGE)
            fig_g.add_bar(x=p_plot["_goal"], y=to_num(p_plot[prof_col]), name="Extra Profit", marker_color=TEAL)
            fig_g.update_layout(barmode="group")
            fig_g.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_g, height=330, yaxis_title="Amount ($)"), use_container_width=True)
        else:
            st.info("Goal comparison data is unavailable.")

    with c2:
        st.subheader("ROI by Promo Type")
        if not hist_sales.empty:
            hs = prepare_sales_df(hist_sales)
            hs_promo = hs[(hs["_promo_flag"] == 1) & (hs["_roi"].notna()) & (hs["_promo_type"] != "None")]
            if not hs_promo.empty:
                by_type = hs_promo.groupby("_promo_type", as_index=False)["_roi"].mean().sort_values("_roi", ascending=True)
                by_type["_color"] = np.where(by_type["_roi"] >= 0, TEAL, RED)
                fig_t = go.Figure(
                    go.Bar(
                        x=by_type["_roi"],
                        y=by_type["_promo_type"],
                        orientation="h",
                        marker_color=by_type["_color"],
                        text=by_type["_roi"].map(lambda v: f"{v:+.2f}"),
                        textposition="outside",
                    )
                )
                fig_t.add_vline(x=0, line_color=SLATE, line_width=1)
                st.plotly_chart(style_fig(fig_t, height=330, xaxis_title="Profit per $1 Spent", show_legend=False), use_container_width=True)
            else:
                st.info("No historical promotion ROI records available.")

    st.subheader("Recommended Promo Plan")
    if not recs.empty:
        plan_df = recs.copy()
        if is_profit and not alt_months.empty:
            alt_prod = pick_col(alt_months, ["product", "product_name", "sku"], contains=["product"])
            alt_m = pick_col(alt_months, ["backup_month", "alternative_month", "alt_month", "second_best_month"])
            if alt_prod and prod_col and alt_m and alt_m not in plan_df.columns:
                plan_df = plan_df.merge(
                    alt_months[[alt_prod, alt_m]].drop_duplicates(alt_prod),
                    left_on=prod_col,
                    right_on=alt_prod,
                    how="left",
                )
                if alt_prod != prod_col:
                    plan_df = plan_df.drop(columns=[alt_prod])
        st.dataframe(clean_headers(plan_df), use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        st.subheader("Average Profit by Month")
        src_m = monthly_sum if not monthly_sum.empty else scenarios
        m_col = pick_col(src_m, ["month_name", "month", "best_month"])
        p_col = pick_col(src_m, ["avg_incremental_profit", "avg_profit", "incremental_profit", "expected_profit", "extra_profit"], contains=["profit"])
        if not src_m.empty and m_col and p_col:
            mdf = src_m.assign(_p=to_num(src_m[p_col])).groupby(m_col, as_index=False)["_p"].mean()
            month_order = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
                "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ]
            if mdf[m_col].dtype == object:
                mdf["_ord"] = mdf[m_col].astype(str).apply(lambda x: month_order.index(x) if x in month_order else 99)
                mdf = mdf.sort_values(["_ord", m_col]).drop(columns=["_ord"])
            else:
                mdf = mdf.sort_values(m_col)
            fig_mo = px.bar(mdf, x=m_col, y="_p", color_discrete_sequence=[BLUE])
            fig_mo.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_mo, height=320, yaxis_title="Avg Extra Profit ($)", show_legend=False), use_container_width=True)
        else:
            st.info("Monthly profit data is unavailable.")

    with b2:
        st.subheader("Promo Cost vs Profit")
        sc_cost = pick_col(scenarios, ["promo_cost", "promotion_cost", "expected_promo_cost"], contains=["cost"])
        sc_prof = pick_col(scenarios, ["incremental_profit", "extra_profit", "expected_profit"], contains=["profit"])
        if not scenarios.empty and sc_cost and sc_prof:
            sc = scenarios.copy()
            sc["_c"] = to_num(sc[sc_cost])
            sc["_p"] = to_num(sc[sc_prof])
            sc["Result"] = np.where(sc["_p"] >= 0, "Profitable", "Loss")
            hover_cols = [c for c in [pick_col(sc, ["product", "product_name"]), pick_col(sc, ["promo_type", "promotion_type"]), pick_col(sc, ["month_name", "month"])] if c]
            fig_sc = px.scatter(
                sc,
                x="_c",
                y="_p",
                color="Result",
                hover_data=hover_cols,
                color_discrete_map={"Profitable": TEAL, "Loss": RED},
                opacity=0.68,
            )
            fig_sc.add_hline(y=0, line_color=SLATE, line_width=1, line_dash="dash")
            fig_sc.update_xaxes(tickprefix="$")
            fig_sc.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_sc, height=320, xaxis_title="Promo Cost ($)", yaxis_title="Extra Profit ($)"), use_container_width=True)
        else:
            st.info("Scenario data is unavailable.")

    st.caption("Estimates based on 2025 promotional campaign data.")


# ---------------------------------------------------------------------------
# Page 4: Sales Forecasting
# ---------------------------------------------------------------------------
def render_sales_forecasting():
    st.title("Sales Forecasting")

    sales_daily = load_table("store_sales_daily", CLEAN_SALES_CSV)
    stores = load_table("stores", CLEAN_STORES_CSV)
    forecasts = load_table("demand_forecasts", FORECAST_CSV)
    metrics = load_csv_only(METRICS_CSV)

    if sales_daily.empty and forecasts.empty:
        st.info("Forecast data could not be found.")
        return

    s_date = pick_col(sales_daily, ["date"])
    s_fam = pick_col(sales_daily, ["family", "product_family", "category"])
    s_val = pick_col(sales_daily, ["total_sales", "sales", "units_sold"])

    f_date = pick_col(forecasts, ["forecast_date", "date"])
    f_fam = pick_col(forecasts, ["family", "product_family", "category"])
    f_val = pick_col(forecasts, ["predicted_sales", "forecast", "yhat"])
    f_low = pick_col(forecasts, ["lower_ci", "lower", "yhat_lower"])
    f_high = pick_col(forecasts, ["upper_ci", "upper", "yhat_upper"])

    sd = sales_daily.copy()
    if s_date and s_val:
        sd["_date"] = pd.to_datetime(sd[s_date], errors="coerce")
        sd["_sales"] = to_num(sd[s_val]).fillna(0.0)
        sd["_family"] = sd[s_fam].astype(str) if s_fam else "All"

    fc = forecasts.copy()
    if f_date and f_val:
        fc["_date"] = pd.to_datetime(fc[f_date], errors="coerce")
        fc["_pred"] = to_num(fc[f_val]).fillna(0.0)
        fc["_low"] = to_num(fc[f_low]).fillna(fc["_pred"]) if f_low else fc["_pred"]
        fc["_high"] = to_num(fc[f_high]).fillna(fc["_pred"]) if f_high else fc["_pred"]
        fc["_family"] = fc[f_fam].astype(str) if f_fam else "All"

    fam_set = set(fc["_family"].unique().tolist() if not fc.empty else []) | set(sd["_family"].unique().tolist() if not sd.empty else [])
    selected_fam = st.selectbox("Category", ["All Categories"] + sorted(fam_set), index=0, key="forecast_category")

    if selected_fam == "All Categories":
        sd_sel = sd.groupby("_date", as_index=False)["_sales"].sum().sort_values("_date") if not sd.empty else pd.DataFrame()
        fc_sel = fc.groupby("_date", as_index=False)[["_pred", "_low", "_high"]].sum().sort_values("_date") if not fc.empty else pd.DataFrame()
    else:
        sd_sel = sd[sd["_family"] == selected_fam].groupby("_date", as_index=False)["_sales"].sum().sort_values("_date") if not sd.empty else pd.DataFrame()
        fc_sel = fc[fc["_family"] == selected_fam].groupby("_date", as_index=False)[["_pred", "_low", "_high"]].sum().sort_values("_date") if not fc.empty else pd.DataFrame()

    next_16 = fc_sel["_pred"].sum() if not fc_sel.empty else 0.0
    prior_16 = sd_sel.tail(16)["_sales"].sum() if not sd_sel.empty else 0.0
    chg_pct = safe_div(next_16 - prior_16, prior_16) * 100.0 if prior_16 > 0 else 0.0

    err_str, err_delta = "N/A", None
    if not metrics.empty:
        m_fam = pick_col(metrics, ["family", "product_family", "category"])
        m_wape = pick_col(metrics, ["wape_pct", "wape", "selected_wape"])
        m_base = pick_col(metrics, ["baseline_wape_pct", "baseline_wape", "naive_wape"])
        m_act = pick_col(metrics, ["actual_total", "total_actual", "test_actual_total", "actual_sum"])

        mdf = metrics.copy()
        if selected_fam != "All Categories" and m_fam:
            mdf = mdf[mdf[m_fam].astype(str) == selected_fam]

        if not mdf.empty and m_wape:
            wv = to_num(mdf[m_wape])
            if m_act and selected_fam == "All Categories" and to_num(mdf[m_act]).sum() > 0:
                av = to_num(mdf[m_act]).fillna(0.0)
                wape_val = safe_div((wv.fillna(0.0) * av).sum(), av.sum())
                base_val = safe_div((to_num(mdf[m_base]).fillna(0.0) * av).sum(), av.sum()) if m_base else None
            else:
                wape_val = float(wv.mean())
                base_val = float(to_num(mdf[m_base]).mean()) if m_base else None

            if wape_val <= 1.0 and wv.max() <= 1.0:
                wape_val *= 100.0
                if base_val is not None:
                    base_val *= 100.0

            err_str = f"{wape_val:.1f}%"
            if base_val is not None:
                err_delta = f"{wape_val - base_val:+.1f} pts vs baseline"

    store_count = len(stores) if not stores.empty else 0
    state_col = pick_col(stores, ["state", "region", "province"])
    state_count = int(stores[state_col].nunique()) if state_col and not stores.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Next 16 Days", f"{fmt_units(next_16)} units", delta=f"{chg_pct:+.1f}% vs last 16 days")
    k2.metric("Last 16 Days", f"{fmt_units(prior_16)} units")
    k3.metric("Forecast Error", err_str, delta=err_delta, delta_color="inverse")
    k4.metric("Total Stores", f"{store_count} stores", delta=f"{state_count} states" if state_count else None, delta_color="off")

    st.subheader("Sales Forecast")
    if not sd_sel.empty or not fc_sel.empty:
        hist_90 = sd_sel.tail(90).copy() if not sd_sel.empty else pd.DataFrame()
        fig_fc = go.Figure()

        if not hist_90.empty:
            fig_fc.add_trace(go.Scatter(x=hist_90["_date"], y=hist_90["_sales"], name="Actual Sales", mode="lines", line=dict(color=BLUE, width=2)))

        if not fc_sel.empty:
            fx = fc_sel["_date"].tolist()
            fy = fc_sel["_pred"].tolist()
            fl = fc_sel["_low"].tolist()
            fh = fc_sel["_high"].tolist()

            if not hist_90.empty:
                fx = [hist_90["_date"].iloc[-1]] + fx
                fy = [hist_90["_sales"].iloc[-1]] + fy

            fig_fc.add_trace(
                go.Scatter(
                    x=fc_sel["_date"].tolist() + fc_sel["_date"].tolist()[::-1],
                    y=fh + fl[::-1],
                    fill="toself",
                    fillcolor="rgba(25, 169, 150, 0.22)",
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    name="Expected Range",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=fx,
                    y=fy,
                    name="Forecast",
                    mode="lines+markers",
                    line=dict(color=TEAL, width=2.3, dash="dash"),
                    marker=dict(size=4),
                )
            )

        st.plotly_chart(style_fig(fig_fc, height=370, yaxis_title="Units Sold"), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fastest-Growing Categories")
        if not sd.empty and not fc.empty:
            last_dates = sorted(sd["_date"].dropna().unique())[-16:]
            prior_by_fam = sd[sd["_date"].isin(last_dates)].groupby("_family")["_sales"].sum()
            fc_by_fam = fc.groupby("_family")["_pred"].sum()
            growth = pd.DataFrame({"Prior": prior_by_fam, "Forecast": fc_by_fam}).dropna()
            growth = growth[growth["Prior"] > 0].copy()
            growth["Growth %"] = ((growth["Forecast"] - growth["Prior"]) / growth["Prior"]) * 100.0
            growth.index.name = "Category"
            top_g = growth.sort_values("Growth %", ascending=False).head(10).reset_index()
            top_g = top_g.sort_values("Growth %", ascending=True)
            fig_gr = px.bar(
                top_g,
                x="Growth %",
                y="Category",
                orientation="h",
                text=top_g["Growth %"].map(lambda v: f"{v:+.1f}%"),
                color_discrete_sequence=[TEAL],
            )
            fig_gr.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(style_fig(fig_gr, height=340, xaxis_title="Change vs Last 16 Days (%)", show_legend=False), use_container_width=True)
        else:
            st.info("Category growth comparison is unavailable.")

    with c2:
        st.subheader("Stores by State")
        if not stores.empty and state_col:
            sc_df = stores[state_col].value_counts().head(10).rename_axis("State").reset_index(name="Stores").sort_values("Stores", ascending=True)
            fig_st = px.bar(sc_df, x="Stores", y="State", orientation="h", text="Stores", color_discrete_sequence=[BLUE])
            fig_st.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(style_fig(fig_st, height=340, xaxis_title="Stores", show_legend=False), use_container_width=True)
        else:
            st.info("Store location data is unavailable.")

    st.caption("Unit sales from 2013–2017 store records and 16-day forecasts.")


# ---------------------------------------------------------------------------
# Left Sidebar Navigation & Sales Filters
# ---------------------------------------------------------------------------
sales_df = None
sales_filters = None

with st.sidebar:
    st.markdown("### Retail Sales Dashboard")
    page = st.radio(
        "Pages",
        [
            "Sales Performance",
            "Inventory Analysis",
            "Promotion ROI",
            "Sales Forecasting",
        ],
        label_visibility="collapsed",
    )

    if page == "Sales Performance":
        raw_sales = load_table("promo_roi_clean", CLEAN_PROMO_CSV)
        if not raw_sales.empty:
            sales_df = prepare_sales_df(raw_sales)
            _, _, period_options = get_sales_period_options(sales_df)

            st.divider()
            st.markdown("**Sales Filters**")
            selected_period = st.selectbox("Period", period_options, index=0, key="sales_period")
            selected_cat = st.selectbox(
                "Category",
                ["All"] + sorted(sales_df["_category"].unique().tolist()),
                index=0,
                key="sales_category",
            )
            selected_ret = st.selectbox(
                "Retailer",
                ["All"] + sorted(sales_df["_retailer"].unique().tolist()),
                index=0,
                key="sales_retailer",
            )
            selected_reg = st.selectbox(
                "Region",
                ["All"] + sorted(sales_df["_region"].unique().tolist()),
                index=0,
                key="sales_region",
            )
            sales_filters = (selected_period, selected_cat, selected_ret, selected_reg)

if page == "Sales Performance":
    render_sales_performance(sales_df=sales_df, filters=sales_filters)
elif page == "Inventory Analysis":
    render_inventory_analysis()
elif page == "Promotion ROI":
    render_promotion_roi()
elif page == "Sales Forecasting":
    render_sales_forecasting()