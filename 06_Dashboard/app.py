from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Retail Performance Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= VISUAL PALETTE =================
NAVY = "#1B365D"
TEAL = "#0D9488"
CORAL = "#E07A5F"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"

# Subtle polish for clean executive presentation
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(100, 116, 139, 0.08);
            border: 1px solid rgba(100, 116, 139, 0.18);
            padding: 14px 16px;
            border-radius: 10px;
        }
        div[data-testid="stMetricLabel"] p { font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ================= PATHS & DATA LOADING =================
BASE_DIR = Path(__file__).resolve().parent.parent


def find_folder(base: Path, keyword: str, fallback: str) -> Path:
    matches = [p for p in base.iterdir() if p.is_dir() and keyword in p.name.lower()]
    return matches[0] if matches else base / fallback


CLEAN_DIR = BASE_DIR / "01_Dataset" / "Cleaned_Dataset"
DB_PATH = BASE_DIR / "sales_analytics.db"
FORECAST_OUT_DIR = BASE_DIR / "04_Sales_Forecasting" / "Sales_Forecasting_Output"
PROMOTION_OUT_DIR = BASE_DIR / "05_Promotion_Optimisation" / "Promotion_Output"


def get_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load_db_table(db_path_str: str, table_name: str, mtime: float) -> pd.DataFrame:
    db_path = Path(db_path_str)
    if not db_path.exists():
        return pd.DataFrame()
    con = sqlite3.connect(db_path)
    try:
        exists = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        if not exists:
            return pd.DataFrame()
        return pd.read_sql_query(f'SELECT * FROM "{table_name}"', con)
    finally:
        con.close()


@st.cache_data
def load_csv_file(csv_path_str: str, mtime: float) -> pd.DataFrame:
    csv_path = Path(csv_path_str)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def load_table(table_name: str) -> pd.DataFrame:
    return load_db_table(str(DB_PATH), table_name, get_mtime(DB_PATH))


def load_output_csv(filename: str) -> pd.DataFrame:
    p = FORECAST_OUT_DIR / filename
    return load_csv_file(str(p), get_mtime(p))


def to_num(df: pd.DataFrame, cols: list[str], fill_zero: bool = False) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
            if fill_zero:
                out[c] = out[c].fillna(0.0)
    return out


def safe_div(num, den) -> np.ndarray:
    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(den, dtype=float)
    return np.divide(num_arr, den_arr, out=np.zeros_like(num_arr, dtype=float), where=den_arr != 0)


def fmt_money(val: float, symbol: str = "$") -> str:
    sign = "-" if val < 0 else ""
    av = abs(float(val))
    if av >= 1_000_000_000:
        return f"{sign}{symbol}{av / 1_000_000_000:,.2f}B"
    if av >= 1_000_000:
        return f"{sign}{symbol}{av / 1_000_000:,.2f}M"
    if av >= 100_000:
        return f"{sign}{symbol}{av / 1_000:,.1f}K"
    return f"{sign}{symbol}{av:,.2f}"


def fmt_units(val: float) -> str:
    av = abs(float(val))
    sign = "-" if val < 0 else ""
    if av >= 1_000_000_000:
        return f"{sign}{av / 1_000_000_000:,.2f}B"
    if av >= 1_000_000:
        return f"{sign}{av / 1_000_000:,.2f}M"
    if av >= 100_000:
        return f"{sign}{av / 1_000:,.1f}K"
    return f"{sign}{av:,.0f}"


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        hovermode="x unified",
    )
    return fig


if not DB_PATH.exists():
    st.error("Retail analytics data could not be located. Please check the project folder structure.")
    st.stop()

# Load all underlying team datasets seamlessly
promo_df = load_table("promo_roi_clean")
sales_df = load_table("store_sales_daily")
stores_df = load_table("stores")
inv_df = load_table("inventory_clean")
macro_df = load_table("opendosm_market")

db_fc_df = load_table("demand_forecasts")
fc_df = db_fc_df.copy() if not db_fc_df.empty else load_output_csv("demand_forecasts.csv")
fc_metrics_df = load_output_csv("forecast_metrics.csv")
alerts_df = load_output_csv("stockout_alerts.csv")

opt_profit_df = load_table("promo_profit_recommendations")
opt_roi_df = load_table("promo_roi_recommendations")
opt_scenarios_df = load_table("promo_monthly_scenarios")
opt_portfolio_df = load_table("promo_portfolio_summary")
opt_alt_months_df = load_table("promo_alternative_months")
opt_metrics_df = load_table("promo_model_metrics")
opt_hist_monthly_df = load_table("promo_historical_monthly")
opt_sim_monthly_df = load_table("promo_monthly_summary")
has_opt_model = (not opt_profit_df.empty) and (not opt_roi_df.empty)

# ================= PREPROCESS =================
if not promo_df.empty:
    promo_df["week_start"] = pd.to_datetime(promo_df["week_start"], errors="coerce")
    promo_df = to_num(
        promo_df,
        [
            "promo_flag", "actual_units", "baseline_units", "unit_cost", "discount_pct",
            "uplift_pct", "baseline_revenue", "actual_revenue",
            "baseline_gross_profit", "gross_profit_before_promo_cost",
            "promo_cost", "incremental_profit_after_promo_cost", "promo_roi",
        ],
        fill_zero=True,
    )
    promo_df["product_cost"] = promo_df["actual_units"] * promo_df["unit_cost"]
    promo_df["total_cost"] = promo_df["product_cost"] + promo_df["promo_cost"]
    promo_df["net_profit"] = promo_df["gross_profit_before_promo_cost"] - promo_df["promo_cost"]
    promo_df["month_start"] = promo_df["week_start"].dt.to_period("M").dt.to_timestamp()

if not inv_df.empty:
    inv_df["date"] = pd.to_datetime(inv_df["date"], errors="coerce")
    inv_df = to_num(inv_df, ["inventory_level", "units_sold", "units_ordered", "price", "revenue", "stock_gap"], fill_zero=True)

if not alerts_df.empty:
    alerts_df = to_num(
        alerts_df,
        ["daily_demand", "stock_on_hand", "reorder_point", "days_of_cover", "suggested_order"],
        fill_zero=True,
    )
    if not inv_df.empty:
        inv_meta = (
            inv_df.sort_values("date")
            .drop_duplicates(subset=["store_id", "product_id"], keep="last")[
                ["store_id", "product_id", "category", "region", "price"]
            ]
        )
        alerts_df = alerts_df.merge(inv_meta, on=["store_id", "product_id"], how="left")
        alerts_df["est_restock_cost"] = alerts_df["suggested_order"] * alerts_df["price"].fillna(0.0)
    else:
        alerts_df["est_restock_cost"] = 0.0

if not sales_df.empty:
    sales_df["date"] = pd.to_datetime(sales_df["date"], errors="coerce")
    sales_df = to_num(sales_df, ["total_sales", "avg_store_sales", "promo_store_count"], fill_zero=True)

if not fc_df.empty:
    fc_df["forecast_date"] = pd.to_datetime(fc_df["forecast_date"], errors="coerce")
    fc_df = to_num(fc_df, ["predicted_sales", "lower_ci", "upper_ci"], fill_zero=True)

if not fc_metrics_df.empty:
    fc_metrics_df = to_num(fc_metrics_df, ["wape_pct", "baseline_wape_pct", "actual_total"])

if not macro_df.empty:
    macro_df["date"] = pd.to_datetime(macro_df["date"], errors="coerce")
    macro_df = to_num(
        macro_df,
        ["retail_sales_rm_mil", "volume_index", "volume_index_sa", "growth_mom_pct", "growth_yoy_pct"],
    )
    macro_df["retail_sales_rm_bil"] = macro_df["retail_sales_rm_mil"] / 1000.0

opt_num_cols = [
    "month_number", "discount_pct", "expected_uplift", "baseline_revenue", "expected_revenue",
    "incremental_revenue", "estimated_promo_cost", "expected_incremental_profit", "projected_roi",
    "expected_gross_margin",
]
opt_profit_df = to_num(opt_profit_df, opt_num_cols)
opt_roi_df = to_num(opt_roi_df, opt_num_cols)
opt_scenarios_df = to_num(opt_scenarios_df, opt_num_cols)
opt_portfolio_df = to_num(
    opt_portfolio_df,
    ["promoted_products", "baseline_revenue", "expected_revenue", "incremental_revenue", "revenue_growth", "promotion_cost", "incremental_profit", "portfolio_roi"],
)
opt_alt_months_df = to_num(opt_alt_months_df, ["alternative_profit", "profit_difference"])
opt_metrics_df = to_num(opt_metrics_df, ["r2", "mae", "rmse"])
opt_hist_monthly_df = to_num(opt_hist_monthly_df, ["month_number", "aggregate_roi", "total_incremental_profit", "avg_uplift"])
opt_sim_monthly_df = to_num(opt_sim_monthly_df, ["month_number", "avg_incremental_profit", "avg_projected_roi", "avg_expected_uplift"])

# ================= MINIMAL SIDEBAR FILTERS =================
st.sidebar.title("Sales Filters")
st.sidebar.caption("Applies to **1. Sales Performance**.")

p_filt = promo_df.copy()
if not p_filt.empty:
    valid_dates = p_filt["week_start"].dropna()
    min_d, max_d = valid_dates.min().date(), valid_dates.max().date()
    picked = st.sidebar.date_input("Period", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(picked, (list, tuple)) and len(picked) == 2:
        p_filt = p_filt[
            (p_filt["week_start"] >= pd.to_datetime(picked[0]))
            & (p_filt["week_start"] <= pd.to_datetime(picked[1]))
        ]

    cats = sorted(promo_df["category"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", cats, default=cats)
    p_filt = p_filt[p_filt["category"].isin(sel_cats)]

    accts = sorted(promo_df["account"].dropna().unique().tolist())
    sel_accts = st.sidebar.multiselect("Retailer Account", accts, default=accts)
    p_filt = p_filt[p_filt["account"].isin(sel_accts)]

    regs = sorted(promo_df["region"].dropna().unique().tolist())
    sel_regs = st.sidebar.multiselect("Region", regs, default=regs)
    p_filt = p_filt[p_filt["region"].isin(sel_regs)]

# ================= HEADER =================
st.title("Retail Performance Dashboard")
st.caption("Executive overview of revenue, profit, inventory, promotions, demand outlook, and Malaysia market trends.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Sales Performance",
    "2. Inventory Analysis",
    "3. Promotion ROI",
    "4. Sales Forecasting",
    "5. Market Overview",
])

# ================= TAB 1: SALES PERFORMANCE =================
with tab1:
    if p_filt.empty:
        st.info("No sales records match your current filter selection. Please pick at least one category, retailer, and region in the sidebar.")
    else:
        tot_rev = float(p_filt["actual_revenue"].sum())
        base_rev = float(p_filt["baseline_revenue"].sum())
        tot_product_cost = float(p_filt["product_cost"].sum())
        tot_promo_cost = float(p_filt["promo_cost"].sum())
        tot_cost = float(p_filt["total_cost"].sum())
        tot_profit = float(p_filt["net_profit"].sum())
        base_profit = float(p_filt["baseline_gross_profit"].sum())

        margin_pct = (tot_profit / tot_rev * 100) if tot_rev > 0 else 0.0
        cost_pct = (tot_cost / tot_rev * 100) if tot_rev > 0 else 0.0
        rev_vs_base = ((tot_rev - base_rev) / base_rev * 100) if base_rev > 0 else 0.0
        profit_vs_base = ((tot_profit - base_profit) / base_profit * 100) if base_profit > 0 else 0.0

        # Quick executive takeaway
        top_cat_row = p_filt.groupby("category", as_index=False)["actual_revenue"].sum().sort_values("actual_revenue", ascending=False).iloc[0]
        top_cat_share = (top_cat_row["actual_revenue"] / tot_rev * 100) if tot_rev > 0 else 0.0
        st.info(
            f"**Executive Highlight:** Total incoming revenue reached **{fmt_money(tot_rev)}**, generating **{fmt_money(tot_profit)}** "
            f"in net profit (**{margin_pct:.1f}%** margin). **{top_cat_row['category']}** leads sales at **{top_cat_share:.1f}%** of revenue."
        )

        # Row 1: Headline Business KPIs
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Revenue", fmt_money(tot_rev), f"{rev_vs_base:+.1f}% vs regular baseline", help="Total money coming in from sales.")
        k2.metric("Net Profit", fmt_money(tot_profit), f"{profit_vs_base:+.1f}% vs baseline profit", help="Revenue minus product cost and promotion spending.")
        k3.metric("Total Cost", fmt_money(tot_cost), f"{cost_pct:.1f}% of revenue", delta_color="inverse", help="Product cost plus promotion spending.")
        k4.metric("Profit Margin", f"{margin_pct:.1f}%", help="Share of every dollar earned kept as profit.")
        k5.metric("Promotion Spend", fmt_money(tot_promo_cost), f"Product cost: {fmt_money(tot_product_cost)}", delta_color="off")

        # Monthly Revenue, Cost & Profit Time Series
        st.subheader("Monthly Revenue, Cost & Profit Trend")
        ts = (
            p_filt.dropna(subset=["month_start"])
            .groupby("month_start", as_index=False)[["actual_revenue", "total_cost", "net_profit"]]
            .sum()
            .sort_values("month_start")
            .rename(columns={
                "month_start": "Month",
                "actual_revenue": "Revenue",
                "total_cost": "Total Cost",
                "net_profit": "Net Profit",
            })
        )
        fig_ts = px.line(
            ts,
            x="Month",
            y=["Revenue", "Total Cost", "Net Profit"],
            markers=True,
            color_discrete_map={"Revenue": NAVY, "Total Cost": CORAL, "Net Profit": TEAL},
            labels={"value": "Amount ($)", "Month": ""},
        )
        fig_ts.update_yaxes(tickprefix="$")
        st.plotly_chart(style_fig(fig_ts, height=370), width="stretch")

        # Category Breakdown + Cost Mix
        left, right = st.columns([1.45, 1])
        with left:
            st.subheader("Sales Breakdown by Category")
            cat_df = (
                p_filt.groupby("category", as_index=False)[["actual_revenue", "total_cost", "net_profit"]]
                .sum()
                .rename(columns={
                    "category": "Category",
                    "actual_revenue": "Revenue",
                    "total_cost": "Total Cost",
                    "net_profit": "Net Profit",
                })
                .sort_values("Revenue", ascending=False)
            )
            cat_df["Margin %"] = (safe_div(cat_df["Net Profit"], cat_df["Revenue"]) * 100).round(1)
            fig_cat = px.bar(
                cat_df,
                x="Category",
                y=["Revenue", "Total Cost", "Net Profit"],
                barmode="group",
                color_discrete_map={"Revenue": NAVY, "Total Cost": CORAL, "Net Profit": TEAL},
                labels={"value": "Amount ($)", "Category": ""},
            )
            fig_cat.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_cat, height=360), width="stretch")

        with right:
            st.subheader("Where Costs Go")
            cost_mix = pd.DataFrame([
                {"Cost Type": "Product Cost", "Amount": tot_product_cost},
                {"Cost Type": "Promotion Spend", "Amount": tot_promo_cost},
            ])
            fig_donut = px.pie(
                cost_mix,
                names="Cost Type",
                values="Amount",
                hole=0.52,
                color_discrete_sequence=[NAVY, CORAL],
            )
            fig_donut.update_traces(textinfo="percent+label", hovertemplate="%{label}: $%{value:,.0f}<extra></extra>")
            fig_donut.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
            st.plotly_chart(fig_donut, width="stretch")

        # Retailer & Region Breakdown + Category Summary Table
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Revenue & Profit by Retailer")
            acc_df = (
                p_filt.groupby("account", as_index=False)[["actual_revenue", "net_profit"]]
                .sum()
                .rename(columns={"account": "Retailer", "actual_revenue": "Revenue", "net_profit": "Net Profit"})
                .sort_values("Revenue", ascending=False)
            )
            fig_acc = px.bar(
                acc_df, x="Retailer", y=["Revenue", "Net Profit"], barmode="group",
                color_discrete_map={"Revenue": NAVY, "Net Profit": TEAL},
                labels={"value": "Amount ($)", "Retailer": ""},
            )
            fig_acc.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_acc, height=320), width="stretch")

        with c2:
            st.subheader("Revenue & Profit by Region")
            reg_df = (
                p_filt.groupby("region", as_index=False)[["actual_revenue", "net_profit"]]
                .sum()
                .rename(columns={"region": "Region", "actual_revenue": "Revenue", "net_profit": "Net Profit"})
                .sort_values("Revenue", ascending=False)
            )
            fig_reg = px.bar(
                reg_df, x="Region", y=["Revenue", "Net Profit"], barmode="group",
                color_discrete_map={"Revenue": NAVY, "Net Profit": TEAL},
                labels={"value": "Amount ($)", "Region": ""},
            )
            fig_reg.update_yaxes(tickprefix="$")
            st.plotly_chart(style_fig(fig_reg, height=320), width="stretch")

        st.subheader("Category Summary Table")
        st.dataframe(
            cat_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Revenue": st.column_config.NumberColumn(format="$%,.0f"),
                "Total Cost": st.column_config.NumberColumn(format="$%,.0f"),
                "Net Profit": st.column_config.NumberColumn(format="$%,.0f"),
                "Margin %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        st.caption("Sales currency shown in dataset dollar values ($). Dates reflect full 2025 retail trading weeks.")

# ================= TAB 2: INVENTORY ANALYSIS =================
with tab2:
    if inv_df.empty and alerts_df.empty:
        st.info("Inventory data is currently unavailable.")
    else:
        inv_rev = float(inv_df["revenue"].sum()) if not inv_df.empty else 0.0
        units_sold = float(inv_df["units_sold"].sum()) if not inv_df.empty else 0.0
        n_alerts = len(alerts_df)
        n_crit = int(alerts_df["status"].astype(str).str.upper().str.contains("CRITICAL").sum()) if (not alerts_df.empty and "status" in alerts_df.columns) else 0
        restock_units = float(alerts_df["suggested_order"].sum()) if not alerts_df.empty else 0.0
        restock_cost = float(alerts_df["est_restock_cost"].sum()) if not alerts_df.empty else 0.0

        st.info(
            f"**Action Needed:** **{n_crit:,} items** are at critical stock risk (out of **{n_alerts:,}** alerts). "
            f"Ordering the suggested **{fmt_units(restock_units)} units** (~{fmt_money(restock_cost)}) protects near-term store sales."
        )

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Tracked Inventory Sales", fmt_money(inv_rev), f"{fmt_units(units_sold)} units sold", delta_color="off")
        i2.metric("Active Low-Stock Alerts", f"{n_alerts:,}")
        i3.metric("Critical Risk Items", f"{n_crit:,}")
        i4.metric("Suggested Restock Order", f"{fmt_units(restock_units)} units", f"Est. value: {fmt_money(restock_cost)}", delta_color="off")

        if not alerts_df.empty:
            a1, a2 = st.columns([1, 1.35])
            with a1:
                st.subheader("Stock Alerts by Risk Level")
                st_cnt = alerts_df["status"].astype(str).value_counts().reset_index()
                st_cnt.columns = ["Risk Level", "Items"]
                color_map = {
                    "CRITICAL": RED,
                    "HIGH": AMBER,
                    "WARNING": AMBER,
                    "LOW": TEAL,
                    "OK": TEAL,
                }
                fig_st = px.bar(
                    st_cnt,
                    x="Risk Level",
                    y="Items",
                    color="Risk Level",
                    color_discrete_map=color_map,
                    text="Items",
                )
                fig_st.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
                st.plotly_chart(fig_st, width="stretch")

            with a2:
                st.subheader("Suggested Restock Units by Category")
                if "category" in alerts_df.columns and alerts_df["category"].notna().any():
                    ord_cat = (
                        alerts_df.groupby("category", as_index=False)["suggested_order"]
                        .sum()
                        .rename(columns={"category": "Category", "suggested_order": "Suggested Units"})
                        .sort_values("Suggested Units", ascending=True)
                    )
                    fig_ord = px.bar(
                        ord_cat,
                        x="Suggested Units",
                        y="Category",
                        orientation="h",
                        color_discrete_sequence=[NAVY],
                        labels={"Category": ""},
                    )
                    fig_ord.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
                    st.plotly_chart(fig_ord, width="stretch")

            st.subheader("Top Priority Restock List")
            alert_cols = [c for c in ["store_id", "product_id", "category", "region", "stock_on_hand", "days_of_cover", "stockout_date", "status", "suggested_order", "est_restock_cost"] if c in alerts_df.columns]
            top_alerts = (
                alerts_df.sort_values(["days_of_cover", "suggested_order"], ascending=[True, False])[alert_cols]
                .rename(columns={
                    "store_id": "Store",
                    "product_id": "Product",
                    "category": "Category",
                    "region": "Region",
                    "stock_on_hand": "On Hand",
                    "days_of_cover": "Days Left",
                    "stockout_date": "Est. Stockout",
                    "status": "Risk Level",
                    "suggested_order": "Order Qty",
                    "est_restock_cost": "Est. Value ($)",
                })
            )
            st.dataframe(
                top_alerts,
                hide_index=True,
                width="stretch",
                column_config={
                    "Days Left": st.column_config.NumberColumn(format="%.1f"),
                    "Order Qty": st.column_config.NumberColumn(format="%,.0f"),
                    "Est. Value ($)": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )

        if not inv_df.empty:
            st.subheader("Inventory Sales Performance")
            b1, b2, b3 = st.columns(3)
            cat_i = inv_df.groupby("category", as_index=False)["revenue"].sum().sort_values("revenue", ascending=True)
            f_b1 = px.bar(cat_i, x="revenue", y="category", orientation="h", title="Revenue by Category", color_discrete_sequence=[NAVY], labels={"revenue": "Revenue ($)", "category": ""})
            f_b1.update_xaxes(tickprefix="$")
            f_b1.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            b1.plotly_chart(f_b1, width="stretch")

            reg_i = inv_df.groupby("region", as_index=False)["revenue"].sum().sort_values("revenue", ascending=True)
            f_b2 = px.bar(reg_i, x="revenue", y="region", orientation="h", title="Revenue by Region", color_discrete_sequence=[TEAL], labels={"revenue": "Revenue ($)", "region": ""})
            f_b2.update_xaxes(tickprefix="$")
            f_b2.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            b2.plotly_chart(f_b2, width="stretch")

            sea_i = inv_df.groupby("seasonality", as_index=False)["units_sold"].sum().sort_values("units_sold", ascending=False)
            f_b3 = px.bar(sea_i, x="seasonality", y="units_sold", title="Units Sold by Season", color_discrete_sequence=[CORAL], labels={"units_sold": "Units Sold", "seasonality": ""})
            f_b3.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            b3.plotly_chart(f_b3, width="stretch")
        st.caption("Store inventory dataset covers 2022–2024 daily stock records in dollar values ($).")

# ================= TAB 3: PROMOTION ROI =================
with tab3:
    if has_opt_model:
        # Single clean strategy toggle for executive decision
        goal = st.radio(
            "Choose Promotion Goal",
            ["Maximize Extra Profit", "Maximize Return (ROI)"],
            horizontal=True,
        )
        if goal == "Maximize Extra Profit":
            recs = opt_profit_df.copy()
            sort_col = "expected_incremental_profit"
            is_profit_goal = True
        else:
            recs = opt_roi_df.copy()
            sort_col = "projected_roi"
            is_profit_goal = False

        inc_rev = float(recs["incremental_revenue"].sum())
        promo_spend = float(recs["estimated_promo_cost"].sum())
        inc_profit = float(recs["expected_incremental_profit"].sum())
        port_roi = (inc_profit / promo_spend) if promo_spend > 0 else 0.0
        n_promoted = int((recs["promo_type"] != "No Promotion").sum())
        n_skip = int((recs["promo_type"] == "No Promotion").sum())

        best_row = recs[recs["promo_type"] != "No Promotion"].sort_values(sort_col, ascending=False).iloc[0]
        skip_names = ", ".join(recs[recs["promo_type"] == "No Promotion"]["product"].astype(str).tolist())

        st.info(
            f"**Top Recommendation:** Under **{goal}**, run **{best_row['promo_type']} ({best_row['discount_pct']*100:.0f}% off)** "
            f"on **{best_row['product']}** in **{best_row['month_name']}**. "
            + (f"Hold back promotions on **{skip_names}** (not profitable to discount)." if n_skip > 0 else "Every product has a profitable plan.")
        )

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Extra Revenue", fmt_money(inc_rev))
        p2.metric("Expected Promo Cost", fmt_money(promo_spend))
        p3.metric("Extra Net Profit", fmt_money(inc_profit))
        p4.metric("Overall Return (ROI)", f"{port_roi:.2f}x", help="Extra profit earned per $1 spent on promotions.")
        p5.metric("Products to Promote", f"{n_promoted} of {len(recs)}", f"{n_skip} held at regular price", delta_color="off")

        # Portfolio comparison + Historical Performance by Promo Type
        l_col, r_col = st.columns([1.15, 1])
        with l_col:
            st.subheader("Compare Both Goals Side by Side")
            if not opt_portfolio_df.empty:
                pf_plot = opt_portfolio_df.copy()
                pf_plot["Goal"] = pf_plot["objective"].replace({
                    "Maximum Incremental Profit": "Maximize Extra Profit",
                    "Maximum Promotion ROI": "Maximize Return (ROI)",
                })
                pf_plot = pf_plot.rename(columns={
                    "incremental_revenue": "Extra Revenue",
                    "promotion_cost": "Promo Cost",
                    "incremental_profit": "Extra Profit",
                })
                fig_pf = px.bar(
                    pf_plot,
                    x="Goal",
                    y=["Extra Revenue", "Promo Cost", "Extra Profit"],
                    barmode="group",
                    color_discrete_map={"Extra Revenue": NAVY, "Promo Cost": CORAL, "Extra Profit": TEAL},
                    labels={"value": "Amount ($)", "Goal": ""},
                )
                fig_pf.update_yaxes(tickprefix="$")
                st.plotly_chart(style_fig(fig_pf, height=350), width="stretch")

        with r_col:
            st.subheader("Past ROI by Promotion Type")
            if not promo_df.empty:
                act_h = promo_df[promo_df["promo_flag"] > 0]
                pt_df = (
                    act_h.groupby("promo_type", as_index=False)
                    .agg(promo_cost=("promo_cost", "sum"), inc_profit=("incremental_profit_after_promo_cost", "sum"))
                )
                pt_df["ROI (x)"] = safe_div(pt_df["inc_profit"], pt_df["promo_cost"]).round(2)
                pt_df = pt_df.sort_values("ROI (x)", ascending=True)
                fig_pt = px.bar(
                    pt_df,
                    x="ROI (x)",
                    y="promo_type",
                    orientation="h",
                    color_discrete_sequence=[TEAL],
                    labels={"promo_type": "", "ROI (x)": "Profit Earned per $1 Spent"},
                )
                fig_pt.update_layout(height=350, margin=dict(l=10, r=10, t=42, b=10))
                st.plotly_chart(fig_pt, width="stretch")

        # Recommended Action Table (with backup month included cleanly when Profit goal active)
        st.subheader(f"Recommended Promotion Plan — {goal}")
        show_df = recs.copy()
        if is_profit_goal and not opt_alt_months_df.empty:
            alt_map = opt_alt_months_df[["product", "alternative_month"]].rename(columns={"alternative_month": "backup_month"})
            show_df = show_df.merge(alt_map, on="product", how="left")
            show_df["backup_month"] = show_df["backup_month"].fillna("—")
        else:
            show_df["backup_month"] = "—"

        show_df["Discount %"] = (show_df["discount_pct"] * 100).round(0)
        show_df["Est. Sales Lift %"] = (show_df["expected_uplift"] * 100).round(1)
        display_cols = [
            "product", "category", "promo_type", "Discount %", "month_name", "backup_month",
            "Est. Sales Lift %", "expected_revenue", "estimated_promo_cost",
            "expected_incremental_profit", "projected_roi",
        ]
        disp_table = show_df[display_cols].rename(columns={
            "product": "Product",
            "category": "Category",
            "promo_type": "Best Mechanic",
            "month_name": "Best Month",
            "backup_month": "Backup Month",
            "expected_revenue": "Expected Revenue",
            "estimated_promo_cost": "Promo Cost",
            "expected_incremental_profit": "Extra Profit",
            "projected_roi": "ROI (x)",
        }).sort_values("Extra Profit", ascending=False)

        st.dataframe(
            disp_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Discount %": st.column_config.NumberColumn(format="%.0f%%"),
                "Est. Sales Lift %": st.column_config.NumberColumn(format="%+.1f%%"),
                "Expected Revenue": st.column_config.NumberColumn(format="$%,.0f"),
                "Promo Cost": st.column_config.NumberColumn(format="$%,.0f"),
                "Extra Profit": st.column_config.NumberColumn(format="$%,.0f"),
                "ROI (x)": st.column_config.NumberColumn(format="%.2fx"),
            },
        )

        # Monthly Timing + Risk vs Reward Scatter
        t_left, t_right = st.columns(2)
        with t_left:
            st.subheader("Expected Profit by Campaign Month")
            if not opt_sim_monthly_df.empty:
                sm = opt_sim_monthly_df.sort_values("month_number")
                fig_sm = px.bar(
                    sm,
                    x="month_name",
                    y="avg_incremental_profit",
                    category_orders={"month_name": sm["month_name"].tolist()},
                    color_discrete_sequence=[NAVY],
                    labels={"month_name": "", "avg_incremental_profit": "Avg. Extra Profit ($)"},
                )
                fig_sm.update_yaxes(tickprefix="$")
                fig_sm.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_sm, width="stretch")

        with t_right:
            st.subheader("Cost vs. Extra Profit Across All Tested Options")
            if not opt_scenarios_df.empty:
                fig_sc = px.scatter(
                    opt_scenarios_df,
                    x="estimated_promo_cost",
                    y="expected_incremental_profit",
                    color="profitability_status",
                    color_discrete_map={"Profitable": TEAL, "Unprofitable": RED, "Break-even": SLATE},
                    hover_data=["product", "month_name", "promo_type", "discount_pct"],
                    labels={
                        "estimated_promo_cost": "Promo Cost ($)",
                        "expected_incremental_profit": "Extra Profit ($)",
                        "profitability_status": "Outcome",
                    },
                )
                fig_sc.add_hline(y=0, line_dash="dash", line_color=SLATE)
                fig_sc.update_xaxes(tickprefix="$")
                fig_sc.update_yaxes(tickprefix="$")
                fig_sc.update_layout(height=340, margin=dict(l=10, r=10, t=35, b=10), legend=dict(orientation="h", y=1.08, title_text=""))
                st.plotly_chart(fig_sc, width="stretch")

        # Plain-English footnote instead of ML jargon
        if not opt_metrics_df.empty and pd.notna(opt_metrics_df["r2"].iloc[0]):
            r2_pct = float(opt_metrics_df["r2"].iloc[0]) * 100
            st.caption(
                f"Recommendations are tested across {len(opt_scenarios_df):,} historical campaign scenarios; "
                f"the uplift model explains {r2_pct:.1f}% of past promotion sales-lift variation. Currency shown in $."
            )
    elif not promo_df.empty:
        st.info("Showing past promotion results (optimization plan has not been generated yet).")
        act_p = promo_df[promo_df["promo_flag"] > 0]
        pt_df = (
            act_p.groupby("promo_type", as_index=False)
            .agg(promo_cost=("promo_cost", "sum"), inc_profit=("incremental_profit_after_promo_cost", "sum"))
        )
        pt_df["ROI (x)"] = safe_div(pt_df["inc_profit"], pt_df["promo_cost"]).round(2)
        st.dataframe(pt_df, hide_index=True, width="stretch")
    else:
        st.info("Promotion data is currently unavailable.")

# ================= TAB 4: SALES FORECASTING =================
with tab4:
    if sales_df.empty:
        st.info("Historical sales forecasting data is currently unavailable.")
    else:
        fams = ["All Categories"] + sorted(sales_df["family"].dropna().unique().tolist())
        sel_fam = st.selectbox("Select Product Category to Inspect", fams)

        h_df = sales_df if sel_fam == "All Categories" else sales_df[sales_df["family"] == sel_fam]
        f_sub = fc_df if sel_fam == "All Categories" else (fc_df[fc_df["family"] == sel_fam] if not fc_df.empty else pd.DataFrame())

        h_daily = h_df.groupby("date", as_index=False)["total_sales"].sum().sort_values("date")
        f_daily = (
            f_sub.groupby("forecast_date", as_index=False)[["predicted_sales", "lower_ci", "upper_ci"]]
            .sum()
            .sort_values("forecast_date")
            if not f_sub.empty
            else pd.DataFrame()
        )

        fc_total = float(f_daily["predicted_sales"].sum()) if not f_daily.empty else 0.0
        last_actual_date = h_daily["date"].max()
        prior_16 = float(h_daily[h_daily["date"] >= last_actual_date - pd.Timedelta(days=15)]["total_sales"].sum())
        fc_delta = ((fc_total - prior_16) / prior_16 * 100) if prior_16 > 0 else 0.0

        # Friendly plain-English accuracy metric
        if not fc_metrics_df.empty:
            mrow = fc_metrics_df if sel_fam == "All Categories" else fc_metrics_df[fc_metrics_df["family"] == sel_fam]
            err_pct = float(mrow["wape_pct"].mean()) if not mrow.empty else float(fc_metrics_df["wape_pct"].mean())
            base_err_pct = float(mrow["baseline_wape_pct"].mean()) if not mrow.empty else float(fc_metrics_df["baseline_wape_pct"].mean())
            err_label = f"{err_pct:.1f}%"
            err_delta = f"{err_pct - base_err_pct:+.1f} pts vs simple average"
        else:
            err_label, err_delta = "N/A", None

        st.info(
            f"**16-Day Outlook ({sel_fam}):** Demand is expected to reach **{fmt_units(fc_total)} units** "
            f"(**{fc_delta:+.1f}%** compared to the prior 16 days)."
        )

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Next 16-Day Forecast", f"{fmt_units(fc_total)} units", f"{fc_delta:+.1f}% vs prior 16 days")
        f2.metric("Prior 16-Day Actual", f"{fmt_units(prior_16)} units")
        f3.metric("Avg. Forecast Error", err_label, err_delta, delta_color="inverse", help="Lower percentage means tighter historical predictions.")
        f4.metric("Retail Store Network", f"{len(stores_df):,} stores", f"{stores_df['state'].nunique()} states" if (not stores_df.empty and "state" in stores_df.columns) else None, delta_color="off")

        # Seamless Actual vs Forecast Chart (last 90 days + 16-day outlook)
        st.subheader(f"Actual Sales vs. 16-Day Forecast — {sel_fam}")
        h_recent = h_daily[h_daily["date"] >= last_actual_date - pd.Timedelta(days=90)]

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=h_recent["date"], y=h_recent["total_sales"],
            mode="lines", name="Actual Sales", line=dict(color=NAVY, width=2.2),
        ))
        if not f_daily.empty:
            fig_fc.add_trace(go.Scatter(
                x=f_daily["forecast_date"], y=f_daily["upper_ci"],
                mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig_fc.add_trace(go.Scatter(
                x=f_daily["forecast_date"], y=f_daily["lower_ci"],
                mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor="rgba(13, 148, 136, 0.18)", name="Expected Range",
            ))
            # Bridge last actual point into forecast line for clean visual continuity
            last_pt = h_recent.iloc[-1]
            fc_x = pd.concat([pd.Series([last_pt["date"]]), f_daily["forecast_date"]], ignore_index=True)
            fc_y = pd.concat([pd.Series([last_pt["total_sales"]]), f_daily["predicted_sales"]], ignore_index=True)
            fig_fc.add_trace(go.Scatter(
                x=fc_x, y=fc_y,
                mode="lines+markers", name="Forecast",
                line=dict(color=TEAL, width=2.5, dash="dash"),
            ))
        fig_fc.update_yaxes(title_text="Units Sold")
        st.plotly_chart(style_fig(fig_fc, height=390), width="stretch")

        # Bottom row: Fastest-growing categories + Store footprint
        fc_l, fc_r = st.columns([1.25, 1])
        with fc_l:
            st.subheader("Top 10 Growing Categories (Next 16 Days)")
            if not fc_df.empty:
                prior_cat = (
                    sales_df[sales_df["date"] >= last_actual_date - pd.Timedelta(days=15)]
                    .groupby("family", as_index=False)["total_sales"].sum()
                    .rename(columns={"total_sales": "prior_sales"})
                )
                fc_cat = (
                    fc_df.groupby("family", as_index=False)["predicted_sales"].sum()
                    .rename(columns={"predicted_sales": "fc_sales"})
                )
                g_df = fc_cat.merge(prior_cat, on="family", how="left").fillna(0.0)
                g_df = g_df[g_df["prior_sales"] > 0].copy()
                g_df["Expected Growth %"] = ((g_df["fc_sales"] - g_df["prior_sales"]) / g_df["prior_sales"] * 100).round(1)
                g_top = g_df.sort_values("Expected Growth %", ascending=False).head(10).sort_values("Expected Growth %", ascending=True)
                fig_g = px.bar(
                    g_top, x="Expected Growth %", y="family", orientation="h",
                    color_discrete_sequence=[TEAL], labels={"family": ""},
                )
                fig_g.update_xaxes(ticksuffix="%")
                fig_g.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_g, width="stretch")

        with fc_r:
            st.subheader("Store Network by State (Top 10)")
            if not stores_df.empty and "state" in stores_df.columns:
                st_top = stores_df["state"].value_counts().head(10).reset_index()
                st_top.columns = ["State", "Stores"]
                fig_sn = px.bar(
                    st_top.sort_values("Stores", ascending=True),
                    x="Stores", y="State", orientation="h",
                    color_discrete_sequence=[NAVY], labels={"State": ""},
                )
                fig_sn.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_sn, width="stretch")

        st.caption("Store sales volume and 16-day forecasts are measured in units sold across 33 product categories (2013–2017 historical series).")

# ================= TAB 5: MARKET OVERVIEW (MALAYSIA OPEN DOSM) =================
with tab5:
    if macro_df.empty:
        st.info("Malaysia market overview data is currently unavailable.")
    else:
        m_valid = macro_df.dropna(subset=["date", "retail_sales_rm_bil"]).sort_values("date")
        latest = m_valid.iloc[-1]
        latest_month_str = latest["date"].strftime("%B %Y")
        sales_rm_bil = float(latest["retail_sales_rm_bil"])
        yoy_val = latest["growth_yoy_pct"]
        mom_val = latest["growth_mom_pct"]
        vol_val = latest["volume_index"]

        yoy_txt = f"{yoy_val:+.2f}%" if pd.notna(yoy_val) else "N/A"
        mom_txt = f"{mom_val:+.2f}%" if pd.notna(mom_val) else "N/A"
        vol_txt = f"{vol_val:,.1f}" if pd.notna(vol_val) else "N/A"

        st.info(
            f"**Malaysia Retail Snapshot ({latest_month_str}):** National wholesale & retail trade totaled "
            f"**RM {sales_rm_bil:,.2f} Billion** (**{yoy_txt}** vs same month last year; **{mom_txt}** vs previous month)."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Monthly Retail Sales ({latest['date'].strftime('%b %Y')})", f"RM {sales_rm_bil:,.2f}B")
        m2.metric("Year-on-Year Growth", yoy_txt)
        m3.metric("Month-on-Month Growth", mom_txt)
        m4.metric("Retail Volume Index", vol_txt, help="Tracks real physical sales volume adjusted from base year.")

        # Headline trend chart
        st.subheader("Malaysia Monthly Retail Sales Trend (RM Billion)")
        fig_ms = px.area(
            m_valid, x="date", y="retail_sales_rm_bil",
            labels={"date": "", "retail_sales_rm_bil": "Sales (RM Billion)"},
            color_discrete_sequence=[NAVY],
        )
        fig_ms.update_yaxes(tickprefix="RM ", ticksuffix="B")
        st.plotly_chart(style_fig(fig_ms, height=370), width="stretch")

        # Side-by-side Growth & Volume Index
        ml, mr = st.columns(2)
        with ml:
            st.subheader("Year-on-Year Growth (%)")
            m_yoy = macro_df.dropna(subset=["date", "growth_yoy_pct"]).sort_values("date").copy()
            m_yoy["Direction"] = np.where(m_yoy["growth_yoy_pct"] >= 0, "Growth", "Decline")
            fig_yoy = px.bar(
                m_yoy, x="date", y="growth_yoy_pct", color="Direction",
                color_discrete_map={"Growth": TEAL, "Decline": RED},
                labels={"date": "", "growth_yoy_pct": "YoY Change (%)"},
            )
            fig_yoy.add_hline(y=0, line_color=SLATE, line_width=1)
            fig_yoy.update_yaxes(ticksuffix="%")
            st.plotly_chart(style_fig(fig_yoy, height=330), width="stretch")

        with mr:
            st.subheader("Retail Volume Index (Actual vs Seasonally Adjusted)")
            m_vol = (
                macro_df.dropna(subset=["date"])
                .sort_values("date")
                .rename(columns={"volume_index": "Actual Index", "volume_index_sa": "Seasonally Adjusted"})
            )
            fig_vol = px.line(
                m_vol, x="date", y=["Actual Index", "Seasonally Adjusted"],
                color_discrete_map={"Actual Index": NAVY, "Seasonally Adjusted": CORAL},
                labels={"date": "", "value": "Index"},
            )
            st.plotly_chart(style_fig(fig_vol, height=330), width="stretch")

        st.caption("Source: Department of Statistics Malaysia (OpenDOSM) wholesale & retail trade data, displayed in Malaysian Ringgit (RM).")