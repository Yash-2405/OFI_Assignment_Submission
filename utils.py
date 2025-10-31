import pandas as pd
import os
import numpy as np

#CSV/Excel Loader
def load_csv_if_exists(path):
    try:
        if path.endswith(".xlsx"):
            return pd.read_excel(path)
        elif path.endswith(".csv"):
            return pd.read_csv(path)
        else:
            return None
    except Exception:
        return None


def load_datasets(data_dir="data"):
    """
    Loads all dataset files and normalizes column names.
    """
    files = [
        "orders", "delivery_performance", "routes_distance",
        "vehicle_fleet", "warehouse_inventory",
        "customer_feedback", "cost_breakdown"
    ]
    out = {}
    for f in files:
        csv = os.path.join(data_dir, f + ".csv")
        xlsx = os.path.join(data_dir, f + ".xlsx")
        path = csv if os.path.exists(csv) else xlsx
        df = load_csv_if_exists(path) if os.path.exists(path) else None
        if df is not None:
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        out[f] = df
    return out


# Preprocessing for Delay Prediction

def preprocess_for_prediction(orders, delivery, routes=None, costs=None):
    """
    Produces a merged dataframe with features:
    order_id, order_value, priority_code, is_delayed
    """
    if orders is None or delivery is None:
        return pd.DataFrame()

    df_o = orders.copy()
    df_d = delivery.copy()

    df_o.columns = df_o.columns.str.strip().str.lower()
    df_d.columns = df_d.columns.str.strip().str.lower()

    # Create delay flag
    if "promised_delivery_days" in df_d.columns and "actual_delivery_days" in df_d.columns:
        df_d["promised_delivery_days"] = pd.to_numeric(df_d["promised_delivery_days"], errors="coerce")
        df_d["actual_delivery_days"] = pd.to_numeric(df_d["actual_delivery_days"], errors="coerce")
        df_d["is_delayed"] = (df_d["actual_delivery_days"] > df_d["promised_delivery_days"]).astype(int)
    elif "delivery_status" in df_d.columns:
        df_d["is_delayed"] = df_d["delivery_status"].astype(str).apply(
            lambda x: 1 if str(x).lower() not in ["delivered", "on time", "ontime", "on-time"] else 0
        )
    else:
        df_d["is_delayed"] = 0

    # Merge
    if "order_id" in df_o.columns and "order_id" in df_d.columns:
        merged = pd.merge(df_o, df_d, on="order_id", how="inner")
    else:
        merged = pd.concat([df_o.reset_index(drop=True), df_d.reset_index(drop=True)], axis=1)

    # Order value
    merged["order_value"] = pd.to_numeric(merged.get("order_value_inr", merged.get("order_value", np.nan)), errors="coerce")

    # Priority
    if "priority" in merged.columns:
        merged["priority_code"] = merged["priority"].astype(str).str.lower().map(
            {"express": 2, "standard": 1, "economy": 0}
        )

    merged = merged.drop_duplicates(subset=["order_id"], keep="first")
    cols = ["order_id", "order_value", "priority_code", "is_delayed"]
    return merged[[c for c in cols if c in merged.columns]]


# CO₂ Computation

def compute_co2_summary(fleet, routes=None):
    """
    Returns estimated CO₂ emissions in grams/km.
    """
    if fleet is None or fleet.empty:
        return pd.DataFrame(columns=["vehicle_type", "estimated_co2_per_km", "data_source"])

    df = fleet.copy()
    df.columns = df.columns.str.strip().str.lower()

    vehicle_col = "vehicle_type" if "vehicle_type" in df.columns else None
    if vehicle_col is None:
        df["vehicle_type"] = "Unknown"
        vehicle_col = "vehicle_type"

    # Direct CO₂ column
    if "co2_emissions_kg_per_km" in df.columns:
        df["estimated_co2_per_km"] = pd.to_numeric(df["co2_emissions_kg_per_km"], errors="coerce") * 1000
        df["data_source"] = "From dataset"
    elif "fuel_efficiency_km_per_l" in df.columns:
        df["fuel_efficiency_km_per_l"] = pd.to_numeric(df["fuel_efficiency_km_per_l"], errors="coerce")
        df["estimated_co2_per_km"] = (2.31 / df["fuel_efficiency_km_per_l"]) * 1000  # 2.31 kg CO₂ per liter
        df["data_source"] = "Derived from fuel efficiency"
    else:
        df["estimated_co2_per_km"] = np.nan
        df["data_source"] = "Missing"

    summary = df.groupby(vehicle_col, as_index=False).agg(
        {"estimated_co2_per_km": "mean", "data_source": lambda x: ", ".join(set(x))}
    )
    return summary


# KPI Calculations
def calculate_kpis(delivery_df, cost_df, fleet_df, routes_df=None):
    """
    Calculates core KPIs:
      - avg_delay (hrs)
      - avg_cost (₹)
      - avg_co2 (g/km)
    """
    avg_delay, avg_cost, avg_co2 = np.nan, np.nan, np.nan

    # Delay
    if delivery_df is not None and not delivery_df.empty:
        d = delivery_df.copy()
        d.columns = d.columns.str.lower()
        if "promised_delivery_days" in d.columns and "actual_delivery_days" in d.columns:
            delay_days = pd.to_numeric(d["actual_delivery_days"], errors="coerce") - pd.to_numeric(
                d["promised_delivery_days"], errors="coerce"
            )
            avg_delay = float(delay_days.mean() * 24)
        elif "delivery_status" in d.columns:
            delayed_ratio = d["delivery_status"].astype(str).str.lower().apply(
                lambda x: x not in ["delivered", "on time", "ontime", "on-time"]
            ).mean()
            avg_delay = delayed_ratio * 2.0

    # Cost
    if cost_df is not None and not cost_df.empty:
        c = cost_df.copy()
        c.columns = c.columns.str.lower()
        numeric_cols = c.select_dtypes(include=[np.number])
        if not numeric_cols.empty:
            per_order_sum = numeric_cols.sum(axis=1)
            avg_cost = float(per_order_sum.mean())
    elif delivery_df is not None and "delivery_cost_inr" in delivery_df.columns:
        avg_cost = float(pd.to_numeric(delivery_df["delivery_cost_inr"], errors="coerce").mean())

    # CO₂
    if fleet_df is not None and not fleet_df.empty:
        co2_df = compute_co2_summary(fleet_df)
        avg_co2 = float(co2_df["estimated_co2_per_km"].mean())

    return avg_delay, avg_cost, avg_co2


# Route Optimization 
def optimize_routes(routes_df, fleet_df, cost_df=None):
    """
    Assigns vehicles to routes and estimates total cost, CO₂, and travel time.
    Uses realistic average speeds (based on Indian road conditions).
    """
    if routes_df is None or fleet_df is None:
        return None, np.nan, np.nan, np.nan

    routes = routes_df.copy()
    fleet = fleet_df.copy()
    routes.columns = routes.columns.str.lower()
    fleet.columns = fleet.columns.str.lower()

    # Average speed (km/h) based on Indian data
    speed_map = {
        "express_bike": 95,
        "small_van": 75,
        "medium_truck": 35,
        "large_truck": 30,
        "refrigerated": 32
    }

    fleet["avg_speed_kmph"] = fleet["vehicle_type"].str.lower().map(speed_map).fillna(40)

    # Randomly assign vehicles to routes for prototype
    routes["vehicle_id"] = fleet["vehicle_id"].sample(n=len(routes), replace=True).values
    df_assign = pd.merge(routes, fleet, on="vehicle_id", how="left", suffixes=("_route", "_fleet"))

    # Travel Time (hours)
    df_assign["traffic_delay_minutes"] = pd.to_numeric(df_assign.get("traffic_delay_minutes", 0), errors="coerce")
    df_assign["travel_time_hr"] = (
        pd.to_numeric(df_assign.get("distance_km", 0), errors="coerce") / df_assign["avg_speed_kmph"]
    ) + (df_assign["traffic_delay_minutes"] / 60)

    # CO₂ (kg)
    df_assign["co2_kg"] = (
        pd.to_numeric(df_assign.get("distance_km", 0), errors="coerce") *
        pd.to_numeric(df_assign.get("co2_emissions_kg_per_km", 0), errors="coerce")
    )

    # Cost
    total_cost = np.nan
    if cost_df is not None:
        cost_df.columns = cost_df.columns.str.lower()
        numeric_costs = cost_df.select_dtypes(include=[np.number])
        total_cost = numeric_costs.sum(axis=1).mean() * len(routes)

    total_co2 = df_assign["co2_kg"].sum()
    avg_time = df_assign["travel_time_hr"].mean()

    return df_assign, total_cost, total_co2, avg_time
