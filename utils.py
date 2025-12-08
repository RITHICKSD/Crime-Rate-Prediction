import os
import pandas as pd
from data_loader import aggregate_dataset
from model import train_model, load_model

ROOT = os.path.dirname(__file__)
RAW_CSV = os.path.join(ROOT, "Indian_Crime_Dataset.csv")
AGG_CSV = os.path.join(ROOT, "aggregated_district_year.csv")
MODEL_PKL = os.path.join(ROOT, "models", "rf_crime_model.joblib")


def ensure_aggregated():
    if not os.path.exists(AGG_CSV):
        print("Aggregating dataset with Spark (this will start SparkSession and Spark UI)...")
        aggregate_dataset(RAW_CSV, AGG_CSV)
    return AGG_CSV


def ensure_model():
    os.makedirs(os.path.dirname(MODEL_PKL), exist_ok=True)
    if not os.path.exists(MODEL_PKL):
        print("Training model (this may take a short while)...")
        agg = ensure_aggregated()
        model, mae = train_model(agg, MODEL_PKL)
        print(f"Model trained. MAE={mae:.2f}")
    return MODEL_PKL


def load_aggregated_df():
    ensure_aggregated()
    return pd.read_csv(AGG_CSV)


def load_raw_df():
    return pd.read_csv(RAW_CSV, sep='\t')


def load_trained_model():
    ensure_model()
    return load_model(MODEL_PKL)


if __name__ == "__main__":
    print("Ensure aggregated and model: ")
    ensure_aggregated()
    ensure_model()


def aggregated_by_crime_type_df():
    """Aggregate raw CSV by State, District, Year and Crime_Type and return a pandas DataFrame with columns:
    State, District, Year, Crime_Type, total_crimes, avg_lat, avg_lon
    """
    raw = load_raw_df()
    raw["Frequency_Count"] = raw["Frequency_Count"].astype(int)
    agg = (
        raw.groupby(["State", "District", "Year", "Crime_Type"]) 
        .agg({"Frequency_Count": "sum", "Latitude": "mean", "Longitude": "mean"})
        .reset_index()
        .rename(columns={"Frequency_Count": "total_crimes", "Latitude": "avg_lat", "Longitude": "avg_lon"})
    )
    return agg


def simple_forecast(state, district, years=1, crime_type="All"):
    """Simple forecasting helper.

    - If crime_type == 'All', uses trained sklearn RandomForest model (iterative multi-year prediction using prev-year as feature).
    - If crime_type != 'All', uses historical growth-rate of that crime type per district to extrapolate.

    Returns: list of dicts [{'Year': year, 'predicted': value}, ...]
    """
    # use aggregated overall df for latest year and history
    agg_df = load_aggregated_df()
    latest_year = int(agg_df["Year"].max())

    if crime_type is None or crime_type == "All":
        # try to use trained model
        try:
            model = load_trained_model()
        except Exception:
            model = None

        # determine latest prev crimes for district
        prev_row = agg_df[(agg_df["State"] == state) & (agg_df["District"] == district) & (agg_df["Year"] == latest_year)]
        if not prev_row.empty:
            prev_crimes = float(prev_row["total_crimes"].iloc[0])
        else:
            prev_crimes = float(agg_df[(agg_df["State"] == state) & (agg_df["District"] == district)]["total_crimes"].mean() or 0)

        preds = []
        current_prev = prev_crimes
        for i in range(years):
            year = latest_year + 1 + i
            if model is not None:
                X = pd.DataFrame({"Year": [year], "prev_year_crimes": [current_prev]})
                p = float(model.predict(X)[0])
            else:
                # fallback: use same value (no change)
                p = current_prev
            preds.append({"Year": year, "predicted": p})
            current_prev = p
        return preds

    # crime_type-specific forecast using growth-rate
    ct_df = aggregated_by_crime_type_df()
    hist = (
        ct_df[(ct_df["State"] == state) & (ct_df["District"] == district) & (ct_df["Crime_Type"] == crime_type)]
        .sort_values("Year")
    )
    if hist.empty:
        return []

    hist = hist.copy()
    hist["lag"] = hist["total_crimes"].shift(1)
    hist = hist.dropna()
    if hist.empty:
        last = ct_df[(ct_df["State"] == state) & (ct_df["District"] == district) & (ct_df["Crime_Type"] == crime_type)]["total_crimes"].iloc[-1]
        preds = []
        cur = float(last)
        for i in range(years):
            year = latest_year + 1 + i
            preds.append({"Year": year, "predicted": cur})
        return preds

    hist["ratio"] = hist["total_crimes"] / hist["lag"]
    rate = float(hist["ratio"].mean())
    last = float(ct_df[(ct_df["State"] == state) & (ct_df["District"] == district) & (ct_df["Crime_Type"] == crime_type)].sort_values("Year")["total_crimes"].iloc[-1])
    preds = []
    cur = last
    for i in range(years):
        cur = cur * rate
        year = latest_year + 1 + i
        preds.append({"Year": year, "predicted": cur})
    return preds