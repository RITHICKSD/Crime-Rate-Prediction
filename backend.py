"""
Flask backend API for Crime Rate Prediction.
Serves data aggregation, model predictions, and analytics via REST endpoints.
"""
import os
import json
from flask import Flask, jsonify, request
import pandas as pd
from data_loader import aggregate_dataset
from model import train_model, load_model
from utils import (
    load_aggregated_df,
    load_raw_df,
    load_trained_model,
    ensure_aggregated,
    ensure_model,
    simple_forecast,
    aggregated_by_crime_type_df,
)

app = Flask(__name__, static_folder="static", static_url_path="/static")

# Ensure data and model are ready on startup
print("Initializing backend: aggregating data and training model...")
try:
    ensure_aggregated()
    ensure_model()
    print("✓ Data and model ready")
except Exception as e:
    print(f"⚠ Warning during initialization: {e}")


@app.route("/")
def index():
    """Serve the main HTML file."""
    return app.send_static_file("index.html")


@app.route("/api/data", methods=["GET"])
def get_data():
    """Return aggregated data for dashboard."""
    try:
        agg_df = load_aggregated_df()
        raw_df = load_raw_df()

        total_crimes = int(agg_df["total_crimes"].sum())
        latest_year = int(agg_df["Year"].max())
        num_states = agg_df["State"].nunique()
        num_districts = agg_df["District"].nunique()

        top_states = (
            agg_df.groupby("State")["total_crimes"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        crimes_by_year = agg_df.groupby("Year")["total_crimes"].sum().reset_index()

        top_crime_types = (
            raw_df["Crime_Type"]
            .value_counts()
            .head(5)
            .to_dict()
        )

        return jsonify(
            {
                "total_crimes": total_crimes,
                "latest_year": latest_year,
                "num_states": num_states,
                "num_districts": num_districts,
                "top_states": top_states.to_dict(),
                "crimes_by_year": crimes_by_year.to_dict("records"),
                "top_crime_types": top_crime_types,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict crime rate for a state/district."""
    try:
        data = request.json
        state = data.get("state")
        district = data.get("district")
        years = int(data.get("years", 1))
        crime_type = data.get("crime_type", "All")

        preds = simple_forecast(state, district, years=years, crime_type=crime_type)

        if not preds:
            return jsonify({"error": "Not enough history to forecast"}), 400

        return jsonify({"predictions": preds})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/districts", methods=["GET"])
def get_districts():
    """Get list of districts for a given state."""
    try:
        state = request.args.get("state")
        agg_df = load_aggregated_df()
        districts = (
            agg_df[agg_df["State"] == state]["District"]
            .unique()
            .tolist()
        )
        return jsonify({"districts": sorted(districts)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/states", methods=["GET"])
def get_states():
    """Get list of all states."""
    try:
        agg_df = load_aggregated_df()
        states = sorted(agg_df["State"].unique().tolist())
        return jsonify({"states": states})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/analytics", methods=["GET"])
def get_analytics():
    """Return analytics data for charts."""
    try:
        agg_df = load_aggregated_df()
        raw_df = load_raw_df()
        state_filter = request.args.get("state", "All")

        ddf = raw_df.copy()
        if state_filter != "All":
            ddf = ddf[ddf["State"] == state_filter]

        # Chart 1: Crime type distribution
        crime_types = (
            ddf["Crime_Type"]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Crime_Type", "Crime_Type": "count"})
            .to_dict("records")
        )

        # Chart 2: Crimes by month
        months = (
            ddf["Month"]
            .value_counts()
            .sort_index()
            .reset_index()
            .rename(columns={"index": "Month", "Month": "count"})
            .to_dict("records")
        )

        # Chart 3: Arrest made
        arrests = (
            ddf["Arrest_Made"]
            .fillna("No")
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Arrest_Made", "Arrest_Made": "count"})
            .to_dict("records")
        )

        # Chart 4: Top districts
        topd = agg_df.groupby(["State", "District"])["total_crimes"].sum().reset_index()
        if state_filter != "All":
            topd = topd[topd["State"] == state_filter]
        topd = topd.sort_values("total_crimes", ascending=False).head(10)

        # Chart 5: Crime severity
        severity = (
            ddf["Crime_Severity"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Crime_Severity", "Crime_Severity": "count"})
            .to_dict("records")
        )

        # Chart 6: Victim age groups
        victim_age = (
            ddf["Victim_Age"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Victim_Age", "Victim_Age": "count"})
            .to_dict("records")
        )

        # Chart 7: Accused gender
        accused_gender = (
            ddf["Accused_Gender"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Accused_Gender", "Accused_Gender": "count"})
            .to_dict("records")
        )

        # Chart 8: Top districts for map
        top_map = topd.head(20).to_dict("records")

        return jsonify(
            {
                "crime_types": crime_types,
                "months": months,
                "arrests": arrests,
                "top_districts": topd.to_dict("records"),
                "severity": severity,
                "victim_age": victim_age,
                "accused_gender": accused_gender,
                "top_map": top_map,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/riskzone", methods=["GET"])
def get_riskzone():
    """Return top 7 risk zones."""
    try:
        agg_df = load_aggregated_df()
        latest_year = int(agg_df["Year"].max())
        latest = agg_df[agg_df["Year"] == latest_year]
        top7 = latest.sort_values("total_crimes", ascending=False).head(7)

        data = top7[["State", "District", "total_crimes", "avg_lat", "avg_lon"]].to_dict(
            "records"
        )

        return jsonify({"riskzones": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/district-crimes", methods=["GET"])
def get_district_crimes():
    """Return all districts with their crime counts for risk assessment."""
    try:
        agg_df = load_aggregated_df()
        latest_year = int(agg_df["Year"].max())
        latest = agg_df[agg_df["Year"] == latest_year]
        
        # Group by State and District to get total crimes
        district_crimes = latest.groupby(["State", "District"])["total_crimes"].sum().reset_index()
        district_crimes = district_crimes.sort_values("total_crimes", ascending=False)
        
        data = district_crimes.to_dict("records")
        
        return jsonify({"districts": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/crime-types", methods=["GET"])
def get_crime_types():
    """Get list of crime types."""
    try:
        raw_df = load_raw_df()
        crime_types = sorted(raw_df["Crime_Type"].fillna("All").unique().tolist())
        crime_types = ["All"] + [c for c in crime_types if c != "All"]
        return jsonify({"crime_types": crime_types})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
