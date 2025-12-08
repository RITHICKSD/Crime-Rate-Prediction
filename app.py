"""
Flask backend API for Crime Rate Prediction.
Serves data aggregation, model predictions, and analytics via REST endpoints.
"""
import os
import json
import threading
import webbrowser
import time
import sys
from flask import Flask, jsonify, request, redirect
import pandas as pd
from pyspark.sql import SparkSession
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

# Initialize Spark Session with detailed logging
spark = None
try:
    print("Initializing Spark session...")
    # Create events directory if it doesn't exist
    events_dir = "C:/tmp/spark-events"
    os.makedirs(events_dir, exist_ok=True)
    print(f"Spark event log directory: {events_dir}")
    # Normalize path separators for Spark URLs (use forward slashes)
    events_dir_unix = events_dir.replace("\\", "/")
    
    # Set environment variables for Spark
    os.environ['PYSPARK_PYTHON'] = sys.executable
    os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
    
    # Initialize Spark with detailed configuration
    spark = SparkSession.builder \
        .appName("CrimeAnalysisApp") \
        .config("spark.driver.memory", "1g") \
        .config("spark.executor.memory", "1g") \
        .config("spark.sql.debug.maxToStringFields", "100") \
        .config("spark.driver.host", "localhost") \
        .config("spark.master", "local[2]") \
        .config("spark.eventLog.enabled", "true") \
        .config("spark.eventLog.dir", f"file:///{events_dir_unix}") \
        .config("spark.history.fs.logDirectory", f"file:///{events_dir_unix}") \
        .config("spark.ui.enabled", "true") \
        .config("spark.ui.port", "4040") \
        .config("spark.ui.showConsoleProgress", "true") \
        .config("spark.sql.shuffle.partitions", "2") \
        .config("spark.sql.autoBroadcastJoinThreshold", "-1") \
        .getOrCreate()
    
    # Test the Spark context
    print("Testing Spark context...")
    test_rdd = spark.sparkContext.parallelize(range(1000), 2)
    print(f"Spark context test successful. RDD count: {test_rdd.count()}")
    print("Spark session created successfully")
    print(f"Spark UI available at: http://localhost:4040")
    
except Exception as e:
    import traceback
    print("Error initializing Spark:")
    print(traceback.format_exc())
    print("Running in non-Spark mode. Some features may be limited.")

app = Flask(__name__, static_folder="static", static_url_path="/static")

# Ensure data and model are ready on startup
print("Initializing backend: aggregating data and training model...")
try:
    ensure_aggregated()
    ensure_model()
    print("[OK] Data and model ready")
except Exception as e:
    print(f"[WARNING] Warning during initialization: {e}")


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

        # Top crime types
        crime_types_counts = raw_df["Crime_Type"].value_counts().head(5).reset_index()
        crime_types_counts.columns = ["Crime_Type", "count"]
        top_crime_types = crime_types_counts.to_dict("records")

        # Victim gender distribution
        victim_gender_counts = raw_df["Victim_Gender"].fillna("Unknown").value_counts().reset_index()
        victim_gender_counts.columns = ["Victim_Gender", "count"]
        victim_gender = victim_gender_counts.to_dict("records")

        # Weapon usage
        weapon_counts = raw_df["Weapon_Used"].fillna("Unknown").value_counts().head(8).reset_index()
        weapon_counts.columns = ["Weapon_Used", "count"]
        weapon_usage = weapon_counts.to_dict("records")

        # Arrest made distribution
        arrest_counts = raw_df["Arrest_Made"].fillna("No").value_counts().reset_index()
        arrest_counts.columns = ["Arrest_Made", "count"]
        arrest_made = arrest_counts.to_dict("records")

        return jsonify(
            {
                "total_crimes": total_crimes,
                "latest_year": latest_year,
                "num_states": num_states,
                "num_districts": num_districts,
                "top_states": top_states.to_dict(),
                "crimes_by_year": crimes_by_year.to_dict("records"),
                "top_crime_types": top_crime_types,
                "victim_gender": victim_gender,
                "weapon_usage": weapon_usage,
                "arrest_made": arrest_made,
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
        crime_types_counts = ddf["Crime_Type"].value_counts().reset_index()
        crime_types_counts.columns = ["Crime_Type", "count"]
        crime_types = crime_types_counts.to_dict("records")

        # Chart 2: Crimes by month
        months_counts = ddf["Month"].value_counts().sort_index().reset_index()
        months_counts.columns = ["Month", "count"]
        months = months_counts.to_dict("records")

        # Chart 3: Arrest made
        arrests_counts = ddf["Arrest_Made"].fillna("No").value_counts().reset_index()
        arrests_counts.columns = ["Arrest_Made", "count"]
        arrests = arrests_counts.to_dict("records")

        # Chart 4: Top districts
        topd = agg_df.groupby(["State", "District"])["total_crimes"].sum().reset_index()
        if state_filter != "All":
            topd = topd[topd["State"] == state_filter]
        topd = topd.sort_values("total_crimes", ascending=False).head(10)

        # Chart 5: Crime severity
        severity_counts = ddf["Crime_Severity"].fillna("Unknown").value_counts().reset_index()
        severity_counts.columns = ["Crime_Severity", "count"]
        severity = severity_counts.to_dict("records")

        # Chart 6: Victim age groups
        victim_age_counts = ddf["Victim_Age"].fillna("Unknown").value_counts().reset_index()
        victim_age_counts.columns = ["Victim_Age", "count"]
        victim_age = victim_age_counts.to_dict("records")

        # Chart 7: Accused gender
        accused_gender_counts = ddf["Accused_Gender"].fillna("Unknown").value_counts().reset_index()
        accused_gender_counts.columns = ["Accused_Gender", "count"]
        accused_gender = accused_gender_counts.to_dict("records")

        # Chart 8: Victim gender
        victim_gender_counts = ddf["Victim_Gender"].fillna("Unknown").value_counts().reset_index()
        victim_gender_counts.columns = ["Victim_Gender", "count"]
        victim_gender = victim_gender_counts.to_dict("records")

        # Chart 9: Weapon used
        weapon_counts = ddf["Weapon_Used"].fillna("Unknown").value_counts().head(6).reset_index()
        weapon_counts.columns = ["Weapon_Used", "count"]
        weapon_usage = weapon_counts.to_dict("records")

        # Chart 10: Status
        status_counts = ddf["Status"].fillna("Pending").value_counts().reset_index()
        status_counts.columns = ["Status", "count"]
        case_status = status_counts.to_dict("records")

        # Chart 11: Crimes by year
        if state_filter != "All":
            crimes_by_year = agg_df[agg_df["State"] == state_filter].groupby("Year")["total_crimes"].sum().reset_index()
        else:
            crimes_by_year = agg_df.groupby("Year")["total_crimes"].sum().reset_index()
        crimes_by_year = crimes_by_year.sort_values("Year")

        # Chart 12: Top states
        if state_filter != "All":
            # If filtering by state, return that state only
            top_states_dict = {state_filter: int(agg_df[agg_df["State"] == state_filter]["total_crimes"].sum())}
        else:
            top_states_dict = agg_df.groupby("State")["total_crimes"].sum().sort_values(ascending=False).head(6).to_dict()

        # Chart 13: Top crime types
        top_crime_types = crime_types_counts.head(6).to_dict("records")
        
        # Chart 14: Accused age distribution
        accused_age_counts = ddf["Accused_Age"].fillna("Unknown").value_counts().reset_index()
        accused_age_counts.columns = ["Accused_Age", "count"]
        accused_age = accused_age_counts.to_dict("records")
        
        # Chart 15: Crime time distribution (Hour-based)
        if "Time" in ddf.columns:
            ddf["Hour"] = ddf["Time"].str.split(":").str[0].astype(int)
            time_counts = ddf["Hour"].value_counts().sort_index().reset_index()
            time_counts.columns = ["Hour", "count"]
            crime_time = time_counts.to_dict("records")
        else:
            crime_time = []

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
                "victim_gender": victim_gender,
                "weapon_usage": weapon_usage,
                "case_status": case_status,
                "crimes_by_year": crimes_by_year.to_dict("records"),
                "top_states": top_states_dict,
                "top_crime_types": top_crime_types,
                "accused_age": accused_age,
                "crime_time": crime_time,
                "top_map": top_map,
                "total_crimes": int(ddf.shape[0]),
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
        
        # Group by State and District across ALL years to get total crimes
        district_crimes = agg_df.groupby(["State", "District"])["total_crimes"].sum().reset_index()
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


@app.route('/test-spark')
def test_spark():
    """Test endpoint to trigger a Spark job"""
    if spark is None:
        return jsonify({"status": "error", "message": "Spark is not available"}), 503
    
    try:
        import time
        from pyspark.sql.functions import col
        
        # Create a larger dataset for better visualization
        print("Creating test data...")
        languages = ["Java", "Python", "Scala", "JavaScript", "C++", "Go", "Rust"] * 1000
        data = [(lang, i % 10 * 1000) for i, lang in enumerate(languages)]
        
        # Create DataFrame with logging
        print("Creating DataFrame...")
        df = spark.createDataFrame(data, ["Language", "Users"])
        print(f"DataFrame created with {df.count()} rows")
        
        # Perform multiple operations to generate jobs
        print("Running Spark operations...")
        
        # Job 1: Simple aggregation
        result1 = df.groupBy("Language").count().collect()
        
        # Job 2: Filter and sort
        result2 = df.filter(col("Users") > 5000).groupBy("Language").count().collect()
        
        # Job 3: More complex operation with RDD
        word_count = df.rdd.flatMap(lambda x: x[0].lower()).countByValue()
        
        # Job 4: SQL operation
        df.createOrReplaceTempView("languages")
        result_sql = spark.sql(
            """
            SELECT Language, COUNT(*) as count
            FROM languages
            GROUP BY Language
            ORDER BY count DESC
            """
        ).collect()
        
        print("Spark jobs completed successfully")
        
        return jsonify({
            "status": "success",
            "simple_count": len(result1),
            "filtered_count": len(result2),
            "unique_chars": len(word_count),
            "sql_result_count": len(result_sql),
            "spark_ui": os.environ.get("SPARK_UI_URL", "http://localhost:4040")
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/spark-ui')
def spark_ui():
    """Redirect to Spark UI if available"""
    if spark is None:
        return "Spark is not available in the current configuration. Please check the console for details.", 503
    
    try:
        # Start Spark History Server in the background
        import subprocess
        import sys
        import os
        
        # Get the Spark home directory
        import findspark
        findspark.init()
        spark_home = os.environ.get('SPARK_HOME', '')
        
        if spark_home:
            # Start history server
            history_server = os.path.join(spark_home, 'sbin', 'start-history-server.sh')
            if os.name == 'nt':  # Windows
                history_server = os.path.join(spark_home, 'bin', 'spark-class.cmd')
                subprocess.Popen([history_server, 'org.apache.spark.deploy.history.HistoryServer'])
            else:  # Unix-like
                subprocess.Popen([history_server])
    except Exception as e:
        print(f"Warning: Could not start Spark History Server: {str(e)}")
    
    # Prefer an externally-configured Spark UI URL (e.g., ngrok) if provided
    external_url = os.environ.get("SPARK_UI_URL", "")
    if external_url:
        # Do not proxy or rewrite; redirect the client to the external URL
        return redirect(external_url)
    return redirect("http://localhost:4040")


@app.route('/api/config')
def api_config():
    """Return small runtime config for the frontend (non-sensitive).

    Exposes `spark_ui_url` when configured via environment variable
    so the frontend can open it directly in a new tab without proxying.
    """
    try:
        spark_ui = os.environ.get("SPARK_UI_URL", "")
        return jsonify({"spark_ui_url": spark_ui})
    except Exception as e:
        return jsonify({"spark_ui_url": ""})

if __name__ == "__main__":
    # Start the Flask app in a separate thread
    def run_flask():
        app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
    
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True
    flask_thread.start()
    
    # Give Flask a moment to start
    time.sleep(2)
    
    # Open the browser to the app
    webbrowser.open('http://localhost:5000')
    
    # Keep the main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down...")
