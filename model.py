import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib


def train_model(agg_csv_path, model_out_path=None):
    df = pd.read_csv(agg_csv_path)

    # create lag feature: previous year crimes per district
    df = df.sort_values(["State", "District", "Year"])
    df["prev_year_crimes"] = df.groupby(["State", "District"])["total_crimes"].shift(1)

    # drop rows without lag (first year for each district)
    df_model = df.dropna(subset=["prev_year_crimes"]).copy()

    X = df_model[["Year", "prev_year_crimes"]]
    y = df_model["total_crimes"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    if model_out_path:
        os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
        joblib.dump(model, model_out_path)

    return model, mae


def load_model(path):
    return joblib.load(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("agg_csv")
    parser.add_argument("--out", help="model output path (file)")
    args = parser.parse_args()

    print("Training model on aggregated data...")
    model, mae = train_model(args.agg_csv, args.out)
    print(f"Trained model. MAE={mae:.2f}")