import os
import pandas as pd


def aggregate_dataset(csv_path, out_path=None):
    """Read the raw CSV with pandas, aggregate by State/District/Year and write aggregated CSV.

    Returns path to aggregated CSV.
    """
    print("Loading CSV with pandas...")
    df = pd.read_csv(csv_path, sep='\t')

    # Ensure Frequency_Count is numeric
    df["Frequency_Count"] = df["Frequency_Count"].astype(int)

    print("Aggregating by State, District, Year...")
    agg = (
        df.groupby(["State", "District", "Year"])
        .agg({
            "Frequency_Count": "sum",
            "Latitude": "mean",
            "Longitude": "mean",
        })
        .reset_index()
        .rename(columns={"Frequency_Count": "total_crimes", "Latitude": "avg_lat", "Longitude": "avg_lon"})
    )

    if out_path is None:
        out_path = os.path.join(os.path.dirname(csv_path), "aggregated_district_year.csv")

    print(f"Writing aggregated CSV to {out_path}...")
    agg.to_csv(out_path, index=False)

    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Path to Indian_Crime_Dataset.csv")
    parser.add_argument("--out", help="Output aggregated CSV path (file)")
    args = parser.parse_args()

    print("Starting Spark and aggregating dataset...")
    out = aggregate_dataset(args.csv, args.out)
    print("Aggregated file written to:", out)