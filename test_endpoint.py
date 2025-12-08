import json
from utils import load_aggregated_df

agg_df = load_aggregated_df()

# Group by State and District across ALL years to get total crimes
district_crimes = agg_df.groupby(["State", "District"])["total_crimes"].sum().reset_index()
district_crimes = district_crimes.sort_values("total_crimes", ascending=False)

data = district_crimes.to_dict("records")

print("First 15 records:")
for i, record in enumerate(data[:15]):
    print(f"{i+1}. {record['District']:20} ({record['State']:15}): {record['total_crimes']}")

print(f"\nTotal records: {len(data)}")
print(f"\nSearching for Bihar/Muzaffarpur:")
result = [r for r in data if r["State"] == "Bihar" and r["District"] == "Muzaffarpur"]
print(result)
