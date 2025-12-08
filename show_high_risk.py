import pandas as pd

df = pd.read_csv('Indian_Crime_Dataset.csv', sep='\t')
dc = df.groupby(['State', 'District']).agg({'Frequency_Count': 'sum'}).rename(columns={'Frequency_Count': 'Total_Crimes'}).sort_values('Total_Crimes', ascending=False)

# Districts with >= 40 crimes (HIGH RISK)
high_risk = dc[dc['Total_Crimes'] >= 40]

print("=" * 80)
print("HIGH-RISK DISTRICTS (40+ crimes) - WILL SHOW AS HIGH RISK PREDICTION")
print("=" * 80)
print()
print("Rank | District             | State           | Crimes | Risk Status")
print("-" * 80)

for i, (idx, row) in enumerate(high_risk.iterrows(), 1):
    crimes = int(row[0])
    print(f"{i:<4} | {row.name[1][:20].ljust(20)} | {row.name[0][:15].ljust(15)} | {crimes:3}   | 🔴 HIGH RISK")

print()
print("=" * 80)
print(f"Total HIGH-RISK Districts: {len(high_risk)}")
print(f"Total Districts (All): {len(dc)}")
print("=" * 80)
