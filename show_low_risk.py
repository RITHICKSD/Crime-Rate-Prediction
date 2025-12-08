import pandas as pd

df = pd.read_csv('Indian_Crime_Dataset.csv', sep='\t')
dc = df.groupby(['State', 'District']).agg({'Frequency_Count': 'sum'}).rename(columns={'Frequency_Count': 'Total_Crimes'}).sort_values('Total_Crimes', ascending=False)

# Districts with < 40 crimes (NOT HIGH RISK)
low_risk = dc[dc['Total_Crimes'] < 40]

print("=" * 75)
print("LOW/MEDIUM RISK DISTRICTS (< 40 crimes) - NOT HIGH RISK")
print("=" * 75)
print()
print("Rank | District             | State           | Crimes | Risk Level")
print("-" * 75)

for i, (idx, row) in enumerate(low_risk.iterrows(), 1):
    crimes = int(row[0])
    if crimes >= 30:
        risk = "MEDIUM RISK"
    elif crimes >= 20:
        risk = "LOW-MEDIUM"
    else:
        risk = "LOW RISK"
    
    print(f"{i:<4} | {row.name[1][:20].ljust(20)} | {row.name[0][:15].ljust(15)} | {crimes:3}   | {risk}")

print()
print("=" * 75)
print(f"Total NOT HIGH-RISK Districts: {len(low_risk)}")
print(f"Total HIGH-RISK Districts (40+ crimes): {len(dc[dc['Total_Crimes'] >= 40])}")
print(f"Grand Total Districts: {len(dc)}")
print("=" * 75)
