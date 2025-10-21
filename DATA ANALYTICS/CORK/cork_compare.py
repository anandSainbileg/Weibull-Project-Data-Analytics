import os
import pandas as pd
import numpy as np
from scipy.stats import weibull_min
import matplotlib.pyplot as plt

# 1. Define your paths
paths = {
    "mly3723": "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/CORK AIRPORT/CORK_AIRPORT.csv",
    "mly532":  "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/MOORE PARK/MOORE_PARK_CORK.csv",
    "mly175":  "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/ROCHES POINT/ROCHES_POINT_CORK.csv",
    "mly177":  "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/SHERKINSISLAND/SHERKINS_ISLAND_CORK.csv"
}

skip_rows = 20
air_density = 1.225

column_names = [
    "year", "month", "wdsp", "mxspd", "mnspd", "avspd", "maxgt",
    "rain", "min_temp", "max_temp", "sun", "ground_frost"
]

# 2. File parser
def parse_file(path):
    df = pd.read_csv(path, skiprows=skip_rows, names=column_names)
    df.columns = df.columns.str.strip().str.lower()
    return df

# 3. Analyzer
def analyze_station(name, df):
    if 'wdsp' not in df.columns:
        raise ValueError(f"'wdsp' column not found in {name}. Columns: {df.columns.tolist()}")

    # copy to avoid SettingWithCopyWarning
    df = df.copy()
    df['wdsp'] = pd.to_numeric(df['wdsp'], errors='coerce')
    df = df.dropna(subset=['wdsp'])
    wind = df['wdsp']

    # Fit Weibull
    k, loc, c = weibull_min.fit(wind, floc=0)

    stats = {
        'Station': name,
        'Mean Wind': wind.mean(),
        'Std Dev': wind.std(),
        'Coef of Var': wind.std() / wind.mean(),
        'Weibull k': k,
        'Weibull c': c,
        'Wind Power Density (W/m^2)': 0.5 * air_density * wind.mean() ** 3,
        'Max Gust': pd.to_numeric(df.get('maxgt'), errors='coerce').max()
    }

    # Month & season
    df.loc[:, 'month'] = pd.to_numeric(df['month'], errors='coerce').astype('Int64')
    df = df.dropna(subset=['month'])
    df['season'] = df['month'].map({
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Autumn',10: 'Autumn',11: 'Autumn'
    })

    # Monthly & seasonal averages
    for m, v in df.groupby('month')['wdsp'].mean().items():
        stats[f'Month_{m:02d} Avg Wind'] = v
    for s, v in df.groupby('season')['wdsp'].mean().items():
        stats[f'{s} Avg Wind'] = v

    return stats, df

# 4. Main loop
all_stats = []
all_dfs = {}

for key, path in paths.items():
    # Derive label from file name
    label = os.path.splitext(os.path.basename(path))[0]

    try:
        df = parse_file(path)
        stats, cleaned_df = analyze_station(label, df)
        all_stats.append(stats)
        all_dfs[label] = cleaned_df
    except Exception as e:
        print(f"Error processing {label}: {e}")

# 5. Output & plots
if all_stats:
    # Summary table
    summary_df = pd.DataFrame(all_stats).set_index('Station').round(2)
    print(summary_df)

    # ---- HISTOGRAMS ----
    n = len(all_dfs)
    plt.figure(figsize=(4*n, 4))
    for i, (label, df) in enumerate(all_dfs.items()):
        plt.subplot(1, n, i+1)
        plt.hist(df['wdsp'], bins=20, alpha=0.7, edgecolor='black')
        plt.title(f"{label} Wind Speed")
        plt.xlabel("Wind Speed (knots)")
        plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    # ---- MONTHLY AVERAGE LINE PLOT ----
    plt.figure(figsize=(10, 6))
    for label, df in all_dfs.items():
        monthly_avg = df.groupby('month')['wdsp'].mean()
        plt.plot(monthly_avg.index, monthly_avg.values, marker='o', label=label)
    plt.title("Monthly Average Wind Speed by Station (Cork)")
    plt.xlabel("Month")
    plt.ylabel("Average Wind Speed (knots)")
    plt.legend()
    plt.grid(True)
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.show()

else:
    print("No station data could be processed. Please check your CSV files.")
