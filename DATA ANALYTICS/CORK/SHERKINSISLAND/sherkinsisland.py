import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import numpy as np

# Path to your file
csv_path = "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/SHERKINSISLAND/SHERKINS_ISLAND_CORK.csv"

# Extract filename without extension
filename = os.path.splitext(os.path.basename(csv_path))[0]

# Debug: show the first few lines to inspect header structure
with open(csv_path, "r") as file:
    for i in range(25):
        print(f"{i+1:02d}: {file.readline().strip()}")

# Load the cleaned table (adjust skiprows if needed)
df = pd.read_csv(
    csv_path,
    skiprows=19,
    na_values=[" "]
)

# Display first few rows and column names
print(df.head())
print("\nColumn names:\n", df.columns)

# Adjust this to match the exact column name
wind_speeds = df['wdsp'].dropna()

# Helper to build titles
def make_title(plot_type):
    return f"{plot_type} Plot of Wind Speeds at {filename}"

# Density Plot
plt.figure()
sns.kdeplot(wind_speeds, fill=True)
plt.title(make_title("Density"))
plt.xlabel('Wind Speed')
plt.ylabel('Density')
plt.grid(True)
plt.show()

# Q-Q Plot
plt.figure()
stats.probplot(wind_speeds, dist="norm", plot=plt)
plt.title(make_title("Q-Q"))
plt.grid(True)
plt.show()

# CDF Plot
sorted_data = wind_speeds.sort_values()
cdf = sorted_data.rank(method='first') / len(sorted_data)
plt.figure()
plt.plot(sorted_data, cdf, marker='.', linestyle='none')
plt.title(make_title("CDF"))
plt.xlabel('Wind Speed')
plt.ylabel('Cumulative Probability')
plt.grid(True)
plt.show()

# P-P Plot
ecdf = sm.distributions.ECDF(wind_speeds)
x = np.linspace(wind_speeds.min(), wind_speeds.max(), 100)
empirical_probs = ecdf(x)
theoretical_probs = stats.norm.cdf(x, loc=wind_speeds.mean(), scale=wind_speeds.std())

plt.figure()
plt.plot(theoretical_probs, empirical_probs, marker='o', linestyle='none')
plt.plot([0, 1], [0, 1], 'r--')
plt.title(make_title("P-P"))
plt.xlabel('Theoretical Probability')
plt.ylabel('Empirical Probability')
plt.grid(True)
plt.show()
