import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import numpy as np

# Show the first few lines to debug structure
with open("/Users/anandsainbileg/Desktop/DATA ANALYTICS/DUBLIN/CASEMENT/dublin_wind.csv", "r") as file:
    for i in range(25):
        print(f"{i+1:02d}: {file.readline().strip()}")

# Load the cleaned table (adjust skiprows if needed)
df = pd.read_csv(
    "/Users/anandsainbileg/Desktop/DATA ANALYTICS/DUBLIN/CASEMENT/dublin_wind.csv",
    skiprows=19,
    na_values=[" "]
)


# Display first few rows and column names
print(df.head())
print("\nColumn names:\n", df.columns)

# Adjust this to match the exact column name
wind_speeds = df['wdsp'].dropna()

# Density Plot
plt.figure()
sns.kdeplot(wind_speeds, fill=True)
plt.title('Density Plot of Wind Speeds Overall Dublin')
plt.xlabel('Wind Speed')
plt.ylabel('Density')
plt.grid(True)
plt.show()

# Q-Q Plot
plt.figure()
stats.probplot(wind_speeds, dist="norm", plot=plt)
plt.title('Q-Q Plot of Wind Speeds Overall Dublin')
plt.grid(True)
plt.show()

# CDF Plot
sorted_data = wind_speeds.sort_values()
cdf = sorted_data.rank(method='first') / len(sorted_data)
plt.figure()
plt.plot(sorted_data, cdf, marker='.', linestyle='none')
plt.title('CDF Plot of Wind Speeds Overall Dublin')
plt.xlabel('Wind Speed')
plt.ylabel('Cumulative Probability')
plt.grid(True)
plt.show()

# P-P Plot
ecdf = sm.distributions.ECDF(wind_speeds)
x = np.linspace(min(wind_speeds), max(wind_speeds), 100)
empirical_probs = ecdf(x)
theoretical_probs = stats.norm.cdf(x, loc=wind_speeds.mean(), scale=wind_speeds.std())
plt.figure()
plt.plot(theoretical_probs, empirical_probs, marker='o', linestyle='none')
plt.plot([0, 1], [0, 1], 'r--')
plt.title('P-P Plot of Wind Speeds Overall Dublin')
plt.xlabel('Theoretical Probability')
plt.ylabel('Empirical Probability')
plt.grid(True)
plt.show()
