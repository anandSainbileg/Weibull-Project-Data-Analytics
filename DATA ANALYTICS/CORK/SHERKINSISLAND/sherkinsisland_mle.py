import os
import warnings

import pandas as pd
import numpy as np
import scipy
from scipy.stats import weibull_min, kstest
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import statsmodels.api as sm

warnings.filterwarnings("ignore")

def load_wind_data(file_path, skiprows=19):
    df = pd.read_csv(file_path, skiprows=skiprows)
    print("Columns detected:", df.columns.tolist())  # ✅ Debug print
    # Try common variants of wind speed column
    wind_col_candidates = [col for col in df.columns if 'wdsp' in col.lower()]
    if not wind_col_candidates:
        raise ValueError("Wind speed column not found. Please check the CSV headers.")
    wind_col = wind_col_candidates[0]
    wind_data = df[wind_col].replace(" ", pd.NA).dropna().astype(float)
    return wind_data

def weibull_mle(data):
    c, loc, scale = weibull_min.fit(data, floc=0)
    return c, scale

def weibull_mom(data):
    mean = np.mean(data)
    std = np.std(data)

    def objective(k):
        return (std / mean - np.sqrt(
            scipy.special.gamma(1 + 2 / k) /
            (scipy.special.gamma(1 + 1 / k) ** 2) - 1)) ** 2

    result = minimize(objective, x0=np.array([1.5]), bounds=[(0.1, 10)])
    k = result.x[0]
    lam = mean / scipy.special.gamma(1 + 1 / k)
    return k, lam

def weibull_ls(data):
    sorted_data = np.sort(data)
    n = len(sorted_data)
    empirical_cdf = np.arange(1, n + 1) / (n + 1)

    def ls_objective(params):
        c, scale = params
        if c <= 0 or scale <= 0:
            return np.inf
        fitted_cdf = weibull_min(c, scale=scale).cdf(sorted_data)
        return np.sum((empirical_cdf - fitted_cdf) ** 2)

    result = minimize(ls_objective, x0=[1.5, np.mean(data)], bounds=[(0.1, 10), (0.1, 100)])
    return result.x

def evaluate_fit(data, shape, scale, method_name):
    dist = weibull_min(shape, scale=scale)
    log_likelihood = np.sum(dist.logpdf(data))
    n = len(data)
    k = 2
    aic = 2 * k - 2 * log_likelihood
    bic = np.log(n) * k - 2 * log_likelihood
    ks_stat, ks_p = kstest(data, dist.cdf)
    return {
        "Method": method_name,
        "Shape (k)": shape,
        "Scale (λ)": scale,
        "AIC": aic,
        "BIC": bic,
        "KS Stat": ks_stat,
        "KS p-value": ks_p
    }

def analyze_weibull_fit(file_path):
    data = load_wind_data(file_path)

    mle_params = weibull_mle(data)
    mom_params = weibull_mom(data)
    ls_params = weibull_ls(data)

    results = [
        evaluate_fit(data, *mle_params, "MLE"),
        evaluate_fit(data, *mom_params, "MoM"),
        evaluate_fit(data, *ls_params, "LS")
    ]

    return pd.DataFrame(results), data, mle_params, mom_params, ls_params

def plot_weibull_fits(data, mle_params, mom_params, ls_params, basename):
    x = np.linspace(data.min(), data.max(), 1000)

    plt.figure(figsize=(10, 6))
    plt.hist(data, bins=30, density=True, alpha=0.5, label="Observed Data (Histogram)")

    # Plot PDF curves for each method
    plt.plot(x, weibull_min(*mle_params).pdf(x), label="MLE Fit", linewidth=2)
    plt.plot(x, weibull_min(*mom_params).pdf(x), label="MoM Fit", linewidth=2)
    plt.plot(x, weibull_min(*ls_params).pdf(x), label="LS Fit", linewidth=2)

    plt.title(f"Weibull Fit Comparison - {basename}")
    plt.xlabel("Wind Speed (knots)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 1. Point this at your CSV
    csv_path = "/Users/anandsainbileg/Desktop/DATA ANALYTICS/CORK/SHERKINSISLAND/SHERKINS_ISLAND_CORK.csv"
    # 2. Derive basename
    basename = os.path.splitext(os.path.basename(csv_path))[0]

    # 3. Analyze fits
    result_df, data, mle_params, mom_params, ls_params = analyze_weibull_fit(csv_path)

    # 4. Print with dynamic header
    print(f"\nWeibull Fit Evaluation for {basename}:")
    print(result_df)

    # 5. Plot with dynamic title
    plot_weibull_fits(data, mle_params, mom_params, ls_params, basename)
