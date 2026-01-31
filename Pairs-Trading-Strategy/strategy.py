import yfinance as yf
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

def fetch_data(ticker1, ticker2, start, end):
    """
    Fetches historical adjusted close prices for two assets.
    """
    print(f"Fetching data for {ticker1} and {ticker2}...")
    data = yf.download([ticker1, ticker2], start=start, end=end, progress=False)['Adj Close']
    return data

def calculate_spread_and_zscore(data, ticker1, ticker2):
    """
    1. Runs OLS Regression to find the Hedge Ratio (Beta).
    2. Calculates the Spread (Residuals).
    3. Checks for Cointegration.
    4. Normalizes spread into a Z-Score.
    """
    # Use Log prices to normalize volatility
    S1 = np.log(data[ticker1])
    S2 = np.log(data[ticker2])
    
    # 1. OLS Regression to find Hedge Ratio
    # S1 = beta * S2 + alpha
    X = sm.add_constant(S2)
    model = sm.OLS(S1, X).fit()
    hedge_ratio = model.params[1]
    alpha = model.params[0]
    
    print(f"Hedge Ratio (Beta): {hedge_ratio:.4f}")
    
    # 2. Calculate Spread
    spread = S1 - (hedge_ratio * S2) - alpha
    
    # 3. Check Cointegration (Augmented Dickey-Fuller Test)
    adf = sm.tsa.stattools.adfuller(spread)
    print(f"ADF P-Value: {adf[1]:.4f}")
    if adf[1] < 0.05:
        print(">> Result: The pair is Cointegrated (Mean Reverting).")
    else:
        print(">> Result: The pair is NOT Cointegrated.")

    # 4. Calculate Z-Score
    z_score = (spread - spread.mean()) / spread.std()
    
    return z_score, spread, hedge_ratio

if __name__ == "__main__":
    # --- Configuration ---
    # Good pairs: (GLD, SLV), (PEP, KO), (EWA, EWC)
    ASSET_A = 'GLD'  # Gold ETF
    ASSET_B = 'SLV'  # Silver ETF
    START_DATE = '2023-01-01'
    END_DATE = '2024-01-01'
    
    # --- Execution ---
    df = fetch_data(ASSET_A, ASSET_B, START_DATE, END_DATE)
    z_scores, raw_spread, beta = calculate_spread_and_zscore(df, ASSET_A, ASSET_B)
    
    # --- Visualization ---
    plt.figure(figsize=(12, 6))
    
    # Plot Z-Score
    z_scores.plot(label='Spread Z-Score', color='blue', alpha=0.7)
    
    # Plot Thresholds
    plt.axhline(0, color='black', lw=1)
    plt.axhline(2.0, color='red', linestyle='--', label='Sell Threshold (+2)')
    plt.axhline(-2.0, color='green', linestyle='--', label='Buy Threshold (-2)')
    
    plt.title(f'Pairs Trading Signal: {ASSET_A} vs {ASSET_B} (Hedge Ratio: {beta:.2f})')
    plt.ylabel('Z-Score (Standard Deviations)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print("\nDisplaying Z-Score plot...")
    plt.show()