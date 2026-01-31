# Quantitative Finance Experiments 

A collection of Python-based quantitative finance projects focusing on derivative pricing, statistical arbitrage, and time-series analysis.

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/Python-3.9-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-orange)
![NumPy](https://img.shields.io/badge/NumPy-Computation-blue)

##  Projects

### 1. [Monte Carlo Option Pricing](./Monte-Carlo-Simulation)
* **Objective:** Estimate the price of European Call Options by simulating 10,000+ random stock price paths using Geometric Brownian Motion (GBM).
* **Key Tech:** NumPy Vectorization for high-speed simulation, SciPy for Black-Scholes validation.
* **Result:** Validated pricing accuracy against the Black-Scholes analytical model.

### 2. [Statistical Arbitrage (Pairs Trading)](./Pairs-Trading-Strategy)
* **Objective:** Identify trading opportunities between cointegrated assets (e.g., Gold vs. Silver).
* **Method:** Calculated the Z-Score of the price spread using OLS Regression and ADF tests.
* **Key Tech:** `yfinance` for data, `statsmodels` for cointegration tests.

##  How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

2.Run the Monte Carlo Simulation:

Bash
python Monte-Carlo-Simulation/pricer.py

## Author
B. Susan Chandra IIITDM Kancheepuram (CSE - Major in AI)