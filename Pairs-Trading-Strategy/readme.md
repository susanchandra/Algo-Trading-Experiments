# Statistical Arbitrage: Pairs Trading Strategy 

This project implements a **Mean Reversion Strategy** using two correlated assets (e.g., Gold and Silver). Unlike simple correlation, this strategy relies on **Cointegration** to ensure that the spread between the two assets is stationary over time.

##  The Math
We identify two assets $X$ and $Y$ and model their relationship using Linear Regression (OLS):

$$\log(Y_t) = \alpha + \beta \log(X_t) + \epsilon_t$$

Where:
* $\beta$ is the **Hedge Ratio**.
* $\epsilon_t$ is the **Spread** (Residuals).

If the spread $\epsilon_t$ is stationary (verified via the **Augmented Dickey-Fuller Test**), we can trade based on its Z-Score:

$$Z_t = \frac{\epsilon_t - \mu}{\sigma}$$

* **Short Signal:** $Z > 2.0$ (Spread is too high, expect it to fall).
* **Long Signal:** $Z < -2.0$ (Spread is too low, expect it to rise).

##  Tech Stack
* **Statsmodels:** For OLS Regression and Cointegration tests (ADF).
* **Pandas & NumPy:** For time-series manipulation.
* **YFinance:** For fetching historical market data.

##  Usage
Run the strategy script to calculate the hedge ratio and visualize entry/exit signals:

```bash
python strategy.py

Sample Output
Hedge Ratio (Beta): 0.4215

ADF P-Value: 0.034 (Cointegrated)

Visual: Generates a Z-Score plot with +/- 2.0 Sigma trading bands.

 ## Author
B.Susan Chandra IIITDM Kancheepuram (CSE - Major in AI)