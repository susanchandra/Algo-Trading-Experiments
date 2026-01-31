# Monte Carlo Option Pricing Engine 

This project implements a **Monte Carlo Simulation** to price European Call Options. It utilizes **Geometric Brownian Motion (GBM)** to simulate random stock price paths and validates the results against the analytical **Black-Scholes Model**.

##  The Math
The stock price evolution is modeled using the stochastic differential equation:

$$dS_t = rS_tdt + \sigma S_tdW_t$$

Which has the solution (Geometric Brownian Motion):

$$S_T = S_0 e^{(r - \frac{1}{2}\sigma^2)T + \sigma \sqrt{T}Z}$$

Where $Z$ is a standard normal random variable.

## 🛠 Tech Stack
* **Python 3.9+**
* **NumPy:** For vectorized path generation (100k+ paths in milliseconds).
* **SciPy:** For Black-Scholes validation logic.
* **Matplotlib:** For visualizing the distribution of final stock prices.

##  Usage
Run the script directly to see the pricing and the distribution plot:

```bash
python pricer.py

Sample Output
Monte Carlo Estimated Price: $10.4562

Black-Scholes Theoretical Price: $10.4506

Difference: $0.0056 (High Accuracy)

 Author
B. Susan Chandra IIITDM Kancheepuram (CSE - Major in AI)
