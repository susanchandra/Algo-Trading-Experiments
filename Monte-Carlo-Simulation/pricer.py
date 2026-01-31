import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    """
    Calculates the theoretical price using the Black-Scholes analytical formula.
    Used for validation of the Monte Carlo model.
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return call_price

def monte_carlo_option_pricing(S, K, T, r, sigma, simulations=100000):
    """
    Prices a European Call Option using Monte Carlo Simulation.
    
    Parameters:
    S = Current Stock Price
    K = Strike Price
    T = Time to maturity (in years)
    r = Risk-free interest rate (e.g., 0.05 for 5%)
    sigma = Volatility (standard deviation)
    simulations = Number of paths to simulate
    """
    
    print(f"--- Starting Monte Carlo Simulation ({simulations} paths) ---")
    
    # 1. Simulate Price Paths using Geometric Brownian Motion (GBM)
    # Formula: St = S0 * exp((r - 0.5*sigma^2)T + sigma*sqrt(T)*Z)
    
    np.random.seed(42) # For reproducible results
    Z = np.random.standard_normal(simulations) # Random Z-scores
    
    # Calculate stock price at maturity (ST)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    
    # 2. Calculate Payoffs for Call Option
    # Payoff = Max(ST - K, 0)
    payoffs = np.maximum(ST - K, 0)
    
    # 3. Discount to Present Value
    mc_price = np.exp(-r * T) * np.mean(payoffs)
    
    # Standard Error (to measure precision)
    std_error = np.std(payoffs) / np.sqrt(simulations)
    
    return mc_price, std_error, ST

if __name__ == "__main__":
    # --- Configuration ---
    S0 = 100    # Current Price
    K = 100     # Strike Price
    T = 1.0     # Time (1 Year)
    r = 0.05    # Risk-free rate (5%)
    sigma = 0.2 # Volatility (20%)
    
    # --- Run Simulation ---
    mc_price, error, final_prices = monte_carlo_option_pricing(S0, K, T, r, sigma)
    
    # --- Validation ---
    bs_price = black_scholes_call(S0, K, T, r, sigma)
    
    print(f"\nRESULTS:")
    print(f"Monte Carlo Estimated Price: ${mc_price:.4f}")
    print(f"Black-Scholes Theoretical Price: ${bs_price:.4f}")
    print(f"Difference: ${abs(mc_price - bs_price):.4f}")
    
    # --- Visualization ---
    plt.figure(figsize=(10, 6))
    plt.hist(final_prices, bins=100, alpha=0.6, color='skyblue', edgecolor='black')
    plt.axvline(x=K, color='r', linestyle='--', linewidth=2, label=f'Strike Price (${K})')
    plt.axvline(x=np.mean(final_prices), color='g', linestyle='-', linewidth=2, label=f'Mean Final Price (${np.mean(final_prices):.2f})')
    
    plt.title(f'Monte Carlo Simulation: Distribution of Final Stock Prices\n(Simulations: 100,000 | Volatility: {sigma*100}%)')
    plt.xlabel('Final Stock Price ($)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print("\nDisplaying distribution plot...")
    plt.show()