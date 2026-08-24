import numpy as np
from scipy.stats import chi2

def sigma_test(X, sigma0_sq, alpha=0.05):
    """Two-sided variance test following the coursework specification."""
    n = len(X)
    xbar = np.mean(X)
    s2_hat = np.mean((X - xbar) ** 2)

    lower = n * s2_hat / chi2.ppf(1 - alpha / 2, df=n - 1)
    upper = n * s2_hat / chi2.ppf(alpha / 2, df=n - 1)

    return int(not (lower <= sigma0_sq <= upper))

def empirical_size(repetitions=1000, n=100, mu=0, sigma0_sq=4, alpha=0.05):
    np.random.seed(123)
    decisions = []
    for _ in range(repetitions):
        X = np.random.normal(mu, np.sqrt(sigma0_sq), n)
        decisions.append(sigma_test(X, sigma0_sq, alpha))
    return float(np.mean(decisions))

def empirical_power(repetitions=1000, n=100, mu=0,
                    sigma_true=4, sigma0_sq=2, alpha=0.05):
    np.random.seed(123)
    decisions = []
    for _ in range(repetitions):
        X = np.random.normal(mu, np.sqrt(sigma_true), n)
        decisions.append(sigma_test(X, sigma0_sq, alpha))
    return float(np.mean(decisions))

def run():
    size = empirical_size()
    power = empirical_power()
    print(f"Empirical rejection probability under H0: {size:.3f}")
    print(f"Empirical power under alternative: {power:.3f}")

if __name__ == "__main__":
    run()
