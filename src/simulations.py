import numpy as np
import matplotlib.pyplot as plt

from common import FIGURE_DIR

def random_walk(n_steps):
    """Simulate x_(t+1) = x_t + epsilon_t with epsilon_t ~ N(0,1)."""
    epsilon = np.random.normal(loc=0, scale=1, size=n_steps)
    return np.cumsum(epsilon)

def repeat_random_walk(n_steps, n_rep=1000):
    walks = np.zeros((n_rep, n_steps))
    for i in range(n_rep):
        walks[i, :] = random_walk(n_steps)
    return walks

def run():
    FIGURE_DIR.mkdir(exist_ok=True)

    np.random.seed(1234)
    x = random_walk(100)

    print("Random-walk realization")
    print(f"Minimum: {x.min():.2f}")
    print(f"Maximum: {x.max():.2f}")
    print(f"Mean: {x.mean():.2f}")
    print(f"Median: {np.median(x):.2f}")

    plt.figure(figsize=(8, 4))
    plt.plot(x, linewidth=2)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Time step")
    plt.ylabel("Random-walk value")
    plt.title("Gaussian Random Walk")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "random_walk.png", dpi=160)
    plt.close()

    np.random.seed(1234)
    walks = repeat_random_walk(100, 1000)
    means = walks.mean(axis=1)

    print("\nRepeated simulation")
    print(f"Minimum of means: {means.min():.2f}")
    print(f"Maximum of means: {means.max():.2f}")
    print(f"Standard deviation of means: {means.std():.2f}")

    plt.figure(figsize=(7, 4))
    plt.hist(means, bins=30, edgecolor="black")
    plt.xlabel("Mean of random walk")
    plt.ylabel("Frequency")
    plt.title("Distribution of Random-Walk Means")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "random_walk_means.png", dpi=160)
    plt.close()

if __name__ == "__main__":
    run()
