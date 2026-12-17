
import numpy as np

data = np.load("data/processed/water_pbe_descriptors.npz")

n = data["density"]
s = data["reduced_gradient"]
alpha = data["alpha"]
weights = data["weights"]

# Focus on physically relevant grid points
mask = n > 1e-6

print("Total grid points:", len(n))
print("Points above density cutoff:", mask.sum())
print("Fraction retained:", mask.mean())

for name, values in [
    ("density", n),
    ("reduced_gradient", s),
    ("alpha", alpha),
]:
    x = values[mask]
    print(f"\n{name}")
    print("  min:", np.min(x))
    print("  median:", np.median(x))
    print("  95th percentile:", np.percentile(x, 95))
    print("  99th percentile:", np.percentile(x, 99))
    print("  max:", np.max(x))

print("\nIntegrated electron count:")
print(np.sum(n * weights))
