
import numpy as np

components = np.load(
    "data/processed/water_pbe_xc_components.npz"
)

previous = np.load(
    "data/processed/water_pbe_xc.npz"
)

ex = float(components["exchange_energy"])
ec = float(components["correlation_energy"])
exc_sum = float(components["total_xc_energy"])
exc_previous = float(previous["total_xc_energy"])

difference = abs(exc_sum - exc_previous)

print("PBE XC validation")
print("-----------------")
print(f"Exchange energy: {ex:.10f} Ha")
print(f"Correlation energy: {ec:.10f} Ha")
print(f"Sum of components: {exc_sum:.10f} Ha")
print(f"Previous XC energy: {exc_previous:.10f} Ha")
print(f"Absolute difference: {difference:.3e} Ha")

assert np.isclose(exc_sum, exc_previous, atol=1e-8), (
    "XC decomposition does not reproduce the total XC energy."
)

assert np.isfinite(ex)
assert np.isfinite(ec)

print("\nValidation passed.")
