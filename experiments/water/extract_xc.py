
import numpy as np
from pyscf import gto, dft

mol = gto.M(
    atom="""
        O  0.000000  0.000000  0.000000
        H  0.000000 -0.757000  0.587000
        H  0.000000  0.757000  0.587000
    """,
    basis="def2-tzvpp",
    unit="Angstrom",
    charge=0,
    spin=0,
)

mf = dft.RKS(mol)
mf.xc = "PBE"
mf.grids.level = 3
energy = mf.kernel()

if not mf.converged:
    raise RuntimeError("SCF did not converge")

# Evaluate PBE exchange and correlation energy densities
ni = mf._numint
coords = mf.grids.coords
weights = mf.grids.weights
ao = ni.eval_ao(mol, coords, deriv=1)

rho = ni.eval_rho(mol, ao, mf.make_rdm1(), xctype="GGA")

exc = ni.eval_xc_eff(
    "PBE", rho, deriv=1, xctype="GGA"
)[0]

# exc is energy per particle; integrate n * exc
density = rho[0]
xc_energy_density = density * exc

# Obtain total XC energy
total_xc_energy = np.dot(weights, xc_energy_density)

np.savez_compressed(
    "data/processed/water_pbe_xc.npz",
    density=density,
    xc_energy_per_particle=exc,
    xc_energy_density=xc_energy_density,
    weights=weights,
    total_xc_energy=total_xc_energy,
    total_energy=energy,
)

print("PBE total energy:", energy)
print("Integrated PBE XC energy:", total_xc_energy)
print("Saved data/processed/water_pbe_xc.npz")
