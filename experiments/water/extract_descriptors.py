
import numpy as np
from pyscf import gto, dft

from metaxc.descriptors.metagga import compute_descriptors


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
    raise RuntimeError("SCF calculation did not converge.")

# Build numerical integration grid
mf.grids.build()
coords = mf.grids.coords
weights = mf.grids.weights

# Evaluate atomic orbitals and meta-GGA quantities
ao = mf._numint.eval_ao(mol, coords, deriv=1)

rho = mf._numint.eval_rho(
    mol,
    ao,
    mf.make_rdm1(),
    xctype="MGGA",
)

density = rho[0]
grad_density = rho[1:4].T
tau = rho[5]

descriptors = compute_descriptors(
    density=density,
    grad_density=grad_density,
    tau=tau,
)

np.savez_compressed(
    "data/processed/water_pbe_descriptors.npz",
    coords=coords,
    weights=weights,
    density=np.asarray(descriptors.density),
    grad_density=grad_density,
    reduced_gradient=np.asarray(descriptors.reduced_gradient),
    alpha=np.asarray(descriptors.alpha),
    tau=np.asarray(descriptors.tau),
    tau_unif=np.asarray(descriptors.tau_unif),
    total_energy=np.asarray(energy),
)

print("Water descriptor dataset generated.")
print("Number of grid points:", len(coords))
print("Density range:", density.min(), density.max())
print("Reduced gradient range:",
      descriptors.reduced_gradient.min(),
      descriptors.reduced_gradient.max())
print("Alpha range:", descriptors.alpha.min(), descriptors.alpha.max())
print("Saved: data/processed/water_pbe_descriptors.npz")
