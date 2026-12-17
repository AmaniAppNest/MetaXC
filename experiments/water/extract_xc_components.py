
import numpy as np
from pyscf import gto, dft
from pyscf.dft import libxc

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

# Converged self-consistent PBE density
mf = dft.RKS(mol)
mf.xc = "PBE"
mf.grids.level = 3

total_energy = mf.kernel()

if not mf.converged:
    raise RuntimeError("SCF calculation did not converge.")

# Evaluate density and its gradient on the integration grid
ni = mf._numint
coords = mf.grids.coords
weights = mf.grids.weights

ao = ni.eval_ao(mol, coords, deriv=1)
rho = ni.eval_rho(
    mol,
    ao,
    mf.make_rdm1(),
    xctype="GGA",
)

# Evaluate PBE exchange and correlation separately
exc_x = libxc.eval_xc(
    "GGA_X_PBE", rho, spin=0, deriv=1
)[0]

exc_c = libxc.eval_xc(
    "GGA_C_PBE", rho, spin=0, deriv=1
)[0]

density = rho[0]

# Convert energy per particle to energy per volume
energy_density_x = density * exc_x
energy_density_c = density * exc_c

# Integrate over the numerical grid
exchange_energy = np.dot(weights, energy_density_x)
correlation_energy = np.dot(weights, energy_density_c)
total_xc_energy = exchange_energy + correlation_energy

np.savez_compressed(
    "data/processed/water_pbe_xc_components.npz",
    density=density,
    weights=weights,
    exchange_energy_per_particle=exc_x,
    correlation_energy_per_particle=exc_c,
    exchange_energy_density=energy_density_x,
    correlation_energy_density=energy_density_c,
    exchange_energy=exchange_energy,
    correlation_energy=correlation_energy,
    total_xc_energy=total_xc_energy,
    total_energy=total_energy,
)

print(f"PBE total energy: {total_energy:.10f} Ha")
print(f"PBE exchange energy: {exchange_energy:.10f} Ha")
print(f"PBE correlation energy: {correlation_energy:.10f} Ha")
print(f"Sum of XC components: {total_xc_energy:.10f} Ha")
print("Saved: data/processed/water_pbe_xc_components.npz")
