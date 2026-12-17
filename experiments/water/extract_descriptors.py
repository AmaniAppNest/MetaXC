"""Extract PBE meta-GGA descriptors for H2O without grid pruning."""

from pathlib import Path

import numpy as np
from pyscf import dft, gto

from metaxc.descriptors.metagga import compute_descriptors


OUTPUT_PATH = Path("data/processed/water_pbe_descriptors.npz")


def main():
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
    mf.grids.prune = None

    energy = mf.kernel()

    if not mf.converged:
        raise RuntimeError("Water PBE SCF calculation did not converge.")

    grids = mf.grids
    grids.build(with_non0tab=True)

    ao = mf._numint.eval_ao(mol, grids.coords, deriv=2)
    rho = mf._numint.eval_rho(
        mol, ao, mf.make_rdm1(), xctype="MGGA"
    )

    density = rho[0]
    grad_density = rho[1:4].T
    tau = rho[5]

    descriptors = compute_descriptors(
        density=density,
        grad_density=grad_density,
        tau=tau,
    )

    density_np = np.asarray(descriptors.density)
    weights_np = np.asarray(grids.weights)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        coords=grids.coords,
        weights=weights_np,
        density=density_np,
        grad_density=grad_density,
        reduced_gradient=np.asarray(descriptors.reduced_gradient),
        alpha=np.asarray(descriptors.alpha),
        tau=np.asarray(descriptors.tau),
        tau_unif=np.asarray(descriptors.tau_unif),
        total_energy=np.asarray(energy),
    )

    electron_count = np.dot(density_np, weights_np)

    print(f"Water PBE total energy: {energy:.10f} Hartree")
    print(f"Number of grid points: {len(density_np)}")
    print(f"Negative grid weights: {np.count_nonzero(weights_np < 0)}")
    print(f"Integrated electron count: {electron_count:.10f}")
    print(f"Saved descriptors to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
