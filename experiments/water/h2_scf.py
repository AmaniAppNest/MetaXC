"""Run a PBE DFT calculation for H2 and extract meta-GGA descriptors."""

from pathlib import Path

import numpy as np
from pyscf import dft, gto

from metaxc.descriptors.metagga import compute_descriptors


OUTPUT_PATH = Path("data/processed/h2_pbe_descriptors.npz")


def main():
    mol = gto.M(
        atom="""
        H 0.000000 0.000000 0.000000
        H 0.000000 0.000000 0.740000
        """,
        basis="def2-tzvpp",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=4,
    )

    mf = dft.RKS(mol)
    mf.xc = "PBE"
    mf.grids.level = 3

    energy = mf.kernel()

    if not mf.converged:
        raise RuntimeError("H2 PBE SCF calculation did not converge.")

    print(f"H2 PBE total energy: {energy:.10f} Hartree")

    grids = mf.grids
    grids.build(with_non0tab=True)

    ao = mf._numint.eval_ao(
        mol,
        grids.coords,
        deriv=2,
    )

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
        density,
        grad_density,
        tau,
    )

    density_np = np.asarray(descriptors.density)
    grad_density_np = np.asarray(grad_density)
    s_np = np.asarray(descriptors.reduced_gradient)
    alpha_np = np.asarray(descriptors.alpha)
    tau_np = np.asarray(descriptors.tau)

    weights = grids.weights

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        density=density_np,
        grad_density=grad_density_np,
        reduced_gradient=s_np,
        alpha=alpha_np,
        tau=tau_np,
        weights=weights,
        coordinates=grids.coords,
        total_energy=np.asarray(energy),
    )

    electron_count = np.sum(density_np * weights)

    print(f"Number of grid points: {len(density_np)}")
    print(f"Integrated electron count: {electron_count:.10f}")
    print(f"Reduced gradient range: {s_np.min():.6g} to {s_np.max():.6g}")
    print(f"Alpha range: {alpha_np.min():.6g} to {alpha_np.max():.6g}")
    print(f"Saved descriptors to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
