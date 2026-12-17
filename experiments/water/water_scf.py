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
    verbose=4,
)

mf = dft.RKS(mol)
mf.xc = "PBE"
mf.grids.level = 3

energy = mf.kernel()

print(f"\nPBE total energy: {energy:.10f} Hartree")