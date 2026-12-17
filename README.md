# MetaXC
### Physics-Informed Machine Learning of Meta-GGA Exchange-Correlation Functionals

**Developing transferable, physically constrained machine-learning functionals for electronic-structure calculations.**

How can machine learning improve the accuracy and transferability of density-functional approximations without losing the physical principles that make them useful?

This is the central question behind MetaXC.

MetaXC is a computational research framework for the development and assessment of machine-learning exchange-correlation (XC) functionals, with a particular focus on the meta-GGA level of density-functional theory (DFT). It brings together electronic descriptors, physically constrained neural architectures, exchange-correlation modelling, and descriptor-space analysis within a common computational environment.

The aim is not simply to fit a model to reference energies. It is to investigate how electronic information, physical constraints, and the choice of training domain shape the behaviour of a learned functional, and how these models can ultimately be used in self-consistent electronic-structure calculations.

---

## Research questions

The development of a useful machine-learning XC functional raises several connected questions:

- How can meta-GGA descriptors provide an informative representation of the local electronic environment?
- How can neural models learn exchange behaviour while respecting known physical constraints and limiting conditions?
- How should exchange and correlation contributions be combined to obtain a consistent XC approximation?
- How does the distribution of electronic environments in a training set affect accuracy and transferability?
- Can a learned functional remain reliable when applied to systems and density regimes beyond those represented in its training data?
- How can these models be incorporated into self-consistent electronic-structure calculations and assessed under actual computational conditions?

MetaXC is structured around these questions. Its components address different parts of the functional-development process, from descriptor construction to model design and computational evaluation.

---

## 1. Electronic representation: beyond the electron density

Why should a machine-learning functional rely on the electron density alone when meta-GGA theory provides additional information about the electronic environment?

Meta-GGA approximations incorporate the positive kinetic-energy density, providing information that helps distinguish different electronic regimes.

MetaXC implements a differentiable, spin-unpolarized descriptor representation based on:

- Electron density, `n(r)`
- Reduced density gradient, `s`
- Positive kinetic-energy density, `tau`
- Uniform-electron-gas kinetic-energy density, `tau_unif`
- Iso-orbital indicator, `alpha`

These quantities provide the electronic input representation used by the meta-GGA modelling components. The implementation uses JAX to support differentiable calculations.

The iso-orbital indicator is particularly relevant because it helps distinguish regions with different orbital characteristics, providing information beyond that contained in the density and its gradient alone.

## 2. Physics-informed neural exchange

How can a neural network learn a flexible exchange enhancement factor while respecting known physical behaviour?

MetaXC implements a neural exchange-enhancement architecture with a non-negative learned correction:

\[
F_x(s,\alpha)=1+\frac{\kappa C(s,\alpha)}{\kappa+C(s,\alpha)}
\]

where `C(s, alpha)` is a non-negative neural correction and `kappa` controls the upper bound.

The architecture enforces:

- `F_x(0, alpha) = 1`
- `F_x(s, 0) = 1`
- `1 <= F_x < 1 + kappa`

These conditions encode the uniform-density limit, a model-specific iso-orbital gate, and an upper bound on the enhancement factor.

Physical considerations are therefore incorporated into the model architecture rather than treated only as penalties during training.

The implementation provides a basis for studying how descriptor-dependent neural corrections can be introduced while retaining selected physical properties of the exchange enhancement.

## 3. Exchange-correlation construction: neural exchange and SCAN correlation

An exchange-correlation functional requires a consistent treatment of both exchange and correlation. A learned exchange contribution therefore needs to be considered alongside a physically motivated correlation approximation.

MetaXC includes a neural meta-GGA exchange component and a spin-unpolarized implementation of SCAN correlation. This provides a concrete functional assembly in which the exchange and correlation contributions can be evaluated together.

The current implementation includes:

- Neural meta-GGA exchange enhancement.
- Exchange energy per particle and exchange energy density.
- SCAN correlation with PW92 correlation as its uniform-electron-gas reference.
- Alpha-dependent correlation interpolation.
- Numerically stable handling of the `alpha = 1` region.

This construction provides a computational basis for examining the interaction between a learned exchange model and an established meta-GGA correlation approximation.

The neural exchange architecture is implemented as a model component; it should not be interpreted as a fully trained or independently validated new XC functional.

## 4. Descriptor-space coverage: comparing different electronic environments

A central question in machine-learning functional development is whether the electronic environments represented in the available data are sufficiently diverse.

A model may perform well within a restricted descriptor domain while encountering substantially different conditions when applied to another molecular system. For this reason, descriptor-space analysis is an important part of the MetaXC workflow.

The project examines the descriptor distributions of molecular hydrogen (H₂) and water (H₂O), using PBE-derived electronic densities and descriptors.

This comparison is useful because the two systems provide different molecular electronic environments. H₂ offers a relatively restricted descriptor distribution, whereas H₂O, as a multi-atom molecule with chemically distinct bonding and spatial regions, samples a broader range of local electronic conditions.

The analysis considers:

- The distribution of reduced density gradients.
- The distribution of the iso-orbital indicator.
- Shared and system-specific regions of descriptor space.
- Electron-weighted overlap between descriptor distributions.

In the current histogram-based comparison, the analysis identifies:

| Descriptor-space measure | Result |
|---|---:|
| Shared occupied bins | 10 |
| H₂-only occupied bins | 87 |
| H₂O-only occupied bins | 1,392 |
| Electron-weighted distribution overlap | 0.092775 |

The overlap value depends on the selected descriptor domain and histogram binning. It is a measure of distributional similarity under the chosen analysis, not a direct measure of functional accuracy or proof of transferability.

The comparison illustrates why training-domain coverage deserves explicit attention when designing machine-learning XC approximations.

### Descriptor-space visualisation

**H₂ and H₂O descriptor comparison**

![H2 and H2O descriptor comparison](data/processed/h2_water_descriptor_comparison.png)

**H₂ and H₂O descriptor-space coverage**

![H2 and H2O coverage heatmap](data/processed/h2_water_coverage_heatmap.png)

**Water descriptor distribution**

![Water descriptor coverage](data/processed/water_descriptor_coverage.png)

## 5. Training-domain coverage and model representation

The choice of training domain can influence how a model represents the underlying functional behaviour.

MetaXC includes a controlled comparison of different descriptor sampling domains using the analytical PBE exchange enhancement as a reference target. This provides a way to examine the relationship between sampling coverage and approximation error before moving to more demanding reference-data-driven functional training.

The current comparison considers three descriptor domains:

| Sampling domain | Test MSE |
|---|---:|
| Uniform, `0–10` | `2.10 × 10⁻¹⁰` |
| Low-gradient, `0–2` | `1.64 × 10⁻⁸` |
| Restricted, `0–5` | `1.05 × 10⁻⁹` |

These results describe the reproduction of the analytical PBE enhancement under different sampling strategies. They are not results from training a new exchange-correlation functional against high-level quantum-chemical reference data.

The comparison provides a controlled setting for investigating how the coverage of descriptor space affects the numerical representation of a known functional form.

![Training domain coverage comparison](data/processed/coverage_training_comparison.png)

## 6. Electronic-structure calculations and the SCF workflow

Machine-learning XC models ultimately need to be considered in the context of electronic-structure calculations. Their practical relevance depends not only on their mathematical form, but also on how their energy contributions and derivatives can be evaluated within a self-consistent framework.

MetaXC uses PySCF as an electronic-structure backend for molecular calculations and descriptor generation. This provides access to molecular electron densities and kinetic-energy-density information required by the meta-GGA descriptor pipeline.

The broader computational workflow connects several stages:

1. Molecular electronic-structure calculations.
2. Extraction of density-based electronic descriptors.
3. Construction and evaluation of neural exchange models.
4. Combination of exchange and correlation contributions.
5. Analysis of descriptor coverage and model behaviour.
6. Development towards self-consistent integration and assessment.

The current framework provides functional components and electronic descriptor workflows relevant to this process. Full integration of the neural meta-GGA functional into a portable, self-consistent Kohn–Sham SCF workflow remains a subsequent development step.

This distinction is important: evaluating a functional component from supplied electronic descriptors is not equivalent to demonstrating a complete self-consistent calculation using that functional.

## 7. Framework organisation

MetaXC is organised around modular components that separate electronic representation, model construction, functional evaluation, and computational analysis.

| Component | Purpose |
|---|---|
| `descriptors/` | Meta-GGA electronic descriptor construction |
| `models/` | Neural exchange-enhancement architectures |
| `functionals/` | Analytical and neural exchange-correlation components |
| `experiments/` | Computational experiments and descriptor studies |
| `tests/` | Numerical and implementation tests |

The main implementation includes:

- JAX-based meta-GGA descriptor calculations.
- Analytical PBE exchange enhancement.
- Physics-informed neural exchange models.
- Neural meta-GGA exchange evaluation.
- Spin-unpolarized SCAN correlation.
- Combined exchange-correlation energy evaluation.
- Automated tests for model behaviour and numerical consistency.

The modular structure is intended to support the systematic development and comparison of alternative functional forms and descriptor representations.

## 8. Further development

The framework provides a foundation for several connected research directions:

- Training neural exchange-correlation models against accurate electronic-structure reference data.
- Expanding the physical constraints incorporated into neural architectures.
- Improving descriptor-aware sampling and training-domain coverage.
- Examining transferability across molecular systems and different electronic regimes.
- Developing self-consistent integration with Kohn–Sham electronic-structure solvers.
- Assessing the numerical stability, accuracy, and computational behaviour of learned functionals.

These directions connect the development of physically constrained models with the practical requirements of electronic-structure calculations.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AmaniAppNest/MetaXC.git
cd MetaXC
```

Install the package and development dependencies:

```bash
pip install -e ".[dev,dft]"
```

## Tests

Run the test suite:

```bash
pytest
```

The current test suite covers descriptor and model behaviour, neural enhancement constraints, and functional implementation checks.

**Latest recorded test result: 24 passed.**

---

## Scientific references

The theoretical and computational foundations of MetaXC are connected to established developments in density-functional theory, meta-GGA approximations, and machine-learning exchange-correlation models.

### Density-functional approximations

1. J. P. Perdew, K. Burke, and M. Ernzerhof, “Generalized Gradient Approximation Made Simple,” *Physical Review Letters* **77**, 3865 (1996).  
   https://doi.org/10.1103/PhysRevLett.77.3865

2. J. Sun, A. Ruzsinszky, and J. P. Perdew, “Strongly Constrained and Appropriately Normed Semilocal Density Functional,” *Physical Review Letters* **115**, 036402 (2015).  
   https://doi.org/10.1103/PhysRevLett.115.036402

3. J. P. Perdew and Y. Wang, “Accurate and simple analytic representation of the electron-gas correlation energy,” *Physical Review B* **45**, 13244 (1992).  
   https://doi.org/10.1103/PhysRevB.45.13244

### Machine learning for exchange-correlation functionals

4. S. Dick and M. Fernandez-Serra, “Machine learning accurate exchange and correlation functionals of the electronic density,” *Nature Communications* **11**, 3509 (2020).  
   https://doi.org/10.1038/s41467-020-17265-7

5. S. Dick and M. Fernandez-Serra, “Highly accurate and constrained density functional obtained with differentiable programming,” *Physical Review B* **104**, L161109 (2021).  
   https://doi.org/10.1103/PhysRevB.104.L161109

6. J. Kirkpatrick et al., “Pushing the frontiers of density functionals by solving the fractional electron problem,” *Science* **374**, 1385–1389 (2021).  
   https://doi.org/10.1126/science.abj6511

7. J. Wu, S.-M. Pun, X. Zheng, and G. Chen, “Construct exchange-correlation functional via machine learning,” *The Journal of Chemical Physics* **159**, 090901 (2023).  
   https://doi.org/10.1063/5.0150587

---

**MetaXC — Physics-informed machine learning for the development of transferable electronic-structure functionals.** 