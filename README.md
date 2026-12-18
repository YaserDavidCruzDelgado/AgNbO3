# AgNbO₃ — First-Principles Study

**Structural · Electronic · Vibrational Properties · Polar Energy Landscape**

[![ABINIT](https://img.shields.io/badge/DFT%20%2F%20DFPT-ABINIT-315A8A?style=for-the-badge)](https://www.abinit.org/)
![PBEsol](https://img.shields.io/badge/Exchange--correlation-PBEsol-6A8EAE?style=for-the-badge)
![MPI](https://img.shields.io/badge/Computing-MPI-4C8C72?style=for-the-badge)
![Python](https://img.shields.io/badge/Analysis-Python-F2C14E?style=for-the-badge)

This repository contains the input files, calculation outputs, analysis scripts and figures from a first-principles investigation of **cubic AgNbO₃**. The project uses density functional theory (DFT) and density functional perturbation theory (DFPT), as implemented in [ABINIT](https://www.abinit.org/), to examine the cubic reference structure, its electronic bands and phonon dispersions, and the energy landscape associated with an unstable polar mode.

The ideal cubic perovskite structure, with space group \(Pm\bar{3}m\), is treated as a **high-symmetry reference**, not assumed to be the stable experimental ground state.

---

## Project at a glance

| Topic | Main result |
|---|---|
| Reference structure | Five-atom cubic perovskite, \(Pm\bar{3}m\) |
| Exchange–correlation | PBEsol |
| Electron–ion interaction | Norm-conserving pseudopotentials |
| Equilibrium lattice parameter | Approximately **3.9495 Å** from the equation-of-state fit; **3.9487 Å** after automatic cell relaxation |
| Electronic gap | **1.4011 eV**, indirect along the sampled path, from \(M\) (VBM) to \(X\) (CBM) |
| Phonons | Unstable modes in the cubic reference structure; three degenerate polar modes at \(\Gamma\) near **−182.85 cm⁻¹** |
| Polar distortions tested | \([100]\), \([110]\) and \([111]\) |
| Lowest fully relaxed structure among those tested | The [110]-derived structure, approximately **0.81 meV** below [111] |

> **Scope:** The band extrema are identified along the selected high-symmetry path, not over a fully sampled Brillouin zone. The energy-landscape study is restricted to distortions of the five-atom primitive cell along three polar directions. The results therefore do not establish the complete experimental ground state of AgNbO₃.

---

## Repository map

The numbered directories follow the calculation workflow. Large ABINIT output files are retained alongside the corresponding inputs so that the calculations and post-processing can be traced.

```text
.
├── 01_convergence/
│   ├── ecut_5/ ... ecut_40/       # Plane-wave cutoff tests
│   └── run_convergence.sh         # Cutoff-scan script
│
├── 02_lattice_parameter/          # Energy/pressure versus lattice parameter
│
├── 03_relax/                      # Automatic structural relaxation
│
├── 04_bands/
│   ├── agnbo3_bandstructure.abi    # Band-structure calculation input
│   ├── agnbo3_band_analysis/       # Python analysis script and instructions
│   └── band_analysis_results/     # Band edges, groups, tables and plots
│
├── 05_phonons/
│   ├── 00_ground_state/
│   ├── 01_qgrid_111/               # 1×1×1 q-point grid
│   ├── 02_qgrid_222/               # 2×2×2 q-point grid
│   ├── 03_long_range_222/          # Dipole–dipole correction
│   └── 04_energy_landscape_unstable/
│                                  # Γ-mode distortions, energy scans,
│                                  # constrained/full relaxations and fits
│
└── results/                       # Main convergence and equation-of-state plots
```

### What is stored in each stage?

- **`01_convergence/`** — ABINIT inputs and outputs for the plane-wave cutoff study. The subdirectories `ecut_5` through `ecut_40` keep the individual runs separate. The electronic k-point grid was held at \(6\times6\times6\) during this test.
- **`02_lattice_parameter/`** — Calculations at different cubic lattice parameters, including the total energies and pressures used to estimate the equilibrium volume and lattice constant.
- **`03_relax/`** — Input, output and history files from the automatic L-BFGS structural relaxation.
- **`04_bands/`** — The band calculation and its post-processing. The analysis directory contains the Python script, a short README and its requirements. The results directory includes band-edge and band-group data in CSV/LaTeX formats, a band-gap summary and the plotted band structure.
- **`05_phonons/`** — DFPT calculations, DDB files, MRGDDB/ANADDB inputs and outputs, and the polar-mode energy-landscape work. The `04_energy_landscape_unstable/` directory contains the frozen-mode input structures, scripts, sampled energies, fitting results and relaxation data.
- **`results/`** — Main plots and supporting data/scripts for the cutoff convergence and equation-of-state analysis.

---

## Calculation workflow

### 1. Numerical convergence

The plane-wave cutoff was varied while keeping the electronic k-point grid fixed at \(6\times6\times6\). The resulting energy and pressure data were used to select the numerical settings for the subsequent calculations.

### 2. Equilibrium lattice parameter and structural relaxation

Total energy and pressure were evaluated for a series of cubic lattice parameters. A local quadratic fit to the energy data and a linear interpolation of the pressure sign change provided two estimates of the equilibrium volume. The resulting structure was then relaxed using the L-BFGS algorithm, allowing the cell volume to change while preserving its cubic shape.

### 3. Electronic band structure

The electronic bands were calculated along

\[
\Gamma-X-M-\Gamma-R-X-M-R.
\]

The calculation contains 52 bands and 86 points along the path, with 25 occupied bands per spin channel in the non-spin-polarized calculation. The post-processing script identifies the VBM, CBM, direct and indirect gaps, and groups of bands separated by the selected energy threshold. The calculated indirect gap is **1.4011 eV**, with the VBM at \(M\) and the CBM at \(X\). No orbital-projected density of states (PDOS) was calculated in this project; orbital-character statements in the report are attributed to published work.

### 4. Phonon dispersions and long-range interactions

Phonons were calculated using DFPT for \(1\times1\times1\) and \(2\times2\times2\) q-point grids. The DDB files from the latter grid were merged before interpolation with ANADDB. A further calculation included the long-range dipole–dipole contribution using Born effective charges and the electronic dielectric tensor.

The cubic reference structure shows dynamical instabilities. At \(\Gamma\), three degenerate unstable modes form a polar triplet. Long-range dipolar interactions modify the optical branches near the zone centre, but do not remove the instabilities.

### 5. Polar-mode energy landscape

The unstable zone-centre eigen-displacements were condensed along \([100]\), \([110]\) and \([111]\). Three different structural constraints were considered:

1. **Fixed cell:** all five atomic positions were fixed at each imposed displacement amplitude (`natfix = 5`), and the cubic lattice vectors were unchanged.
2. **Cell relaxed, internal coordinates fixed:** the five reduced atomic coordinates were constrained at the imposed distortion, while the cell was allowed to relax. This probes the coupling between the imposed distortion and homogeneous strain.
3. **Complete relaxation:** the lowest sampled configuration from each direction in the cell-relaxed scans was used as the starting point. The atomic constraints were removed; first the ions were relaxed at fixed cell (DS1), then both ions and cell were relaxed (DS2).

The [111] direction has the lowest sampled energy in the first two constrained scans. After complete relaxation, the [110]-derived structure is lowest among the three tested configurations, by approximately **0.81 meV** relative to [111]. This small difference should be interpreted within the numerical setup and the restricted set of structures explored.

---

## Computing and project workflow

The project was version-controlled in this [GitHub repository](https://github.com/YaserDavidCruzDelgado/AgNbO3) to keep the working files synchronized between the local computer and the **Shiva** computing cluster.

- **Local computer:** editing ABINIT input files, developing Python/shell scripts, organizing the project and post-processing the results.
- **Shiva cluster:** running the computationally demanding ABINIT DFT and DFPT calculations with MPI.
- **GitHub:** version control and synchronization of inputs, scripts, analysis files and selected outputs.

The repository includes `.abi` input files, shell scripts used to organize calculation batches, Python analysis/fitting scripts and the corresponding calculation outputs. Cluster-specific submission or execution settings may need to be adapted to the available environment.

---

## Main tools

- [ABINIT](https://www.abinit.org/) — DFT and DFPT calculations.
- [ABINIT documentation and tutorials](https://docs.abinit.org/) — basic calculations and response-function workflows.
- [Python](https://www.python.org/) — numerical analysis, fitting and plotting.
- qAgate — visualization of phonon eigen-displacements and structural distortions.
- [Git](https://git-scm.com/) and [GitHub](https://github.com/) — version control and synchronization.

### ABINIT tutorials used as references

- [Basic tutorial 1](https://docs.abinit.org/tutorial/base1/)
- [Basic tutorial 2](https://docs.abinit.org/tutorial/base2/)
- [Basic tutorial 3](https://docs.abinit.org/tutorial/base3/)
- [DFPT tutorial 1](https://docs.abinit.org/tutorial/rf1/)
- [DFPT tutorial 2](https://docs.abinit.org/tutorial/rf2/)

---

## Notes on interpretation

- The cubic \(Pm\bar{3}m\) structure is a reference configuration used to investigate instabilities; it is not asserted to be the ambient-pressure ground state.
- The \(2\times2\times2\) q-point grid is more informative than the \(1\times1\times1\) grid used here, but it does not demonstrate q-grid convergence.
- The reported band gap is obtained along the selected high-symmetry path. A full-Brillouin-zone search could, in principle, locate different extrema.
- The fitted energy wells are approximations to finite sets of DFT points. Their fitted minima are not identical by definition to the lowest sampled configurations.
- The lowest fully relaxed configuration is identified only among the three tested polar starting directions in the five-atom cell. Larger-cell octahedral tilts and antipolar distortions were not explored.

---

## Repository

**GitHub:** [YaserDavidCruzDelgado/AgNbO3](https://github.com/YaserDavidCruzDelgado/AgNbO3)

*Course project — PHYS0981, University of Liège.*
