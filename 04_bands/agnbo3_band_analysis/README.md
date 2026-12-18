# AgNbO3 band-structure post-processing (ABINIT outputs only)

These scripts do **not** run ABINIT. They post-process the already-generated band eigenvalues.

## Files expected in `04_bands/`

Preferred inputs:

- `agnbo3_bandstructureo_DS2_EIG.nc` — band eigenvalues and, normally, reduced k-point coordinates.
- `agnbo3_bandstructureo_DS2_GSR.nc` — used for the reciprocal lattice vectors and, if present, occupation data.
- `agnbo3_bandstructure.abi` — fallback source for `nelect`.
- `agnbo3_bandstructureo_DS2_EBANDS.agr` — fallback if the NetCDF file cannot be read.

The script uses 25 occupied bands by default for this project (50 electrons, non-spin-polarized). Verify that this agrees with the actual ABINIT calculation. You can change this with `--nocc N`.

## Dependencies

From the `04_bands/` directory:

```bash
python3 -m pip install -r requirements.txt
```

`netCDF4` is preferred. The Python script also tries `h5py` and SciPy as NetCDF readers if `netCDF4` is unavailable. Matplotlib is required for the figure.

## Run

Copy `analyze_bandstructure.py` and `run_analysis.sh` into `04_bands/`, then:

```bash
chmod +x run_analysis.sh
./run_analysis.sh
```

Or invoke Python directly:

```bash
python3 analyze_bandstructure.py \
  --eig agnbo3_bandstructureo_DS2_EIG.nc \
  --gsr agnbo3_bandstructureo_DS2_GSR.nc \
  --abi agnbo3_bandstructure.abi \
  --nocc 25 \
  --group-gap-tol 0.05 \
  --plot-max 5.0 \
  --output band_analysis_results
```

If the NetCDF cannot be read, the script can use the existing Grace file:

```bash
python3 analyze_bandstructure.py \
  --eig missing_file.nc \
  --agr agnbo3_bandstructureo_DS2_EBANDS.agr \
  --nocc 25
```

## Outputs

The output folder contains:

- `bandgap_summary.txt` — VBM, CBM, gap and direct/indirect classification along the sampled path.
- `band_groups.csv` and `band_groups.tex` — contiguous band groups, their energy ranges and widths.
- `band_edges.csv` and `band_edges.tex` — VBM/CBM indices, coordinates and energies.
- `band_energies_relative_to_vbm.csv` — all eigenvalues relative to the VBM.
- `band_structure_vbm_zero.pdf` and `.svg` — plot with VBM set to 0 eV and an upper energy limit of 5 eV.
- `pdos_limitation.txt` — explains why the provided files cannot yield atom/orbital-resolved PDOS.

## Interpretation limits

1. VBM and CBM are found on the k-point path in the band-structure calculation. The calculated gap and its direct/indirect character are therefore **path results**, not guaranteed global extrema over the entire Brillouin zone.
2. Band groups are separated when the global energy separation between adjacent bands exceeds `--group-gap-tol` (default 0.05 eV). The group width is `E_max - E_min` across all k-points and all bands in that group. Inspect `band_groups.csv` if you want to test a different threshold.
3. The listed EIG/EIG.nc and DEN files do not contain the orbital projections needed to calculate Ag 4d, Nb 4d and O 2p PDOS. No orbital character is guessed by the script. A qualitative bond discussion based on published literature must be identified as such, not presented as a projection from this calculation.
