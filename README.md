# Gaia J1310-5319: data and analysis scripts

Data products and analysis scripts for the paper

> K. B. Burdge & A. Householder, *An Accreting 36 Minute White Dwarf–Hot Subdwarf Binary Discovered in a
> Periodicity Search of 1.64 Billion Gaia Photometric Time Series*, arXiv:XXXX.XXXXX (to be updated).

Gaia J1310-5319 (Gaia DR4 `source_id` 6068009304224118272; ICRS RA 197.582263°, Dec −53.324835°) is an eclipsing
binary with a 36.4-minute orbit. A Roche-lobe-filling hot subdwarf (sdO) transfers mass to a white dwarf through an accretion disk.

This repository contains only material for the paper's analysis of J1310-5319: the reduced Magellan/MIKE spectra,
derived light curves, eclipse timings, posterior samples, and the scripts that produce the paper's figures and quoted
numbers. It does not include the all-sky periodicity search that found the source.

## Contents

```
data/
  mike/                         Magellan Clay / MIKE spectroscopy, 2026 December 7 UT (14 blue + 14 red exposures)
    spectra/{b,r}00NN_merged.fits   reduced 1D spectrum per exposure and arm (orders merged), NN = frame 17..30
    exposure_times.csv              per-exposure timing: mid-exposure BJD_TDB, orbital phase, barycentric correction
    spectra_meta.csv                per-exposure wavelength zero point, barycentric correction, S/N
    rv_table.csv                    per-exposure radial velocities of the donor (paper Figure "RV curve")
    coadd/coadd_v4_{b,r}.fits       coadded spectrum in the donor's rest frame (input to the atmospheric fit)
    coadd/coadd_v4.npz              the same coadd as read by scripts/fig_spectrum.py
    coadd/coadd_v4_smear_kernel.npz orbital-smearing kernel of the coadd
  gaia/                         Gaia DR4 photometry of J1310-5319 (and of the comparison systems in Figure 1)
    J1310-5319_gaia_dr4_ccd_G_cleaned.csv    per-CCD G light curve as modelled: 843 samples in 100 transits
    *_EPOCH_PHOTOMETRY_CCD.csv               Gaia DR4 EPOCH_PHOTOMETRY_CCD (DataLink) for J1310-5319 and ZTF J1946+3203, J2130+4420, J2055+4651
    gaia_epochs.csv                          Gaia DR4 transit-level G, BP, RP epoch photometry of J1310-5319 with BJD_TDB
    gaia_{G,BP,RP}_dr4.npz                   transit-level light curves as used by scripts/bprp_colour_check.py
  timing/                       eclipse timings (Gaia per-CCD, TESS, ATLAS, ASAS-SN) and ephemeris fits
    oc_timings_adopted.csv          ADOPTED timings (paper O-C figure and ephemeris)
    oc_fits_adopted.txt             ADOPTED ephemeris fits (linear, quadratic; T0, P, Pdot); its final GR block (earlier set-B posterior) is marked superseded
    gaia_ccd_timings.csv, oc_timings_ccd.csv, timing_summary.txt, gaia_timings_variant_*.csv   per-CCD Gaia timing products and variants
    oc_timings_all.csv, oc_timings.csv  TESS / ATLAS / ASAS-SN timings (oc_all.py) and the earlier timings it reproduces
    flag_rule.txt                   what the Gaia per-CCD flag rule removes, per system
  tess/sector{64,99,100,101}_lightcurve.csv  TESS light curves extracted from TESScut cutouts (BJD_TDB, differential flux in e-/s)
  posterior/                    joint light-curve + spectrum fit (the adopted solution)
    ccdroche_post_subset25.npz      random 25 % subset of the 316,800 posterior samples, with their DR4-passband importance weights (w_dr4)
    ccdroche_summary.txt            convergence diagnostics and posterior summary (computed on the full chain)
    derived_ccdroche.txt            derived quantities
    ccdlc_post_subset25.npz, roche_post_subset25.npz   comparison posteriors drawn in the corner-plot figure (5 derived columns)
  orbit/summary.json, mc_main.npz  Galactic orbit Monte Carlo
  lcurve/coeffs_dr4.json        light-curve limb-darkening (4-coefficient), gravity-darkening and beaming coefficients per Gaia band, by set
                                name (adopted set: tlusty_50k), integrated through the official Gaia DR4 passbands (v3.5)
  sed/                          DECaPS2 / Gaia DR4 SED check and extinction
    decaps_phot.npz, decaps_dr4_diag.npz, zp_check_dr4.npz   photometry, SED residuals, DECaPS2-to-Gaia DR4 flux tie
    filters/svo_DECam_*.xml         DECam total throughputs (SVO Filter Profile Service)
    extinction_profile.csv          Edenhofer et al. (2024) extinction along the line of sight
scripts/                        figure and analysis scripts (Python 3; see below)
  paths.py                      every file location in one place
  style.py                      shared figure style; figures are written to figures/
  data/                         small inputs of the figure scripts
```

Size: about 70 MB, almost all of it the MIKE spectra.

## Time system

All times are **BJD_TDB** (Barycentric Julian Date, Barycentric Dynamical Time).

* MIKE: `mid_bjd_tdb` is the barycentric time at **mid-exposure**. Radial velocities are plotted and fitted at
  mid-exposure phase, and the RV fit accounts for orbital smearing within each exposure.
* Gaia DR4: each per-CCD sample has its own time. `af_obs_time` in the DataLink files is BJD(TCB) − 2455197.5 d,
  converted with `astropy.time.Time(af_obs_time + 2455197.5, format='jd', scale='tcb').tdb.jd` (`scripts/ccdlib.py`).
* Orbital phases in `exposure_times.csv` and `rv_table.csv` use the reference ephemeris
  T_ref = 2457900.023951431 BJD_TDB, P_ref = 2186.116742 s, with the quadratic O−C correction at the epoch of the
  spectra (`oc_s`, −68.2 s). Phase 0 is the deeper photometric minimum.
* Adopted quadratic ephemeris (paper Eq. "ephem"): T_min(E) = T0 + P E + ½ P Ṗ E², with T0 = 59211.370995(16) BMJD_TDB (= 2459211.870995 BJD_TDB, the convention of the files in data/timing),
  P = 2186.116348(14) s and Ṗ from `data/timing/oc_fits_adopted.txt`.

## File formats

### `data/mike/spectra/{arm}{frame:04d}_merged.fits`
Binary table (HDU 1). One file per exposure and arm (`b` = blue, 3500–5055 Å; `r` = red, 4850–9150 Å), on a
log-uniform wavelength grid with 4 km/s pixels. The extraction fits a Moffat profile along the slit together with a sky
model (paper Section "Observations and reduction").

| column | unit | meaning |
|---|---|---|
| `wave` | Å, **air**, **barycentric** | wavelength (wavelength zero point and barycentric correction applied) |
| `flux` | e⁻ s⁻¹ / response | **the flux used in the paper**: counts divided by the EG 21 response (a relative F_λ, not absolute: no slit-loss or extinction correction) |
| `err` | same as `flux` | 1σ error of `flux` per 4 km/s pixel |
| `flux_interp` | same | as `flux`, with the response replaced inside ±25 Å of the EG 21 Balmer lines by an interpolated blaze shape (check) |
| `flux_model` | same | as `flux`, with an earlier response that did not shift the DA model to EG 21's velocity (check) |
| `flux_joint` | same | as `flux`, from the extraction pass with the sky free in every row (noisier; check) |

Header keywords: `FRAME`, `ARM`, `DATEOBS` (UT start), `EXPTIME` (s), `BJDTDB` (mid-exposure BJD_TDB), `PHASE`,
`BARYCORR` (km/s, applied), `ZEROPT` (km/s, wavelength zero point applied), `WAVTYPE`, `FLUXUNIT`.
Pixels with no valid data (masked sky-emission rows, gaps) are NaN.

### `data/mike/exposure_times.csv`
`frame, arm, start_ut` (UTC, start of exposure), `exptime` (s), `mid_bjd_tdb`, `phase`, `cycle`, `bary_kms`
(barycentric correction, km/s), `airmass`, `oc_s, oc_err_s` (O−C correction used for the phase, s).

### `data/mike/spectra_meta.csv`
`frame, arm, zeropoint_kms` (wavelength zero point applied: telluric O₂ for red, transferred to blue), `bary_kms`,
`snr_per_4kms_pix` (median S/N per 4 km/s pixel).

### `data/mike/rv_table.csv`
Per-exposure RVs of the donor (km/s, barycentric), from a fit of TLUSTY/SYNSPEC NLTE templates
(T_eff 50150 K, log g 5.64, log He/H −0.50, v sin i 292 km/s) to each exposure, with orbital smearing modelled.
The paper uses the 14 blue-arm (`arm == b`) rows. The red-arm rows are included for completeness; their RVs are not adopted.

| column | meaning |
|---|---|
| `frame, arm, start_ut, exptime, mid_bjd_tdb, phase` | as in `exposure_times.csv` |
| `rv_kms` | radial velocity (km/s) |
| `err_formal, err_scaled, err_segjk` | formal error, formal × √χ²_red, jackknife over spectral segments |
| `err_adopted` | per-exposure error bar = max(`err_scaled`, `err_segjk`) |
| `chi2_red` | reduced χ² of the template fit |
| `resid_orbit, resid_orbit_noecl` | residual from the blue 14-exposure orbit / from the orbit fitted without the 3 in-eclipse exposures |
| `rv_win_e, err_win_e` | RV with the alternative line-window normalisation (paper appendix) |
| `rv_v5, err_v5` | RV from the previous template (comparison) |
| `in_eclipse` | 1 for the three exposures at phases 0.90–0.10 |

Orbit (V = γ − K₁ sin 2π(φ − φ₀)) from a global fit to the 14 blue-arm exposures: K₁ = 448.2 ± 11.2 km/s,
γ = −12.3 km/s, φ₀ = +0.0084. The quoted uncertainties are exposure jackknife errors.

### `data/mike/coadd/coadd_v4_{b,r}.fits`
The 14 exposures of each arm shifted to the donor's rest frame and averaged. Air wavelengths, with the orbit and γ removed
(header: K1 = 444.9 km/s, GAMMA, PHI0 of the RV solution used for the shift). Columns:
`wave` (Å), `flux_norm, err_norm` (continuum-normalised), `flux, err`, `continuum`, `n_exp` (number of exposures), `t_eff` (summed
exposure time per pixel, s). Tellurics, sky emission, and interstellar Ca II / Na D are masked in each exposure before
shifting. Orbital smearing within each exposure is not removed (`coadd_v4_smear_kernel.npz`). Neighbouring pixels are correlated.

### `data/gaia/J1310-5319_gaia_dr4_ccd_G_cleaned.csv`
`transit_id`, `af_ccd` (1–9), `bjd_tdb` (mid-exposure of the 4.42-s CCD sample), `g_flux`, `g_flux_error` (e⁻/s,
DR4 calibration). This is the output of `scripts/ccdlib.py` applied to `J1310-5319_EPOCH_PHOTOMETRY_CCD.csv`. A sample is
rejected if `ccd_acq_flags & 0xFF` has bit 7, 4, 3, or 2 set, or if `phot_ccd_proc_flags` has bit 1, 3, 4, 5, 6, or 8 set
(DR4 documentation Sect. 25.12.2). Samples are then clipped at 5 MAD about their own transit median, and only transits with
at least 5 samples are kept. This leaves 843 samples in 100 of 102 transits.

### `data/gaia/gaia_epochs.csv`
DR4 transit-level epoch photometry: `g_obs_time_ds` (DR4 G time, units of 0.1 s), `g_flux, bp_flux, rp_flux` and
errors (e⁻/s), `transit_proc_flags`, `bjd_tdb`.

### `data/timing/oc_timings_adopted.csv`
One row per timing (Gaia yearly per-CCD timings, TESS sectors, ATLAS seasons, ASAS-SN seasons): `survey, filter, bin, year`,
`n` (points), `bjd_tdb` (time of the deeper minimum), `start_bjd, end_bjd`, `oc_s` (O−C relative to the reference ephemeris, s),
`err_minus_s, err_plus_s` (Δχ² = 1), `err_boot_s` (bootstrap over transits), `err_adopted_s`, `timestamp_offset_s` and
`oc_s_corrected` (ATLAS +15 s mid-exposure correction), `alternate_min_delta_chi2`, `flag`, `usable`. The paper fits Gaia + TESS + ATLAS. ASAS-SN is shown for comparison but not fitted.

### `data/posterior/ccdroche_post_subset25.npz`
`names` (14 sampled parameters), `flat` (samples × parameters), `lnp`, `blobs`, `ens` (ensemble), and derived columns
`d_q, d_i, d_M_WD, d_M_sdO, d_R_sdO, d_a, d_K1, d_M_chirp, d_R_disc, d_Teff, ...`. The chain was sampled with light-curve coefficients
integrated through an earlier version of the Gaia passbands. The paper quotes it importance-reweighted to the coefficients integrated
through the DR4 passbands (`data/lcurve/coeffs_dr4.json`), and two columns carry that reweighting row by row:
`chi2_LC_dr4` (light-curve χ² of the sample recomputed with the DR4 coefficients, at the same physical gravity-darkening exponent y_G)
and `w_dr4` = exp(−½[`chi2_LC_dr4` − `blobs[:, 0]`]), normalised to unit mean over this subset (range 0.83–1.20; effective sample size
99.8 %). The spectrum term does not depend on the Gaia passbands. Use `w_dr4` as sample weights to reproduce the adopted numbers;
without it the samples are equally weighted (the chain as sampled), and medians move by less than 0.02σ.
This file is a seeded random 25 % subset of the full chain. Its 16/50/84th percentiles agree with the full chain to
within Monte Carlo noise, so the last quoted digit of a number can differ slightly from the paper. `scripts/adopted.py`
loads it and applies `w_dr4` (`load(use_dr4=False)` gives the chain as sampled).

## Scripts

Requirements: Python ≥ 3.10, numpy, scipy, pandas, astropy, matplotlib, pyarrow. Some scripts also need corner,
dust_extinction, healpy, dustmaps, galpy (orbit), or legwork (LISA). Run each script from `scripts/`, for example
`cd scripts; python fig_rv.py`. Figures are written to `figures/`. Analysis scripts rewrite their output files in
`data/`, so `git diff` shows whether a re-run reproduces the distributed products.

| script | produces | runs from this repository alone? |
|---|---|---|
| `fig_rv.py` | RV curve | yes |
| `fig_four.py`, `ccdlib.py` | Figure 1 (per-CCD Gaia light curves of four systems) | yes |
| `fig_oc.py` | O−C diagram | yes |
| `fig_corner.py`, `adopted.py` | corner plot; adopted parameters (`python adopted.py`) | yes |
| `fig_orbit.py` | Galactic orbit and Toomre diagrams | yes |
| `fig_sed.py` | DECaPS2 SED figure | needs the Gaia DR4 passbands (external) |
| `flag_rule.py` | `data/timing/flag_rule.txt` | yes |
| `ccdtiming.py`, `run_timing.py` | per-CCD Gaia eclipse timings, `timing_summary.txt` | yes |
| `timing_adopted.py` | adopted ephemeris `oc_fits_adopted.txt` | yes (its final GR comparison uses superseded chains that are not distributed and is skipped) |
| `oc_all.py` | TESS / ATLAS / ASAS-SN timings `oc_timings_all.csv` | needs TESScut cutouts, ATLAS, ASAS-SN (external) |
| `fig_folds.py` | archival TESS / ATLAS / ASAS-SN folds | needs ATLAS and ASAS-SN (external) |
| `bprp_colour_check.py` | BP−RP colour check | needs the Gaia DR4 passbands (external) |
| `lisa_snr_adopted.py` | LISA S/N, GW strain, Ṗ_GR | needs the Gaia DR4 passbands (external) and legwork |
| `lisa_snr_gbgpu.py` | sky/polarisation factor of the LISA response | needs GBGPU and lisatools |
| `orbit_mc.py`, `dr4lib.py` | Galactic orbit Monte Carlo; DR4 photometric system and distance posterior | needs the passbands (external) and galpy |
| `extinction.py` | line-of-sight extinction | needs the Edenhofer et al. map (external, dustmaps) |
| `zp_check_dr4.py`, `decaps_dr4_diag.py` | DECaPS2 flux tie and SED residuals | needs DECaPS2 / Gaia DR4 field data and model spectra (see below) |
| `catalog_criteria.py` | why earlier hot-subdwarf / white-dwarf catalogues missed J1310-5319 | queries the ESA Gaia archive (DR2/EDR3, only for those catalogues' criteria) |
| `fig_cmd.py`, `cmd_extinction.py` | colour–magnitude diagram | needs Gaia DR4 gaia_source rows and a 100-pc sample (external), OpenWD spectra |
| `fig_spectrum.py`, `fig_lines.py` | coadded spectrum and atmospheric fit | needs the TLUSTY/SYNSPEC fitting code and grid (not distributed) |
| `fig_lc.py`, `fig_disc.py`, `fit_disc_comparison_ccd.py`, `fit_disc_converge_ccd.py`, `fit_disc_converge2_ccd.py` | light-curve fit, disk comparison (all read the DR4-passband coefficients in `data/lcurve/coeffs_dr4.json`) | needs the GPU port of LCURVE and its wrappers (not distributed) |

The light-curve models in the paper come from a custom GPU port of LCURVE (Copperwheat et al. 2010) with an added
opaque disk. That code, and the TLUSTY/SYNSPEC atmosphere-fitting code and model grid, are not part of this
release. The scripts that need them are included as provenance for the figures. Their outputs are distributed:
the posterior samples, `scripts/data/disc_comparison_fits_ccd_converged.jsonl` and `scripts/chi2_disc_comparison_ccd_converged.txt`
(best of the multi-start runs of `fit_disc_converge_ccd.py` and `fit_disc_converge2_ccd.py`, summarised by `fit_disc_converge_summary.py` in
`scripts/data/disc_converge_summary.txt`; the single-run fits of `fit_disc_comparison_ccd.py`, kept as their starting points in
`scripts/data/disc_comparison_fits_ccd.jsonl`, put the disk without edge irradiation in a local minimum). These were computed with the DR4-passband coefficients (`data/lcurve/coeffs_dr4.json`), as are the χ² values printed in the paper for
this comparison. `fig_lc.py` draws the maximum-posterior sample (sampled with the coefficients integrated through the earlier passbands) with the
DR4-passband coefficients; the plotted model changes by at most 4e-5 of the normalised flux.

### External inputs (public; not redistributed)

Put these files under `external/`, or point the environment variable `J1310_EXTERNAL` at another directory. The
expected layout is set in `scripts/paths.py`.

* **Gaia DR4 passbands and zero points** (`external/gaia-dr4-passbands/`): the unzipped
  `gaia-dr4-passbands.zip` from <https://www.cosmos.esa.int/web/gaia/dr4-passbands>, version 3.5.
* **Gaia DR4 per-CCD and epoch photometry**: already included for the four sources in `data/gaia/`. To re-download, use
  the Gaia archive DataLink service (`https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_PHOTOMETRY_CCD&ID=<source_id>&RELEASE=Gaia+DR4&FORMAT=csv`).
* **Gaia DR4 `gaia_source`** (for `fig_cmd.py`, `zp_check_dr4.py`): query the ESA Gaia archive
  (<https://gea.esac.esa.int/archive/>). The CMD background is the 100-pc selection given in the docstring of
  `fig_cmd.py`, saved as `external/gaia_dr4_100pc.parquet`.
* **TESS** (sectors 64, 99, 100, 101): 11×11-pixel TESScut cutouts centred on the target
  (<https://mast.stsci.edu/tesscut/>), saved in `external/tesscut/`. The extracted light curves are in `data/tess/`.
* **ATLAS** forced photometry at the target position from the ATLAS Forced Photometry Server
  (<https://fallingstar-data.com/forcedphot/>), saved as `external/atlas/atlas.txt` (the server's text format).
* **ASAS-SN** Sky Patrol light curve (<https://asas-sn.osu.edu/>), saved as `external/asassn/light_curve.csv`.
* **DECaPS2** (Saydjari et al. 2023) catalogue rows within 6″ and 4′ of the target, through NOIRLab Astro Data Lab, saved in
  `external/decaps/`. The derived photometry is included in `data/sed/`.
* **Edenhofer et al. (2024) 3D dust map**: `dustmaps` (`dustmaps.edenhofer2023.fetch()`), in `external/dustmaps_data/`.
* **PHOENIX** model spectra (Husser et al. 2013), used only to validate the DECaPS2 colour terms, in `external/phoenix/`.

## How to cite

If you use these data or scripts, please cite the paper (arXiv:XXXX.XXXXX; journal reference to be added) and this
repository. A BibTeX entry will be added when the paper is posted.

## License

* Code (`scripts/`): MIT License (`LICENSE`).
* Data products (`data/`): Creative Commons Attribution 4.0 International (`LICENSE-DATA`). Files derived from Gaia
  (`data/gaia/`, and the Gaia-based parts of `data/timing/` and `data/sed/`) remain subject to the ESA Gaia data terms:
  acknowledge the European Space Agency mission Gaia and the Gaia Data Processing and Analysis Consortium (DPAC).
