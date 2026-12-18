# TODO

Status as of 2026-12-13 (branch `dev`): every item is done except the unticked one below.

Features and improvements, roughly by priority. "(at)" marks features the original GMRT scripts in
`refs/at` already have. "(mosaic)" marks features MOSAIC has. See `BUGS.md` for fixes; several of
the items below depend on those fixes being made first.

## Correctness infrastructure
- [x] **Test suite** (`pytest`). Cover at least:
  - `xyz2uvw` against a hand-computed case;
  - a single-baseline fringe orientation, to settle the E–W sign;
  - a round trip of the fitters on synthetic rotated Gaussians (axes, PA, centre);
  - tiling beam counts, filling factor and that no beams are duplicated;
  - WCS/`to_fits` orientation;
  - the IST→UTC conversion independent of `TZ`.
- [x] **One documented angle convention.** Store PA in `BeamEllipse` both as math angle and as
      astronomical PA (N through E), and use it everywhere.
- [x] Compare against the reference pipelines: run `refs/at/make_beam.py` + `make_tile.py` and
      `gmrtbeam` on the same inputs and check that the beams and tilings agree.

## Beam simulation
- [x] **Vectorise `GMRTBeam.compute`** with numpy, or a GEMM-like trick: `phase = 2π(U·l + V·m + W·(n−1))`
      over baselines × pixels in chunks. Alternatively use numba, or FFT gridding. Expect a
      speed-up of 100× or more, and drop the GIL-bound joblib threads.
- [x] **Correct PA mode** (`|Σ_k e^{iφ_k}|²`) and **IA mode** (primary beam only).
- [x] **Multiply by the primary beam** (the `hwhm` polynomials, or the full PBCOR polynomial) so
      sidelobes and edge beams have realistic sensitivity. Include an option to limit the tiling
      radius to some fraction of the primary-beam HWHM.
- [x] **Bandwidth and time averaging.** Average the PSF over channels in the band, and over the
      scan's hour-angle range. The original computes the beam at scan mid-time (at).
- [x] **Per-antenna weights or gains**, including complex weights (mosaic). Flagged antennas count
      as weight 0.
- [x] **Antenna bitmask input** (`ant_mask2str`), matching TGC's 32-bit mask, where bits 30–31 are
      C07X/S05X (at).
- [x] Use **apparent coordinates and apparent sidereal time** (the TETE frame) for HA, with the
      input epoch chosen by the caller (at).
- [x] Accept `astropy.time.Time`, `datetime`, or Unix timestamp inputs, not only `dd/mm/yy` strings
      in IST.
- [x] Add the site height to `GMRTLOC` (588 m for C02, from the GMRT Observer's Manual). The
      latitude and longitude are still the ones confirmed by Mekhala and Sanjay.
- [x] Auto-zoom the PSF grid around the main lobe, with finer cells, so compact beams fit
      accurately (mosaic).

## Fitting
- [x] **Fit at several isophote levels** (default 0.4/0.5/0.6) and pick the level whose tiling
      radius best matches the primary-beam HWHM (at: `auto_tile.select_tiling`).
- [x] Optional overlap→(a, b, θ) lookup table, as MOSAIC builds from 33 contour levels (mosaic).
- [x] **uv-plane fallback estimate**: turn `uvestimate` into a `BeamEllipse` and use it when the
      image-plane fits fail or look implausible, e.g. major axis > 2.5× the uv estimate (at).
- [x] Return fit quality: residuals, the lmfit `result` and parameter uncertainties.
- [x] Drop the heavy `opencv-python` dependency. Done with a direct least-squares ellipse fit
      (`fit.fitconic`, Halíř & Flusser 1998), since `EllipseModel` in scikit-image 0.26 fails on
      clean elliptical contours.

## Tiling
- [x] **Sky-coordinate output**: a method that returns beam centres as `SkyCoord` (with a proper
      inverse SIN projection) and as a table (`astropy.table`/CSV).
- [x] **Other tiling shapes and modes**: hexagon, ellipse, polygon or annulus boundaries, and a
      fixed-radius "variable overlap" mode (mosaic).
- [x] Tiling with a **fixed radius**, e.g. the primary-beam HWHM, that returns as many beams as
      fit (at: `make_tile -r`).
- [x] **Coverage and overlap maps** (beam hit counts, or the max of the beam responses over the
      field) and coverage statistics (mosaic: `calculateBeamOverlaps`).
- [x] **Coverage over time**: re-evaluate the beam shape across a scan with the tiling held fixed,
      and report when coverage drops below a threshold (mosaic: `example/overview.py`).
- [x] Simulate the **tiled-beam response map** by summing the actual shifted PSFs, not ellipses.

## SPOTLIGHT integration

These items, and the CLI, moved to [girih](https://github.com/astrogewgaw/girih) after
commit `e0b091e`; gmrtbeam is now a pure library.

- [x] **`tile2spotlight` writer**: `ra-dec_centers.txt` (`DEC_rad RA_rad idx`) with the
      16-node interleaving, the pointing beam at row 0, the 160 imaging beams, and the
      targeted/commensal modes (at).
- [x] **In-field target insertion**: cross-match a catalogue (FRB, PSR, RRAT, magnetar) within
      the primary beam and put dedicated beams on those sources (at: `ang_cal`, `sort_infield`).
- [x] **`auto_tile` equivalent**: a single entry point that takes an antenna mask, RA/Dec in
      radians, frequency, a Unix time and the number of beams, and produces the beam file, the
      tiling and a log (at).
- [x] **CLI** (`gmrtbeam beam|fit|tile|auto`), using `cyclopts` and `rich`.

## I/O and plotting
- [x] A sensible FITS output for the mosaic, e.g. a coverage image, plus a beam-centre table.
- [x] Export DS9 (as MOSAIC does) and CASA CRTF region files of the tiled ellipses:
      `GMRTMosaic.to_ds9` and `to_crtf`, both in ICRS. The CRTF convention (semi-axes, PA of the
      first axis North through East) follows the CASA docs and astropy-regions, and both files
      are checked by reading them back with astropy-regions.
- [x] Save and load a whole run (beam parameters, fit, tiling) as JSON/ASDF/HDF5 instead of
      pickles.
- [x] Sky overlays for tiling plots: primary-beam circle, catalogue sources, in-field
      targets (at: `plot_tile.py`, `replot_tile.py`).
- [ ] Overlay a background survey image (e.g. NVSS via astroquery's SkyView), as
      `refs/at/replot_tile.py` does. Not done: it needs network access and astroquery.
- [x] Plot the uv coverage without requiring `beam.data`.

## Packaging and docs
- [x] Re-export the public API in `__init__.py` (`GMRTBeam`, `BeamMode`, `BeamFitter`,
      `BeamEllipse`, `GMRTMosaic`, `__version__`).
- [x] Replace `pytz` with the standard-library `zoneinfo`.
- [x] Add the beams, fitting and mosaic notebooks to the docs toctree, and write API docs
      (autodoc/autoapi). Docstrings are needed for `interrogate`'s 85% threshold.
- [x] CI: lint (ruff), type-check (pyright), tests, and a docs build
      (`.github/workflows/ci.yml`, not yet run on GitHub).
- [x] Invalidate `GMRTBeam`'s caches (and its computed beam) when an input changes.
      `GMRTMosaic` has no cached properties any more.
