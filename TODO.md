# TODO

Features and improvements, roughly by priority. "(at)" marks features the original GMRT scripts in
`refs/at` already have. "(mosaic)" marks features MOSAIC has. See `BUGS.md` for fixes; several of
the items below depend on those fixes being made first.

## Correctness infrastructure
- [ ] **Test suite** (`pytest`). Cover at least:
  - `xyz2uvw` against a hand-computed case;
  - a single-baseline fringe orientation, to settle the E–W sign;
  - a round trip of the fitters on synthetic rotated Gaussians (axes, PA, centre);
  - tiling beam counts, filling factor and that no beams are duplicated;
  - WCS/`to_fits` orientation;
  - the IST→UTC conversion independent of `TZ`.
- [ ] **One documented angle convention.** Store PA in `BeamEllipse` both as math angle and as
      astronomical PA (N through E), and use it everywhere.
- [ ] Compare against the reference pipelines: run `refs/at/make_beam.py` + `make_tile.py` and
      `gmrtbeam` on the same inputs and check that the beams and tilings agree.

## Beam simulation
- [ ] **Vectorise `GMRTBeam.compute`** with numpy, or a GEMM-like trick: `phase = 2π(U·l + V·m + W·(n−1))`
      over baselines × pixels in chunks. Alternatively use numba, or FFT gridding. Expect a
      speed-up of 100× or more, and drop the GIL-bound joblib threads.
- [ ] **Correct PA mode** (`|Σ_k e^{iφ_k}|²`) and **IA mode** (primary beam only).
- [ ] **Multiply by the primary beam** (the `hwhm` polynomials, or the full PBCOR polynomial) so
      sidelobes and edge beams have realistic sensitivity. Include an option to limit the tiling
      radius to some fraction of the primary-beam HWHM.
- [ ] **Bandwidth and time averaging.** Average the PSF over channels in the band, and over the
      scan's hour-angle range. The original computes the beam at scan mid-time (at).
- [ ] **Per-antenna weights or gains**, including complex weights (mosaic). Flagged antennas count
      as weight 0.
- [ ] **Antenna bitmask input** (`ant_mask2str`), matching TGC's 32-bit mask, where bits 30–31 are
      C07X/S05X (at).
- [ ] Use **apparent coordinates and apparent sidereal time** (the TETE frame) for HA, with the
      input epoch chosen by the caller (at).
- [ ] Accept `astropy.time.Time`, `datetime`, or Unix timestamp inputs, not only `dd/mm/yy` strings
      in IST.
- [ ] Add the site height to `GMRTLOC`, and source the coordinates from an authoritative reference.
- [ ] Auto-zoom the PSF grid around the main lobe, with finer cells, so compact beams fit
      accurately (mosaic).

## Fitting
- [ ] **Fit at several isophote levels** (default 0.4/0.5/0.6) and pick the level whose tiling
      radius best matches the primary-beam HWHM (at: `auto_tile.select_tiling`).
- [ ] Optional overlap→(a, b, θ) lookup table, as MOSAIC builds from 33 contour levels (mosaic).
- [ ] **uv-plane fallback estimate**: turn `uvestimate` into a `BeamEllipse` and use it when the
      image-plane fits fail or look implausible, e.g. major axis > 2.5× the uv estimate (at).
- [ ] Return fit quality: residuals, the lmfit `result` and parameter uncertainties.
- [ ] Replace OpenCV with `skimage.measure.EllipseModel` to drop the heavy `opencv-python`
      dependency.

## Tiling
- [ ] **Sky-coordinate output**: a method that returns beam centres as `SkyCoord` (with a proper
      inverse SIN projection) and as a table (`astropy.table`/CSV).
- [ ] **Other tiling shapes and modes**: hexagon, ellipse, polygon or annulus boundaries, and a
      fixed-radius "variable overlap" mode (mosaic).
- [ ] Tiling with a **fixed radius**, e.g. the primary-beam HWHM, that returns as many beams as
      fit (at: `make_tile -r`).
- [ ] **Coverage and overlap maps** (beam hit counts, or the max of the beam responses over the
      field) and coverage statistics (mosaic: `calculateBeamOverlaps`).
- [ ] **Coverage over time**: re-evaluate the beam shape across a scan with the tiling held fixed,
      and report when coverage drops below a threshold (mosaic: `example/overview.py`).
- [ ] Simulate the **tiled-beam response map** by summing the actual shifted PSFs, not ellipses.

## SPOTLIGHT integration
- [ ] **`tile2spotlight` writer**: `ra-dec_centers.txt` (`DEC_rad RA_rad idx`) with the
      16-node interleaving, the pointing beam at row 0, the 160 imaging beams, and the
      targeted/commensal modes (at).
- [ ] **In-field target insertion**: cross-match a catalogue (FRB, PSR, RRAT, magnetar) within
      the primary beam and put dedicated beams on those sources (at: `ang_cal`, `sort_infield`).
- [ ] **`auto_tile` equivalent**: a single entry point that takes an antenna mask, RA/Dec in
      radians, frequency, a Unix time and the number of beams, and produces the beam file, the
      tiling and a log (at).
- [ ] **CLI** (`gmrtbeam beam|fit|tile|auto`), e.g. using `rich` (already a dependency) together
      with `typer` or `click`.

## I/O and plotting
- [ ] A sensible FITS output for the mosaic, e.g. a coverage image, plus a beam-centre table.
- [ ] Export DS9/CRTF region files of the tiled ellipses (mosaic).
- [ ] Save and load a whole run (beam parameters, fit, tiling) as JSON/ASDF/HDF5 instead of
      pickles.
- [ ] Sky overlays for tiling plots: primary-beam circle, NVSS/catalogue sources, in-field
      targets (at: `plot_tile.py`, `replot_tile.py`).
- [ ] Plot the uv coverage without requiring `beam.data`.

## Packaging and docs
- [ ] Re-export the public API in `__init__.py` (`GMRTBeam`, `BeamMode`, `BeamFitter`,
      `BeamEllipse`, `GMRTMosaic`, `__version__`).
- [ ] Replace `pytz` with the standard-library `zoneinfo`.
- [ ] Add the beams, fitting and mosaic notebooks to the docs toctree, and write API docs
      (autodoc/autoapi). Docstrings are needed for `interrogate`'s 85% threshold.
- [ ] CI: lint (ruff), type-check (pyright/mypy), tests, and a docs build.
- [ ] Make `GMRTBeam`/`GMRTMosaic` immutable (`frozen=True`) or invalidate caches when inputs
      change.
