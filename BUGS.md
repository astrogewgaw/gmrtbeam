# Known bugs

Bugs found in `src/gmrtbeam/` while reviewing the code against MOSAIC (`refs/mosaic`) and
the original GMRT scripts (`refs/at`). Items marked **[verified]** were reproduced numerically
(test beam: 650 MHz, RA 12h, Dec +30°, 01/01/25 12:00:00 IST, all default arguments).
Line numbers refer to the working tree as of 2026-11-27, including uncommitted changes.

Severity: **High** means wrong science output. **Medium** means wrong output in some cases, or a
broken feature. **Low** means robustness or cosmetic problems.

Each bug lists **possible fixes**. Where there are several, the recommended one comes first.

## Status (2026-12-13, branch `dev`)

Every bug below has been fixed; the original descriptions are kept for reference. Each fix has a
test in `tests/`.

| # | Fix |
|---|-----|
| 1 | Gaussian fitted on a proper mesh, in (l, m), starting from the image moments (A + C). |
| 2 | `zoneinfo`; `pytz` dropped; `obstime` accepts `Time`, `datetime`, Unix time or ISO (A). |
| 3 | 30 real antennas; `GMRTMASKORDER` for masks; placeholders and unknown names rejected (A + C). |
| 4 | PA is `\|Σ w e^{iφ}\|²`; PC is `(PA − IA)/2`; `data` is documented as power (A + B). |
| 5 | Columns increase westward; `pix2lm`/`lm2pix`; no `invert_xaxis` on WCS axes (A). |
| 6 | One convention on `BeamEllipse` (θ from East towards North, `pa_deg`); round-trip tests. |
| 7 | Mosaic WCS in arcsec, fixed `NPIX`, not cached; shared `make_wcs` (A + B). |
| 8 | Vectorised lattice; exactly N beams nearest the centre (B). |
| 9 | IA is the primary-beam pattern; unknown modes raise; no uninitialised memory (A). |
| 10 | Contour enclosing the peak, ordered axes, short contours skipped, `BeamFitError`, OpenCV dropped. |
| 11 | Odd grids centred on a pixel; `CRPIX = (npix + 1)/2` (A). |
| 12 | `fixcenter`, with `"vary": not fixcenter` (A). |
| 13 | Explicit root selection; `GMRTBANDS` table; `pbradius`, `primarybeam`. |
| 14 | Nearest band with a warning between bands; errors in MHz (B). |
| 15 | Changing an input invalidates cached properties and the beam (B). |
| 16 | `GMRTANTNAMES` is a tuple; `gac` defaults to a fresh list. |
| 17 | `PC` keys removed; one WCS builder. |
| 18 | HA and Dec of date from astropy's `HADec` chain; `frame="apparent"` for TGC input (A). |
| 19 | `decrad > −20°`; `fovscale` parameter. |
| 20 | `plotuv` needs no computed beam. |
| 21 | Vectorised numpy kernel, chunked; joblib dropped (A). |
| 22 | FITS: tiled-response map, plus a `BEAMS` table extension (A + B). |
| 23 | First ellipse labelled, the rest `_nolegend_`. |
| 24 | Cutout bounds clamped (A); main lobe touching the edge raises, or the field is widened. |
| 25 | All notebooks, a CLI page and an API page in the toctree; notebooks re-executed. |
| 26 | Nothing to do: the modules are committed as 644. |

## Suggested order of work

1. **#2, #3, #12, #16, #19** are one-line fixes with no dependencies. Do them first.
2. **#5, #11, #1, #6, #10** all concern orientation and pixel conventions, so fix them together.
   Agree on the pixel ↔ (l, m) ↔ (RA, Dec) convention first (#5, #11), then fix the fitters against
   it (#1, #6, #10). Finish with the round-trip tests described in #6.
3. **#8, then #7, #22:** tiling correctness, then the mosaic's WCS and FITS output.
4. **#4, #9, #21:** beam modes, plus vectorising `compute()`. A vectorised kernel makes PA and IA
   easy to add.
5. Everything else.

---

## High

### 1. The `gaussian` fitter evaluates the model only along the diagonal [verified]
`fit.py:101-102`
```python
X, Y = np.arange(Nx), np.arange(Ny)
xy = np.vstack((X.ravel(), Y.ravel()))
```
These are 1‑D ranges, not a mesh. `gaussian()` therefore returns `Nx` values along the diagonal
`x == y`, and lmfit broadcasts them against the `(Nx, Ny)` cutout. The fit is meaningless.

- On a synthetic Gaussian (σ = 6 × 2 px, PA 30°), the fitter returned axes of 12.7″ × 7.4″
  (expected 7.2″ × 2.4″) and a PA of about 71°.
- On the real PSF, it returned an almost circular 6.97″ × 6.94″ beam, while the `elliptical`
  fitter gave 9.2″ × 4.9″.

**Possible fixes**

- **A. Use a proper mesh, in (x = column, y = row) order** (recommended). The rest of the code then
  treats x as l and y as m:
  ```python
  row, col = np.unravel_index(np.argmax(data), data.shape)
  cutout = data[row - side : row + side, col - side : col + side]
  yy, xx = np.mgrid[0 : cutout.shape[0], 0 : cutout.shape[1]]   # yy = rows (m), xx = cols (l)
  result = model.fit(cutout.ravel(), params, xy=(xx.ravel(), yy.ravel()))
  xpix = result.best_values["x0"] + col - side    # column → l
  ypix = result.best_values["y0"] + row - side    # row    → m
  ```
  Rename `xc, yc` to `row, col` so the order can't be mixed up again. That mix-up is the root of
  half of #6.
- **B. Use `astropy.modeling.models.Gaussian2D` with `fitting.LevMarLSQFitter`** (or
  `TRFLSQFitter`). Its `theta` is documented as counter-clockwise from +x, it exposes
  `x_fwhm`/`y_fwhm`, and it removes the hand-written model along with the lmfit dependency. The
  meshgrid fix from A is still needed.
- **C. Get the starting guess, or a fallback, from image moments.** Take pixels above the isophote
  in the main lobe. Their intensity-weighted covariance matrix gives the axes (from √eigenvalues)
  and the angle (from the eigenvectors) with no ambiguity. This also makes a good third fitter.

Whichever you choose, add a test that recovers a synthetic rotated Gaussian (see #6).

### 2. Timezone: naive `datetime.astimezone()` uses the *machine's* timezone, not IST [verified]
`core.py:187`
```python
datetime.strptime(...).astimezone(local)
```
On a naive datetime, `astimezone()` assumes the system local zone. With `TZ=UTC`, an input of
`12:00:00` IST becomes 12:00 UTC (17:30 IST), a 5.5 h error in LST and hour angle. It only works by
accident on machines set to IST.

This line is an **uncommitted regression**: HEAD used `local.localize(...)`, which is correct. The
original `refs/at/set_obs_par.py:51-52` had the same bug.

**Possible fixes**

- **A. Use the standard-library `zoneinfo`** (recommended; it also removes the `pytz`
  dependency):
  ```python
  from zoneinfo import ZoneInfo
  dt = datetime.strptime(f"{self.datestr} {self.timestr}", "%d/%m/%y %H:%M:%S")
  return dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
  ```
- **B. Revert to `pytz.timezone("Asia/Kolkata").localize(dt)`.** Note that with pytz,
  `dt.replace(tzinfo=pytz.timezone(...))` is *wrong*: it uses the LMT offset of +05:53.
- **C. Avoid timezones entirely.** IST has no DST, so
  `Time(dt_naive.isoformat(), scale="utc") - 5.5 * u.hour` works.

Also let callers pass an `astropy.time.Time` or an aware `datetime` directly (see TODO). Add a test
that sets `os.environ["TZ"] = "UTC"` and calls `time.tzset()`, then checks the conversion
`12:00 IST → 06:30 UTC`.

### 3. The default antenna list includes the non-existent C07 and S05
`core.py:153`, `core.py:29-61`

`gac` defaults to `GMRTANTNAMES`, which has 32 entries. C07 and S05 are placeholders whose
coordinates almost coincide with W06. So by default:

- the beam is computed with two phantom antennas, which add duplicate long W06-like baselines and
  over-weight them;
- C07–S05 contributes a zero-length baseline.

The original code (`refs/at/gmrt_beam.py:54-58`) used the 30 real antennas by default, and named
the placeholders `C07X`/`S05X` so they could not be selected by mistake.

**Possible fixes**

- **A. Split the constants** (recommended):
  - `GMRTANTS` holds the 30 real antennas only, and `GMRTNUMANT = 30`.
  - A separate `GMRTMASKORDER` tuple holds the 32 names in TGC bitmask order (`..., "C07X",
    "S05X"`). Use it only to decode antenna masks (see TODO).
  - Default `gac` to `list(GMRTANTS)` (see also #16).
- **B. Keep one table but tag the placeholders,** e.g. `GMRTPLACEHOLDERS = {"C07", "S05"}`, and
  default to `[a for a in GMRTANTNAMES if a not in GMRTPLACEHOLDERS]`.
- **C. Validate in `__post_init__`.** Raise on unknown names, warn on placeholders, and
  de-duplicate. This guards user-supplied lists too.

### 4. The phased-array (PA) beam formula is wrong
`core.py:379-388`

The code computes `|Σ_{pairs} exp(2πi·b_AB·s)|`, the magnitude of a sum over *baselines*. The
tied-array power beam is `|Σ_k exp(2πi·u_k·s)|² = N + 2·Σ_{pairs} cos(2π·b_AB·s)`, a sum over
*antennas* that includes the self terms. MOSAIC uses this form (`beamforming.py`/
`interferometer.py:331`).

The original `ph_beam` (`refs/at/make_beam.py:34-38`) summed over antennas, but had its `return`
inside the loop, so it only ever used the first antenna.

**Possible fixes**

- **A. Sum over antennas** (recommended). This is O(N) per pixel instead of O(N²):
  ```python
  phi = 2 * np.pi * (u_k * ll + v_k * mm + w_k * (nn - 1))   # shape (N,)
  V = np.exp(1j * phi).sum()
  beamgrid[j, i] = np.abs(V) ** 2          # power; use np.abs(V) for the voltage pattern
  ```
- **B. Reuse the PC sum before normalising:** `PA = N + 2 * PC_raw`. This is cheap if PC is already
  computed, and makes the PA/PC relationship explicit.

Document whether `data` is power or voltage. Note that after peak normalisation, PA has a floor of
about `1/N` where PC goes negative. That difference matters for the contour levels in fitting.

### 5. Beam images and WCS disagree in the East–West direction
`core.py:291-313`, `core.py:372-388`, `core.py:490`, `mosaic.py:261`

- `compute()` puts increasing `l` along increasing column index. Since `u` ≈ +Y = East at HA = 0,
  `l` is East.
- The WCS has `CDELT1 < 0`, so increasing column means decreasing RA (West).
- The array written by `to_fits()` is therefore mirrored E–W relative to its header. Because
  mirroring a point-symmetric PSF flips the sign of its position angle, the fitted PA is also
  affected.
- `plotsky()` and `GMRTMosaic.plot()` then call `ax.invert_xaxis()` on a WCSAxes. The picture looks
  East-left, but the RA tick labels now increase to the right.

*Where this came from:* the original code never attached a WCS to the beam, and had no FITS
output. `refs/at/plot_beam.py` plots in plain `l`/`m` arcsec with `invert_xaxis()`, which the port's
`GMRTBeam.plot()` still does correctly. Its sky tiling plot (`refs/at/plot_tile.py`) uses a WCS only
as a blank canvas. It places beams with a proper inverse SIN projection (`gmrt_tile.lm2radec`, with
+l = +RA) and does **not** invert the axis. So `plotsky()`, the beam `to_fits()`, and the
`invert_xaxis()` on WCS axes are all new in the port.

**Possible fixes**

- **A. Store images in standard FITS orientation, so column increases westward** (recommended).
  - In `compute()`, use `ll = +0.5*fov - i*delta`, or flip once at the end with
    `beamgrid = beamgrid[:, ::-1]`.
  - Keep `CDELT1 < 0`.
  - Remove `invert_xaxis()` from `plotsky()` and `GMRTMosaic.plot()`, since WCSAxes already puts
    East on the left.
  - In `plot()` (plain axes), use `extent=(+side/2, -side/2, -side/2, +side/2)` and drop
    `invert_xaxis()`.
  - Give `GMRTBeam` a single helper, `pix2lm(row, col) -> (l, m)` (or use
    `self.wcs.pixel_to_world`). The fitters must convert pixels to arcsec only through it, never by
    hand. Otherwise #6 comes back.
- **B. Keep the data as it is and set `CDELT1 > 0`.** This is legal FITS and the viewers cope, but
  it is unconventional and confusing when people compare the output with other images.
- **C. Flip only at the edges:** `np.fliplr` inside `to_fits()` and `plotsky()`. This is the
  smallest change, but leaves two orientations alive in the code. Not recommended.

**Test.** The PSF is point-symmetric (apart from the w-term), so a single baseline can't tell
which way East is. Instead:
- build a synthetic 3-antenna array elongated NE–SW;
- the PSF should be elongated NW–SE;
- use `beam.wcs.pixel_to_world` to check that the PSF's long axis points towards (RA−, Dec+) and
  (RA+, Dec−).

### 6. The fitted ellipse's angle convention is inconsistent across functions
`fit.py:25-33`, `fit.py:57-64`, `fit.py:117-131`, `mosaic.py:84`

- `gaussian()` puts its `Wx` axis at angle `−θ` from the first coordinate. That coordinate is the
  *row* (m) index, because `xc, yc = unravel_index(...)` returns `(row, col)` (`fit.py:90-94`).
- `BeamEllipse.new` uses `r(p) = (b/2)/√(1−e²cos²(p+t))`, which puts the major axis at `−t`.
- `fit()` then adds or removes 90° depending on whether `Wx > Wy`. The uncommitted diff changed
  `t = theta + 90` to `t = theta`, which suggests this is being tuned by eye.
- `mosaic.gridder` re-maps `t → π − t`.
- `x0`/`y0` are taken in (row, col) order but used as (l, m) offsets (`fit.py:118-137`,
  `fit.py:150-165`).

For the `elliptical` model these errors happen to cancel: the synthetic PA of 30° came back as
30.1°. For the Gaussian, they don't.

**Possible fixes**

1. **Pick one convention and document it on `BeamEllipse`.** Recommended:
   - `a ≥ b` are full axes in arcsec;
   - `theta` is the angle of the major axis in radians, measured counter-clockwise from +l (East)
     towards +m (North), normalised to [0, π);
   - add a derived property `pa_deg = (90 - rad2deg(theta)) % 180`, the astronomical PA measured
     North through East, for output and logging.
2. **Fix `gaussian()`** to the textbook rotated form, where `theta` is the angle of the `Wx` axis:
   ```python
   dx, dy = x - x0, y - y0
   xr =  dx * np.cos(theta) + dy * np.sin(theta)
   yr = -dx * np.sin(theta) + dy * np.cos(theta)
   Z = A * np.exp(-0.5 * ((xr / Wx) ** 2 + (yr / Wy) ** 2))
   ```
   After fitting: if `Wy > Wx`, swap them and add 90°. Normalise to [0°, 180°). Make no other
   adjustments.
3. **Fix the `elliptical` path.** Pass `contour[:, ::-1]` (i.e. (col, row) = (x, y)) to
   `cv2.fitEllipse`. With `origin="lower"`, the returned `angle` is then counter-clockwise from +x
   for the first axis. Take `theta = angle` if `w ≥ h`, else `angle + 90`. Alternatively, switch to
   `skimage.measure.EllipseModel` (see TODO), whose `(xc, yc, a, b, theta)` convention is
   documented.
4. **Convert pixels to (l, m)** only through the helper from #5. If columns run westward, flipping
   l also maps the angle θ to π − θ. Do that once, inside the helper, and nowhere else.
5. **Fix `BeamEllipse.new`** to use the parametric form, which has no sign trap and no `e`:
   ```python
   p = np.linspace(0, 2 * np.pi, 360)
   x = x0 + 0.5 * a * np.cos(p) * np.cos(t) - 0.5 * b * np.sin(p) * np.sin(t)
   y = y0 + 0.5 * a * np.cos(p) * np.sin(t) + 0.5 * b * np.sin(p) * np.cos(t)
   ```
6. **Fix `gridder`.** Delete the `t → π − t` remap and rotate the lattice by `ellipse.theta`
   directly. The lattice's x axis should be the major axis.
7. **Add round-trip tests** for both fitters on synthetic Gaussians at θ ∈ {0°, 30°, 60°, 90°,
   120°, 150°}. Check that axes are within 2% and θ within 1°. Also add a check that the tiled
   ellipses, drawn via WCS, line up with the PSF's own 0.5 contour.

---

## Medium

### 7. `GMRTMosaic.wcs` scale is wrong by ~2×10⁵ [verified]
`mosaic.py:44`
```python
dra = ddec = 2.2 * np.rad2deg(self.radius) / self.npix
```
`self.radius` is in **arcseconds**, not radians. With the test beam, `CDELT` came out as ±65.4° per
pixel.

This was introduced in the port. The original `refs/at/plot_tile.py::set_wcs` divides the radius by
3600 before using it, and fixes `n_pix=100`.

Two related problems:
- `npix` is set to the *number of beams*.
- `npix` is a `cached_property`, so if anything reads it before `tile()`, it is frozen at `nbeams`.

**Possible fixes**

- **A. Convert units and fix the pixel count** (recommended):
  ```python
  NPIX = 512
  @property                      # not cached: radius changes after tile()
  def wcs(self) -> WCS:
      if self.radius <= 0:
          raise RuntimeError("call tile() first")
      cdelt = 2.2 * self.radius / 3600 / NPIX
      ... "CDELT1": -cdelt, "CDELT2": cdelt, "CRPIX1": NPIX / 2 + 1, "CRPIX2": NPIX / 2 + 1 ...
  ```
- **B. Build it from the beam's WCS.** Take `self.beam.wcs` (after fixing #5 and #11) and only
  change `CDELT`/`NAXIS`/`CRPIX`, so both WCSs share one code path. Consider a module-level
  `make_wcs(ra, dec, cdelt_deg, npix)` helper used by both classes.

### 8. The over-provisioning logic in `GMRTMosaic.tile` is dead code; when it does run, it copies the wrong beams
`mosaic.py:117-197`

- `gridder()` is always called with `N=self.nbeams`, so it never returns more than `nbeams`
  positions. As a result:
  - `n = floor(N*fac)` is never reached, so the `Nopt == n` branch is dead;
  - `fac += 0.05` has no effect on the grid;
  - the `Nopt > N` trimming branch (`mosaic.py:185-195`) never runs.
- The truncation simply keeps the *first* `N` grid points in raster order. That gives a lopsided,
  non-circular tiling instead of the `N` points closest to the centre. MOSAIC and the original code
  ask for the inflated `n` and then drop the outermost beams.
- If the trimming branch were reached, it has an indexing bug:
  ```python
  if ix not in distant:
      X[i], Y[i] = x[i], y[i]   # should be x[ix], y[ix]
  ```

**Possible fixes**

- **A. Minimal patch.** Call `gridder(N=n, ...)`, size its output arrays by `n`, and replace the
  trimming loop with:
  ```python
  keep = np.argsort(np.hypot(x[:Nopt] - X0, y[:Nopt] - Y0))[:N]
  X, Y = x[keep], y[keep]
  ```
- **B. Rewrite `gridder`** (recommended), vectorised and with no cap:
  - generate every lattice point inside radius `R` with `np.mgrid` over column and row indices;
  - apply the half-row offset to odd columns, rotate, and optionally recentre;
  - return *all* points.

  The optimiser then reduces to: find the smallest `R` for which the count is ≥ N (bisection on
  `R`, starting from `½√(N·a·b/eff)`), then keep the `N` points nearest the centre. This replaces
  the two nested loops with their four tuning knobs (`fac`, `dgrid`, `beamusage`, `areausage`),
  is deterministic, and always returns exactly N beams.
- **C. Port MOSAIC's `createTiling` "variable_size" search** (`refs/mosaic/src/mosaic/tile.py`).
  Worth it only if the other boundary shapes from TODO are wanted at the same time.

After the fix, add a test that `tile()` returns exactly `nbeams` unique positions, and that the
beam centroid lies within one beam of the pointing.

### 9. IA mode produces garbage
`core.py:370`, `core.py:378-396`

`BeamMode.IA` has no `case` in `compute()`, and `beamgrid` is created with `np.ndarray(...)`,
which is uninitialised memory. Calling `compute()` with `mode=BeamMode.IA` returns whatever was in
that memory, normalised.

**Possible fixes**

- **Always:** allocate with `np.zeros(...)`, and add `case _: raise NotImplementedError(self.mode)`
  so a missing mode can never fail silently again.
- **A. Implement IA as the primary-beam pattern** (recommended). `I_IA = Σ_k |V_k|² ∝ N·PB(r)`.
  Evaluate the full PBCOR polynomial (constant term 1.0, not the 0.5 used for `hwhm`) at
  `r = √(l² + m²)` in arcmin × f_GHz. Over the small field of `compute()` this is nearly flat, so
  also offer it on a larger grid. This shares code with the "multiply by primary beam" item in
  TODO.
- **B. Remove `IA` from `BeamMode`** until it is needed.

### 10. `elliptical` fitter: unordered axes, crashes on short contours, can return nothing silently
`fit.py:140-167`

- `cv2.fitEllipse` returns `(w, h)` in no particular order, but the code assumes `(b, a)` with
  `a ≥ b`. If `w > h`, `BeamEllipse.new` computes `e = √(1 − b²/a²)` from a negative number and
  returns NaN.
- `cv2.fitEllipse` raises an error for contours with fewer than 5 points, which happens with small
  sidelobe islands.
- If no contour is within `maxoffset`, `self.contour` stays `None`. `GMRTMosaic.tile()` then does
  nothing and gives no warning.

**Possible fixes**

- **Order the axes:** `a, b = max(w, h), min(w, h)`, and add 90° to the angle when `h > w` (see
  #6 item 3).
- **Skip short contours:** `if len(contour) < 5: continue`.
- **Choose the contour that encloses the peak** instead of the one whose fitted centre is closest:
  - `skimage.measure.points_in_poly([[row, col]], contour)[0]`, or
    `matplotlib.path.Path(contour).contains_point(...)`;
  - this picks the main lobe directly, so the `maxoffset` heuristic and the confusing
    "keep the smaller one" comparison can go;
  - if several contours enclose the peak (nested levels), take the innermost.
- **Fail loudly:**
  - raise a `BeamFitError` (or return a status) when no suitable contour exists;
  - in `GMRTMosaic.tile()`, raise if `fitter.contour is None` instead of silently doing nothing;
  - optionally fall back to the uv estimate, as `refs/at/auto_tile.py` does (see TODO).
- **Drop OpenCV:** `skimage.measure.EllipseModel().estimate(points)` makes the same fit with a
  documented parameter order.

### 11. `CRPIX` is off by one pixel
`core.py:304-305`, `mosaic.py:56-57`

FITS pixels are 1-based. The phase centre (`l = 0`) is at 0-based index `npix/2`, which is FITS
pixel `npix/2 + 1`. MOSAIC uses `N/2+1` (`coordinate.py:528`). At 8 pixels per beam, this shifts
everything by 1/8 of a beam.

**Possible fixes**

- **A. Use an odd `npix`, centred on a pixel** (recommended). Use `l_i = (i - (npix - 1)/2)·delta`
  with `CRPIX = (npix + 1)/2`. The phase centre, and the PSF peak, then fall exactly on a pixel, so
  the peak is at the true value of 1 and the fitters' starting guesses are exact.
- **B. Keep even `npix` and set `CRPIX = npix/2 + 1`** in both WCS builders. This is the minimal
  change.
- **Test:** `beam.wcs.world_to_pixel(beam.coords)` should equal the 0-based index of `l = m = 0`,
  and `np.unravel_index(np.argmax(beam.data), ...)` should land there too.

### 12. `x0`/`y0` parameter semantics are inverted
`fit.py:110-111`

```python
"vary": fix
```
Under the default `fix=False`, the centre is held *fixed*. Passing `fix=True` lets it vary. The
original `fix_centre` option meant the opposite.

**Possible fixes**

- **A. Rename and invert** (recommended): `fit(..., fixcenter: bool = False)` with
  `"vary": not fixcenter`. The new name makes the meaning obvious, and the default (centre free)
  matches the original's default.
- **B. Keep the name `fix` but use `"vary": not fix`.** Check the notebooks in `docs/source/`,
  which may rely on the current (inverted) behaviour.

---

## Low

### 13. `hwhm` picks `roots()[0]` blindly
`core.py:319-325`

It happens to be the smallest positive real root today, but numpy does not guarantee root order.
`hwhm` is also never used.

**Fix:** select the root explicitly:
```python
r = poly.roots()
x = r[np.isclose(r.imag, 0) & (r.real > 0)].real.min()
hwhm = np.sqrt(x) / f_ghz
```
Factor the band lookup into a table, `GMRTBANDS = {2: (0.120, 0.250), ...}`, plus one function, so
the four copy-pasted branches go away. Either use `hwhm` (primary beam, tiling radius limit; see
TODO) or delete it.

### 14. Frequency gaps
`core.py:318-327`

500–550 MHz and 850–1000 MHz raise `ValueError`, although Band 4 extends to ~900 MHz and Band 5
starts at ~1000 MHz.

**Possible fixes**

- **A.** Confirm the band edges against the polynomial source (Santaji's 2023 note) and the
  current uGMRT band definitions, then update the table from #13.
- **B.** For frequencies between bands, use the nearest band's polynomial and `warnings.warn`
  instead of raising. The polynomials vary smoothly in `r·f`, so this is a reasonable
  approximation.
- Either way, put the frequency in the error message in MHz. It currently prints GHz but labels it
  MHz.

### 15. Stale cached properties
`GMRTBeam` and `GMRTMosaic` are mutable dataclasses with `cached_property`. Changing `f0`, `gac`,
the coordinates or `nbeams` after first access leaves `uvw`, `size`, `npix` and `wcs` stale.

**Possible fixes**

- **A. `@dataclass(frozen=True)` for `GMRTBeam`'s inputs** (recommended). Make variants with
  `dataclasses.replace(beam, f0=...)`. `cached_property` still works on frozen dataclasses because
  it writes to `__dict__` directly. Keep the outputs (`data`, `contour`, `grid`) as separate result
  objects returned by `compute()`, `fit()` and `tile()`, rather than mutated fields.
- **B. Invalidate on assignment:** override `__setattr__` to pop every `cached_property` name from
  `self.__dict__` whenever an input field changes.
- **C. Use plain `@property`** for the cheap values, and keep caching only for `allantennas` and
  `wcs`, behind explicit `functools.lru_cache` keyed on the inputs.

### 16. Shared mutable default
`field(default_factory=lambda: GMRTANTNAMES)` returns the module-level list itself, so mutating
`beam.gac` mutates the global.

**Fix:** `default_factory=lambda: list(GMRTREALANTS)` (combined with #3). Store `GMRTANTNAMES` as a
`tuple` so it cannot be mutated at all.

### 17. WCS keys have trailing spaces
`"PC1_1 "` etc., `core.py:308-311`, `mosaic.py:60-63`. They are silently ignored or warned about.

**Fix:** delete the four `PC` entries (identity is the default), or spell them `"PC1_1"`. Better
still, build the WCS once in a shared helper (see #7 B) so the error is fixed in one place.

### 18. ICRS coordinates combined with mean sidereal time
`core.py:165`, `core.py:199-203`

Precession from J2000 to date (~0.36° in 2026) is ignored, and so is nutation (mean vs apparent
LST). This slightly misplaces HA and the uv rotation. The original code switched to *apparent*
sidereal time in 2025, so the port has gone back to the older behaviour.

**Possible fixes**

- **A. Let astropy do the whole chain** (recommended; needs astropy ≥ 5.2):
  ```python
  from astropy.coordinates import HADec
  hadec = self.coords.transform_to(HADec(obstime=self.time, location=GMRTLOC))
  ha, dec = hadec.ha.radian, hadec.dec.radian    # use this dec in xyz2uvw too
  ```
  This handles precession, nutation and aberration consistently. Refraction is off unless you
  pass a pressure, which is the right default here.
- **B. Use TETE and apparent LST,** matching the original:
  - `ra_app = self.coords.transform_to(TETE(obstime=self.time, location=GMRTLOC)).ra`;
  - `lst = self.time.sidereal_time("apparent")`;
  - `ha = lst - ra_app`, and use the apparent Dec as well.
- Add an `epoch` / `frame` argument so callers can pass already-apparent coordinates straight from
  TGC without double-precessing them.

### 19. `fovsize` uses `self.dec.dms[0]`
`core.py:280`

The degrees component of a DMS tuple is fragile around 0°/−20°.

**Fix:** `10 if self.dec.deg > -20.0 else 30`. Consider making the factor a parameter as well.

### 20. `GMRTBeam.plotuv` ignores `self.data`
It only plots when `self.data is not None`, even though uv coverage doesn't need a computed beam.

**Fix:** remove the `if self.data is not None:` guard in `plotuv`'s inner `plotter`.

### 21. The `Parallel(require="sharedmem")` threads are GIL-bound
`core.py:398-403`

The pure Python double loop gets almost no speed-up: 5.4 s for 80×80 px, and ~9× longer for
Dec < −20°.

**Possible fixes**

- **A. Vectorise with numpy** (recommended). Precompute the baseline matrix `B` (n_bl × 3, in
  wavelengths). Then, per chunk of pixels:
  ```python
  L = np.stack([ll, mm, nn - 1])               # 3 × n_pix_chunk
  beam_chunk = np.cos(2 * np.pi * (B @ L)).sum(axis=0)
  ```
  Chunk so that `n_bl × chunk` stays at about 10⁷ elements: 435 baselines × 240² pixels is about
  200 MB in one go. PA becomes an antenna sum (#4), which is cheaper still. Expect a speed-up of
  100× or more. Drop joblib.
- **B. `numba.njit(parallel=True)`** with `prange` over rows. This keeps the loop readable and is
  as fast as A, at the cost of adding numba as a dependency.
- **C. FFT gridding** of the uv points, ignoring the w-term or with w-projection. This is the
  fastest for large grids, but it is approximate and adds complexity. Only consider it if
  time- or frequency-averaging (TODO) needs hundreds of PSFs.

### 22. `GMRTMosaic.to_fits` output is meaningless
It writes the `(X, Y)` tuple as image data, a `(2, N)` array, under a celestial WCS header.

**Possible fixes**

- **A. Write a table:** a `BinTableHDU` (or ECSV) with beam index, RA, Dec, and the l/m offsets in
  arcsec, plus the ellipse parameters and radius in the header. This is what downstream tools
  (SPOTLIGHT, DS9 regions) actually need.
- **B. Write a coverage image** on the fixed mosaic WCS from #7, e.g. the maximum over beams of
  each beam's response, as a primary HDU. The table from A goes in an extension.
- **C. Remove `to_fits`** until there is a defined use for it.

### 23. Legend de-duplication uses `set(labels)`
`mosaic.py:272`, so legend order is non-deterministic.

**Fix:** `legend = dict(zip(labels, lines))` already de-duplicates while keeping order, so pass
`legend.values(), legend.keys()` directly. Alternatively, set `label=` on the first ellipse only
and `"_nolegend_"` on the rest.

### 24. The `fit()` cutout wraps or empties near the edge
`data[xc-xside:xc+xside, ...]` (`fit.py:94`) silently wraps or empties if the peak is within
`xside` pixels of the edge.

**Possible fixes**

- **A.** Clamp the bounds with `r0 = max(row - side, 0)`, `r1 = min(row + side, npix)` (and the
  same for columns), then use `r0`/`c0` as the offsets when converting back to full-image pixels.
- **B.** Raise if the peak is not near the image centre. A peak at the edge means the field is too
  small or the beam is badly mis-pointed, and a fit would hide that.

### 25. Docs toctree is incomplete
`docs/source/contents.md` lists only `overview.ipynb`, which is untracked. `beams.ipynb`,
`fitting.ipynb` and `mosaic.ipynb` are not reachable.

**Fix:** add all four notebooks to the toctree, or use `:glob:` with `*.ipynb`. Run
`git add docs/source/overview.ipynb`. Consider running the notebooks during the docs build
(`nb_execution_mode = "cache"`), so they break visibly when the API changes.

### 26. File modes changed `100755 → 100644`
This applies to all `src/gmrtbeam/*.py` in the working tree.

**Fix:** none needed. Library modules don't need the executable bit, so committing 644 is correct.
If the change was accidental and you want to keep 755, run `chmod 755 src/gmrtbeam/*.py`, or
`git config core.fileMode false` to stop tracking mode changes.
