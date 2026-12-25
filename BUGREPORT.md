# tripyview `workbench` branch — bug report

**Date:** 2026-07-10
**Branch audited:** `workbench` (commit at time of audit: `origin/workbench` HEAD)
**Method:** full read-through of all `tripyview/sub_*.py` modules (~28k lines), split across four parallel reviews (mesh/data core, transport/transect/MOC diagnostics, plotting, driver/utility/CLI), followed by manual verification of the four highest-severity claims against the actual source.
**Scope:** correctness bugs and clear inconsistencies only — not style, missing docs, or missing type hints.

This report does not fix anything; it documents findings and recommended fixes for someone to apply and test against real FESOM2 output before `workbench` is promoted to `main`.

---

## Severity legend

- 🔴 **Critical** — crashes or silently corrupts output under the function's own **default** arguments, on a documented/advertised feature.
- 🟠 **High** — crashes or silently corrupts output under common (non-default but not exotic) settings.
- 🟡 **Medium** — real bug, but on a narrow, rarely-exercised code path, or degrades gracefully.
- ⚪ **Low / cosmetic** — minor correctness issue or inconsistency, small practical impact.

Findings marked **[verified]** were confirmed by directly reading the code during this audit. Findings marked **[reported]** come from the sub-agent review and are stated with high confidence but were not independently re-read line-by-line.

---

## 🔴 Critical

### 1. `sub_dmoc.py:442-446` — `NameError`, density-space MOC crashes under default arguments **[verified]** — ✅ FIXED

```python
# line ~415-416
data_dMOC = xr.merge([data_dMOC, data_div], combine_attrs=which_combineattrs)
del(data_div)          # <-- data_div deleted here
gc.collect()

# line ~420-459, inside `if (do_bolus): ... if not do_wdiap:`
e_i = xr.DataArray(mesh.e_i[:,0], dims=['elem'])
aux_dmoc_div =                data_div['dmoc_bolus'].isel(nod2=e_i)   # <-- data_div no longer exists
e_i = xr.DataArray(mesh.e_i[:,1], dims=['elem'])
aux_dmoc_div = aux_dmoc_div + data_div['dmoc_bolus'].isel(nod2=e_i)   # same
e_i = xr.DataArray(mesh.e_i[:,2], dims=['elem'])
aux_dmoc_div = aux_dmoc_div + data_div['dmoc_bolus'].isel(nod2=e_i)   # same
```

`data_div` is deleted before this block runs. The dataset that actually holds `'dmoc_bolus'` at this point is `data_div_bolus` (loaded and renamed a few lines above, at line ~422-423). `load_dmoc_data()`'s own defaults are `do_bolus=True`, `do_wdiap=False`, so this crashes on essentially any call requesting `which_transf='dmoc'` or `'inner'` — the density-space MOC diagnostic credited to Dmitry Sidorenko in the README.

**Fix:** replace `data_div` with `data_div_bolus` on all three lines:

```python
e_i = xr.DataArray(mesh.e_i[:,0], dims=['elem'])
aux_dmoc_div =                data_div_bolus['dmoc_bolus'].isel(nod2=e_i)
e_i = xr.DataArray(mesh.e_i[:,1], dims=['elem'])
aux_dmoc_div = aux_dmoc_div + data_div_bolus['dmoc_bolus'].isel(nod2=e_i)
e_i = xr.DataArray(mesh.e_i[:,2], dims=['elem'])
aux_dmoc_div = aux_dmoc_div + data_div_bolus['dmoc_bolus'].isel(nod2=e_i)
```

**Applied:** as above, plus a fourth stray reference at (now) line 453 (`aux_dmoc_div.assign_attrs(data_div['dmoc_bolus'].attrs)`) that wasn't caught in the initial audit — also corrected to `data_div_bolus`.

---

### 2. `sub_tripyrun.py:293` — `KeyError`, `-d`/`-v` CLI flags crash on first use **[verified]** — ✅ FIXED

```python
for vname in inargs.variable:
    cnt, cnt_max = -1, -1
    for values in webpages["analyses"][analysis_name].values():   # <-- KeyError if analysis_name not present yet
        cnt_max = np.maximum(cnt_max, values['cnt'])
        if values['variable']==vname:
            cnt = values['cnt']
            break
    if cnt==-1:
        print(" --> could not find variable: {vname} in loaded webpage. This variable will be attached if it exist")
        cnt=cnt_max+1
```

The code assumes `webpages["analyses"][analysis_name]` already exists. On a fresh run (no prior `.json`, so `webpages["analyses"] = {}`), or when `-v` targets a diagnostic not yet in an existing results file, this raises `KeyError` — before the fallback logic that's clearly designed to handle exactly this case (`if cnt==-1: ... "will be attached if it exist"`) ever gets to run.

**Fix:** use `.get()` with a default empty dict so the loop simply doesn't execute and falls through to the existing fallback:

```python
for values in webpages["analyses"].get(analysis_name, {}).values():
```

**Applied:** as above (both the scan-loop read and the driver-call read at the old line 301 now use `.get(analysis_name, ...)`), plus: (1) an explicit message printed when `analysis_name` has no prior entry at all, naming the driver, the JSON file, and the variable(s) about to be created fresh; (2) fixed a related bug on the same line — the "could not find variable" message was missing its `f` prefix, so `{vname}` was never substituted.

**Scope note (confirmed via testing):** this bug only triggers when `-d` and `-v` are used *together* targeting a driver with no prior JSON entry. A plain `tripyrun file.yml` (no flags) never reaches this code path — it takes the separate "run everything" branch — so normal full-run usage was never affected.

---

### 3. `sub_transp.py:1325` — `NameError`, zonal heat-flux crashes under default arguments **[verified]** — ✅ FIXED

```python
for ix, lon_i in enumerate(zhflx.lon):
    if do_info: print('{:+06.1f}|'.format(lat_i), end='')   # <-- lat_i is undefined here
```

Inside `calc_zhflx_box_fast_lessmem`, the loop variable is `lon_i`; `lat_i` is a copy-paste leftover from the sibling function `calc_mhflx_box_fast_lessmem` (meridional flux) and is never defined in this function's scope. This function's own defaults are `do_info=True`, `do_parallel=False`, so it crashes on the very first iteration of any non-parallel zonal heat-flux computation (`zhflx` driver).

**Fix:**

```python
if do_info: print('{:+06.1f}|'.format(lon_i), end='')
```

**Applied:** as above. Confirmed the identical print string also appears at `sub_transp.py:438` and `:676`, inside the two meridional (`calc_mhflx_box_fast`/`calc_mhflx_box_fast_lessmem`) sibling functions, where `lat_i` is genuinely the loop variable — those two are correct and were left unchanged.

---

### 4. `sub_mesh.py:1280-1283` — vertex area weights collapse to ~0 on FESOM1.4 fallback path **[verified]** — ✅ FIXED

```python
self.n_area = np.zeros((self.n2dn))
count_e = 0
for idx in self.e_i.flat:
    self.n_area[idx] = self.n_area[idx] + e_area_x3[count_e]
    count_e = count_e+1
    self.n_area = self.n_area/3.0     # <-- indented inside the loop, runs 3*n2de times
del e_area_x3, count_e
```

In `compute_n_area()`'s fallback branch (taken when no `griddes.nc` is found, i.e. the FESOM1.4/CMIP6-conversion path), the `/3.0` normalization is indented one level too far and executes on every loop iteration (`3 * n2de` times) instead of once after the loop. `n_area` ends up divided by `3**(3*n2de)`, i.e. numerically zero for any realistic mesh size. Any area-weighted computation on such a mesh (e.g. binned AMOC diagnostics on cmorized FESOM1.4 output) will silently produce garbage.

**Fix:** dedent the normalization line to run once, after the loop:

```python
self.n_area = np.zeros((self.n2dn))
count_e = 0
for idx in self.e_i.flat:
    self.n_area[idx] = self.n_area[idx] + e_area_x3[count_e]
    count_e = count_e+1
self.n_area = self.n_area/3.0
del e_area_x3, count_e
```

---

### 5. `sub_climatology.py:117` — climatology comparisons silently use lat where lon is expected **[reported, high confidence]** — ✅ FIXED

```python
data_lon = data[coord_lon].expand_dims(...)              # line 116, correct
data_lon = data_lat.transpose(coord_zlev, coord_lat, coord_lon)   # line 117, overwrites with data_lat!
```

`data_lon` is computed correctly, then immediately clobbered by a transpose of `data_lat` instead of `data_lon`. Downstream, `gsw.SA_from_SP(..., data_lon, data_lat)` (line ~122) and the potential-density/sigma branch (line ~143) both receive latitude values in the longitude argument slot. This silently corrupts every `load_climatology()` call for `temp`/`sst`/`pdens`/`sigma*` — the PHC3 climatology-comparison diagnostics.

A related, likely-connected issue at the same call site: line ~143 passes the raw `data_depth` where line ~122's (correct) call passes the derived sea-pressure `data_p` — worth checking both together.

**Fix:**

```python
data_lon = data_lon.transpose(coord_zlev, coord_lat, coord_lon)
```
and verify the line-143 call site uses `data_p` consistently with line 122.

**Applied:** as above, plus the related line-143 fix: `gsw.SA_from_SP(data[vname_salt].data, data_depth, data_lon, data_lat)` → `..., data_p, ...`. Confirmed against the `gsw.SA_from_SP(SP, p, lon, lat)` signature — its second argument must be sea pressure in dbar (as correctly computed via `gsw.p_from_z()` and used at line 122), not raw depth in meters; the `pdens`/`sigma*` branch was passing depth directly, understating/distorting Absolute Salinity (and everything downstream: `CT_from_pt`, `gsw.rho`) with growing error at depth.

---

## 🟠 High

### 6. `sub_utility.py:290` / `sub_dmoc.py:634` — `TypeError`, stale keyword argument **[reported]** — ✅ FIXED

`calc_basindomain_fast()`'s current signature takes `do_exclude`/`exclude_list`, not `exclude_meditoce`. `sub_dmoc.py:634` still calls it with `exclude_meditoce=exclude_meditoce`. A second, correct call site exists at `sub_dmoc.py:1012` using the current signature — confirming line 634 is simply stale and was missed when the signature changed.

**Fix:** update the call at `sub_dmoc.py:634` to match the current `calc_basindomain_fast()` signature, mirroring the call at line 1012.

**Applied:** rather than translating only the call site, `calc_dmoc()`'s own public signature was changed from `exclude_meditoce=False` to `do_exclude=False, exclude_list=['ocean_basins/Mediterranean_Basin.shp', [26,42,39.5,47]]` — matching `calc_dmoc_dask()`'s signature exactly, so both sibling functions now share one interface. Confirmed via repo-wide grep that no active caller (`.py`/`.ipynb`/`.yml`) passes `exclude_meditoce=` to `calc_dmoc()` — the only other reference was a commented-out notebook example — so this is a safe interface change. Both functions' docstrings (lines ~559, ~954) were updated to document `do_exclude`/`exclude_list` instead of the stale `exclude_meditoce` entry.

**Known pre-existing rough edge (not fixed):** `sub_utility.py:313`, inside `calc_basindomain_fast()`'s `isinstance(which_moc, shp.Reader)` branch, still assigns a local `exclude_meditoce=False` that is never read anywhere in the function — dead/vestigial code from before the `do_exclude`/`exclude_list` refactor. Harmless but confusing; left for the cosmetic cleanup pass.

---

### 7. `sub_transect.py:1366` — `NameError`, typo `mesh_zmid` **[reported]** — ✅ FIXED

```python
... mesh.zmid[:-1] - mesh_zmid[1:] ...   # missing dot
```

Undefined name; every other reference in the codebase uses `mesh.zmid`. Triggers whenever `calc_transect_Xtransp` runs with velocity data on full levels (`nz`) rather than mid-levels (`nz1`).

**Fix:** `mesh_zmid` → `mesh.zmid`.

**Applied:** as above.

---

### 8. `sub_zmoc.py:414` and `:775` — `KeyError` in info-summary block **[reported]** — ✅ FIXED

```python
zmoc['zmoc'].isel(...)['moc'].min()   # should be ['zmoc'], not ['moc']
```

Present identically in both `calc_zmoc()` (line 414) and `calc_zmoc_dask()` (line 775). Triggers when `do_info=True` (the default) and `which_moc` is `'pmoc'`/`'ipmoc'` with no time dimension: the MOC computation itself succeeds, but the function crashes on the summary print right before returning.

**Fix:** `['moc']` → `['zmoc']` in both locations.

**Applied:** `zmoc['zmoc'].isel(...)['moc']` (a DataArray indexed a second time by string, which is invalid) → `zmoc.isel(...)['zmoc']` in both locations, mirroring the working `amoc`/`aamoc`/`gmoc` pattern two lines above (`.isel()` on the Dataset, then select the `'zmoc'` variable).

---

### 9. `sub_tripyrundriver.py:477` — wrong notebook template for `hquiver` **[reported]** — ✅ FIXED

```python
loop_over_param(..., exec_template='hslice')   # should be 'hquiver'
```

`drive_hquiver()`'s branch for when no `depths`/`depth` key is given in the YAML still points at `'hslice'` — the template it was cloned from — while the other three branches in the same function correctly use `'hquiver'`.

**Fix:** `exec_template='hslice'` → `exec_template='hquiver'` in that branch.

**Applied:** as above. Note `sub_tripyrundriver.py`'s module-level `exec_papermill(..., exec_template='hslice')` default (line 22) and `drive_hslice()`'s own four call sites (lines 275-291) are unrelated/correct and were left untouched.

---

### 10. `sub_tripyrundriver.py:1106` — wrong notebook template for `transect_mmean_clim` **[reported]** — ✅ FIXED

```python
exec_template='transect_zmean_clim'   # hardcoded; should track analysis_name
```

`drive_transect_zm_mean_clim()` is registered for both `transect_zmean_clim` and `transect_mmean_clim` (see the dispatch table in `sub_tripyrun.py`), but hardcodes the zmean template regardless of which one was requested. Its sibling `drive_transect_zm_mean()` correctly uses `exec_template=analysis_name`. Running `-d transect_mmean_clim` executes `template_transect_zmean_clim.ipynb` instead of the separately-existing `template_transect_mmean_clim.ipynb`.

**Fix:** `exec_template='transect_zmean_clim'` → `exec_template=analysis_name`.

**Applied:** as above. Confirmed both `template_transect_zmean_clim.ipynb` and `template_transect_mmean_clim.ipynb` exist in `templates_notebooks/`.

---

### 11. `sub_plot.py:6955` — always-true guard corrupts log-scale colorbar auto-ranging **[reported]** — ✅ FIXED

```python
# if not do_rescale=='log10' and not do_rescale=='slog10':   <- commented-out original intent
if not isinstance(do_rescale,str) or not isinstance(do_rescale, np.ndarray):
```

A value can never be both a `str` and an `np.ndarray` at once, so `not A or not B` is unconditionally `True` regardless of `do_rescale`. This is a De Morgan inversion of the commented-out original condition. The linear-only cmin/cmax decimal-rounding block that follows now always runs, including for `do_rescale='log10'`/`'slog10'` and custom `np.ndarray` rescale steps, silently shifting auto-computed log-scale colorbar bounds away from the true data extrema whenever no explicit `crange` is passed.

**Fix:** restore the intended condition, e.g.:

```python
if do_rescale not in ('log10', 'slog10'):
```

**Applied differently than suggested above — the suggested one-liner itself crashes.** `do_rescale` can legitimately be a multi-element `np.ndarray` (custom rescale bin edges, see `mcolors.BoundaryNorm(do_rescale, ...)` at line ~4737). Both `do_rescale not in ('log10','slog10')` (the fix suggested above) and the original commented-out intended condition (`not do_rescale=='log10' and not do_rescale=='slog10'`) raise `ValueError: truth value of an array... is ambiguous` when `do_rescale` is such an ndarray, since comparing an array to a string produces an elementwise array that Python's `in`/`not`/boolean context can't collapse to a single bool. Verified this with a standalone repro before applying. Fixed with an isinstance-guarded condition that short-circuits before ever comparing an ndarray to a string, and — consistent with this finding's own description that the block should be linear-only — also skips the decimal-rounding block for ndarray custom rescale steps, not just the two log strings:
```python
if not (isinstance(do_rescale, str) and do_rescale in ('log10', 'slog10')) and not isinstance(do_rescale, np.ndarray):
```

---

### 12. `sub_plot.py:5649-5652` — mutates caller's dict, breaks multipanel streamline plots **[reported]** — ✅ FIXED

```python
if 'lw_min' in streaml_opt:
    lw_min = streaml_opt['lw_min']
    del(streaml_opt['lw_min'])   # mutates the caller's dict object
```

`streaml_opt` is the same dict object passed once into `plot_hslice(...)` and reused, unmodified by the caller, across the per-panel loop in a multipanel figure. On the first panel, `lw_min`/`lw_max` are deleted from the caller's dict; every subsequent panel's lookup silently fails and falls back to hardcoded defaults (0.25/5.0) with no warning.

**Fix:** operate on a local copy instead of the caller's dict, e.g. at the top of the function:

```python
streaml_opt = dict(streaml_opt) if streaml_opt else {}
```

**Applied:** as above, at the top of `do_plt_streaml_reg()` right after `h0=None`.

---

### 13. `sub_data.py:979-984` — wrong coordinate/length check for full-level (`nz`) area weights **[reported]** — ✅ FIXED

The `'nz1'` (mid-level) branch in `do_gridinfo_and_weights()` correctly checks against `len(mesh.zmid)` and, in the subset case, reads the index coordinate `data['nzi']`. The `'nz'` (full-level) sibling branch instead checks `data.sizes['nz'] == len(mesh.zmid)` (should compare to `len(mesh.zlev)`, since `mesh.n_area` has `len(mesh.zlev)` rows) and its `else` reads `data['nz']` — actual depth-in-meters values, possibly already dropped by an earlier `drop_vars('nz')` — instead of `data['nzi']`.

**Failure:** loading any full-level variable (e.g. `w`, `Kv`) with `do_hweight=True` (default) either raises `KeyError`, or uses depth-in-meters cast to `uint8` (wrapping mod 256) as row indices into `mesh.n_area`, producing wrong horizontal area weights.

**Fix:** mirror the `nz1` branch's logic — compare against `len(mesh.zlev)`, and use `data['nzi']` in the subset `else` case.

**Applied:** as above.

---

## 🟡 Medium

### 14. `sub_dmoc.py:1284` — off-by-one in bottom-topography mask (dask path only) **[reported]** — ✅ FIXED

```python
mesh.zlev[mesh.e_iz-1]   # extra, unwarranted -1
```

`mesh.e_iz` is already 0-based and used directly (no `-1`) everywhere else in the codebase, including the non-dask `calc_dmoc()` sibling in the same file. This extra `-1` in `calc_dmoc_dask()` makes the `do_botmax_z` bottom-topography mask one vertical level too shallow, giving results that differ depending on whether `do_parallel` is used.

**Fix:** `mesh.zlev[mesh.e_iz-1]` → `mesh.zlev[mesh.e_iz]`.

**Applied:** as above. Confirmed via `grep` that `calc_dmoc()`'s own uses of `mesh.e_iz` (lines 861, 872) never subtract 1, consistent with the fix.

---

### 15. `sub_transp.py:1392` — off-by-one drops northernmost latitude bin **[reported]** — ✅ FIXED

```python
for bini in range(lat_i.min(), lat_i.max()):   # excludes lat_i.max()
```

Python's `range()` excludes its upper bound, so the bin at `lat_i.max()` is never summed and stays at its zero-initialized value; that zero then propagates through the subsequent cumulative sum in `calc_gmhflx`, understating global meridional heat flux near the domain edge. (The apparently-preferred sibling `calc_gmhflx_box` bins differently and does not have this bug.)

**Fix:** `range(lat_i.min(), lat_i.max()+1)`.

**Applied:** as above.

---

### 16. `sub_plot.py:6598` — typo produces blank colorbar label **[reported]** — ✅ FIXED

```python
elif 'short_name' in loc_attrs:
    c_label = cb_label+loc_attrs['short_name'].capitalize()   # should be cb_label
```

Writes to `c_label`, a variable that's never read; `cb_label` stays empty. Any variable whose attrs carry `short_name` but no `long_name` (common for FESOM diagnostics) gets a colorbar with a blank/missing name label when no explicit `cb_label` is passed.

**Fix:** `c_label` → `cb_label`.

**Applied:** as above.

---

### 17. `sub_plot.py:6365` — user's custom density-axis ticks silently ignored **[reported]** — ✅ FIXED

```python
elif ii in ['ysig_majorticks']:
    yexp_majorticks = grid_optdefault[ii]   # should be ysig_majorticks
```

Copy-paste bug in `do_plt_gridlines`: a user-supplied `grid_opt={'ysig_majorticks': [...]}` for a density-coordinate (`dmoc`) plot updates the unused `yexp_majorticks` variable instead of `ysig_majorticks`, which is what's actually read later for the density-axis tick labels. The override is silently ignored.

**Fix:** `yexp_majorticks` → `ysig_majorticks`.

**Applied:** as above. Confirmed `ysig_majorticks` is genuinely read downstream (`hax_ii.set_yticks(ysig_majorticks, ...)` and two further uses at lines ~6417-6423) — this was a live bug, not dead code.

---

### 18. `sub_mesh.py:3568` — wrong index in land-sea-mask contour tracer **[reported]** — ✅ FIXED

```python
if canreturn[0]==0 and isreturn[cur]==0:   # should be canreturn[cur]
```

In the numba land-sea-mask boundary tracer, this checks the fixed flag for node index 0 instead of the current node (`cur`) being traced — inconsistent with the surrounding `canreturn[cur]=...` assignments. At boundary nodes with more than 2 neighbors (a documented, if rare, topology), traversal decisions incorrectly depend on node 0's flag state rather than the current node's.

**Fix:** `canreturn[0]` → `canreturn[cur]`.

**Applied:** as above, after tracing the full `njit_lsmask_trace_loops()` function to confirm: `canreturn` persists across the whole trace (all `start` values), so once any node sets `canreturn[0]`, the junction-vs-normal branch decision is silently wrong for every other node in the mesh, not just the one containing node 0. Only manifests on meshes with a genuine boundary pinch point (a node with 4 valid neighbor slots).

---

### 19. `sub_data.py:639` — dead branch, out-of-range depths not clamped for full-level variables **[reported]** — ✅ FIXED

```python
if   dim_vert == 'nz1': auxdepth = np.clip(auxdepth, abs(mesh.zmid[0]), abs(mesh.zmid[-1]))
elif dim_vert == 'nz ': auxdepth = np.clip(auxdepth, abs(mesh.zlev[0]), abs(mesh.zlev[-1]))   # trailing space typo
```

`dim_vert` is always assigned exactly `'nz'` (no trailing space) elsewhere, so this branch never fires. For full-level variables, requested interpolation depths outside the mesh's valid z-range are never clamped, so `data.interp(...)` silently returns `NaN` instead of clamping to the nearest valid level (as the `nz1` branch correctly does).

**Fix:** `'nz '` → `'nz'`.

**Applied:** as above. Confirmed `do_gridinfo_and_weights()` (`sub_data.py:922`) always assigns exactly `dimn_v = 'nz'`, which flows through as `dim_vert` at the call site.

---

## ⚪ Low / cosmetic

### 20. `sub_index.py:103-104,152` — dead branch from bitwise-not misuse **[reported]** — ✅ FIXED

`do_elem` is set to `False` on both branches that assign it, then checked via `if ~do_elem:`. In Python, `~False == -1`, which is truthy — so this condition is always `True` regardless of `do_elem`'s actual value, permanently disabling the intended toggle. Only affects the optional `do_checkbasin=True` debug plot's triangle-centroid variant (not production output).

**Fix:** use proper boolean logic, e.g. `if not do_elem:`.

**Applied:** as above. Verified `bool(~False)` and `bool(~True)` are both `True` in Python, confirming the guard was unconditionally true regardless of `do_elem`.

### 21. `sub_warmup_numba.py:224-228` — unguarded numba warm-up calls at import time **[reported]** — ✅ FIXED

`warmup_grid_kernels()`, `warmup_vec_r2g_kernels()`, `warmup_lsmask()`, and `warmup_smoothing_kernels()` run unconditionally at package-import time without the try/except guard that `warmup_compute_x_nghbr_x()` uses. Any numba typing/signature drift in these specific kernels would crash `import tripyview` for every user instead of degrading to a warning.

**Fix:** wrap these four calls in the same try/except pattern already used for `warmup_compute_x_nghbr_x()`.

**Applied:** wrapped each of the four module-level calls in its own try/except with a warning print (one exception handler per function call, coarser-grained than `warmup_compute_x_nghbr_x()`'s per-kernel wrapping, but consistent with the "don't let a single kernel's compile failure crash import" intent). Verified `import tripyview` still prints all five "Warming up..." lines with no warnings.

### 22. `sub_utility.py:1354` — off-by-one in interactive box navigation **[reported]** — ✅ FIXED

```python
self.idx_box = np.min([self.idx_box+1, len(self.box_list)])   # should cap at len(self.box_list)-1
```

Lets `idx_box` reach `len(box_list)`, causing an `IndexError` on the next `box_list[idx_box]` access in the interactive polygon-selection GUI helper `select_scatterpts_depth`. GUI-only, no effect on batch/`tripyrun` diagnostics.

**Fix:** `len(self.box_list)` → `len(self.box_list)-1`.

**Applied:** as above.

### 23. `sub_plot.py:7172` — sign error in histogram bin-midpoint formula **[reported]** — ✅ FIXED

```python
bin_m = bin_e[:-1]+(bin_e[:-1]-bin_e[1:])/2   # computes left_edge - width/2 instead of + width/2
```

Shifts every histogram-based auto cmin/cmax (default `chist=True`, outlier-robust auto color range) one full bin width toward smaller values. With the default `cbin=1000`, this is roughly a 0.1% offset — mathematically wrong but unlikely to be visually noticeable.

**Fix:** `(bin_e[:-1]-bin_e[1:])/2` → `(bin_e[1:]-bin_e[:-1])/2`.

**Applied:** as above.

### 24. Minor items not independently verified, worth a quick look

- **`sub_tripyrundriver.py:97`** — ✅ FIXED. Confirmed real: the established convention in this function (verified at lines 41, 45, 51) is `str_proj1` = filename-safe form (feeds `str_all1`), `str_proj2` = human-readable form (feeds `str_all2`). Line 97, in the `dmoc_wdiap`/`dmoc_srfcbflx` branch, used `str_proj1` in both. Fixed: `str_all2 = f"{str_isop2}{str_proj1}{str_mon2}"` → `f"{str_isop2}{str_proj2}{str_mon2}"`. Cosmetic-only (webpage display title), no effect on filenames or figure content.
- **`sub_tripyrun.py:52-56`** — ✅ FIXED. `render_experiment_html()` now renders the template into `output` *before* opening the file, then writes it inside a `with open(...) as ofile:` block. This is a stronger fix than just adding a `with`: opening in `"w"` mode truncates the file immediately, so if `template.render()` raised (e.g. malformed `webpages` dict), the previous run's `.html` report was being wiped to 0 bytes before any new content existed. Rendering first means a failed render now leaves the last successful report on disk untouched instead of destroying it — relevant here since `tripyrun` calls this after every driver specifically to support resuming/re-rendering a partially-finished run.
- **`sub_tripyrun.py` CLI help text** (around line 98) — ✅ FIXED. `' - ghflx, mhflx, zhflx \n'` → `' - gmhflx, mhflx, gzhflx \n'`, matching the actual `analyses_driver_list` keys (`sub_tripyrun.py:235-236`).
- **`sub_data.py:2427`** — ✅ FIXED, confidence upgraded from low to confirmed. `dx, dy = Rearth*dlon*rad*np.cos((lat)/2.0*rad), ...` halved latitude before taking cosine, with no physical basis for a zonal-cell-width scaling factor. Confirmed by finding the same computation done correctly elsewhere in the codebase (`sub_mesh.py:1104-1107`: `cos(lat*rad)`, no halving). Fixed: `np.cos((lat)/2.0*rad)` → `np.cos(lat*rad)`. As previously noted, only affects the `w_A` metadata coordinate written onto coarse-grained output (mis-stating each output cell's area in m²) — confirmed the actual coarse-graining/binning math uses the original mesh's native `data['w_A']`, not this recomputed `dA`.
- **`sub_transect.py`, `calc_transect_zm_mean_chnk`** — investigated further, left **unfixed**. Confirmed the shape mismatch is real *if* the 3D branch is reached: `chnk_d[:,:,nod_i]` has shape `(ntime, nlev)` while `binned_d[0,:,:,jj]` has shape `(nlev, ntime)` — these should raise a broadcast `ValueError` unless `ntime==nlev` coincidentally, in which case they'd silently combine transposed data. However, whether this branch is actually reachable depends on the true axis order dask hands `chnk_d` at runtime through the caller (`calc_transect_zm_mean_dask`, lines 2508-2529), which prepares inputs in a way that's hard to pin down statically: `chnk_lonlat`/`chnk_ispbnd` get one synthetic `[None,:]` axis to "match dimensionality," `drop_axis=[0]`'s inline comment ("drop dim nz1") appears to contradict the text comment two lines above it ("drop_axis = [1]"), and there's no explicit `.transpose()` anywhere to pin down the order. Resolving this needs a runtime test against real multi-timestep FESOM2 data (`do_parallel=True`, transect zonal-mean on time-dependent output), not further static reading.

---

## Recommended order of work

Given the goal of promoting `workbench` to `main`, address in this order:

1. Findings **1-5** (🔴 Critical) — these break advertised, default-path behavior of `dmoc`, `zhflx`, the `tripyrun -d/-v` CLI, and climatology comparisons. Fix and smoke-test each before anything else.
2. Findings **6-13** (🟠 High) — real crashes/corruption on common but non-default settings; each is a small, isolated fix.
3. Findings **14-19** (🟡 Medium) — fix opportunistically; narrower blast radius.
4. Findings **20-24** (⚪ Low/cosmetic) — low priority, batch these into a cleanup pass.

None of these require design changes — every fix above is a one-to-few-line correction. Suggest adding a regression test (or at minimum a manual `tripyrun` smoke-test run covering `dmoc`, `zhflx`, `hquiver`, `transect_mmean_clim`, and a fresh `-d/-v` invocation) once fixed, since the underlying reason these survived is that none of these specific code paths (non-default arguments, first-run CLI states, particular basin/mesh combinations) are covered by any existing test.

---

# Second pass — 2026-09-10 (usability / performance scan)

Found during a repo-wide usability/performance scan. Each finding below was reproduced by running it (not just by reading) and re-tested after the fix on the `core2_pool` mesh / the `dvd_core2_tke+idemix_GM1000_01` run.

### 25. `setup.py` — non-editable installs ship no templates, shapefiles or backgrounds 🟠 — ✅ FIXED

`packages=['tripyview']` with no `package_data` meant `pip install .` (what the `Dockerfile` runs) installed only the `.py` files: no `templates_notebooks/`, `templates_html/` (both live at the repo root), `tripyview/shapefiles/` or `tripyview/backgrounds/`. `tripyrun` could not find its templates and every region-mask diagnostic would fail. Only `pip install -e .` worked.

**Applied:** `setup.py` maps the two template directories into the package (`tripyview.templates_notebooks`, `tripyview.templates_html`) and adds `package_data` for shapefile components one level deep (`shapefiles/<category>/<name>.*`, which keeps ~150 MB of untracked local data such as `shapefiles/marineregions.org/` out of builds) and `backgrounds/*`. Template paths are now resolved once in `sub_tripyrundriver.py`: in-package when installed, repo root for an editable checkout (unchanged behaviour); the duplicate definition in `sub_tripyrun.py` was removed. The default `Results/` folder stays in the repo for a dev checkout and becomes the current working directory for an installed package (instead of writing into `site-packages`). Verified with a non-editable install into a scratch target and with the existing `egg-link` checkout.

### 26. `sub_utility.py` `do_boxmask` / `do_boxmask_dask` — `ndarray` polygon boxes crash 🟡 — ✅ FIXED

`if box == None or box == 'global'` is elementwise for an `np.ndarray` box, so the documented `[2 x npts]` polygon form (e.g. `[np.array(...), 'name']` in a `box_list`) raised `ValueError: The truth value of an array ... is ambiguous`. **Applied:** `box is None or (isinstance(box, str) and box == 'global')` in both functions; same type-safe check for the equivalent condition in `sub_transect.py` (`load_zmeantransect_fesom2`, `calc_transect_zm_mean_dask`).

### 27. `sub_utility.py` `do_boxmask` — `MultiPolygon` boxes crash on Shapely ≥ 2 🟡 — ✅ FIXED

`for p in box:` — a `MultiPolygon` is no longer iterable in Shapely 2 (installed: 2.0.7), and the mask was allocated with `mesh.n2dn` even for `do_elem=True`. **Applied:** `for p in box.geoms`, mask sized `mesh_x.size`. Same iteration fix in `sub_index.py` `plot_index_region`.

### 28. Multi-part shapefiles turned into a single garbage polygon 🟡 — ✅ FIXED

`Polygon(shape.points)` concatenates all parts (islands, disjoint pieces) of a shapefile shape into one self-intersecting ring and ignores holes. Affected 3 of 55 tracked shapefiles: `iho_def/Greenland_Sea` (1174 parts; old mask 883 nodes vs. correct 2024), `iho_def/Iceland_Sea` (769 vs 830), `iho_def/Norwegian_Sea` (2239 vs 2250). **Applied:** new helper `shp_shape_to_geom()` (`sub_utility.py`) builds the shapely geometry from the shape's `__geo_interface__`; used in `do_boxmask`, `do_boxmask_dask` and `plot_index_region`. The 52 single-part shapefiles give bit-identical masks to before; the 3 multi-part ones now match an independent geopandas reference exactly.

### 29. `sub_data.py` `compute_optimal_chunks` — invalid default and unformatted error ⚪ — ✅ FIXED

Default `opti_dim='hori'` is not a value the function accepts (it would raise when called with defaults and a client), the docstring listed options the code does not handle, and the error used `r'...'` instead of `f'...'` so `{opti_dim}` was never substituted. All existing callers pass `'h'`/`'v'`, so this was latent. **Applied:** default `'h'`, docstring lists the real options, f-string error naming the accepted values.

## Robustness / usability fixes (same pass, 2026-09-10)

### 30. `tripyrun` hid failed notebooks and exited 0 🟠 — ✅ FIXED

`exec_papermill` (`sub_tripyrundriver.py`) caught every exception, printed one line, then still registered the (missing) figure in the html report, and `tripyrun` exited 0, so a SLURM job with failed diagnostics looked successful; on success it printed a misleading `Data found`. **Applied:** failures print the notebook path plus `ename: evalue` (full traceback stays in the executed notebook), are collected in `failed_notebooks`, and a failed notebook without a figure is no longer linked in the html. `tripyrun()` lists the failed notebooks at the end and returns 1, which the console script turns into exit status 1. Successful runs are registered exactly as before (5 templates do not write the standard `save_fname`, so file existence is only checked for failed runs). Verified with a real `tripyrun` run whose `hmesh` notebook fails.

### 31. `tripyrun` resume JSON could be truncated by a killed job 🟡 — ✅ FIXED

The `<tripyrun_name>.json` was written with `open(..., "w")`; a walltime kill during the write left a truncated file and the next resume crashed in `json.load`. **Applied:** write to `<file>.tmp`, then `os.replace` (atomic).

### 32. Misspelled options were silently ignored 🟡 — ✅ FIXED

`do_axes_arrange(**kwargs)` (receives every `ax_opt` dict) and `load_dmoc_data`, `calc_dmoc`, `calc_dmoc_dask` accepted `**kwargs` and never used them, so e.g. `ax_opt={'cb_poss': ...}` or `do_bolous=False` had no effect and no error. Real example found: old executed dmoc notebooks under `Results/` passed `exclude_meditoce=...` to `calc_dmoc`, which was dropped. **Applied:** a `UserWarning` naming the ignored option(s). Checked beforehand that no internal call, tracked template or local notebook passes an unknown key, so correct code stays silent.

### 33. Debug output on every import / load / plot ⚪ — ✅ FIXED

Removed leftover debug prints: repo path on every `import tripyview` (`sub_tripyrun.py`), `sel_levidx` and `ndimax=` on every depth-selecting `load_data_fesom2` call, `print(cinfo)` / `cmin, cmax =` / slog10 threshold / `print(plt_optdefault)` / `print(auxidx)` / `print(proj, box)` / log10 decimal limits in `sub_plot.py`, a shape print in `sub_3dsphere.py`. Gated on the existing `do_info`: `print(dmoc)` in `calc_dmoc`, lon/lat range in `calc_transect_zm_mean_dask`, and the eight `mesh_fesom2.compute_*` messages (now silent with `load_mesh_fesom2(..., do_info=False)`, also for cached meshes). The five numba warm-up lines on every import are gone; one line is printed only when the kernels actually had to be compiled (> 5 s). Kept on purpose: chunk progress counters, genuine warnings, `grid_interp_e2n` timing and the `vec_r2g_dask` message (deliberate info output without a `do_info` parameter).

### 34. Smaller items ⚪ — ✅ FIXED

- papermill kernel can be chosen with `TRIPYVIEW_KERNEL=<name>` (default stays `python3`); documented in the README together with the new exit-code behaviour.
- `load_mesh_fesom2` docstring had the `do_pickle`/`do_joblib` defaults swapped; `chnksize` docstrings said `1e6` instead of `6.5e6` (`plot_hslice`) / `3e6` (`plot_hmesh`, `plot_hquiver`).
- Removed the empty cookiecutter stub `tripyview/tripyview.py` (unreferenced).
- `sub_utility.contains` now uses `shapely.contains_xy` (identical to the deprecated `shapely.vectorized.contains`, which it falls back to on shapely < 2); masks verified identical for all 55 tracked shapefiles.

**Deliberately not changed:** `xr.set_options(keep_attrs=True)` at package import (many functions rely on attributes surviving arithmetic, e.g. labels and file names), and adding `__all__` to the modules (the `sub_*` modules pick up `np`, `xr`, `plt`, ... from each other via `import *`). Both would need a dedicated refactor with tests.

## Performance fixes — 2026-09-11

### 35. `compute_n_area` FESOM1.4 fallback: Python scatter-add loop → `np.bincount` — ✅ FIXED

`sub_mesh.py` accumulated 1/3 of every triangle area onto its 3 vertices with a Python loop over `3 x n2de` `(element, corner)` pairs. Measured on core2 (244659 elements, 733977 pairs, ~5.8 triangles per vertex): loop 313 ms, `np.add.at` 62 ms, `np.bincount(idx, weights=..., minlength=n2dn)` 2.2 ms. The obvious `n_area[e_i.ravel()] += ...` is **not** an option: fancy-index assignment is buffered, so only the last of the ~6 triangles sharing a vertex survives — measured 16.2% of the correct total area, silently. **Applied:** `np.bincount`, verified bit-identical to the old loop (max abs diff 0.0) through the real fallback branch (`do_f14cmip6=True`, no `griddes.nc`): 372 ms -> 5.4 ms, i.e. 69x; total area 3.643543e+14 m^2 either way.

### 36. Chunked plotting redrew the whole figure per chunk on non-interactive backends — ✅ FIXED

`do_plt_data`, `do_plt_bot`, `do_plt_mesh` and the two quiver/streamline paths called `hfig.canvas.draw_idle()` + `flush_events()` after every plotted chunk. On a GUI backend that shows the figure filling up; on `agg` / jupyter `inline` (papermill, tripyrun) `draw_idle()` is a full synchronous redraw of the complete figure, so the cost grows with the chunk count. Measured (core2, robinson, Agg): 5 chunks 4.65 s (25% inside draw_idle), 13 chunks 6.12 s (41%), 49 chunks 12.08 s (70%). **Applied:** new helper `do_progressive_draw()` gates all 5 call sites on an interactive backend (qt/tk/gtk/wx/macosx/nbagg/webagg/ipympl -> yes; agg/inline/pdf/svg -> no). Runtime is now flat in the chunk count: 3.9/3.2/3.3/3.5 s for 1/5/13/49 chunks (3.4x at 49 chunks), and the rendered PNG is pixel-identical between 1 and 49 chunks.

### 37. `pyvista`/`vtk` and `ipywidgets` imported eagerly at package import — ✅ FIXED

Both were paid by every `import tripyview` — in each papermill kernel and each dask worker — although most runs never touch 3D rendering or the interactive point picker. **Applied:** `ipywidgets` is imported inside `select_scatterpts_depth.__init__` (its only user, all 18 uses), and `sub_3dsphere` is imported on first attribute access via a module-level `__getattr__` (PEP 562) in `__init__.py` instead of `from .sub_3dsphere import *`; `tpv.create_3dsphere_*(...)` keeps working unchanged, the import just happens at that moment and is cached. `importlib.import_module` is used there because `from . import sub_3dsphere` re-enters `__getattr__` and recurses. `TRIPYVIEW_WITHOUT_VTK=1` behaves as before. Import time 4.1 s -> ~3.1 s; `pyvista`/`vtk`/`ipywidgets` are no longer in `sys.modules` after a plain import. No package module imports `sub_3dsphere`, and nothing uses `from tripyview import *` (which module `__getattr__` would not serve).

## zmoc binning + dependency — 2026-09-11

### 38. Non-dask `calc_zmoc`: irregular latitude bins, psi labelled half a bin too far north — ✅ FIXED

From branch `origin/fix/zmoc-half-degree-bins` (commit 0dbc8bc, Jan Streffing, branched off `main`): `calc_zmoc` binned with `np.round(lat/dlat)*dlat`, i.e. bin centres on multiples of dlat — at dlat=1 that is 181 bins for 180 degree with half-width polar bins, not a grid. His fix bins on edges (`floor`), but labels the result at the bin centres, justified by consistency with `calc_zmoc_dask`'s midpoint axis. On `workbench` that axis no longer exists: 914a251 moved `calc_zmoc_dask` to label psi at the bin **edges** plus a psi=0 north-wall point, because after the reverse cumulative sum psi[i] is the transport through the southern edge of bin i. Cherry-picked alone the two paths would have disagreed by half a bin.

**Applied (not a literal cherry-pick):** new helper `_zmoc_lat_bins()` builds exactly the bins of `calc_zmoc_dask` (edges `floor(min(lat))+k*dlat` .. `ceil(max(lat))`, `np.digitize`, a point on the last edge stays in the last bin); used for both the vertex and the element path of `calc_zmoc`. After `calc_bottom_patch` (which aligns on the bin centres) the result is relabelled to the bin edges and the north-wall column is appended (psi=0, bottom patch of the last bin). For dlat values that divide 1 degree the bins are identical to Jan's formula.

**Verified** (core2_pool, `dvd_core2_tke+idemix_GM1000_01`, year 2000): `calc_zmoc` and `calc_zmoc_dask` now have an identical latitude axis for AMOC/GMOC at dlat 1.0 and 0.5 and agree to <=1e-4 Sv (float32 accumulation); also with a time dimension (1e-5 Sv). Against the old `calc_zmoc` at the same latitude label: median change 0.07 Sv (AMOC) / 0.18 Sv (GMOC), 99th percentile 1.2 / 3.4 Sv, largest 5.8 / 29 Sv right at the equator near the surface, where the tropical cells give up to 45 Sv per degree. Maximum AMOC 15.44 -> 15.51 Sv. Affects the users of the non-dask path: `tools/eerie/`, `tools/fesom14cmip6/` zmoc templates and several `PAPER/` notebooks; the tripyrun templates use `calc_zmoc_dask` and are unchanged. The branch itself can be dropped, 0dbc8bc is superseded by this change.

### 39. `setup.py` required the PyPI placeholder `libnetcdf` — ✅ FIXED

`libnetcdf` is a conda package (netCDF C library + `ncdump`, `nccopy`, `ncgen`, `nc-config`); pip resolved the name to an empty PyPI project `libnetcdf 0.0.1` (no author, no code, only metadata files), which provides neither the library nor the tools. tripyview itself never calls the command-line tools (Python access via `netCDF4`/`h5netcdf`). **Applied:** removed from `install_requires`, README install line now `conda install -c conda-forge libstdcxx-ng libnetcdf`, with a note that it brings the handy command-line tools.

## External report — 2026-09-11

### 40. `load_data_fesom2` crashes on newer FESOM2 output using `time_bounds` instead of `time_bnds` — ✅ FIXED

Reported by an external user (no push access to the repo): newer FESOM2 output writes `time_bounds(time, axis_nbounds)` (CF long form) instead of `time_bnds`. `load_data_fesom2` only ever dropped `time_bnds`/`lon_bnds`/`lat_bnds`/`lev_bnds`, so `time_bounds` and its `axis_nbounds` dimension stayed in the Dataset and broke a later step (reproduced: `ValueError: operands could not be broadcast together with shapes (47, 126858) (3, 2) ()`, from `axis_nbounds` unexpectedly showing up in a weighting/arithmetic broadcast; a couple of lines further down there's also a `Dataset.transpose(...)` that would separately fail on the same leftover dimension since `Dataset.transpose` requires naming every dimension present).

**Applied:** drop `time_bounds` alongside the existing `time_bnds` (`sub_data.py`). Verified against a synthetic FESOM2-shaped file with a real core2_pool mesh: fails with the reported error on the unpatched code, loads cleanly after the fix, with `time_bounds`/`axis_nbounds` no longer present in the returned Dataset. `lon_bnds`/`lat_bnds`/`lev_bnds` don't have a reported long-form variant yet; worth the same treatment if one shows up.

## `calc_zmoc(..., do_onelem=True)` — 2026-09-11

### 41. Seven independent bugs, the element path had apparently never run to completion — ✅ FIXED

Follow-up on the "still open" item from #38: `calc_zmoc(..., do_onelem=True)` crashed with `IndexError: index 1763 is out of bounds for axis 0 with size 48`. Fixing it uncovered a chain of six further latent bugs in the same code path -- each one only surfaced once the previous was fixed, consistent with this path never having been exercised successfully:

1. `data[vname][e_i, :]` / `data[vname][:, e_i, :]` indexed by axis **position**, assuming `('nod2', 'nz')` / `('time', 'nod2', 'nz')`. `load_data_fesom2` actually returns e.g. `('nz', 'nod2')` (horizontal last), so `e_i`'s node indices (up to n2dn) were applied to the depth axis (size nlev) -> the reported `IndexError`. Fixed with `.isel(nod2=e_i)`, which selects by dimension **name** and is safe regardless of axis order.
2. `data.where(mat_nzielem.data < mat_elemiz.data)` compared the raw `.data` arrays, i.e. by axis position again, and only "worked" by coincidence with the specific order the old (crashing) code happened to produce. Fixed by comparing the xarray objects directly, so alignment is by dimension name.
3. The bounds-coordinate cleanup `for vdrop in ['lon','lat','nodi','nodiz','w_A']: ...` was missing `ispbnd`, leaving a stray `nod2` dimension in the dataset that broke a `Dataset.transpose(...)` a few lines down (every dimension present must be named). Fixed by dropping any coordinate still carrying the `nod2` dimension, rather than a hardcoded name list.
4. The shared `moc_over_lat()` helper hardcoded `.isel(nod2=...)` / `dim='nod2'`, but the element path's horizontal dimension is `elem`. Fixed with `dhoriz = 'elem' if do_onelem else 'nod2'`.
5. The vertex path reduces to a plain `DataArray` (`data = data[vname]*data['w_A']*1e-6`) before `moc_over_lat()`; the element path never did the equivalent and stayed a one-variable `Dataset`, which cannot be assigned into a `DataArray` slot. Fixed by adding `data = data['w']` at the same point.
6. The subtlest one: `data['elemiz'].expand_dims({'nz': data['nzi']})` attaches `data['nzi']`'s *values* (level indices `0..nlev-1`) as the new dimension's coordinate **labels**. `data`'s own pre-existing `'nz'` coordinate is depth in metres (`0, 5, 10, 20, 30, 40, 50, ...`). The subsequent `data.where(mat_nzielem<mat_elemiz)` then auto-aligns by label and silently **intersects** the two mismatched label sets -- `{0,5,10,20,30,40,50,...}` (values (m)</code> that happen to also be <=nlev-1: 0,5,10,20,30,40, ...) intersected with `{0,1,...,47}` gave exactly 6 matches, silently collapsing the 48-level array to 6 without any error. Verified this exact mechanism against the raw file (`nz`=48 on disk) and by tracing the intermediate shapes step by step. Fixed by stripping the spurious `'nz'` coordinate (`reset_index('nz', drop=True)`) before the comparison, so it is purely positional as intended.
7. Unrelated to the above (pre-existing on `workbench`, affects both the element and vertex path whenever `do_parallel=True`): the joblib branch did `xr.concat(results, dim='nlat')` then `.transpose(..., 'lat')` -- two different names for the same new dimension, raising `ValueError: Dimensions {'lat'} do not exist`. Fixed by concatenating along `'lat'` directly, matching the existing (correct) `.transpose(...)` target name.

**Verified** (core2_pool, `dvd_core2_tke+idemix_GM1000_01`): `do_onelem=True` now runs to completion without a time dimension, with a time dimension, and via `do_parallel=True` (joblib), matching its own serial result exactly (`np.allclose(..., equal_nan=True)` -> True) in both cases; also confirmed `do_parallel=True` was equally broken for the vertex path (`do_onelem=False`) by the same bug #7 and is now fixed there too. Element-path AMOC max 15.44 Sv vs. vertex-path 15.51 Sv -- same order of magnitude; the two use different basin masks (element-centroid vs. vertex-based), so their latitude axis and exact value are not expected to match, only to agree physically.

## `tripyrun` end-to-end smoke test — 2026-09-14

Ran a small/fast `tripyrun` workflow (2 years monthly, core2_pool, `dvd_core2_tke_GM1000_01`) covering 21 of the 44 template notebooks (everything except the `dmoc`/`gmhflx`/`gzhflx`/`mhflx`/`zhflx` family, which needs FESOM2's `diag_DMOC`/heat-flux-transform output that this dataset doesn't have). All 21 ran to completion except one genuine data/usability finding below; two further correctness/usability issues were found by inspection while investigating the run's output.

### 42. Ice variables average "no ice" (NaN) as if it never happened — ✅ FIXED

FESOM2 writes `a_ice`/`m_ice`/`uice`/`vice`/`m_snow` as NaN wherever there is no ice, rather than 0 (same fill-value-vs-real-zero convention already handled for flux terms in `load_dmoc_data`, see #40's neighbourhood). `do_time_arithmetic`'s default `.mean(dim="time")` uses `skipna=True`, so a time-mean over a period that is partly ice-free silently drops the ice-free times instead of counting them as zero, inflating the time-mean concentration/thickness (e.g. one ice-free month + one month at 0.19 averaged to 0.19, not 0.097). **Applied:** in `load_data_fesom2` (`sub_data.py`), NaN is filled with 0 for these variables immediately before a time reduction, then cells that end up exactly 0 for the *entire* reduced period are set back to NaN so a permanently ice-free region still renders masked/transparent rather than a solid 0. Verified against real data: a node NaN in 2018 / 0.1946 in 2019 now averages to 0.0973; a node NaN in both years stays NaN.

### 43. `transect_hflx`/`transect_hflx_t`: mismatched velocity/tracer time axes crashed with an opaque broadcast error — ✅ FIXED (error message)

Found via the smoke test: `transect_hflx_t` crashed with `ValueError: operands could not be broadcast together with shapes (2, 47, 126) (24, 47, 126)` deep inside a dask elemwise multiply. Root cause is not a tripyview bug: in this particular run, `u.fesom.YYYY.nc`/`v.fesom.YYYY.nc` hold one annual-mean record per year while `temp.fesom.YYYY.nc` holds 12 monthly records, so `load_data_fesom2(vname='vec+u+v', ...)` and `load_data_fesom2(vname='temp', ...)` legitimately return different time-axis lengths from the same `input_dict`. **Applied:** `calc_transect_Xtransp` (`sub_transect.py`) now checks the velocity and tracer time-dimension sizes right before combining them and raises a clear `ValueError` naming both sizes and the likely cause, instead of letting it fail several stack frames later inside dask's broadcasting code.

### 44. `nps`/`sps` boundary spine rendered behind the grey "no data" mask, and got no circular boundary at all when `do_grid=False` — ✅ FIXED

Two related issues in the `NorthPolarStereo`/`SouthPolarStereo` circular-boundary handling:

1. The circular clip boundary was only ever set inside `do_plt_gridlines`, gated on `do_grid` being truthy, and after data/land-mask were already plotted. With `do_grid=False` the axes stayed the default rectangle instead of the expected circular disk.
2. **The actual user-reported bug**: the boundary/frame spine (`ax.spines['geo']`) defaults to matplotlib's standard `zorder=2.5`, well below `do_plt_bot`'s grey `[0.8,0.8,0.8]` "no data" mask (`zorder=10`, drawn for any NaN-valued cell -- e.g. ice-free ocean for `a_ice`) and the actual data (`zorder=50`). Wherever that grey mask extends up to the rim, it was drawn on top of the boundary line and visually broke it, exactly matching the report ("boundary partly behind the data and bottom topography layer"). First diagnosed a nearby-but-wrong cause (a tiny land sliver from `add_geometries`, confirmed via `Path.contains_points` on the real post-draw clip path to be correctly clipped, not a bug -- Sardinia's northern tip genuinely sits at 39.2-41.0N, straddling a `box` edge of 40N) before finding the real one by grep'ing every `zorder=` in the polar-plot path and comparing them.

**Applied:** the boundary is now set unconditionally in `do_axes_arrange`, immediately after the axes and extent are created (removed from `do_plt_gridlines`), and `ax.spines['geo'].set_zorder(102)` right after -- matching the other "always on top" decorations from #25-29 (corner label, gridlines). Verified on a real `a_ice` plot (`nps`, GM1000 TKE run): the boundary circle is now an unbroken black ring everywhere the grey no-ice mask touches it, both close-up and at the full-disk scale.

### 45. `do_lsm='fesom'` coastline outline rendered behind the data, same bug as #25-29 but in the one branch they missed — ✅ FIXED

Follow-up, found by the user immediately after #44: the coastline itself (not just the outer circular boundary) disappeared wherever ice data or the grey no-data mask touched land. `do_plt_lsmask`'s `'fesom'` branch draws the land fill and its `edgecolor='k'` outline in a single `add_geometries()` call at `zorder=1` -- both #25-29 in the earlier pass and #44 above only ever bumped the *outline-only* branches (`stock`/`bluemarble`/`etopo`, which sit over a background image) to `zorder=101`; the default filled `'fesom'` mask (used by the `a_ice` plots in question) was explicitly left alone at the time as "the base filled-mask branch," since land and ocean data don't overlap on the mesh itself -- but the thin coastline *line* still needs to render above data that touches it from the ocean side. **Applied:** split the `'fesom'` branch into two `add_geometries()` passes, matching the pattern already used by `stock`/`bluemarble`/`etopo`: the fill stays at its original (low) zorder, and the outline is drawn a second time with `facecolor='none'`, `zorder=101`. Skipped automatically if `edgecolor` is explicitly disabled. Verified on the same `a_ice` plots: the coastline is now visible cutting through the ice data around Greenland, Svalbard and Antarctica instead of disappearing under it.

## Slow reading of FESOM2 2.1.x output — 2026-10-02

### 46. 2.1.x files read at ~0.03 GB/s because HDF5 walks chunks in logical, not on-disk order — ✅ FIXED (on by default, `do_fastread=True`; `False` restores the old reader)

Found via `notebooks/simone/template_hovm_clim.ipynb` (5 versions x 8 cycles, monthly 3D `temp`). The FESOM2 2.1.1 output files store the chunks (`(1, 42286, 16)` for `temp(time, nod2, nz1)`) in a byte order on disk that differs from their logical index order. Any read through netCDF4/HDF5 visits them in index order, so it jumps back and forth through the file, and GPFS read-ahead never kicks in. One file took 10.3 s via h5py in logical order and 0.47 s with the same raw chunks read in byte order. 2.5 files read at ~0.6 GB/s and 2.6-2.8 files at ~0.2 GB/s in a single process; both are fine. **Applied:** `do_fastread_fileorder` / `_fastread_block` in `sub_data.py`, called from `load_data_fesom2` after `open_mfdataset` (also for the second open in the vector/density branch). For every `(time, ...)` data variable, the dask array is rebuilt from `read_direct_chunk` tasks that read their chunks sorted by byte offset. The block layout mirrors the dask chunking xarray already chose, snapped to the on-disk chunk grid, so later reductions sum in the same order. The function falls back silently to the normal reader (with a message if `do_info`) when the time axis doesn't match the per-file time values, or when a variable is not chunked, has HDF5 filters (gzip/shuffle, e.g. 2.8 output), packing attrs (`scale_factor`/`add_offset`/`_Unsigned`) or a non-numeric dtype. `_FillValue`/`missing_value` → NaN, as xarray's decoding does. Verified bit-identical to `do_fastread=False` on real data (`Results_fasttest/verify_fastread.py`): 2.1.1 `temp` full time axis, monthly time mean, `depth=100` mean, 2D `a_ice` (ice NaN handling of #42), `vec+u+v`, and the 2.8 fallback. Timing on 16 workers, 5 years: 2.1.1 `temp` hovmoeller 53.2 s → 2.8 s, `vec+u+v` time mean 24.3 s → 3.9 s. **Follow-up 2026-10-05:** one user run failed with `RuntimeError: Unspecified error in H5Dread_chunk` in `_fastread_block` for an intact file. All 108 chunks of that file read fine raw and normally, three times; the error was not reproducible. The run used `threads_per_worker=2`; the user switched to 1 afterwards. The most likely cause (unverified) is a thread race: h5py serialises its own calls with a global lock, netCDF4 does not take it, and HDF5 is not thread-safe. Contributing: netCDF4 (conda `libhdf5`) and h5py (its own bundled `h5py.libs/libhdf5`) load two HDF5 libraries into the same worker, both opening the same file. **Applied:** if the raw read of a block fails, `_fastread_block` warns and re-reads that block with h5py's normal reader. Same values, verified equal to a plain h5py read for both paths (fallback forced by an injected error).

### 47. Area-weighted mean in `load_index_fesom2` is not bit-reproducible between runs — ⚠️ OPEN (not caused by #46)

Found while verifying #46. The global `do_harithm='wmean'` hovmoeller of the same 3 years of 2.1.1 `temp` was computed twice with the normal reader on bit-identical input and identical chunking. The two runs differ by up to 3.7e-6 (float32, ~1e-7 relative); fastread vs normal differs by 2.3e-6, inside that run-to-run spread. Likely cause (not verified): xarray's `weighted().mean()` reduces via `xr.dot` → einsum/tensordot, i.e. BLAS. BLAS summation order depends on memory alignment and thread count. Irrelevant for plotting; it matters only if exact reproducibility of index time series is ever required. In that case, replace the `xr.dot` path with an explicit `(data*w).sum()/w.sum()`, or accumulate in float64.

### 48. `compute_optimal_chunks(opti_dim='hv')` split a fitting full column into 32+15 levels — ✅ FIXED

The rounding to a multiple of the stored vertical chunk (`vert_chunk - mod(vert_chunk, 16)`) was also applied when the whole column fits (`vert_chunk == vert_size == 47`), giving two vertical chunks (32 + 15) instead of one. **Applied:** the rounding is now skipped when `vert_chunk >= vert_size`. Measured (core2_pool, 5 years 2.1.1 `temp`, 16 workers): global hovmoeller with fastread 2.7 → 2.3 s; normal reader and 2.8 unchanged; `depth=100` selection with fastread ~0.2 s slower (reads all 47 levels per block). Changes the vertical summation order for `'hv'` users, i.e. float32 rounding-level differences.

### 49. Multi-region hovmoeller dominated by dask scheduler overhead and per-region re-reading — ✅ FIXED (`do_onecompute=True` default, `'hvt'` opt-in)

Found with `notebooks/simone/template_hovm_clim.ipynb` after #46 (31 years 2.1.1/2.5 `temp`, 8 regions, 64 workers: ~2.1 min per 31 years). Two causes, I/O was no longer the limit: (1) `load_index_fesom2` `.load()`s every region separately, so lazy input data is re-read from disk once per region (8x); (2) with `opti_dim='hv'` the chunks hold one time step (24 MB, far below the ~200 MB target), giving ~8200 tasks per region graph. The in-kernel LocalCluster scheduler handled ~1000 tasks/s, with workers idle at ~7%. **Applied:** `load_index_fesom2(..., do_onecompute=True)` (the default; `False` restores the region by region path) builds all regional graphs lazily and evaluates them in one `dask.compute`/`dask.persist`, so every data chunk is read once. `compute_optimal_chunks(opti_dim='hvt')` behaves like `'hv'`, and when the full horizontal x vertical field fits, also grows the time chunk up to the target (within one file; core2: time 8 for 3D, 12 for 2D; ~660 tasks per region). Measured (prod-183, fresh files each): `hv` per-region 43.0 s, `hvt` per-region 29.5 s, `hv` + onecompute 29.9 s, `hvt` + onecompute 18.8 s. Results agree within the run-to-run float32 noise of #47: identical calls already differ by up to 8e-6 (per-region) and 3.4e-5 (onecompute); attrs/coords are the same. The remaining gap to the user's 2.1 min (vs ~40 s here for the old path) was not resolved; suspects are the dashboard rendering inside the in-kernel scheduler thread, or other load in the kernel.

### 50. Region masks in `load_index_fesom2` computed one region after the other, as nested dask arrays — ✅ FIXED

Found via the dask dashboard of the hovmoeller notebook: `do_boxmask_dask` always ran on a single worker. With `'hv'`/`'hvt'` on core2, `lon`/`lat`/`ispbnd` are a single `nod2` chunk (they follow the data's horizontal chunking, which stays one chunk up to ~3M nodes with the default worker memory). So `da.map_blocks` gave one task per region, and every region was `.compute()`d separately inside the loop. On top of that, `do_boxmask_dask` built its mask with `da.zeros`/`da.logical_or` inside the task, so every task returned an unevaluated dask array that needed a second compute round trip. **Applied:** `load_index_fesom2` now converts all boxes and builds their masks lazily in a first pass, then computes all masks in one `dask.compute`, and the region loop only looks them up. `do_boxmask_dask` uses numpy (`np.ones`/`np.zeros`/`np.logical_or`). The direct caller in `sub_transp.py` uses `np.asarray(...)` instead of `.compute()`, which previously failed for a single `Polygon` box anyway. Verified against HEAD (8 shapefile regions + global + a named rectangular box, core2, 16 workers): masks and box names bit-identical for 1 and 4 `nod2` chunks; indices identical for 1 chunk, within #47 noise (1.9e-5) for 4 chunks. `load_index_fesom2` on in-memory data 2.10 → 1.44 s (1 chunk), 2.83 → 2.18 s (4 chunks). `do_boxmask_dask` returns numpy for Polygon, MultiPolygon, rectangular list and global.

### 51. `calc_transect_zm_mean_dask` recomputed the lazy input once per region — ✅ FIXED

Found with `notebooks/simone/fesom2_vX_transect_zmean_clim.ipynb` (41 years `temp`, 7 regions, ~49 s per data set × 40 data sets). The templates pass lazy data (`do_load=False, do_persist=False`). The function then did `data.isel(nod2=region).persist()` inside the region loop, so every region recomputed the whole lazy graph, i.e. re-read the 41 years of files for the time mean (7× reading). **Applied:** with `do_persist=True` (the default), lazy input is persisted once before the region loop. The per-region persist stays and is now cheap. Same graph, so the results are bit-identical: verified against HEAD for zonal mean (7 regions), meridional mean and the climatology path. Measured (core2, 2.1.1, 41 years, 24 workers): 95.5 → 18.6 s per data set (2.8: 94.0 → 20.2 s). Additionally, `template_transect_zmean`, `_zmean_clim`, `_mmean`, `_mmean_clim` use `opti_dim='hvt'` (→ ~10 s; float32 rounding differences ≤ 5.7e-6).

### 52. `calc_transect_zm_mean_dask`: per-region overhead dominated small meshes, node selection and a python loop dominated large meshes — ✅ FIXED

Found via the dask dashboard of `fesom2_vX_transect_zmean_clim.ipynb` (after #51 only few workers were busy after the reading). Three causes:

1. Every region was split into `parallel_nprc` pieces, even a 24 MB time mean on core2. The scatter/gather overhead was larger than the work.
2. `calc_transect_zm_mean_chnk` binned with a python loop over every single node (up to 3M iterations on dart).
3. `data.isel(nod2=idxin)` copied the selected nodes for every region: 11.5 s for the global region on dart, 1.6–3.3 s for the others.

**Applied:**
1. New parameter `chunk_minmb=32`: data are only split into pieces ≥ 32 MB (at most `parallel_nprc`; `<=0` restores the old behaviour).
2. The binning uses `np.bincount` per level (float64 accumulation). Verified on synthetic data incl. NaN, pbnd and out-of-range points: same NaN pattern, relative differences ≤ 6e-7, 5–18× faster.
3. No node selection anymore. The full data are chunked and persisted once and reused for all regions. Nodes outside a region are excluded through the existing exclusion mask (`ispbnd | ~idxin`). The bin range comes from the region's lon/lat in numpy.

Results vs HEAD (core2, 2.1.1): same shapes, NaN pattern and region names; max|diff| ≤ 9.5e-6 (float32 summation order) for zonal mean, meridional mean and climatology. 7 regions on in-memory time mean, 32 workers: core2 5.4 → 1.0 s, dart 37.4 → 9.9 s. Debug prints (`--> nchunk=` …) are now only shown with `do_info=True`. **Region masks (follow-up, same day):** the remaining dart time was mostly the serial `do_boxmask` (~1–1.4 s per shapefile region). Added `do_boxmask_parallel(mesh, box_list, do_elem)` (`sub_utility.py`). It splits the mesh coordinates into pieces of ≥100k points, runs the unchanged `do_boxmask` per (region, piece) as dask tasks and computes all regions in one `dask.compute`. `shp.Reader` boxes are passed as their `shp_shape_to_geom` geometries, OR-combined like the Reader branch. Masks are bit-identical to serial `do_boxmask` (core2 nodes + elements, dart nodes, 7 shapefiles + global + rectangle). 8 masks on dart: 5.3 → 1.0 s. `calc_transect_zm_mean_dask` uses it; zonal/meridional/clim means are bit-identical to before. 7 regions on dart now ~5.5 s (from 37.4 s at the start of #52). The 3D branch (`ntime, nlev, nnod`) of `calc_transect_zm_mean_chnk` is broken (writes `(ntime, nlev)` into `(nlev, ntime)` slots) but unreachable from `calc_transect_zm_mean_dask`, which only supports 2D data; left untouched.

### 53. Python loops over every node in the zmoc/dmoc/coarse-graining chunk functions — ✅ FIXED (small gain in practice)

Same pattern as #52 (2): `calc_zmoc_chnk` (2D + 3D), `calc_dmoc_chnk` (2D + 3D, with/without layer thickness), `coarsegrain_h_chnk` and `bottommax_latbin_chnk` summed node by node in Python. **Applied:** `np.bincount` per (variable, time, level) row; coarse graining via a combined 2D bin index `jj*nlon+ii`; maximum per bin via `np.maximum.at`. The NaN→0 handling and `do_maskpbnd` logic of `calc_dmoc_chnk` are unchanged. Verified:
- chunk functions vs HEAD on synthetic data (NaN, pbnd, out-of-range points): relative differences ≤ 4.7e-7 (float64 instead of float32 accumulation); coarse graining and bottom maximum bit-identical;
- end to end vs HEAD: `calc_zmoc_dask` AMOC core2 + dart, time mean + yearly means (≤2.4e-5 Sv at 23.6 Sv, same NaN pattern); `calc_dmoc_dask` on the NeverWorld2 DMOC test run, time mean + time series (≤9.1e-6 Sv at 22 Sv); `coarsegrain_h_dask` core2 + dart (bit-identical).

Measured speed in real use is small: zmoc dart 9.5 → 9.3 s (reading dominates), coarse graining dart 1.33 → 0.78 s.

### 54. `calc_gzmhflx_box_dask` region loop: lazy input recomputed per region, node selection, always split — ✅ FIXED

Same as #51/#52 for the meridional heat transport from surface fluxes (`template_transp_gmhflx`). **Applied:** the lazy input is persisted once before the loop; all region masks come from `do_boxmask_parallel` (elements correctly with `do_elem=True`); the full data are chunked once with the size rule (`chunk_minmb=32`) and reused; nodes outside a region are excluded through `elem_pbnd | ~idxin` instead of `isel`. Debug prints only with `do_info=True`. Verified vs HEAD (core2 2.8 `fh`, 41-year mean, global + 3 basin shapefiles + rectangle): same region names, lat bins and NaN pattern, max|diff| ≤ 1.2e-7 PW (MHT up to 1.6 PW). 6.5 → 1.1 s per call.

### 55. `calc_transect_Xtransp(do_nveccs=True)` (default) is not volume conserving — ✅ FIXED (2026-12-25)

`do_nveccs=True` computes `u*|dy|*nx + v*|dx|*ny` with the mean normal of the whole transect and the absolute lengths of the zigzag path segments (centroid -> edge mid point -> centroid). This is not the flux through the path: it drops the `u*dy` flux through the zigzag faces (zonal sections, nx~0) and counts back-and-forth segments with |dx| (oblique sections). `do_nveccs=False` computes `u*(-dy)+v*dx` per segment, identical to the discrete flux of the FESOM2 continuity equation (`vert_vel_ale`, `(UV(2)*deltaX1 - UV(1)*deltaY1)*helem`).

Verified on CORE2 (omip_ctrl, sections from Wang et al. 2024 Fig. 1): uniform 1 m/s meridional field through the oblique Barents Sea Opening gives 171 km with True vs. the chord 69.5 km with False; three Fram Strait sections 55 km apart differ by up to 1.4 Sv in single months (0.55 Sv rms) with True, 0.01 Sv with False; with False the Arctic box (BS+BSO+FS+DS+Fury&Hecla) closes to the net freshwater input. Monthly Fram Strait Jan 1990: -0.84 Sv (True) vs -1.37 Sv (False).

Why True was the default: per segment, False looks noisy in depth sections, because the `u*dy` part alternates in sign along the zigzag; the noise is real flux and cancels in the integral.

**Applied:** new option `do_bin=<km>` sums the exact segment fluxes into equal bins along the path (`_do_bin_transect_flux`; output dim `npts` = bins, lon/lat/dst = bin centres, segment info on dim `nseg`, attribute `bin_width_km`). Depth sections are smooth and the integral is exact (checked to 1e-15 for numpy and dask input, time series, time mean and heat flux). `do_bin='auto'` uses two times the mean spacing of the crossed edges (CORE2 Fram/BSO: 30/32 km). The four transport templates (`template_transect_transp[_t]`, `template_transect_hflx[_t]`) now pass `do_nveccs=False`; the two depth-section templates also `do_bin=bin_dist` with the new template parameter `bin_dist='auto'` (yml: number in km, or None for per-segment output). Papermill smoke test of all four templates (omip_ctrl 1990-1991, Fram/BSO) passes; the template integrals equal an independent exact computation (-2.3516 / +2.3659 Sv). **Was open on 2026-12-24:** the function default `do_nveccs=True` is unchanged for other callers; results computed earlier with the default (e.g. Drake Passage throughflow via `template_transect_transp_t`) are affected.

**2026-12-25:**
- **Default changed to `do_nveccs=False`** (exact flux). Callers without the argument (e.g. the tuning metric notebooks in `tools/tuning_template`) now get volume-conserving transports.
- **`do_nveccs=True` made formally correct** (kept as a straight-line variant): per segment `(u*n_x + v*n_y) * (ds . e)` with the metric direction `e` of the transect line at the segment latitude (`e ~ (e_lon*cos(lat), e_lat)`, the line is straight in lon/lat) and `n = (-e_y, e_x)`. No double projection, no absolute segment lengths, no degree-space normal; invariant to the sign of `e`, so it has the sign convention of the exact flux. Identical to the exact flux in a uniform field (up to the offset of the path ends from the line on coarse coasts, e.g. CORE2 BSO 79.4 vs 69.5 km for v = 1 m/s). Still not volume conserving: the difference to the exact flux is `sum_k (ds_k . n)(v_k . e)`, the flux through the zigzag faces carried by the along-section velocity. Real data (omip_ctrl 1990 monthly / fArc 2008 Jan-Mar): Bering, BSO, Davis, Arctic dateline sections 1-9 %; Fram Strait up to 0.54 Sv (14 %, CORE2) / 0.12 Sv (5 %, fArc); OSNAP-West up to 2.4 Sv with sign changes (strong along-section boundary currents).
- **Dateline bug in `do_analyse_transects` fixed (older than #55):** `path_dx/dy` are rotated r2g with `vec_r2g` at the mid point of the cut edge, computed as the plain mean of the two node longitudes. For an edge across the dateline (179.4, -179.8) that gives ~0 deg, so the segment vector was rotated at the wrong position (CORE2, 74N: 2 segments turned by ~85 deg, uniform-field flux 600.0 instead of 620.6 km; Southern Ocean 68S-58S: 8 segments, 424.6 instead of 521.3 km). Now the longitude mean is taken across the dateline. Affects all `do_nveccs`/`do_bin` options, only sections crossing the dateline. The plotting helper (`n_x[path_ni].sum/3`, ~line 2120) has the same mean but only positions arrows.
- **Tests (SLURM, CORE2 omip_ctrl 1990 + fArc farc_fin_mevp 2008):** default == explicit False; dateline sections (Arctic 74N, Arctic oblique, Southern oblique) continuous, segment vectors match the path geometry, uniform-field flux = path extent exactly; `do_bin='auto'` binned == exact (<=2e-14, dask, monthly) for 6 sections in one call, bin width per transect correct (fArc 5.1-5.7 km, CORE2 30-33 km); no stale `bin_width_km`; tripyrun with transect_transp/_t, hflx/_t (Fram, BSO, dateline section, `bin_dist: 50`) runs, 8 notebooks without error.

## Still open

- **`calc_dmoc_dask` crashes for time-resolved data with `do_botmax_dens=True` (the default), i.e. `template_transp_dmoc_t`:** `dmoc['ndens_zfh'].max('ndens')` keeps the time dimension `(time, nlat)`, so the edge padding `np.ones(3)*botmax_dens[0]` fails with a broadcast error (`(3,)` vs `(nlat,)`, sub_dmoc.py ~1468). Happens in HEAD as well, found while testing #53 on the NeverWorld2 DMOC run. Not fixed yet: the intended time handling (max over time, or per time step) still has to be decided.

- **`load_index_fesom2` shapefile conversion:** converts `shp.Reader` regions with `MultiPolygon([Polygon(shape.points) ...])`, which joins multi-part shapes into one ring and ignores holes. `do_boxmask`/`shp_shape_to_geom` keep all parts and holes, so the two can give different masks for multi-part shapefiles. Not changed yet (would change existing index results for such regions).

- **Tests:** CI only runs `import tripyview`. A small pytest smoke suite (box masks, shapefile masks, chunk defaults, an image check of plot layering, calc_zmoc vs calc_zmoc_dask) would have caught #25-29, #38 and the four zorder layering bugs.
- **Docker:** `Dockerfile` installs python=3.8 (README: 3.9-3.12), deferred since Docker is currently not used.
- **`dmoc`/`gmhflx`/`gzhflx`/`mhflx`/`zhflx` templates:** not exercised by the 2026-09-14 smoke test; no locally available dataset has the required `diag_DMOC`/`std_heat_flux`-family output. Worth a pass once such a dataset is available.
