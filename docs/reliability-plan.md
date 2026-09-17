# Reliability improvements

Scope: keep the simple model and the full model separate. Improve launch isolation,
verification, reproducibility and scan usability; do not add engine components.

1. Bind launchers to a checkout; provide Windows and macOS entry points.
2. Check the numerical solver against independently evaluated analytic benchmarks.
   This is verification, not validation against measured engine performance.
3. Export/import versioned cases, compare recalculated cases, record provenance,
   and add dependency snapshots and automated tests.
4. Run scans with visible progress, cancellation, local checkpoints and bounded
   worker processes. Keep incomplete points distinct from physically invalid points.

Normal use must remain offline. Network access is only needed for installation.

## Local acceptance, 2026-09-17

- Full checkout: 249 tests passed; simple checkout: 31 tests passed.
- 75 independent analytic comparisons passed.
- Real-chemistry serial and two-process 16-point results agree to 1e-10.
- Browser check: a 31 x 31 scan stopped at 124 points, resumed those points,
  and completed all 961 points with per-point invalidity recorded.
- Windows temporary checkpoint locks are retried; local output folders are
  excluded from the Streamlit file watcher.
- Both installed short commands report the intended checkout.
- No branch switch, merge, commit or push was performed. Cross-platform CI is
  configured, not yet run on GitHub; macOS has not been tested on this machine.
