# Variable-Property Brayton Cycle Dashboard Design

**Status:** User-approved design, including the final compressor pressure-ratio range of 2–60.

**Date:** 2026-07-15

## 1. Purpose

Build a fully local Streamlit application for the third project in `项目建议20260712.pdf`: an interactive visualization of how compressor pressure ratio and turbine inlet temperature affect a simplified aviation gas-turbine Brayton cycle.

The application will use variable thermophysical properties, provide both interactive and publication-oriented visualizations, make its assumptions explicit, and verify thermodynamic consistency. The first Conda installation may use the internet; once installed, the application must run without network access.

## 2. Success Criteria

The project is successful when a user can:

1. Create the named Conda environment from `environment.yml` on Windows.
2. Start the Streamlit application locally and continue using it after disconnecting from the internet.
3. Adjust compressor pressure ratio, turbine inlet temperature, compressor efficiency, turbine efficiency, inlet temperature, and inlet pressure.
4. Compare ideal and non-ideal variable-property Brayton cycles.
5. Inspect state points, component work and heat, thermal efficiency, back-work ratio, entropy generation, and energy-balance residual.
6. Explore one-dimensional pressure-ratio sweeps and two-dimensional pressure-ratio/turbine-inlet-temperature maps.
7. View a thermodynamically consistent energy-flow figure.
8. Export the underlying data and matching Matplotlib figures as 300 dpi PNG, SVG, and PDF files.
9. Re-run automated tests that validate physics, figures, exports, and offline application startup.

## 3. Scope

### 3.1 Included

- A closed, air-standard Brayton-cycle representation of an aviation gas-turbine core.
- Compressor, constant-pressure heat addition, turbine, and constant-pressure heat rejection back to the inlet state.
- Variable air properties from CoolProp `HEOS::Air`.
- Ideal and non-ideal compressor/turbine calculations.
- Pressure-ratio scan from 2 through 60, inclusive.
- Turbine inlet temperature scan from 1000 K through 1800 K, inclusive.
- Interactive Plotly figures in Streamlit.
- Matplotlib publication figures generated from the same result objects.
- CSV, PNG, SVG, and PDF export.
- Energy and entropy consistency checks.
- Short qualitative engineering notes about material temperature limits, blade cooling, and emissions.

### 3.2 Excluded

- Fan, bypass stream, nozzle, thrust, thrust-specific fuel consumption, or complete turbofan performance.
- Fuel chemistry, fuel-to-air ratio, heating value, equilibrium combustion, dissociation, or emissions prediction.
- Compressor maps, turbine maps, surge margin, rotational speed, or transient dynamics.
- Combustor pressure loss, combustion efficiency, cooling-air extraction, mechanical losses, and generator losses.
- Quantitative material-life, cooling-flow, or emissions models.
- The 2000–2500 Chinese-character report and five-slide presentation listed in the source PDF; the application will provide figures and data that support those later deliverables.

## 4. Thermophysical Property Model

Use CoolProp `HEOS::Air`, not a constant-`cp` approximation and not a hand-maintained polynomial table. CoolProp supplies pressure- and temperature-dependent enthalpy, entropy, heat capacities, density, and other state properties through `PropsSI`/`AbstractState`.

The selected air equation of state documents a maximum temperature of 2000 K and maximum pressure of 2000 MPa. The application limits turbine inlet temperature to 1800 K. At the maximum pressure ratio of 60 and default inlet pressure of 101.325 kPa, the high-side pressure is approximately 6.08 MPa, so the requested domain remains inside the documented property range.

Enthalpy and entropy are reference-state-dependent. All reported work and heat therefore use property differences. The T–s plots show entropy relative to state 1, not an unexplained absolute entropy datum.

## 5. Inputs and Defaults

| Input | Symbol | Default | Allowed range | Unit |
|---|---:|---:|---:|---|
| Inlet temperature | \(T_1\) | 288.15 | 250–330 | K |
| Inlet pressure | \(P_1\) | 101.325 | 50–150 | kPa |
| Compressor pressure ratio | \(r_p\) | 10 | 2–60 | dimensionless |
| Turbine inlet temperature | \(T_3\) | 1400 | 1000–1800 | K |
| Compressor isentropic efficiency | \(\eta_c\) | 0.85 | 0.70–1.00 | dimensionless |
| Turbine isentropic efficiency | \(\eta_t\) | 0.90 | 0.70–1.00 | dimensionless |

`T1` and `P1` appear under an “Advanced inlet conditions” expander. The four project variables remain visible in the primary control group.

The default two-dimensional scan uses 61 equally spaced pressure-ratio values and 61 equally spaced turbine-inlet-temperature values. The scan endpoints are included.

## 6. State Definitions and Cycle Equations

All specific energies are reported in kJ/kg of circulating air; CoolProp calculations use SI units internally.

### 6.1 State 1: Compressor inlet

Given \(T_1\) and \(P_1\), query \(h_1\), \(s_1\), \(c_{p,1}\), and \(c_{v,1}\).

### 6.2 State 2: Compressor outlet

Set

\[
P_2 = r_p P_1.
\]

Find the isentropic outlet enthalpy from \((P_2,s_1)\):

\[
h_{2s}=h(P_2,s_1).
\]

Apply compressor isentropic efficiency:

\[
\eta_c=\frac{h_{2s}-h_1}{h_2-h_1},
\qquad
h_2=h_1+\frac{h_{2s}-h_1}{\eta_c}.
\]

Recover the actual state from \((P_2,h_2)\).

### 6.3 State 3: Turbine inlet

Use constant-pressure heat addition:

\[
P_3=P_2,
\qquad
T_3=\mathrm{TIT}.
\]

Query \(h_3\), \(s_3\), and local heat capacities from \((P_3,T_3)\).

### 6.4 State 4: Turbine outlet

Set

\[
P_4=P_1.
\]

Find the isentropic outlet enthalpy from \((P_4,s_3)\):

\[
h_{4s}=h(P_4,s_3).
\]

Apply turbine isentropic efficiency:

\[
\eta_t=\frac{h_3-h_4}{h_3-h_{4s}},
\qquad
h_4=h_3-\eta_t(h_3-h_{4s}).
\]

Recover the actual state from \((P_4,h_4)\).

### 6.5 Performance Metrics

\[
w_c=h_2-h_1,
\qquad
w_t=h_3-h_4,
\]

\[
w_{net}=w_t-w_c,
\qquad
q_{in}=h_3-h_2,
\qquad
q_{out}=h_4-h_1,
\]

\[
\eta_{th}=\frac{w_{net}}{q_{in}},
\qquad
\mathrm{BWR}=\frac{w_c}{w_t}.
\]

The first-law residual is

\[
R_E=q_{in}-q_{out}-w_{net}.
\]

The normalized residual shown to the user is

\[
\epsilon_E=\frac{|R_E|}{\max(|q_{in}|,1\ \mathrm{kJ/kg})}.
\]

Compressor and turbine entropy generation indicators are

\[
\Delta s_c=s_2-s_1,
\qquad
\Delta s_t=s_4-s_3.
\]

The ideal comparison uses the same variable-property backend with \(\eta_c=\eta_t=1\). It is not a constant-property comparison.

## 7. Validity Rules

A single operating point is invalid if any of the following is true:

- An input falls outside its declared range.
- CoolProp cannot resolve a requested state.
- \(T_3\le T_2\), so the defined combustor would not add heat.
- \(q_{in}\le0\), \(q_{out}\le0\), \(w_t\le0\), or \(w_{net}\le0\).
- \(\eta_{th}\le0\) or \(\eta_{th}\ge1\).
- The normalized energy residual exceeds \(10^{-8}\) after unit conversion and floating-point rounding.
- Either adiabatic component produces entropy below \(-10^{-7}\ \mathrm{kJ/(kg\,K)}\).

The selected-point view shows a clear Chinese validation message and does not draw misleading charts for an invalid point. Parameter sweeps preserve the coordinates of invalid points but store their performance values as `NaN`; heatmaps render those cells with a neutral masked color.

## 8. T–s Process Curves

The four state endpoints are solved thermodynamically. Intermediate lines are for process visualization:

- Ideal compressor and turbine paths use constant entropy while pressure is interpolated logarithmically.
- Actual compressor and turbine paths interpolate pressure logarithmically and entropy monotonically between the solved endpoints, querying temperature from each \((P,s)\) pair.
- Heat-addition and heat-rejection paths use constant pressure and interpolate temperature between the solved endpoints.

The figure caption explicitly calls the intermediate actual-component paths “endpoint-consistent guide curves”; no unrequested polytropic model is implied. State endpoints, performance values, and energy balances do not depend on this plotting interpolation.

## 9. Application Layout

Use the user-selected “hybrid two-level” layout:

- A compact left sidebar contains the primary sliders and an advanced inlet-condition expander.
- A top summary row shows thermal efficiency, net specific work, back-work ratio, and normalized energy residual.
- The main area uses five analysis tabs.

### 9.1 Cycle Overview

- Interactive ideal/non-ideal T–s overlay.
- State table containing \(T\), \(P\), relative \(h\), relative \(s\), \(c_p\), and \(\gamma=c_p/c_v\).
- Component energy table and explicit model assumptions.

### 9.2 Pressure-Ratio Sweep

- Two vertically aligned plots with a shared pressure-ratio axis.
- Upper plot: thermal efficiency.
- Lower plot: net specific work.
- Ideal curves use dashed lines; non-ideal curves use solid lines and sparse markers.
- The selected operating point and valid optimum are annotated separately.

### 9.3 Performance Maps

- Two side-by-side contour heatmaps using the same 61 × 61 grid.
- Left: thermal efficiency.
- Right: net specific work.
- Each map includes labeled contour lines, a masked-invalid-region legend, the selected point, and the valid optimum for that metric.

### 9.4 Energy Analysis

Use one figure with two conservation panels to avoid an ambiguous circular Sankey:

1. Cycle balance: \(q_{in}\rightarrow w_{net}+q_{out}\).
2. Shaft balance: \(w_t\rightarrow w_c+w_{net}\).

The accompanying component table names the combustor, compressor, and turbine and reports all five quantities. Both panels must close to the same first-law tolerance as the numerical result.

### 9.5 Publication Export

- Preview Matplotlib versions of the T–s figure, pressure-ratio sweep, performance maps, and energy-balance figure.
- Export each figure as 300 dpi PNG, SVG, and PDF.
- Export selected-point state/component tables and sweep grids as CSV.
- Use stable, descriptive ASCII filenames.

## 10. Visual System

Plotly and Matplotlib consume the same typed result objects and plotting datasets. They must not independently recalculate the cycle.

The visual style is restrained and publication-oriented:

- White plotting field, thin neutral grid lines, outward ticks, and no decorative gradients.
- A color-blind-aware palette with meaning reinforced by line style and markers.
- Actual cycle: solid primary line with state markers.
- Ideal cycle: dashed secondary line.
- All axes contain variable names, symbols, and SI units.
- Hover labels use consistent significant figures and units.
- Heatmaps use perceptually uniform sequential color maps; invalid cells are neutral rather than assigned a numerical color.
- Matplotlib figure sizes include a single-column option near 89 mm and a double-column option near 180 mm.
- Matplotlib runs with the non-interactive `Agg` backend and does not require LaTeX.
- Streamlit UI text and explanations are Chinese. Publication-figure axes use English symbols and units to avoid dependence on a system-specific CJK font; Chinese captions remain in the application.

No chart loads JavaScript, fonts, data, or images from a remote CDN at runtime.

## 11. Architecture and File Responsibilities

```text
Simple Gas Turbine Cycle/
├── app.py
├── environment.yml
├── pyproject.toml
├── README.md
├── .streamlit/
│   └── config.toml
├── src/
│   └── gas_turbine_cycle/
│       ├── __init__.py
│       ├── models.py
│       ├── thermodynamics.py
│       ├── cycle.py
│       ├── sweeps.py
│       ├── validation.py
│       ├── plotly_charts.py
│       ├── paper_figures.py
│       └── exports.py
└── tests/
    ├── test_thermodynamics.py
    ├── test_cycle.py
    ├── test_sweeps.py
    ├── test_plotly_charts.py
    ├── test_paper_figures.py
    ├── test_exports.py
    └── test_app.py
```

- `models.py`: immutable input, state-point, cycle-result, sweep-result, and validation-result dataclasses.
- `pyproject.toml`: package metadata and `src`-layout discovery; runtime version constraints remain owned by `environment.yml`.
- `thermodynamics.py`: isolated CoolProp adapter and unit conversion; no UI or plotting imports.
- `cycle.py`: ideal/non-ideal state solution and cycle metrics.
- `sweeps.py`: one- and two-dimensional evaluations, masking, and optimum selection.
- `validation.py`: input and result-domain rules with user-facing Chinese messages.
- `plotly_charts.py`: interactive figures only.
- `paper_figures.py`: Matplotlib figures only, using a shared style context.
- `exports.py`: CSV and image serialization to in-memory bytes for Streamlit download buttons.
- `app.py`: Streamlit composition and caching; no thermodynamic equations.

## 12. Data Flow and Caching

```text
Sidebar inputs
    → input validation
    → selected non-ideal cycle + ideal comparison
    → typed result objects
    → summary/state tables
    → Plotly figures
    → Matplotlib figures and CSV exports

Scan inputs
    → cached 1-D/2-D evaluations
    → masked sweep result objects
    → Plotly maps/curves
    → Matplotlib maps/curves and CSV exports
```

Pure calculation functions are cached by their complete numerical inputs. Figure objects are regenerated from cached numerical datasets so UI styling changes cannot contaminate physical results. The default 61 × 61 grid is the performance target; higher hidden resolutions are not computed.

## 13. Offline Conda Environment

Create `environment.yml` with environment name `gas-turbine-cycle`, channel `conda-forge`, and these compatibility constraints:

- Python 3.12
- CoolProp `>=7.2,<9`
- NumPy `>=2,<3`
- pandas `>=2.2,<4`
- Streamlit `>=1.47,<2`
- Plotly `>=6,<7`
- Matplotlib `>=3.9,<4`
- pytest `>=8,<10`
- pypdf `>=5,<7` for PDF-export verification
- pip and setuptools for an editable installation of the local `src` package

The `environment.yml` pip section installs the local project in editable mode so `app.py`, pytest, and command-line imports resolve the same package without manipulating `sys.path`. The resolved environment must be created and tested, not merely declared. Streamlit configuration sets `browser.gatherUsageStats = false`. The application contains no HTTP client and no remote asset URLs. After the initial Conda solve and package download, normal startup and use require no internet connection.

## 14. Error Handling

- Convert CoolProp exceptions into a structured invalid-result object containing a concise Chinese message and the failed state name.
- Keep calculation exceptions out of plotting modules.
- Do not catch programming errors with a broad silent fallback.
- Disable or omit export buttons when the selected calculation is invalid.
- If a sweep contains both valid and invalid points, retain and plot valid points while reporting the invalid count.
- If a sweep contains no valid points, show a validation message instead of an empty chart.
- Validate export format and return bytes from memory; do not require writes outside the project.

## 15. Test Strategy

Development follows test-driven development: each new behavior starts with a test that fails for the expected missing behavior, followed by the minimum implementation and a full regression run.

Automated tests cover:

1. CoolProp heat capacity changes between representative low- and high-temperature states.
2. Ideal compressor and turbine entropy equality within numerical tolerance.
3. Compressor and turbine isentropic-efficiency definitions.
4. Positive component work/heat signs for the default point.
5. First-law residual and entropy-generation tolerances.
6. The ideal/non-ideal relationship at the same inputs.
7. Invalid low-TIT/high-pressure-ratio points and masked sweep cells.
8. Pressure-ratio endpoints 2 and 60 and TIT endpoints 1000 K and 1800 K.
9. Sweep shapes, coordinate monotonicity, optimum selection, and all-invalid handling.
10. Expected Plotly traces, state labels, units, contour maps, and Sankey link balances.
11. Expected Matplotlib axes, labels, line styles, and exportable figures.
12. Non-empty, parseable PNG, SVG, PDF, and CSV byte streams.
13. Streamlit application smoke testing with no network calls.

A final verification run includes the complete pytest suite, a headless Streamlit startup check, export generation, PDF parsing, and visual inspection of representative PNG/PDF outputs.

## 16. Documentation

`README.md` will explain:

- The simplified model and its exclusions.
- Online-first Conda environment creation.
- Offline startup commands.
- Input definitions and default values.
- The difference between ideal and non-ideal variable-property cycles.
- How to use each analysis tab and export figures/data.
- How to run tests.
- How to interpret invalid regions and why higher pressure ratio or TIT is not automatically “better.”

## 17. Acceptance Checklist

- Pressure ratio is consistently 2–60 everywhere in code, tests, labels, and documentation.
- TIT is consistently 1000–1800 K.
- Default compressor/turbine efficiencies are 0.85/0.90.
- Single-point and sweep calculations use CoolProp `HEOS::Air` variable properties.
- The ideal comparison uses the same property backend.
- Plotly and Matplotlib outputs agree numerically.
- Invalid regions are masked and explained.
- Energy and shaft Sankey panels conserve their respective flows.
- PNG/SVG/PDF/CSV exports work offline.
- The Streamlit app starts and remains usable without network connectivity after installation.
- All automated tests pass with clean output.

## 18. References

- Source project brief: `项目建议20260712.pdf`, page 3.
- CoolProp Air fluid documentation: <https://coolprop.org/fluid_properties/fluids/Air.html>
- CoolProp high-level API: <https://coolprop.org/coolprop/HighLevelAPI.html>
- Streamlit Plotly integration: <https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart>
- Plotly scientific charts: <https://plotly.com/python/scientific-charts/>
