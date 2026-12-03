# human-kinematics

**Biomechanical Human Pointer & Keystroke Trajectory Synthesis (`v1`–`v4` Core Engine)**

Pure computational neuroscience and human-computer interaction (HCI) modeling in Python + NumPy, paired with an interactive browser Motion Lab for inspecting velocity profiles, Fitts's Law scaling, physiological tremor spectra, keystroke rollover dynamics, and adversarial separability.

[Motion Lab Preview](#interactive-motion-lab-preview) · [Walkthrough Notebook](notebooks/sigma_lognormal_walkthrough.ipynb) · [Methodology](METHODOLOGY.md) · [Benchmark Results](#live-benchmark-results-human-kinematics-bench) · [Citation](CITATION.bib) · [License](LICENSE)

> **Research & Simulation Scope:** This repository generates pure mathematical coordinate and timing vectors `(x, y, t)` and keystroke `(down_t, up_t)` schedules. It contains **zero operating-system input injection**, **zero pointer or keyboard actuation**, **zero screen capture**, and **zero third-party application integrations**. Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE)).

---

## Interactive Motion Lab Preview

The standalone React + TypeScript Motion Lab (`web/`) runs **100% offline in the browser** via the **Live Interactive Motion Lab (GitHub Pages)** auto-deployed by [.github/workflows/pages.yml](.github/workflows/pages.yml), and automatically connects to `http://127.0.0.1:8780` when `human-kinematics lab` is running locally.

<p align="center">
  <img src="docs/assets/motion-lab-pointer.png" alt="human-kinematics Pointer Kinematics Lab showing Sigma-Lognormal v4 vs WindMouse vs Linear Robot trajectories, 4x landing zoom, velocity bell profile v(t), and 5/5 detector readiness" width="100%" />
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/motion-lab-keystroke.png" alt="Keystroke Dynamics Lab showing live 1/f typing playback, Keystroke Dwell and N-Key Rollover Gantt strip with self-corrected QWERTY typos, and inter-key interval cadence plot" width="100%" />
      <p align="center"><sub><strong>Keystroke Dynamics Lab</strong> — <code>1/f</code> pink-noise IKI cadence, N-key rollover Gantt strip, and live QWERTY typo + Backspace self-correction.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/motion-lab-benchmark.png" alt="Adversarial Benchmark Lab showing side-by-side Linear Robot vs WindMouse vs Sigma-Lognormal v4 evaluation, Fitts's Law ID vs MT regression, and Trial Non-Linkability dispersion cloud" width="100%" />
      <p align="center"><sub><strong>Adversarial Benchmark Lab</strong> — Stratified ISO 9241-9 Fitts's Law regression (<code>ID</code> vs <code>MT</code>), side-by-side detector verdicts, and cohort non-linkability cloud.</sub></p>
    </td>
  </tr>
</table>

### All 5 Motion Lab Tabs

1. **Pointer Kinematics** — Calibrated `840x500` coordinate stage with **Speed Heat Trail**, side-by-side overlay of **Linear Robot vs. WindMouse vs. Sigma-Lognormal (`v4`)**, **ISO 9241-9 8-Target Fitts Ring**, live **Velocity Profile $v(t)$ oscilloscope** with shaded `[0.28, 0.50]` human `t_peak` band, **`125 / 500 / 1,000 Hz`** USB polling & **`60 Hz`** browser coalescing toggles, and `4x` endpoint landing zoom.
2. **Keystroke Dynamics** — Real-time animated typing & Backspace self-correction simulator with scrollable **Keystroke Dwell & N-Key Rollover Gantt** strip and **`1/f` Inter-Key Interval** cadence plot.
3. **Adversarial Benchmark** — Stratified ISO Fitts's Law $ID$ vs. $MT$ scatter plot with OLS regression lines ($R^2$, throughput), side-by-side 3-model detector table, and cohort non-linkability dispersion cloud.
4. **Your Mouse vs. `v4`** — Live browser pointer capture that records your own aimed reaches and compares your velocity asymmetry (`t_peak`), lateral bow, curvature coupling, and detector checks directly against Sigma-Lognormal (`v4`).
5. **Build Your Engine** — Interactive neuromotor parameter sandbox for live experimentation with lognormal skew ($\sigma$), lateral bow, physiological micro-tremor, corrective submovements, and HID polling rates.

---

## Why Naive Trajectories Fail Psychomotor Inspection

Standard synthetic pointer generators fail elementary biomechanical and spectral checks within milliseconds:

- **Linear interpolation & cubic splines** exhibit symmetric or flat velocity profiles (`t_peak = 0.00` or `0.50`), straightness ratios near `1.000`, zero physiological tremor, and zero Fitts's Law index-of-difficulty scaling.
- **Spring-damper / gravity algorithms (e.g., WindMouse)** inject artificial high-frequency jitter above 20 Hz, collapse Fitts's Law linearity (`R^2 < 0.35`), omit Meyer corrective submovements, and produce zero inter-subject trait dispersion across repeated trials.
- **Real human neuromotor control** obeys well-established laws of computational neuroscience: asymmetric lognormal velocity impulses, curvature-coupled braking, signal-dependent endpoint variance, visually guided corrective submovements, narrowband 8–12 Hz physiological tremor, and `1/f` fractal typing cadence.

---

## Live Benchmark Results (`human-kinematics bench`)

Measured directly from the Python engine across an ISO 9241-9 factorial `(D x W)` reach matrix (`n_reaches = 60`, `n_personas = 8`, `seed = 42`, HID polling across `125 / 500 / 1,000 Hz`):

| Metric | Linear Robot | WindMouse | Sigma-Lognormal (`v4`) | Human Reference Band |
| --- | ---: | ---: | ---: | --- |
| **Path Ratio (median)** | `1.0000` | `1.0106` | **`1.0364`** | `1.02 – 1.18` |
| **Straight Rate (`< 1.003`)** | `100.0%` | `8.3%` | **`0.0%`** | `< 5%` |
| **`t_peak` (median, 25 ms windowed vel)** | `0.000` | `0.405` | **`0.303`** | `[0.28, 0.50]` |
| **`t_peak` inside `[0.28, 0.50]`** | `0.0%` | `28.3%` | **`70.0%`** | High asymmetric bell |
| **Lateral Bow (median)** | `0.00%` | `1.85%` | **`6.59%`** | `2% – 14%` |
| **Peak Speed (median px/s)** | `947` | `2,062` | **`2,488`** | Distance-scaled |
| **Fitts's Law $R^2$ (`ID` vs `MT`)** | `0.312` | `0.297` | **`0.878`** | `>= 0.80` |
| **Tremor Band Ratio (`8–12 Hz / 20–50 Hz`)** | `0.00x` | `3.18x` | **`12.49x`** | Narrowband 8–12 Hz |
| **Corrective Submovement Rate** | `0.0%` | `0.0%` | **`45.0%`** | `25% – 65%` |
| **Typing IKI Coeff. of Variation (`CV`)** | `0.000` | `0.288` | **`0.568`** | `0.35 – 0.85` |
| **Typing Typo + Correction Rate** | `0.00%` | `0.00%` | **`2.18%`** | `1% – 5%` |
| **Cohort Min Trait Distance** | `0.000` | `0.000` | **`0.308`** | Non-linkable subjects |
| **Composite Human-Likeness Score (`/100`)** | `19.2` | `47.2` | **`93.7`** | `>= 85` |

Reproduce these exact numbers locally in under two seconds:

```bash
human-kinematics bench --reaches 60 --personas 8 --seed 42
```

For full experimental methodology, feature definitions, and statistical protocols, see [METHODOLOGY.md](METHODOLOGY.md).

---

## Biomechanical Pipeline Architecture

```mermaid
flowchart LR
    P["22-Trait Persona Prior<br/>(Non-Linkable Cohort Hyperpriors)"] --> SL["Plamondon Sigma-Lognormal<br/>Primary Impulse + Meyer Submovement"]
    SL --> PL["Two-Thirds Curvature Power Law<br/>v(t) = K * kappa(t)^(-1/3)"]
    PL --> TR["8-12 Hz Physiological Tremor<br/>+ 1/f Pink Noise Floor"]
    TR --> HID["HID Polling Quantization<br/>125 / 500 / 1,000 Hz + 60 Hz Coalescing"]
    P --> KS["QWERTY Keystroke Dynamics<br/>Lognormal Dwell, N-Key Rollover, Adjacency Typos"]
    HID --> VAL["Validation & Adversarial Classifier Panel<br/>Fitts R^2, Spectral Ratio, ROC-AUC"]
    KS --> VAL
```

---

## Mathematical Foundations & References

Detailed derivations, parameter bounds, and validation protocols are documented in [METHODOLOGY.md](METHODOLOGY.md).

### 1. Kinematic Theory of Rapid Human Movements (Sigma-Lognormal)
Following **Plamondon (1995, 2006)**, each neuromuscular stroke is modeled as the response of a large number of coupled linear subsystems whose impulse response converges by the Central Limit Theorem to a lognormal velocity profile:

$$v_i(t) = D_i \frac{1}{\sigma_i \sqrt{2\pi}(t - t_{0,i})} \exp\!\left(-\frac{(\ln(t - t_{0,i}) - \mu_i)^2}{2\sigma_i^2}\right), \quad t > t_{0,i}$$

Multi-stroke reaches compose a primary ballistic impulse with optional visually guided corrective submovements (**Meyer et al., 1988**) when primary signal-dependent motor noise (**Harris & Wolpert, 1998**) lands outside the target tolerance.

### 2. Fitts's Law & ISO 9241-9 Throughput
Movement time scales logarithmically with the Shannon Index of Difficulty (**Fitts, 1954; MacKenzie, 1992**):

$$ID = \log_2\!\left(\frac{D}{W} + 1\right), \qquad MT = a + b \cdot ID$$

### 3. Two-Thirds Curvature Power Law
Curved reaches couple instantaneous tangential speed to local path curvature $\kappa(t)$ (**Lacquaniti et al., 1983; Viviani & Flash, 1995**):

$$v(t) = K \cdot \kappa(t)^{-1/3}$$

### 4. Narrowband Physiological Micro-Tremor & `1/f` Cadence
- **Pointer tremor:** Band-limited 8–12 Hz neuromotor oscillation superimposed with zero-phase spectral validation against high-frequency (`20–50 Hz`) mechanical jitter.
- **Inter-keystroke intervals (IKI):** Voss-McCartney `1/f` pink-noise modulation (**Gilden, 2001**), hand-alternation / same-finger bigram latency, N-key rollover overlap, and QWERTY Euclidean adjacency typos with realistic detection latency and Backspace correction.

### 5. 22-Trait Non-Linkable Persona Prior
Subjects are sampled from continuous biomechanical hyperpriors (`persona.py`) covering movement time intercepts/slopes, lognormal skew ($\sigma$), handedness bow direction, overshoot propensity, tremor amplitude, dwell distributions, and typing rhythm — enforcing positive inter-subject trait separation across cohorts.

### 6. HID Device Coalescing (`motor_env.py`)
Continuous kinematic trajectories are quantized onto realistic USB HID polling clocks (`125 Hz`, `500 Hz`, `1,000 Hz`) with integer screen pixel discretization and optional `60 Hz` compositor coalescing models (`getCoalescedEvents()` equivalence).

---

## Reproducible Jupyter / Colab Walkthrough

Open [notebooks/sigma_lognormal_walkthrough.ipynb](notebooks/sigma_lognormal_walkthrough.ipynb) locally in JupyterLab or upload/open it in Google Colab for an end-to-end executable walkthrough covering:

1. **Setup & imports** (`human_kinematics`, `numpy`, `matplotlib`)
2. **Linear Robot vs. WindMouse vs. Sigma-Lognormal (`v4`)** — speed-colored trajectories + 25 ms sliding-window velocity bell curves $v(t)$ with shaded `[0.28, 0.50]` human `t_peak` band
3. **Spectral Analysis** — velocity-residual FFT power spectral density contrasting narrowband 8–12 Hz physiological tremor against 20–50 Hz synthetic jitter (`12.49x` band ratio)
4. **ISO 9241-9 Fitts's Law Regression** — `ID` vs. `MT` across 60 paired reaches (`R^2 = 0.878` vs. `0.297`)
5. **QWERTY Keystroke Dynamics** — `1/f` IKI cadence, N-key rollover Gantt visualization, and adjacency typo self-correction
6. **Adversarial Classifier Panel & 3-Model Benchmark** — Stratified K-Fold ROC-AUC (`run_classifier_panel`) alongside `benchmark_models`
7. **Grade Your Own Trajectory** — scoring a naive linear curve and symmetric quadratic Bezier spline against a `v4` Sigma-Lognormal reach

---

## Frozen Versioned Progression (`v1`–`v6`)

Every model revision in `version_spec.py` is cryptographically pinned with a SHA-256 specification digest verified by `verify_frozen(FROZEN, FROZEN_DIGESTS)`:

| Revision | Focus | Role |
| --- | --- | --- |
| **`v1`** | Constant-rate baseline & basic lognormal timing | Historical reference |
| **`v2`** | Default simulation baseline with calibrated dwell/think-time | Baseline control |
| **`v3`** | Sigma-Lognormal ballistic + corrective submovement kinematics | Pointer core |
| **`v4`** | Full 22-trait persona prior, 8–12 Hz tremor, HID coalescing, & QWERTY typing | **Flagship research core** |
| **`v5` / `v6`** | Controlled ablation / negative-control parameter profiles | Classifier calibration |

---

## Quickstart

### Install the Python Library & CLI

```bash
pip install -e .
```

Optional scikit-learn extras for extended classifier panel benchmarking (pure-NumPy fallbacks work out of the box with zero extra dependencies):

```bash
pip install -e ".[ml,dev]"
```

### Python API

```python
from human_kinematics import (
    generate_path,
    persona_params,
    to_device_stream,
    type_plan,
)

persona = persona_params("subject-01", seed=42)
path = generate_path(
    (140.0, 220.0),
    (710.0, 390.0),
    target_width=44.0,
    params=persona.motor,
    seed=101,
)
hid_stream = to_device_stream(path, poll_hz=500, seed=101)
typing_events = type_plan("Neuromotor kinematics outperform naive scripting.", params=persona, seed=101)

print(f"Samples @ 500 Hz: {len(hid_stream)}, Typing events: {len(typing_events)}")
```

### CLI Commands

```bash
# Run the full 3-model ISO 9241-9 factorial benchmark
human-kinematics bench --reaches 60 --personas 8 --seed 42

# Grade an external pointer trace (JSON or CSV with x, y, t columns)
human-kinematics grade <trace.json|csv>

# Run the built-in side-by-side trajectory grading demo (Linear vs Bezier vs v4)
human-kinematics grade --demo-compare

# Simulate a single reach as JSON (Linear, WindMouse, or Sigma-Lognormal v4)
human-kinematics simulate --model sigma_lognormal_v4 --from 120,200 --to 680,410 --poll-hz 500

# Generate keystroke dynamics & rollover timing schedule
human-kinematics type "Neuromotor kinematics outperform naive scripting." --seed 42

# Launch the loopback HTTP API + Interactive Motion Lab server (127.0.0.1:8780)
human-kinematics lab --port 8780
```

### Interactive Motion Lab (Web App & GitHub Pages)

Run the React 19 + TypeScript + Tailwind CSS v4 Motion Lab (`web/`) locally in development mode:

```bash
cd web
pnpm install
pnpm dev
```

Or publish static builds automatically to **GitHub Pages** using [.github/workflows/pages.yml](.github/workflows/pages.yml) (triggered on pushes to `main` touching `web/**` or via manual `workflow_dispatch`). All five interactive tabs (**Pointer Kinematics**, **Keystroke Dynamics**, **Adversarial Benchmark**, **Your Mouse vs. `v4`**, and **Build Your Engine**) run natively in the browser with zero server requirement and seamlessly upgrade to the live Python API when `human-kinematics lab` is running on `127.0.0.1:8780`.

---

## Verification & Purity Guarantees

Run the automated test suite, linter, and zero-leak purity gate:

```bash
pytest -v
ruff check src tests
```

`tests/test_purity_audit.py` enforces via AST inspection and repository-wide regex checks that:
- Zero OS input, windowing, or browser-automation libraries are imported anywhere in `src/`.
- All frozen specification digests match their cryptographic SHA-256 pins.
- The codebase stays 100% pure mathematical simulation.

---

## Core Research vs. Commercial Licensing

This repository releases the foundational **`v1`–`v4` mathematical kinematics core**, adversarial classifier panel, and Interactive Motion Lab under the **PolyForm Noncommercial License 1.0.0** for academic research, HCI ergonomics study, accessibility simulation, and personal experimentation.

**Commercial use is not permitted under PolyForm Noncommercial 1.0.0.** Organizations seeking a commercial license — or interested in advanced production biomechanics (closed-loop contact dynamics, multi-session fatigue & circadian modeling, server-side signed trajectory streaming, and enterprise SLAs) — should contact the authors for commercial licensing terms.

---

## Citations

If you use `human-kinematics` in academic research, benchmarks, or HCI studies, please cite the repository using the BibTeX entry in [CITATION.bib](CITATION.bib).

Foundational neuroscience & HCI literature modeled in this library:

- Fitts, P. M. (1954). The information capacity of the human motor system in controlling the amplitude of movement. *Journal of Experimental Psychology*, 47(6), 381–391.
- Gilden, D. L. (2001). Cognitive emissions of 1/f noise. *Psychological Review*, 108(1), 33–56.
- Harris, C. M., & Wolpert, D. M. (1998). Signal-dependent noise determines motor planning. *Nature*, 394, 780–784.
- Lacquaniti, F., Terzuolo, C., & Viviani, P. (1983). The law relating the kinematic and figural aspects of drawing movements. *Acta Psychologica*, 54(1–3), 115–130.
- MacKenzie, I. S. (1992). Fitts' law as a research and design tool in human-computer interaction. *Human-Computer Interaction*, 7(1), 91–139.
- Meyer, D. E., Abrams, R. A., Kornblum, S., Wright, C. E., & Smith, J. E. K. (1988). Optimality in human motor performance: Ideal control of rapid aimed movements. *Psychological Review*, 95(3), 340–370.
- Plamondon, R. (1995). A kinematic theory of rapid human movements. *Biological Cybernetics*, 72(4), 295–320.
- Viviani, P., & Flash, T. (1995). Minimum-jerk, two-thirds power law, and isochrony: Converging approaches to movement planning. *Journal of Experimental Psychology: Human Perception and Performance*, 21(1), 32–53.

---

## Documentation, License & Security

- Experimental methodology & derivations: [METHODOLOGY.md](METHODOLOGY.md)
- Reproducible walkthrough notebook: [notebooks/sigma_lognormal_walkthrough.ipynb](notebooks/sigma_lognormal_walkthrough.ipynb)
- BibTeX citation: [CITATION.bib](CITATION.bib)
- License: **PolyForm Noncommercial License 1.0.0** — see [LICENSE](LICENSE).
- Security & responsible use policy: see [SECURITY.md](SECURITY.md).
