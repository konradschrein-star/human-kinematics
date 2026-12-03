# Scientific Methodology & Mathematical Formulation

**`human-kinematics` v1.0.0 — Pure-Math Neuromotor Trajectory, Keystroke Dynamics, and Biomechanical Validation Framework**

> **Research Scope.** Every equation and algorithm documented below operates strictly on pure mathematical coordinate streams `(x, y, t)` and keystroke timing schedules `(down_t, up_t)` using Python and NumPy. The package performs zero operating-system input actuation, zero screen capture, and zero third-party application integration.

---

## Table of Contents

1. [Kinematic Theory of Rapid Human Movements (Plamondon Sigma-Lognormal)](#1-kinematic-theory-of-rapid-human-movements-plamondon-sigma-lognormal)
2. [Fitts's Law & ISO 9241-9 Throughput Regression](#2-fittss-law--iso-9241-9-throughput-regression)
3. [Two-Thirds Curvature Power Law & Meyer Corrective Submovements](#3-two-thirds-curvature-power-law--meyer-corrective-submovements)
4. [Signal-Dependent Motor Noise & Narrowband 8-12 Hz Physiological Tremor](#4-signal-dependent-motor-noise--narrowband-8-12-hz-physiological-tremor)
5. [22-Trait Population Hyperpriors & Cohort Non-Linkability](#5-22-trait-population-hyperpriors--cohort-non-linkability)
6. [QWERTY Biomechanical Typing Dynamics & 1/f Timing Processes](#6-qwerty-biomechanical-typing-dynamics--1f-timing-processes)
7. [HID Polling Quantization, Browser Coalescing & Trajectory Grading](#7-hid-polling-quantization-browser-coalescing--trajectory-grading)
8. [Adversarial Classifier Panel Evaluation Protocol](#8-adversarial-classifier-panel-evaluation-protocol)

---

## 1. Kinematic Theory of Rapid Human Movements (Plamondon Sigma-Lognormal)

### 1.1 Impulse Response Equation

Following the Kinematic Theory of Rapid Human Movements (Plamondon, 1995), an elementary neuromuscular command propagates through a large cascade of coupled linear sensorimotor subsystems (cortical planning, descending spinal pathways, motor-unit recruitment, and musculoskeletal inertia). By the multiplicative Central Limit Theorem, the resulting tangential velocity impulse converges to a right-skewed **lognormal profile**:

$$v_i(t) = D_i \, \Lambda(t; t_{0,i}, \mu_i, \sigma_i) = \frac{D_i}{\sigma_i \sqrt{2\pi}\,(t - t_{0,i})} \exp\!\left(-\frac{\left(\ln(t - t_{0,i}) - \mu_i\right)^2}{2\sigma_i^2}\right), \qquad t > t_{0,i}$$

and $v_i(t) = 0$ for $t \le t_{0,i}$, where:

- $D_i > 0$ is the stroke amplitude (arc length),
- $t_{0,i}$ is the central command initiation time,
- $\mu_i$ is the log-time delay parameter (in $\ln\text{s}$),
- $\sigma_i > 0$ is the log-response spread governing ballistic asymmetry.

### 1.2 Analytical Parameter Solving from Peak-Time Fraction $\tau$

The velocity impulse $v_i(t)$ achieves its mode (peak tangential speed) at elapsed time $t_{\text{peak}} - t_0 = \exp(\mu - \sigma^2)$. Given a desired stroke duration $T$, target peak-time fraction $\tau \in (0, 1)$, and cumulative lognormal probability mass $m \in (0, 1)$ captured inside $[0, T]$ (default $m = 0.97$), `sigma_lognormal._solve_lognormal_shape` solves the exact closed-form system:

$$\frac{e^{\mu - \sigma^2}}{T} = \tau, \qquad \Phi\!\left(\frac{\ln T - \mu}{\sigma}\right) = m$$

Let $z = \Phi^{-1}(m)$ and $\mu_{\text{off}} = \mu - \ln T = -z\sigma$. Substituting into $\mu_{\text{off}} - \sigma^2 = \ln \tau$ yields the quadratic $\sigma^2 + z\sigma + \ln \tau = 0$, whose unique positive root is:

$$\sigma = \frac{-z + \sqrt{z^2 - 4\ln\tau}}{2}, \qquad \mu = \ln T - z\sigma$$

Subject priors `movement_time_tau` in $[0.15, 0.45]$ are affinely mapped onto the physiological primary-stroke peak band $[0.30, 0.44]$ with per-trial Gaussian jitter ($\sigma_\tau = 0.035$, clipped to $[0.30, 0.45]$). Consequently, rapid ballistic acceleration precedes a longer visually guided deceleration phase, placing the measured 25 ms sliding-window peak fraction $t_{\text{peak}}$ inside the empirical human band $[0.28, 0.50]$.

### 1.3 Multi-Stroke Composition, Ergonomic Arc & Amplitude-Scaled Speed Ceiling

A complete aimed reach composes $K + 1$ time-shifted submovements along curved waypoint segments with inter-submovement lognormal visual-confirmation dwells ($\mu_{\text{dwell}} = 55\,\text{ms}$, $\sigma_{\text{dwell}} = 25\,\text{ms}$):

$$\mathbf{v}(t) = \sum_{i=1}^{K+1} v_i(t)\,\hat{\mathbf{u}}_i(s_i(t))$$

Key physical refinements implemented in `sigma_lognormal.py`:

1. **Ergonomic Forearm-Pivot Curvature:** Each stroke path incorporates a signed lateral sinusoidal bow capped at $2.4\%$ of segment length plus a low-frequency 4-harmonic perpendicular meander vanishing identically at both endpoints ($\sin(c\pi u)$, $u \in [0, 1]$). For up-and-left reaches ($\Delta x < -20\,\text{px}, \Delta y < -20\,\text{px}$), the perpendicular normal accounts for natural wrist/forearm sag.
2. **Amplitude-Scaled Peak Velocity Ceiling:** Following the empirical speed-amplitude scaling law (Gordon & Ghez, 1987; Plamondon $\Delta\Lambda$ scaling), the soft velocity ceiling scales sublinearly with reach amplitude $A$:
   $$v_{\text{cap}}(A) = v_{\text{ref}} \cdot \operatorname{clip}\!\left(\left(\frac{\max(A, 1)}{A_{\text{ref}}}\right)^{\gamma},\; 1.0,\; 2.6\right), \qquad A_{\text{ref}} = 600\,\text{px},\; \gamma = 0.6$$
3. **Idle Micro-Drift (Ornstein-Uhlenbeck):** Reaches shorter than `idle_threshold` ($3.0\,\text{px}$) transition to mean-reverting Ornstein-Uhlenbeck equilibrium drift:
   $$\mathbf{x}_{k+1} = \mathbf{x}_k + \theta(\boldsymbol{\mu} - \mathbf{x}_k)\Delta t + \sigma_{\text{OU}}\sqrt{\Delta t}\,\boldsymbol{\varepsilon}_k, \qquad \theta = 6.0\,\text{s}^{-1},\; \sigma_{\text{OU}} = 1.8\,\text{px}/\sqrt{\text{s}}$$
4. **Device Modalities (`InputDevice`):** Beyond desktop `MOUSE` reaches, `TRACKPAD` reaches exceeding $400\,\text{px}$ split into two clutch-separated strokes bridged by an exponential inertial coasting flick $v(t) = v_0 e^{-t/\tau_{\text{coast}}}$ and a $60\text{–}110\,\text{ms}$ finger-lift pause, while `TOUCH` models rapid ballistic contact with optional Gaussian pad-deformation variance.

---

## 2. Fitts's Law & ISO 9241-9 Throughput Regression

### 2.1 Shannon Index of Difficulty Formulation

Following Fitts (1954) and the Shannon formulation standardized in HCI by MacKenzie (1992) and ISO 9241-9, the task Index of Difficulty ($ID$, in bits) and predicted Movement Time ($MT$, in seconds) for target distance $D$ and effective target width $W$ are:

$$ID = \log_2\!\left(\frac{D}{W} + 1\right), \qquad MT = a + b \cdot ID$$

In `sigma_lognormal.py`, movement timing combines two physiological constraints:

1. **Per-Stroke Fitts Law with Trial Variability:** Each stroke draws a mean-1 lognormal trial factor ($\sigma_{\ln} = 0.20$):
   $$MT_{\text{stroke}} = (a_{\text{stroke}} + b_{\text{stroke}} \cdot ID)\,\exp\!\left(\sigma_{\ln} Z - \tfrac{1}{2}\sigma_{\ln}^2\right), \qquad Z \sim \mathcal{N}(0, 1)$$
   lower-bounded by the amplitude-scaled peak-speed ceiling $MT_{\text{stroke}} \ge \frac{c_{\text{peak}}(\tau, m) \cdot A}{v_{\text{cap}}(A)}$.
2. **Whole-Reach Fitts Floor:** To preserve realistic multi-stroke total movement times calibrated to desktop mouse corpora (Card, English & Burr, 1978; MacKenzie, 1992), a deterministic subject-specific floor $(a_p, b_p) \in [0.10, 0.19]\,\text{s} \times [0.075, 0.115]\,\text{s/bit}$ stretches anomalously fast trials via `reach_floor_seconds` ($\sigma_{\text{reach}} = 0.16$).

### 2.2 Factorial ISO 9241-9 Benchmark & OLS Throughput Regression

In `benchmark.py`, models (`linear_robot`, `windmouse`, `sigma_lognormal_v4`) are evaluated on strictly paired reaches drawn from a $3 \times 3$ factorial $(D \times W)$ grid:

$$D \in \{180,\, 480,\, 900\}\,\text{px} \;\times\; W \in \{12,\, 36,\, 120\}\,\text{px}$$

yielding $ID \in [1.32,\, 6.25]\,\text{bits}$ across random reach angles and pooled across subjects and USB polling rates (`125 / 500 / 1,000 Hz`). Let $\bar{MT}_c$ denote the mean movement time for condition $c \in \{1, \dots, 9\}$ with index of difficulty $ID_c$. Ordinary Least Squares (OLS) fits $\widehat{MT}(ID) = \hat{a} + \hat{b}\,ID$, reporting:

$$R^2 = \max\!\left(0,\; 1 - \frac{\sum_c (\bar{MT}_c - \widehat{MT}_c)^2}{\sum_c (\bar{MT}_c - \overline{MT})^2}\right), \qquad TP = \frac{1}{\hat{b}} \;\text{(bits/s)}$$

Constant-speed linear interpolation ignores target width $W$ ($MT \propto D$ rather than $\log_2(D/W + 1)$), collapsing $R^2 \approx 0.31$; WindMouse collapses similarly ($R^2 \approx 0.30$); `sigma_lognormal_v4` maintains strong linearity ($R^2 \approx 0.88$).

---

## 3. Two-Thirds Curvature Power Law & Meyer Corrective Submovements

### 3.1 Two-Thirds Curvature Power Law

Human planar drawing and pointing trajectories couple tangential speed $v(t)$ inversely to local geometric curvature $\kappa(t) = 1 / R(t)$ (Lacquaniti, Terzuolo & Viviani, 1983; Viviani & Flash, 1995):

$$\omega(t) = K \cdot \kappa(t)^{2/3} \iff v(t) = K \cdot \kappa(t)^{-1/3} = K \cdot R(t)^{1/3}$$

For any three consecutive trajectory samples $(\mathbf{p}_{i-1}, \mathbf{p}_i, \mathbf{p}_{i+1})$ with side lengths $a, b, c$ and triangle area $\Delta = \tfrac{1}{2}|(\mathbf{p}_i - \mathbf{p}_{i-1}) \times (\mathbf{p}_{i+1} - \mathbf{p}_{i-1})|$, the discrete circumradius is:

$$R_i = \operatorname{clip}\!\left(\frac{a b c}{4\Delta},\; R_{\min},\; R_{\max}\right), \qquad R_{\min} = 1.0\,\text{px},\; R_{\max} = 10^6\,\text{px}$$

In `sigma_lognormal._powerlaw_retiming`, curvature braking is enforced without altering total stroke duration by multiplying inter-sample intervals $\Delta t_i$ by a mean-1, slowdown-only factor:

$$f_i = \max\!\left(0.40,\; \min\!\left(1.0,\; \left(\frac{R_{\text{ref}}}{R_i}\right)^{1/3}\right)\right), \qquad \Delta t'_i = \Delta t_i \cdot \frac{f_i}{\bar{f}}$$

where $R_{\text{ref}}$ is the median radius across curved interior samples ($R_i < 0.5\,R_{\max}$).

Two complementary diagnostics verify compliance:

1. **Partial-Regression Exponent (`power_law_beta`):** Regresses $\ln v$ on $\ln \kappa$ while partialling out a quartic normalized-time basis $[1, u, u^2, u^3, u^4]$ to separate curvature coupling from the overarching ballistic bell (expected $\beta \approx -1/3$, acceptance band $[-0.90, -0.05]$).
2. **Log-Speed / Log-Curvature Correlation (`power_law_r` in `grader.py`):** Resamples to $100\,\text{Hz}$, smooths coordinates, and computes the Pearson correlation $r(\ln v, \ln \kappa)$ across curved interior points (negative for human reaches; $0$ for straight scripts).

### 3.2 Meyer Optimized Initial Impulse & Corrective Submovements

In the Optimized Initial Impulse Model (Meyer et al., 1988), an initial high-velocity ballistic impulse intentionally undershoots the target center to trade primary motor noise against secondary homing cost, followed by visually guided corrective submovements. In `generate_path`:

- The expected corrective count scales linearly with Fitts difficulty:
  $$k \sim \operatorname{Poisson}(\lambda_p \cdot ID), \qquad \lambda_p \in [0.15, 0.30]$$
  with a subject-dependent floor probability $p_{\text{floor}} \in [0.85, 0.95]$ enforcing $k \ge 1$ whenever $ID \ge 3.0\,\text{bits}$.
- With probability $p_{\text{over}} \in [0, 0.30]$, the primary impulse overshoots by $3\text{–}10\%$ before correcting backward; otherwise, it undershoots to $u \sim \mathcal{U}(0.85, 0.95)$ of chord amplitude $A$, and each subsequent submovement closes $50\text{–}90\%$ of the remaining gap until landing on target.
- Corrective submovement durations are compressed by factor $0.8$ relative to the primary Fitts baseline and separated by a lognormal visual-feedback dwell (`dwell_ms = 55`, `dwell_ms_sd = 25`) with a subtle $\le 2\,\text{px}$ anticipatory glide.
- Presence of corrective homing is verified independently via `has_corrective_submovement`, which detects a post-peak velocity trough dropping below $17\%$ of $v_{\max}$ followed by a re-acceleration exceeding $1.7\times$ the trough speed.

---

## 4. Signal-Dependent Motor Noise & Narrowband 8-12 Hz Physiological Tremor

### 4.1 Harris-Wolpert Signal-Dependent Motor Noise

Motor neuron firing exhibits Weber-like proportionality between force magnitude and variance (Harris & Wolpert, 1998). In `sigma_lognormal.py`, positional noise variance scales with instantaneous step displacement $\|\Delta \mathbf{p}_i\|$ and is modulated by the run's shared $1/f$ arousal latent multiplier $m_i = \exp(g_L s_i) / \overline{\exp(g_L s)}$ ($g_L = 0.35$):

$$\boldsymbol{\eta}_i = \left(g_{\text{noise}} \, \|\Delta \mathbf{p}_i\| \, m_i\right) \boldsymbol{\zeta}_i, \qquad \boldsymbol{\zeta}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2),\; g_{\text{noise}} = 0.06$$

Because $\sigma_{\text{SD}} \propto \|\Delta \mathbf{p}_i\|$, positional scatter peaks during peak ballistic drive and collapses naturally during terminal homing.

### 4.2 Subject-Keyed 8-12 Hz Physiological Tremor Synthesis

Healthy human limb and hand motion carries a narrowband $8\text{–}12\,\text{Hz}$ physiological tremor arising from mechanical-reflex and central olivocerebellar oscillations. In `sigma_lognormal._tremor`, each subject synthesizes $K = 5$ unit-energy sinusoidal components whose frequencies $f_k \in [8, 12]\,\text{Hz}$, phases $\phi_k \in [0, 2\pi)$, relative weights $w_k$ ($\sum w_k^2 = 1$), and planar axes $\theta_k \in [0, 2\pi)$ are deterministically seeded from `persona_seed`:

$$\mathbf{o}(t) = A_{\text{trem}} \sum_{k=1}^{5} w_k \sin(2\pi f_k t + \phi_k) \begin{bmatrix} \cos\theta_k \\ \sin\theta_k \end{bmatrix}$$

To prevent stationary-sine detectability, $\mathbf{o}(t)$ is modulated by a speed-coupled, slowly wandering non-stationary envelope:

$$E(t) = \left(0.22 + 1.55 \, \frac{v(t)}{v_{\max}}\right) \cdot w_{\text{knot}}(t), \qquad w_{\text{knot}} \in [0.55, 1.45]$$

producing tremor energy that rises during active muscle contraction (`tremor_speed_coupling > 0`) and exhibits realistic envelope non-stationarity (`tremor_envelope_nonstationarity >= 0.95`).

### 4.3 Zero-Phase High-Pass DFT Spectral Band Ratio (`8-12 Hz / 20-50 Hz`)

Detecting physiological tremor against mechanical random-walk jitter requires separating narrowband $8\text{–}12\,\text{Hz}$ power from both the low-frequency ballistic bell ($< 5\,\text{Hz}$) and high-frequency broadband jitter ($20\text{–}50\,\text{Hz}$). `benchmark.tremor_spectral_ratio` executes four steps:

1. **Deduplication & Uniform Resampling:** Deduplicate non-increasing timestamps and linearly interpolate $(x(t), y(t))$ onto a uniform $f_s = 200\,\text{Hz}$ grid ($N \ge 64$, Nyquist $100\,\text{Hz}$).
2. **Velocity Whitening:** Differentiate to velocity $\mathbf{v}[n] = \nabla \mathbf{p}[n] \cdot f_s$. Differentiation multiplies PSD by $(2\pi f)^2$, whitening $1/f^2$ positional random walks (such as WindMouse) into a flat high-frequency floor while preserving narrowband $8\text{–}12\,\text{Hz}$ resonances.
3. **Zero-Phase High-Pass Filtering:** Subtract a centered edge-padded moving average of width $W = \operatorname{round}(f_s / 5\,\text{Hz}) = 40$ samples ($200\,\text{ms}$) from both $v_x$ and $v_y$, yielding zero-phase high-pass residuals $\mathbf{r}[n] = \mathbf{v}[n] - \overline{\mathbf{v}}_W[n]$.
4. **DFT Band-Mean PSD Ratio:** Compute the one-sided real DFT power spectrum $S[k] = |\mathcal{F}\{r_x\}[k]|^2 + |\mathcal{F}\{r_y\}[k]|^2$ and take the ratio of mean power spectral density across $B_{\text{trem}} = [8, 12]\,\text{Hz}$ versus the reference floor $B_{\text{noise}} = [20, 50]\,\text{Hz}$:

$$\rho_{\text{tremor}} = \frac{\frac{1}{|B_{\text{trem}}|} \sum_{f_k \in [8, 12]} S[k]}{\frac{1}{|B_{\text{noise}}|} \sum_{f_k \in [20, 50]} S[k]}$$

Across the 60-reach benchmark, `linear_robot` yields $0.00\times$, `windmouse` yields $3.18\times$ (broadband walk noise), and `sigma_lognormal_v4` yields $12.49\times$ narrowband elevation.

---

## 5. 22-Trait Population Hyperpriors & Cohort Non-Linkability

### 5.1 Two-Level Subject Hierarchy

Pinning a single parameter set across simulated subjects creates an immediately linkable behavioral fingerprint. `persona.py` separates identity from trial realizations via two deterministic levels anchored to SHA-256 (cross-process invariant, avoiding Python's salted `hash()`):

1. **Stable Subject Vector $\boldsymbol{\theta}_p = \operatorname{persona\_params}(\text{id})$:** Sampled uniformly from a 22-dimensional empirical HCI population prior $\mathcal{P} = \prod_{j=1}^{22} [l_j, u_j]$.
2. **Per-Action Realization Seed $s = \operatorname{action\_seed}(p, r, a)$:** Derived via SHA-256 of `(persona_id, run_id, action)` so repeated trials by the same subject share the same statistical distribution $\boldsymbol{\theta}_p$ while generating fresh colored-noise and trajectory realizations.

### 5.2 Complete 22-Trait Population Prior (`DEFAULT_POPULATION`)

| Group | Trait | Prior Range $[l_j, u_j]$ | Units | Literature Anchor |
| :--- | :--- | :---: | :---: | :--- |
| **Mouse Kinematics** | `fitts_a` | $[0.035, 0.085]$ | s | Card et al. (1978); MacKenzie (1992) |
| | `fitts_b` | $[0.026, 0.046]$ | s/bit | Fitts (1954); MacKenzie (1992) |
| | `peak_velocity_mean` | $[2200.0, 4200.0]$ | px/s | Desktop ballistic pointing corpora |
| | `movement_time_tau` | $[0.15, 0.45]$ | fraction | Plamondon (1995) (mapped to $[0.30, 0.44]$) |
| | `submovement_rate` | $[0.15, 0.30]$ | $\text{bit}^{-1}$ | Meyer et al. (1988) |
| | `undershoot_ratio` | $[0.85, 0.95]$ | fraction | Meyer et al. (1988) |
| | `overshoot_rate` | $[0.00, 0.30]$ | prob. | Terminal corrective overshoot rate |
| | `arc_bias` | $[-1.0, 1.0]$ | signed | Handedness & forearm pivot bias |
| | `tremor_amp` | $[0.3, 1.5]$ | px | Physiological tremor amplitude |
| | `tremor_freq` | $[8.0, 12.0]$ | Hz | Physiological tremor center band |
| **Motor Environment** | `dpi` | $[400.0, 3200.0]$ | counts/in | Consumer optical mouse sensor range |
| | `pointer_speed` | $[0.4, 1.6]$ | gain | OS linear pointer speed multiplier |
| **Keystroke Dynamics** | `dwell_mean` | $[72.0, 118.0]$ | ms | Dhakal et al. (2018) ($\approx 77\text{–}95\,\text{ms}$) |
| | `dwell_sd` | $[12.0, 32.0]$ | ms | Dhakal et al. (2018) ($\approx 22\,\text{ms}$) |
| | `iki_base` | $[104.0, 480.0]$ | ms | $\approx 12000 / \text{WPM}$ ($25\text{–}115$ WPM) |
| | `error_rate` | $[0.01, 0.07]$ | prob. | Base pre-skill error propensity |
| **1/f Timing Structure** | `alpha_target` | $[0.75, 1.00]$ | DFA $\alpha$ | Gilden (2001) pink-noise scaling |
| **Scroll Kinematics** | `scroll_fling_fraction` | $[0.5, 0.9]$ | viewport | Inertial scroll fling amplitude |
| | `scroll_peak_velocity` | $[900.0, 2600.0]$ | px/s | Scroll wheel/trackpad peak velocity |
| | `scroll_decay_tau` | $[205.0, 445.0]$ | ms | Exponential inertia decay constant |
| **Behavioral & Skill** | `watch_fraction_bias` | $[0.0, 1.0]$ | bias | Dwell-fraction Beta-mixture bias |
| | `skill` | $[0.0, 1.0]$ | index | Modulates speed, rollover & error rate |

### 5.3 Normalized Trait Distance & Cohort Non-Linkability

Pairwise behavioral separation between subjects $\boldsymbol{\theta}_a$ and $\boldsymbol{\theta}_b$ is quantified by the min-max normalized root-mean-square Euclidean distance in $[0, 1]$ (`persona.trait_distance`):

$$d(\boldsymbol{\theta}_a, \boldsymbol{\theta}_b) = \sqrt{\frac{1}{22} \sum_{j=1}^{22} \left(\frac{\theta_{a,j} - l_j}{u_j - l_j} - \frac{\theta_{b,j} - l_j}{u_j - l_j}\right)^2}$$

For multi-subject cohorts, `fleet_personas(ids, min_distance=d_min)` deterministically iterates attempt indices until every pair satisfies $d(\boldsymbol{\theta}_a, \boldsymbol{\theta}_b) \ge d_{\min}$, guaranteeing non-clustering dispersion.

In `version_spec.py`, each frozen engine revision (`v1`–`v6`) is pinned to a canonical JSON SHA-256 digest (`FROZEN_DIGESTS`) and audited by `lint()`: revisions `v1`–`v4` span full-width population priors, whereas historical `v5` and `v6` preserve zero-width fixed-vector priors explicitly tagged `linkable=True` as negative controls demonstrating structural cohort collapse ($d_{\min} = 0$).

---

## 6. QWERTY Biomechanical Typing Dynamics & 1/f Timing Processes

### 6.1 Shared 1/f Arousal Latent, Voss-McCartney & Timmer-Koenig Synthesis

Human timing series—inter-keystroke intervals, key hold durations, polling jitter, and inter-action think-times—exhibit long-range serial correlation with power spectral density $S(f) \propto 1/f^\beta$ ($\beta \in [0.6, 1.0]$) and Detrended Fluctuation Analysis (DFA) scaling exponent $\alpha \approx (\beta + 1)/2 \in [0.75, 1.0]$ (Gilden, 2001). Naive i.i.d. white draws ($\beta = 0, \alpha = 0.5$) fail serial-correlation tests immediately.

`noise.py` and `latent.py` provide two complementary deterministic $1/f$ generators:

1. **Voss-McCartney Streaming Pink Noise (`voss_mccartney`):** Maintains $O = 16$ independent octave rows where row $k = \operatorname{ctz}(i)$ (trailing zero count of sample index $i$) refreshes every $2^k$ steps in $O(1)$ time per sample, summing to a $1/f$ spectrum.
2. **Timmer-Koenig Spectral Synthesis (`timmer_koenig`):** Synthesizes exact $1/f^\beta$ Gaussian realizations by drawing independent Gaussian real/imaginary Fourier amplitudes scaled by $f^{-\beta/2}$ with Hermitian symmetry and inverse real FFT (Timmer & Koenig, 1995). Each subject's `alpha_target` $\in [0.75, 1.0]$ bijects onto $\beta \in [0.85, 0.95]$ (`alpha_to_beta`), producing a length-$8192$ master latent $s(t)$ shared across modalities so concurrent streams exhibit realistic wall-clock co-drift.

### 6.2 Lognormal Dwell & Biomechanical IKI Modulation

In `keystroke.py`, each physical keystroke produces a US-QWERTY Set-1 hardware scancode event `(down_t, up_t)`:

- **Key Hold Dwell:** Drawn from a right-skewed lognormal distribution matching $(\mu_{\text{dwell}}, \sigma_{\text{dwell}})$ anchored to Dhakal et al. (2018), driven by a normalized blend of the shared run latent ($w_{\text{shared}} = 0.38$) and an independent pink series ($w_{\text{indep}} = 0.80$), clipped to $[40, 200]\,\text{ms}$.
- **Inter-Keystroke Interval (IKI):** For character pair $(c_{i-1}, c_i)$:
  $$\text{IKI}_i = \max\!\left(20\,\text{ms},\; \text{iki}_{\text{base}} \cdot (1 - 0.45\,\text{skill}) \cdot \left(M_{\text{bigram}} \cdot M_{\text{boundary}} \cdot M_{\text{word}}\right)^{0.34} \cdot F(i) \cdot m_{\text{pink},i}\right)$$
  where:
  - $M_{\text{bigram}} \in \{2.0\;\text{(same finger)},\; 0.72\;\text{(common English digraph)},\; 0.85\;\text{(hand alternation)},\; 1.0\;\text{(roll)}\}$,
  - $M_{\text{boundary}} \in \{1.6\;\text{(word space)},\; 2.6\;\text{(sentence punctuation)},\; 1.0\}$,
  - $M_{\text{word}} \in [0.62, 1.35]$ captures high-frequency short words versus long or non-alphabetic tokens,
  - $F(i) = 1 + r_{\text{fat}}\tau_f(1 - e^{-i/\tau_f})$ ($\tau_f = 260$ keystrokes) models bounded progressive typing fatigue, and
  - $m_{\text{pink},i} = \exp(0.62\,s_i) / \overline{\exp(0.62\,s)}$ injects $1/f$ long-range cadence modulation.

### 6.3 N-Key Rollover & QWERTY Adjacency Error Model

- **N-Key Rollover (Negative Flight Time):** When $\text{IKI}_i < 110\,\text{ms}$, skilled typists depress key $i$ before releasing key $i-1$ with probability $p_{\text{roll}} = 0.25 + 0.45\,\text{skill}$. Overlap duration follows $\text{overlap} = 12\,\text{ms} \cdot \exp(0.3\,Z)$ subject to the $200\,\text{ms}$ maximum dwell cap, producing authentic negative up-to-down flight intervals.
- **QWERTY Adjacency Error & Correction Bursts:** Errors fire at rate $p_{\text{err}} = \text{error\_rate} \cdot (1 - \text{skill})$ across three fully corrected classes so `committed_text(plan)` always equals the input string exactly:
  1. *Same-row physical neighbor substitution* ($60\%$): selects an adjacent key on the US-QWERTY row grid, followed by a $300\,\text{ms}$ error-detection pause, Backspace (`0x0E`), and recovery keystroke ($160\,\text{ms}$ burst cadence).
  2. *Adjacent transposition swap* ($20\%$): types $(c_{i+1}, c_i)$, detects the swap, emits two Backspaces, and retypes $(c_i, c_{i+1})$.
  3. *Delayed-detection burst* ($20\%$): types a wrong adjacent key, continues $k \in \{1, 2\}$ valid characters before noticing, issues $k + 1$ Backspaces, and retypes the span.
- **Macro Cognitive Think-Time (`thinktime.py`):** Between discrete actions, heavy-tailed lognormal pauses incorporate the Model Human Processor perceive-decide-act cycle ($\approx 240\,\text{ms}$), Hick-Hyman choice latency $b \cdot \log_2(n + 1)$, and Bernoulli-gated additive attention lapses modulated by the shared $1/f$ latent.

---

## 7. HID Polling Quantization, Browser Coalescing & Trajectory Grading

### 7.1 Physical USB HID & OS Ballistics Pipeline (`motor_env.py`)

Continuous kinematic paths `(x, y, t)` pass through a five-stage forward hardware/compositor model before reaching user-space event listeners:

1. **Non-Uniform USB Polling Clock:** Samples at device polling rates $f_{\text{poll}} \in \{125,\, 500,\, 1000\}\,\text{Hz}$ with white USB oscillator jitter ($\sigma_{\text{USB}} = 0.06$, clipped to $[0.55, 1.45]$) multiplied by the shared $1/f$ latent ($g = 0.55$). Timestamps never align to an artificial round-millisecond sleep grid (`is_on_round_ms_grid == False`).
2. **Sensor DPI Discretization:** Converts screen pixel displacements into discrete optical sensor counts ("mickeys") scaled by $\text{DPI} / 96$.
3. **Enhanced-Pointer-Precision (EPP) Ballistics:** Applies the piecewise-linear `SmoothMouseXCurve` / `SmoothMouseYCurve` gain function $G(v_{\text{counts}})$ normalized to $1.0$ on the lowest velocity segment $(0, 0.43001]\,\text{mickeys/ms}$ and monotonically accelerating through high-speed ballistic flicks.
4. **Integer Pixel Quantization with Sub-Pixel Accumulator:** Rounds sensor-derived displacements to integer screen pixels while carrying the fractional residual forward across samples to prevent drift loss.
5. **60-125 Hz Browser Display Coalescing (`coalesce_stream`):** Models the separation between raw high-rate hardware events (`getCoalescedEvents()`, `observe=False`) and compositor frame-coalesced `pointermove` streams (`observe=True`, jittered cadence drawn in $[58, 125]\,\text{Hz}$ with $\sigma_{\text{frame}} = 0.10$ and $\pm 0.5\,\text{px}$ observation quantization).

### 7.2 Single-Trace Biomechanical Grader (`grader.py` / `human-kinematics grade`)

To audit arbitrary external JSON or CSV pointer traces, `grade_trajectory` evaluates six weighted physiological checks using the same 25 ms sliding-window velocity and spectral estimators as the core benchmark:

| Check | Weight | Primary Metric | Human Target Band | Synthetic Failure Mode |
| :--- | :---: | :--- | :---: | :--- |
| `asymmetric_bell` | `0.24` | $t_{\text{peak}}$ (25 ms vel) | $[0.28, 0.50]$ | Constant velocity ($0.00$) or symmetric spline |
| `non_linear_path` | `0.18` | `path_ratio` | $[1.012, 1.180]$ | Straight line ($< 1.003$) or erratic walk |
| `velocity_variance` | `0.16` | `velocity_cv` | $[0.45, 1.35]$ | Flat speed ($< 0.05$) or speed-clipped walk |
| `curvature_band` | `0.14` | `lateral_bow_pct` & $r_{\text{PL}}$ | $[2.0\%, 14.0\%],\; r \le 0.15$ | Zero ergonomic arc or power-law inversion |
| `physiological_tremor` | `0.14` | $\rho_{\text{tremor}}$ (`8-12 / 20-50 Hz`) | $\ge 4.5\times$ | Zero tremor ($0.0\times$) or broadband jitter |
| `hid_polling_density` | `0.14` | `effective_hz` & grid test | $55\text{–}2000\,\text{Hz}$, off-grid | Sparse waypoints or round-ms sleep timer |

The weighted composite score in $[0, 100]$ maps to three operational verdicts: **Human-Like** ($\ge 80$), **Borderline** ($[50, 80)$), and **Synthetic Flag** ($< 50$).

---

## 8. Adversarial Classifier Panel Evaluation Protocol

### 8.1 Two-Arm Discriminator Design (`classifier_panel.py`)

Validating kinematic realism solely with univariate summary means is insufficient because multivariate interactions (e.g., speed skewness paired with turning-angle entropy) can still betray synthetic streams. `run_classifier_panel` executes a two-arm adversarial evaluation independently per modality (`"mouse"` and `"keystroke"`):

1. **Bot-vs-Human Sanity Arm (Power Check):** Trains discriminators to separate diverse naive baselines (**BOT**: linear, straight+jitter, symmetric min-jerk, sinusoid-bell, WindMouse; constant/white/round-ms typing) from the reference human population (**HUMAN**). A valid test requires $\text{AUC}_{\text{bot}} \ge 0.80$, proving that the feature space and classifiers possess genuine discriminative power.
2. **Engine-vs-Human Indistinguishability Arm:** Trains identical freshly cloned discriminators on **ENGINE** (`sigma_lognormal_v4` + HID stream or `1/f` keystroke plan) versus **HUMAN**. Two-sided label-flip-invariant separability is defined as:
   $$\text{sep} = \max(\text{AUC},\; 1 - \text{AUC})$$
   with strict indistinguishability target $\text{sep} \le 0.55$ (and loose diagnostic threshold $\le 0.60$).

### 8.2 Feature Families, Cross-Validation & Pure-NumPy Discriminators

- **Mouse Features (`MOUSE_FEATURE_NAMES`, 38 dimensions):** BeCAPTCHA-Mouse-style global descriptors (Acien et al., 2020) extracted after uniform $100\,\text{Hz}$ resampling: duration, path length, straightness, speed moments/skew/CV, acceleration moments, jerk moments & log dimensionless jerk, discrete curvature moments, turning-angle mean/SD and 8-bin directional histogram, pause fraction, submovement count, peak velocity fraction, velocity spectral slope $\beta$, DFA $\alpha$, lag-1 ACF, $8\text{–}12\,\text{Hz}$ tremor concentration/log-bandpower/envelope non-stationarity, Two-Thirds Power Law $\beta$, and corrective submovement flag.
- **Keystroke Features (`KEYSTROKE_FEATURE_NAMES`, 27 dimensions):** TypeNet-style summary statistics (Acien et al., 2021) of dwell, down-to-down IKI, and up-to-down flight distributions (mean, SD, median, min, max, range, CV, skewness, quartiles), dwell-to-IKI ratio, IKI lag-1 autocorrelation, negative-flight fraction, and key count.
- **Stratified $K$-Fold Out-of-Fold ROC-AUC & Bootstrap CIs:** Predictions are collected out-of-fold under 5-fold stratified cross-validation (`_stratified_kfold_indices`). Exact tie-averaged Mann-Whitney U rank-sum ROC-AUC (`roc_auc_numpy`) is paired with $B = 400$ percentile bootstrap replicates to report 95% confidence intervals $[\text{CI}_{2.5\%}, \text{CI}_{97.5\%}]$ alongside fold mean and fold SD.
- **Classifier Suites:** Runs out of the box with zero external ML dependencies via three standardized pure-NumPy discriminators—**L2 Logistic Regression** (`_NumpyLogistic`), **Diagonal Linear Discriminant Analysis** (`_NumpyDiagonalLDA`), and **RBF Kernel Ridge** (`_NumpyRBFKernelRidge`)—and automatically extends to **SVM-RBF**, **Random Forest**, **Gradient Boosting**, and **Logistic Regression** when optional `scikit-learn` is installed.

### 8.3 Feature Ablation, Observation-Rate Matching & Self-Validation Battery

To prevent spurious separation from telemetry mismatch rather than genuine kinematic flaws, the protocol supports:

- **Observation-Rate Coalescing (`observe_hz`):** Coalesces ENGINE, HUMAN, and BOT traces onto an identical reporting cadence and integer pixel grid before feature extraction so classifiers cannot exploit sampling-rate artifacts.
- **Real-Corpus & Feature-Group Ablation Hooks:** Supports direct evaluation against external human corpora (Balabit Mouse Dynamics session CSVs via `load_balabit_dir` and the CMU Killourhy-Maxion keystroke benchmark via `load_cmu`), amplitude-matched trajectory sampling (`human_amplitudes`), and controlled feature-subset ablations (geometry-only, velocity/jerk-only, spectral/tremor-only, timing-only) to pinpoint which biomechanical signal drives any residual AUC above $0.55$.
- **7-Check Timing & 6-Check Velocity Self-Battery (`validate.py`):** Complements classifier AUC with distribution-free nonlinear complexity checks—Sample Entropy $\text{SampEn}(m=2, r=0.2\sigma)$, Normalized Permutation Entropy $\text{PermEn}(m=4)$, Approximate Entropy $\text{ApEn}(m=2, r=0.2\sigma)$, shuffle-collapse verification ($\Delta\alpha_{\text{DFA}} \ge 0.08$ under random permutation), wall-clock detrended cross-stream co-drift ($r \in [0.05, 0.60]$), and round-millisecond histogram spike checks ($< 3.0\times$).

---

## References

See [`CITATION.bib`](CITATION.bib) for complete BibTeX entries covering the software release and all eight foundational peer-reviewed papers (Fitts, 1954; Lacquaniti et al., 1983; Meyer et al., 1988; MacKenzie, 1992; Plamondon, 1995; Viviani & Flash, 1995; Harris & Wolpert, 1998; Gilden, 2001).
