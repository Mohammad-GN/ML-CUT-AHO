# Milestone 3A — Mathematical Formulation, Baselines, and Track A Pilot Report

**Project:** `ML_CUT_AHO` (Machine Learning-Assisted Continuous Unitary Transformations for the Quartic Anharmonic Oscillator)  
**Stage:** Milestone 3A — Direct Optimization of CUT Generator Parameters (Track A Pilot Implemented & Verified; Track B Design Only)  
**Pilot System:** `DegreeTruncation(max_degree=4)` ($N = 6$ Hermitian operators, $P = 3$ anti-Hermitian generator operators, `HermitianSymmetry`, `torch.float64`)

> **Scope & Status:** Track A (unsupervised convergence optimization) is implemented and verified on CPU for $g = 0.5, \omega = 1.0$. Track B (ED-supervised spectral optimization) remains a design proposal only. No neural network has been implemented, and Milestone 1–2 source files and reference data remain unmodified.

---

## 1. Refined Mathematical Formulation

### 1.1 Gauge-Fixed Zero-Mean Softmax Parameterization (Eliminating Shift Redundancy)
In the constrained multiplicative generator
$$\eta_p(h) = \alpha_p\, h_{i_p}, \qquad \alpha_p(z) = P \frac{e^{z_p}}{\sum_{q=0}^{P-1} e^{z_q}}, \qquad \alpha_p > 0, \quad \frac{1}{P}\sum_{p=0}^{P-1} \alpha_p = 1,$$
the softmax map is strictly invariant under uniform shifts $z \mapsto z + c\mathbf{1}$ ($c \in \mathbb{R}$). Leaving all $P$ entries of $z$ free introduces a flat null direction $\mathbf{1}$ in the Hessian, degrading second-order optimizers such as L-BFGS.

To eliminate this redundancy cleanly while keeping the parameterization isotropic around exact MKU ($\alpha = \mathbf{1}$), we introduce $P - 1$ independent real parameters $u \in \mathbb{R}^{P-1}$ and map them to zero-mean logits $z = B u \in \mathbb{R}^P$ via the **orthonormal Helmert basis** $B \in \mathbb{R}^{P \times (P-1)}$ satisfying $B^\top \mathbf{1} = \mathbf{0}$ and $B^\top B = I_{P-1}$. For $P = 3$:
$$B = \begin{pmatrix} 1/\sqrt{2} & 1/\sqrt{6} \\ -1/\sqrt{2} & 1/\sqrt{6} \\ 0 & -2/\sqrt{6} \end{pmatrix}, \qquad z = B u = \begin{pmatrix} \frac{u_0}{\sqrt{2}} + \frac{u_1}{\sqrt{6}} \\ -\frac{u_0}{\sqrt{2}} + \frac{u_1}{\sqrt{6}} \\ -\frac{2 u_1}{\sqrt{6}} \end{pmatrix}, \qquad \sum_{p=0}^{2} z_p = 0.$$
- At $u = (0, 0)$, $z = (0, 0, 0)$ and $\alpha = (1, 1, 1)$ recovers **exact MKU**.
- Because $\frac{1}{P}\sum_p \alpha_p = 1$ and $\alpha_p > 0$, trivial global clock rescaling ($\alpha = c\mathbf{1}$ with $c \neq 1$) and sign-flip blow-ups are impossible by construction.
- The exact Jacobian with respect to $u$ is:
  $$\frac{\partial \alpha_p}{\partial z_q} = \alpha_p \left(\delta_{pq} - \frac{\alpha_q}{P}\right), \qquad \frac{\partial \alpha}{\partial u} = \frac{\partial \alpha}{\partial z}\, B \in \mathbb{R}^{P \times (P-1)}.$$

### 1.2 Exact Physical Scaling Symmetry Derived from the Code
In `anharmonic_cut/model/oscillator.py` (`QuarticOscillatorModel`) and `mlcut_aho/torch_cut.py` (`TorchCUTSystem.initial_coefficients`), the bare Hamiltonian is:
$$H(0) = \omega\, H_{0,\mathrm{unit}} + \frac{g}{\omega^2}\, V_{\mathrm{unit}} = \omega \left(H_{0,\mathrm{unit}} + \frac{g}{\omega^3}\, V_{\mathrm{unit}}\right) \implies h_k(0;\, g, \omega) = \omega\, h_k\bigl(0;\, \tilde{g}, 1\bigr), \quad \tilde{g} \coloneqq \frac{g}{\omega^3}.$$
For any bilinear multiplicative flow $\frac{dh_k}{d\ell} = \sum_{p,c} \widetilde{D}_{kpc}\, \alpha_p\, h_{i_p}\, h_c$, substitute $h(\ell;\, g, \omega) = \omega\,\tilde{h}(\tilde{\ell})$ with rescaled flow parameter $\tilde{\ell} = \omega\,\ell$:
$$\frac{dh_k}{d\ell} = \omega^2 \frac{d\tilde{h}_k}{d\tilde{\ell}}, \qquad \sum_{p,c} \widetilde{D}_{kpc}\, \alpha_p\, (\omega \tilde{h}_{i_p})(\omega \tilde{h}_c) = \omega^2 \sum_{p,c} \widetilde{D}_{kpc}\, \alpha_p\, \tilde{h}_{i_p}\, \tilde{h}_c.$$
The factor $\omega^2$ cancels identically! Hence, for fixed $\tilde{g} = g / \omega^3$ and any $\alpha$:
$$h\bigl(\ell;\, \omega^3 \tilde{g}, \omega\bigr) = \omega\, h\bigl(\omega\ell;\, \tilde{g}, 1\bigr), \qquad \mathrm{ROD}_w\bigl(\ell;\, \omega^3 \tilde{g}, \omega\bigr) = \omega\, \mathrm{ROD}_w\bigl(\omega\ell;\, \tilde{g}, 1\bigr), \qquad E_n\bigl(\omega^3 \tilde{g}, \omega\bigr) = \omega\, E_n\bigl(\tilde{g}, 1\bigr).$$
(Under fixed-step RK4, the discrete trajectory is also bit-for-bit scale-invariant when $\Delta\ell' = \Delta\ell / \omega$.)

### 1.3 Scale-Invariant Objectives & Weight Selection

#### Track A (Unsupervised Convergence Efficiency — Implemented)
Dividing $\mathrm{ROD}_w^2$ by $\mathrm{ROD}_w^2(h^{(0)})$ produces a strictly **dimensionless, scale-invariant** objective:
$$\mathcal{J}_{\mathrm{conv}}(u) = w_{\mathrm{final}}\, \frac{\mathrm{ROD}_w^2\bigl(h^{(M)}\bigr)}{\mathrm{ROD}_w^2\bigl(h^{(0)}\bigr)} + w_{\mathrm{traj}}\, \frac{1}{M}\sum_{n=1}^{M} \frac{\mathrm{ROD}_w^2\bigl(h^{(n)}\bigr)}{\mathrm{ROD}_w^2\bigl(h^{(0)}\bigr)} + \lambda_{\mathrm{reg}}\, \frac{1}{P}\bigl\|\alpha(u) - \mathbf{1}\bigr\|_2^2.$$
Because all three terms are dimensionless and $O(1)$ at initialization, weights are chosen by explicit **sensitivity testing** (e.g., comparing $w_{\mathrm{traj}} \in \{0.0, 0.1\}$ at $w_{\mathrm{final}}=1.0, \lambda_{\mathrm{reg}}=0.0$) rather than arbitrary tuning.

#### Track B (ED-Supervised Spectral Optimization — Design Only, Not Implemented Yet)
Because both $E_n$ and $\mathrm{ROD}_w$ scale linearly with $\omega$, Track B energy errors **must be normalized by $\omega$** (or by the level energy / harmonic spacing $\omega$) so that $\mathcal{J}_{\mathrm{spec}}$ is strictly scale-invariant:
$$\mathcal{J}_{\mathrm{spec}}(u) = \lambda_{\mathrm{ROD}}\, \frac{\mathrm{ROD}_w^2\bigl(h^{(M)}\bigr)}{\mathrm{ROD}_w^2\bigl(h^{(0)}\bigr)} + \lambda_E\, \frac{1}{|\mathcal{S}_{\mathrm{train}}|} \sum_{n \in \mathcal{S}_{\mathrm{train}}} \left(\frac{E_n^{\mathrm{diag}}\bigl(h^{(M)}\bigr) - E_n^{\mathrm{ED}}(g, \omega)}{\omega}\right)^2 + \lambda_{\mathrm{reg}}\, \frac{1}{P}\bigl\|\alpha(u) - \mathbf{1}\bigr\|_2^2.$$
When Track B is implemented in a future stage, $(\lambda_{\mathrm{ROD}}, \lambda_E, \lambda_{\mathrm{reg}})$ will be selected via a Pareto / sensitivity sweep ensuring that long-time $\mathrm{ROD}_w$ remains $< 10^{-8}$ and held-out level $E_2$ is evaluated separately.

---

## 2. Complete Numerical MKU Baseline Table & Scaling Check

All MKU baselines were computed with `mlcut_aho.rhs.integrate_rk4` (`DegreeTruncation(4)`, $\alpha = (1, 1, 1)$, $\Delta\ell = 10^{-3}$, $\ell \in [0, 10.0]$, 10,000 steps). Reference ED energies were computed with `anharmonic_cut.spectrum.ed.ExactDiagonalizationSolver.solve_converged(tol=1e-10)`.

### 2.1 Complete Baseline Table ($\omega = 1.0$, $\ell_{\max} = 10.0$, $\Delta\ell = 10^{-3}$)

| $g$ | $\tilde{g} = g/\omega^3$ | ED $N_{\mathrm{fock}}$ (cutoff err) | $\mathrm{ROD}_w(0)$ | $\mathrm{ROD}_w(1.0)$ | $\mathrm{ROD}_w(5.0)$ | $\mathrm{ROD}_w(10.0)$ | $E_0^{\mathrm{CUT}}$ / $E_0^{\mathrm{ED}}$ ($|\Delta E_0|$) | $E_1^{\mathrm{CUT}}$ / $E_1^{\mathrm{ED}}$ ($|\Delta E_1|$) | $E_2^{\mathrm{CUT}}$ / $E_2^{\mathrm{ED}}$ ($|\Delta E_2|$) |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `0.1` | `0.1` | `60` (`2.86e-14`) | `2.5739e-01` | `1.3028e-02` | `5.4025e-07` | `1.6908e-12` | `0.55915742` / `0.55914633` (`1.11e-05`) | `1.77085697` / `1.76950264` (`1.35e-03`) | `3.12094356` / `3.13862431` (`1.77e-02`) |
| `0.5` | `0.5` | `80` (`1.59e-12`) | `1.2870e+00` | `1.7145e-02` | `1.6715e-08` | `4.0737e-16` | `0.69291475` / `0.69617582` (`3.26e-03`) | `2.35742109` / `2.32440635` (`3.30e-02`) | `4.21387579` / `4.32752498` (`1.14e-01`) |
| `1.0` | `1.0` | `100` (`3.28e-12`) | `2.5739e+00` | `1.4006e-02` | `9.4931e-10` | `9.4356e-19` | `0.78708461` / `0.80377065` (`1.67e-02`) | `2.81528286` / `2.73789227` (`7.74e-02`) | `4.95543889` / `5.17929169` (`2.24e-01`) |
| `2.0` | `2.0` | `100` (`2.84e-11`) | `5.1478e+00` | `1.0484e-02` | `2.4762e-10` | `7.3514e-20` | `0.88525121` / `0.95156847` (`6.63e-02`) | `3.40239504` / `3.29286782` (`1.10e-01`) | `5.71218689` / `6.30388057` (`5.92e-01`) |

**Key baseline finding:** Conventional MKU attains $\mathrm{ROD}_w < 10^{-8}$ well before $\ell = 10.0$ on all four couplings (reaching $10^{-12}$ to $10^{-20}$ at $\ell = 10.0$), so $10^{-8}$ is a genuinely attainable validation threshold under these conventions.

### 2.2 Exact Scaling Verification: $(g=4.0, \omega=2.0)$ vs. $(g=0.5, \omega=1.0)$
Both points have $\tilde{g} = g / \omega^3 = 0.5$. Integrating $(0.5, 1.0)$ with $\Delta\ell = 10^{-3}$ for 2,000 steps ($\ell = 2.0$) and $(4.0, 2.0)$ with $\Delta\ell' = 5\times 10^{-4}$ for 2,000 steps ($\ell' = 1.0$):
- $\max_{\ell, k} \bigl|h_k(4.0, 2.0;\, \ell/2) - 2\, h_k(0.5, 1.0;\, \ell)\bigr| = \mathbf{0.000 \times 10^0}$
- $\max_{n \in \{0,1,2\}} \bigl|E_n^{\mathrm{CUT}}(4.0, 2.0) - 2\, E_n^{\mathrm{CUT}}(0.5, 1.0)\bigr| = \mathbf{0.000 \times 10^0}$
- $\max_{n \in \{0,1,2\}} \bigl|E_n^{\mathrm{ED}}(4.0, 2.0) - 2\, E_n^{\mathrm{ED}}(0.5, 1.0)\bigr| = \mathbf{0.000 \times 10^0}$
- $\mathrm{ROD}_w(4.0, 2.0;\, \ell'=1.0) = 1.090647\times 10^{-3} \equiv 2\,\mathrm{ROD}_w(0.5, 1.0;\, \ell=2.0)$.

---

## 3. Separating Differentiable Optimization from Long-Time Validation

Backpropagating through 10,000 RK4 steps (`l=10.0, dt=1e-3`) retains 40,000 intermediate RK4 stage subgraphs in PyTorch autograd memory and takes tens of seconds per single gradient evaluation on CPU.

Instead, we strictly separate two phases:
1. **Short differentiable optimization horizon:** $\ell_T = 1.0$, $\Delta\ell = 5\times 10^{-3}$ ($M = 200$ RK4 steps). At $g = 0.5$, MKU already decays $\mathrm{ROD}_w$ by ~75× over $[0, 1.0]$ (`1.287 -> 1.714e-02`), providing rich, well-conditioned gradients. A full 30-iteration L-BFGS optimization completes in ~46 s on the local CPU laptop with minimal memory.
2. **Separate `torch.no_grad()` long-time validation:** After optimization, the resulting $\alpha^*$ and the MKU baseline $\alpha = \mathbf{1}$ are integrated under `with torch.no_grad():` (zero autograd graph) to $\ell_{\max} = 10.0$ with finer $\Delta\ell = 10^{-3}$ (10,000 steps, ~7 s per trajectory on CPU) to verify step-size convergence, absence of channel starvation, and true long-time decay below $10^{-8}$.

---

## 4. Track A Pilot Results at $g = 0.5, \omega = 1.0$

Implemented in [`mlcut_aho/optimize.py`](../mlcut_aho/optimize.py) and executed via [`scripts/run_track_a_pilot.py`](../scripts/run_track_a_pilot.py) with L-BFGS (`strong_wolfe` line search, `float64`, CPU) for two objective-weight settings:

### 4.1 Weight Sensitivity Comparison ($w_{\mathrm{final}} = 1.0, \lambda_{\mathrm{reg}} = 0.0$)

| Setting | Optimized $\alpha^*$ ($\text{mean}=1.0$) | $\mathrm{ROD}_w(0.5)$ | $\mathrm{ROD}_w(1.0)$ | $\mathrm{ROD}_w(2.0)$ | $\mathrm{ROD}_w(5.0)$ | $\mathrm{ROD}_w(10.0)$ | $\ell(\mathrm{ROD}_w < 10^{-6})$ | $\ell(\mathrm{ROD}_w < 10^{-8})$ |
|---|---|---|---|---|---|---|---|---|
| **MKU Baseline** | `(1.0000, 1.0000, 1.0000)` | `9.863e-02` | `1.714e-02` | `5.453e-04` | `1.671e-08` | `4.074e-16` | `3.825` | `5.148` |
| **Track A (`w_traj=0.0`)** | `(1.6301, 0.7827, 0.5872)` | `2.779e-02` | **`1.741e-03`** | **`1.484e-05`** | **`9.521e-10`** | **`2.021e-16`** | **`2.756`** | **`4.235`** |
| **Track A (`w_traj=0.1`)** | `(2.0862, 0.6002, 0.3136)` | `3.462e-02` | `9.210e-03` | `7.807e-04` | `5.140e-07` | `2.869e-12` | `4.727` | `6.623` |

### 4.2 Worked Numerical Evolution (`w_traj = 0.0`, L-BFGS)
Starting from exact MKU ($u = (0, 0) \implies \alpha = (1, 1, 1)$):
- `iter  0`: $\mathcal{J} = 1.7748\times 10^{-4}$, $\mathrm{ROD}_w(1.0) = 1.7145\times 10^{-2}$, $\|\nabla_u \mathcal{J}\|_\infty = 9.33\times 10^{-4}$, $\alpha = (1.0000, 1.0000, 1.0000)$
- `iter  2`: $\mathcal{J} = 1.0221\times 10^{-4}$, $\mathrm{ROD}_w(1.0) = 1.3011\times 10^{-2}$, $\|\nabla_u \mathcal{J}\|_\infty = 5.60\times 10^{-4}$, $\alpha = (1.0737, 0.9633, 0.9629)$
- `iter  5`: $\mathcal{J} = 2.7005\times 10^{-5}$, $\mathrm{ROD}_w(1.0) = 6.6878\times 10^{-3}$, $\|\nabla_u \mathcal{J}\|_\infty = 1.66\times 10^{-4}$, $\alpha = (1.2479, 0.8731, 0.8790)$
- `iter 10`: $\mathcal{J} = 4.1137\times 10^{-6}$, $\mathrm{ROD}_w(1.0) = 2.6102\times 10^{-3}$, $\|\nabla_u \mathcal{J}\|_\infty = 1.70\times 10^{-5}$, $\alpha = (1.4929, 0.7554, 0.7516)$
- `iter 20`: $\mathcal{J} = 1.8310\times 10^{-6}$, $\mathrm{ROD}_w(1.0) = 1.7415\times 10^{-3}$, $\|\nabla_u \mathcal{J}\|_\infty = 1.87\times 10^{-7}$, $\alpha = (1.6301, 0.7827, 0.5872)$

### 4.3 Physical & Numerical Assessment
1. **Meaningful, Reproducible Improvement for `w_traj = 0.0`:**
   - Under strict mean-1 normalization (zero clock rescaling), `w_traj = 0.0` reduces $\mathrm{ROD}_w(1.0)$ by **9.85×**, $\mathrm{ROD}_w(2.0)$ by **36.7×**, and shortens $\ell(\mathrm{ROD}_w < 10^{-6})$ by **28%** (`3.825 -> 2.756`) and $\ell(\mathrm{ROD}_w < 10^{-8})$ by **18%** (`5.148 -> 4.235`).
   - **Physical mechanism:** Under standard MKU, the band-4 channel $h_5$ decays much faster than the band-2 degree-2 channel $h_3$ (at $\ell=1.0$, MKU has $|h_{\mathrm{off}}| = [1.19\times 10^{-2}, 2.13\times 10^{-3}, 2.86\times 10^{-5}]$). L-BFGS shifts weight from $B_1, B_2$ to the bottleneck channel $B_0$ ($\alpha^* = [1.630, 0.783, 0.587]$), balancing all three channels to $[9.64\times 10^{-4}, 3.99\times 10^{-4}, 6.55\times 10^{-4}]$ at $\ell = 1.0$.
   - **Step-size consistency:** $|\mathrm{ROD}_w(\Delta\ell=10^{-3}) - \mathrm{ROD}_w(\Delta\ell=5\times 10^{-3})| = 1.06\times 10^{-8}$ at $\ell = 1.0$.
   - **Side-effect on final energies ($\ell=10.0$, without using ED):** MKU gives $[0.692915, 2.357421, 4.213876]$ vs. OPT $[0.693211, 2.341284, 4.199413]$ (ED: $[0.696176, 2.324406, 4.327525]$): $E_0$ and $E_1$ errors decrease slightly (`3.26e-3 -> 2.96e-3` and `3.30e-2 -> 1.69e-2`), while $E_2$ error increases slightly (`1.14e-1 -> 1.28e-1`).
2. **Why `w_traj = 0.1` Underperformed at Long Time (Channel Starvation Lesson):**
   - Weighting the early-time trajectory integral over-allocated weight to $B_0$ ($\alpha_0 = 2.086$) and starved $B_2$ ($\alpha_2 = 0.314$), improving $\mathrm{ROD}_w$ at $\ell \le 1.0$ (`0.54×` MKU) but **degrading** long-time convergence ($\ell(\mathrm{ROD}_w < 10^{-8}) = 6.623$ vs. MKU `5.148`). This demonstrates empirically why long-time `no_grad` validation and weight sensitivity studies are essential.

---

## 5. Code Map & Verification

| Mathematical Object | Source File | Symbol / Function |
|---|---|---|
| Orthonormal Helmert basis $B \in \mathbb{R}^{P \times (P-1)}$ | `mlcut_aho/optimize.py` | `orthonormal_zero_sum_basis()` |
| Gauge-fixed generator $z = B u$, $\alpha = P\operatorname{softmax}(z)$ | `mlcut_aho/optimize.py` | `ZeroMeanSoftmaxGenerator(nn.Module)` |
| Scale-invariant Track A loss $\mathcal{J}_{\mathrm{conv}}(u)$ | `mlcut_aho/optimize.py` | `compute_track_a_loss()` |
| L-BFGS / Adam optimizer with safety checks | `mlcut_aho/optimize.py` | `optimize_track_a()`, `TrackAConfig` |
| Long-time `torch.no_grad()` validation to $\ell=10.0$ | `mlcut_aho/optimize.py` | `validate_long_time_no_grad()` |
| Reproducible $g=0.5, \omega=1.0$ pilot CLI | `scripts/run_track_a_pilot.py` | `main()` (`--device`, `--w-traj`, `--lambda-reg`) |
| Unit + `gradcheck` + reproducibility tests | `tests/test_track_a_optimization.py` | `TestTrackAOptimization` (3 tests) |

### Verification Commands (from `ML_CUT_AHO/`)
```bash
# Full test suite (14 tests: 13 passed on CPU, 1 conditional CUDA skipped, 0 failed)
.venv/bin/python -m unittest discover -s tests -v

# Track A pilot (pure endpoint objective, w_traj=0.0)
.venv/bin/python scripts/run_track_a_pilot.py --device cpu --w-traj 0.0 --lambda-reg 0.0

# Track A cross-coupling validation across g in {0.1, 0.5, 1.0, 2.0}
.venv/bin/python scripts/run_track_a_validation.py --device cpu
```

> **Cross-Coupling & Logarithmic Objective Update:** Complete cross-coupling results ($g \in \{0.1, 0.5, 1.0, 2.0\}$, MKU vs. independently optimized vs. transferred $\alpha^*(0.5)$, independent $g=1.0$ long-time validation, exact $g=2.0$ continuous-time blow-up diagnosis, linear vs. logarithmic ROD comparison, and Adam vs. L-BFGS reliability) are documented in [`docs/track_a_cross_coupling_results.md`](track_a_cross_coupling_results.md) with raw JSON outputs in [`docs/track_a_validation_results.json`](track_a_validation_results.json) and [`docs/track_a_diagnostics_results.json`](track_a_diagnostics_results.json).
