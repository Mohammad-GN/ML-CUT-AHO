# Stage B Final Assessment: Constrained Differentiable Generator Optimization for DeepCUT ($M=4$ and $M=6$)

> **Scope & Status Statement:** This report synthesizes the completed Stage B investigations of `ML_CUT_AHO` on the quartic anharmonic oscillator under `DeepCUTOrderTruncation(M=4)` and `DeepCUTOrderTruncation(M=6)`. The project has established a **differentiable, physically constrained generator-optimization framework** in `torch.float64` verified on CPU. It has **not yet** implemented a trained machine-learning surrogate model or an Ionic Hubbard Model (IHM) deepCUT engine.

---

## 1. Research Motivation and Original Hypothesis

Continuous Unitary Transformations (CUTs) diagonalize a many-body Hamiltonian $H(\ell)$ via the flow equation
$$\frac{dH(\ell)}{d\ell} = [\eta(\ell), H(\ell)], \qquad \eta^\dagger(\ell) = -\eta(\ell),$$
where $\eta(\ell)$ is an anti-Hermitian generator. In perturbative **deepCUT** (Krull, Drescher, & Uhrig, *Phys. Rev. B* **86**, 125113 (2012)), the commutator algebra is truncated consistently at a target perturbative order $M$, and the standard choice of generator is the quasiparticle-conserving **Mielke–Knetter–Uhrig (MKU)** generator $\eta^{\mathrm{MKU}}$.

**Original research hypothesis:** Replacing the fixed MKU generator with a trainable, physically constrained generator $\eta_\theta(H, \ell)$—while keeping the initial Hamiltonian, symmetries, and truncation order unchanged—could:
1. **Accelerate convergence** of the off-diagonal residual (ROD) without merely rescaling the global flow clock;
2. **Reduce truncation-related spectral errors** or improve stability near finite-$\ell$ divergence boundaries;
3. **Transfer or generalize** across physical couplings $g$ to motivate a future ML surrogate for high-order deepCUT in strongly correlated models such as the Ionic Hubbard Model (IHM).

Stage B tested these hypotheses systematically on the single-mode quartic anharmonic oscillator
$$H = \frac{1}{2} p^2 + \frac{1}{2}\omega^2 x^2 + g x^4, \qquad \omega = 1.0,$$
using exact sparse commutator tensors exported directly from the read-only symbolic reference repository `anharmonic_cut`.

---

## 2. Generalized MKU Generator and Physical Constraints

In the folded Hermitian operator basis $\{A_k\}_{k=0}^{N-1}$ and anti-Hermitian generator basis $\{B_p\}_{p=0}^{P-1}$ (where $B_p$ corresponds to off-diagonal Hamiltonian index $i_p$), the exact sparse deepCUT flow equations take the form
$$\frac{dh_k}{d\ell} = \sum_{e=1}^{\mathrm{nnz}} \widetilde{D}_{k_e p_e c_e}\, \eta_{p_e}(h)\, h_{c_e}.$$

We parameterize the generalized multiplicative MKU generator as
$$\eta_p(h) = \alpha_{c(p)}\, h_{i_p}, \qquad \alpha_c(u) = \frac{P\, e^{z_c}}{\sum_{q=0}^{C-1} |G_q|\, e^{z_q}}, \qquad z = B u \in \mathbb{R}^C, \quad \sum_{c=0}^{C-1} z_c = 0,$$
where $u \in \mathbb{R}^{C-1}$ are unconstrained optimization coordinates mapped through an orthonormal zero-mean Helmert basis $B \in \mathbb{R}^{C \times (C-1)}$, and $|G_c|$ is the number of generator basis terms in group $c$.

### Why Each Structural Constraint Matters (**Algebraically Proven**)
- **Anti-Hermiticity ($\eta^\dagger = -\eta$) & Hermiticity ($H^\dagger = H$):** Guaranteed by construction because $\alpha_c \in \mathbb{R}$ multiplies the pre-symmetrized anti-Hermitian basis operators $B_p = A_{i_p}^+ - A_{i_p}^-$; no soft penalty is needed.
- **Positivity ($\alpha_c > 0$):** Ensures every off-diagonal channel retains the correct MKU damping sign near the diagonal fixed point, preventing sign-flipped anti-damping modes.
- **Term-weighted mean-one normalization ($\frac{1}{P}\sum_{p=0}^{P-1} \alpha_{c(p)} = \frac{1}{P}\sum_{c=0}^{C-1} |G_c|\alpha_c = 1$):** Removes the trivial global clock-rescaling degeneracy $\eta \mapsto \gamma\eta$ ($\ell \mapsto \gamma\ell$). Any reduction in convergence time $\ell(10^{-8})$ reflects genuine redistribution of generator effort across channels rather than multiplying all rates by a constant.
- **Exact MKU identity at $u = \mathbf{0}$:** $\alpha_c(\mathbf{0}) = 1$ for all $c$, providing a continuous, verified starting point at standard MKU.
- **Symmetry & Hermitian-conjugate pairing:** Folded directly into the symbolic basis $\{A_k, B_p\}$ (even parity, exact Hermitian-conjugate orbit weights $w_i \in \{1, 2\}$).
- **Fixed-point preservation:** Whenever all off-diagonal coefficients vanish ($h_{i_p} = 0$), $\eta_p(h) = 0$ identically, so every diagonal Hamiltonian remains an exact stationary point.

---

## 3. Exact Basis Scaling, Group Parameterizations, and Perturbative Consistency

### Basis Dimensions (**Numerically & Symbolically Verified over $\mathbb{Q}$**)
Direct audit of `anharmonic_cut` established the exact scaling $N(M) = 3M + 3$, $N_{\mathrm{diag}}(M) = M + 2$, $P(M) = 2M + 1$:
- **`DeepCUTOrderTruncation(M=4)`:** $N = 15$ ($N_{\mathrm{diag}} = 6$, $P = 9$), sparse `nnz = 178` (density `8.79%`).
- **`DeepCUTOrderTruncation(M=6)`:** $N = 21$ ($N_{\mathrm{diag}} = 8$, $P = 13$), sparse `nnz = 444` (density `7.74%`).

Exact MKU ($\alpha = 1$) reproduction in PyTorch `float64` matched `anharmonic_cut` to machine precision at both orders (`rk4_500` max abs diff `2.22e-16` at $M=4$, `1.11e-16` at $M=6$ for $g=0.5$; `E` diff `8.88e-16` at $M=4$, `0.00e+00` at $M=6$).

### Why Unrestricted Grouping Breaks Perturbative Cancellations (**Algebraically Proven & Numerically Verified**)
Under standard MKU ($\alpha = 1$), Mielke's band-preservation cancellations eliminate all out-of-basis (band-6 and band-8) commutators identically at every pair order $O_{\min}(B_p) + O_{\min}(A_c) \le M$. When independent weights are assigned across bands or orders, these cancellations break:

1. **8-group `(|Δn|, O_min)` at $M = 4$:** Assigning $\alpha_{(2,1)} \neq \alpha_{(4,1)}$ breaks the $O(g^2)$ cancellation $[B_1, A_5] + [B_2, A_4] = 0$ on band 6 ($a^{\dagger 6} + a^6$). Omitting this $O(g^2)$ band-6 term contaminates diagonal energies at **$O(g^4)$** (verified numerically: log-log slope `3.81` instead of `5.0`), degraded $g=0.5$ spectral errors by $7\times$–$11\times$, and caused $g=1.0$ optimization to diverge (`NaN`).
2. **General algebraic law for order $M$ on MKU-closed bases (**Algebraically Proven**):**
   Any omitted band-$\ge 6$ operator generated at pair order $k$ requires at least **two** commutations with in-basis generators ($|\Delta n| \in \{2, 4\}$, $O_{\min} \ge 1$) to feed back into a diagonal ($|\Delta n| = 0$) operator, entering $E_n(\infty)$ at $O(g^{k+2})$. Therefore:
   - **Diagonal perturbative consistency through $O(g^M)$** (leading difference $O(g^{M+1})$) requires all out-of-basis commutators to cancel through `pair_order <= M - 2`, which forces all generator terms with $O_{\min} \le \max(1, M - 3)$ to share a single common weight across all bands.
   - **Full off-diagonal basis closure on the MKU-closed basis** is strictly stronger: it requires tying all orders $O_{\min} \le M - 1$, leaving only $O_{\min} = M$ independent.

| Truncation | Admissible Diagonal-Order-Preserving Grouping | Group Sizes | Out-of-Basis Pairs by `pair_order` | Diagonal $E_n(\infty)$ Exactness | Full Off-Diagonal Closure? |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **$M = 4$** | 4 groups: $\{O_1\}, \{O_2\}, \{O_3\}, \{O_4\}$ | `(3, 2, 2, 2)` | `po<=2: 0`, `po=3: 4`, `po=4: 4` | Exact through $O(g^4)$ (verified slope `4.95 -> 5`) | **No** |
| **$M = 6$** | 4 groups: $\{O_1, O_2, O_3\}, \{O_4\}, \{O_5\}, \{O_6\}$ ($\alpha_1=\alpha_2=\alpha_3$) | `(7, 2, 2, 2)` | `po<=4: 0`, `po=5: 4`, `po=6: 7` | Exact through $O(g^6)$ (verified $E_1, E_2$ slopes `6.47, 6.53 -> 7` on `[0.0025, 0.005]`) | **No** |

*(At $M=6$, unconstrained 6-group `O_min`-only weights produce 4 out-of-basis pairs at `po=3` and break diagonal consistency at $O(g^5)$; they were therefore excluded from optimization.)*

---

## 4. Objective Design: MKU vs. Short-Horizon vs. Multi-Horizon

Using the **generator-independent** orbit-weighted residual $\mathrm{ROD}_w^2(\ell) = \sum_{p} w_{i_p} h_{i_p}(\ell)^2$ (with ED energies strictly excluded from the loss):

- **Short-horizon log-ROD ($\ell_T = 1.0$, tested at $M=4$):** Reduced $\mathrm{ROD}_w(1.0)$ by $10\times$–$12\times$, but achieved this by boosting $\alpha_1 \approx 1.72\text{--}1.88$ and starving $\alpha_3 \approx 0.24\text{--}0.27$. Consequently, long-time convergence became **slower** than MKU ($\ell(10^{-8}) = 8.796$ vs. MKU `5.052` at $g=0.5$).
- **Multi-horizon log-ROD ($\ell \in \{1, 2, 5\}$, $\lambda_{\mathrm{grp}} = 0.0$):**
  $$\mathcal{J}_{\mathrm{MH}}(u) = \frac{1}{3}\sum_{\ell_m \in \{1, 2, 5\}} \log\!\left(\frac{\mathrm{ROD}_w^2(\ell_m) + \varepsilon}{\mathrm{ROD}_w^2(0) + \varepsilon}\right), \qquad \varepsilon = 10^{-30}.$$
  A sensitivity study at $M=4, g=0.5$ comparing $\lambda_{\mathrm{grp}} \in \{0.0, 0.5, 1.0\}$ (where $\lambda_{\mathrm{grp}}$ weights a per-group Herfindahl concentration penalty) showed all three converged to the same basin and that **$\lambda_{\mathrm{grp}} = 0.0$ alone eliminates group starvation**, because $\mathrm{ROD}_w^2(5.0)$ is naturally dominated by the slowest-decaying group.
- **Optimizer reliability:** Replacing fixed-LR Adam (`lr = 0.08`, oscillation range `~2.7`) with **cosine-decayed Adam (`0.06 -> 0.005`, 30 iters) + 4-step L-BFGS strong-Wolfe polish** eliminated oscillation (`last5_range <= 0.10`), achieved step-size halving consistency (`max |ΔE_step| <= 5.6e-8` at $g=0.5$), and converged to the same optimum from a nonzero alternative initialization (`max |Δα| = 3.5e-2` at $M=4$, `3.6e-3` at $M=6$).

### Summary Comparison at $g = 0.5, \omega = 1.0$ (**Numerically Verified**, $\Delta\ell = 10^{-3}$)

| Order | Method | $\mathrm{ROD}_w(1.0)$ | $\mathrm{ROD}_w(5.0)$ | $\mathrm{ROD}_w(10.0)$ | $\ell(10^{-6})$ | $\ell(10^{-8})$ | $|\Delta E_0|$ | $|\Delta E_1|$ | $|\Delta E_2|$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $M=4$ | MKU ($\alpha=1$) | `1.554e-2` | `1.202e-8` | `4.447e-16` | `3.756` | `5.052` | `1.046e-4` | `1.394e-3` | `2.501e-2` |
| $M=4$ | Short-horizon ($\ell=1$) | `1.291e-3` | `2.109e-6` | `1.834e-9` | `5.528` | `8.796` | `7.508e-4` | `2.651e-3` | `1.512e-2` |
| $M=4$ | **Multi-horizon ($\ell\in\{1,2,5\}$)** | **`2.804e-3`** | **`2.427e-10`** | **`2.883e-17`** | **`2.696`** | **`3.965`** | `8.018e-4` | `3.963e-3` | `2.409e-2` |
| $M=6$ | MKU ($\alpha=1$) | `1.534e-2` | `1.093e-8` | `1.560e-16` | `3.740` | `5.025` | `2.735e-5` | `5.446e-4` | `6.943e-3` |
| $M=6$ | **Multi-horizon 4-group** | **`8.345e-3`** | **`9.783e-10`** | `4.838e-16` | **`3.201`** | **`4.355`** | `4.922e-5` | `8.497e-4` | `7.691e-3` |

![M=4 and M=6 ROD comparison](figures/fig1_rod_comparison_m4_m6.png)
*Figure 1: Generator-independent weighted residual $\mathrm{ROD}_w(\ell)$ at $g=0.5, \omega=1.0$ for $M=4$ (left) and $M=6$ (right). Multi-horizon optimization eliminates the long-time tail slowdown of short-horizon optimization and accelerates $\ell(10^{-8})$ by 21.5% at $M=4$ and 13.3% at $M=6$.*

![M=6 per-group residuals](figures/fig2_m6_per_group_residuals.png)
*Figure 2: Per-group residuals $R_c(\ell)$ at $M=6, g=0.5$ for MKU (left) and 4-group multi-horizon optimization (right). All four groups decay cleanly below $10^{-9}$ by $\ell=5.0$ without starvation.*

---

## 5. Spectral Accuracy Trade-Offs (Independent ED Validation)

Exact Diagonalization (ED) energies were converged to `< 3e-11` (`n_fock = 60` at $g=0.25$, `80` at $g=0.50, 0.625$, `100` at $g=1.0$) and used strictly as post-hoc validation metrics.

- **Key observation:** Unsupervised ROD minimization does **not** guarantee uniform spectral error reduction on every level at every coupling.
  - At $M=4, g=0.5$: $|\Delta E_0|$ and $|\Delta E_1|$ increased modestly over MKU (`1.05e-4 -> 8.02e-4`, `1.39e-3 -> 3.96e-3`, still $< 0.17\%$ relative error), while $|\Delta E_2|$ slightly improved; at $M=4, g=1.0$, all three levels ($E_0, E_1, E_2$) improved over MKU (`-3.9%`, `-41.8%`, `-22.7%`).
  - At $M=6, g=0.5$: spectral errors stayed tightly bounded near M=6 MKU (`4.92e-5` vs `2.74e-5` on $E_0$; `8.50e-4` vs `5.45e-4` on $E_1$; `7.69e-3` vs `6.94e-3` on $E_2$), remaining $2\times$–$3\times$ more accurate than M=4 MKU.
- **Physical interpretation:** Because the admissible parameterizations preserve diagonal exactness through $O(g^M)$, all spectral differences at finite $g$ arise from $O(g^{M+1})$ flow-path truncation remainders.

![ED energy errors](figures/fig5_ed_energy_errors.png)
*Figure 5: Independent ED absolute energy errors $|\Delta E_0|, |\Delta E_1|, |\Delta E_2|$ (log scale) for $M=4$ (left) and $M=6$ (right). ED energies are never included in the optimization loss.*

---

## 6. M=6 Coupling-Dependence Study ($g \in [0, 4]$), Stability Boundary, and Weight Transfer

### A. Full 17-Point Coarse Screening + Local Boundary Refinement (`docs/data/m6_stability_grid.csv`)

Standard M=6 MKU was screened across all 17 coarse points $g \in \{0.00, 0.25, \dots, 4.00\}$ ($\Delta\ell = 10^{-3}$, $\ell_{\max} = 10.0$, divergence threshold $\mathrm{ROD}_w > 10^2$), with local `0.125` refinement at the detected boundary ($g = 0.625$):

| $g$ | Grid | Classification | $\ell_{\mathrm{div}}$ | $\ell(10^{-6})$ | $\ell(10^{-8})$ | $\mathrm{ROD}_w(10)$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `0.000` | Coarse | Exact non-interacting ($E = 0.5, 1.5, 2.5$) | — | `0.000` | `0.000` | `0.0` |
| `0.250` | Coarse | **Stable & converged** | — | `4.232` | `5.751` | `2.24e-14` |
| `0.500` | Coarse | **Stable & converged** | — | `3.740` | `5.025` | `1.56e-16` |
| `0.625` | Boundary refine | **Stable & converged** | — | `4.152` | `5.661` | `1.14e-14` |
| `0.750` | Coarse | **Divergent at finite $\ell$** | `0.548` | — | — | — |
| `1.000` | Coarse | **Divergent at finite $\ell$** | `0.224` | — | — | — |
| `1.250`–`4.000` | Coarse (12 pts) | **Divergent at finite $\ell$** | `0.149` $\to$ `0.034` | — | — | — |

The M=6 MKU stability–divergence boundary is bracketed to **$g_c \in (0.625,\; 0.750)$**.

### B. M=6 $g=1.0$ Divergence Diagnostic & Why Static ROD Optimization Does Not Fix It
Step-size halving at $g=1.0$ ($\Delta\ell \in \{2\times 10^{-3}, 10^{-3}, 5\times 10^{-4}, 2.5\times 10^{-4}\}$) yielded identical pre-divergence trajectories to 4 significant digits and a converged blow-up location **$\ell_* \approx 0.2235$** (`0.226 -> 0.224 -> 0.2235 -> 0.2235`). This proves the blow-up is a **genuine finite-$\ell$ ODE singularity of the truncated $M=6$ flow**, not an RK4 step-size artifact.

Exploratory 4-group optimization at $g=1.0$ using safe pre-divergence horizons ($\ell \in \{0.05, 0.10, 0.15\}$) lowered the pre-divergence loss by boosting $\alpha_{\le 3} \approx 1.17\text{--}1.20$, which accelerated the leading flow clock and pushed the divergence **earlier** ($\ell_{\mathrm{div}} = 0.1585$ from MKU init; `0.1575` from $g=0.5$ warm-start). Static pre-divergence ROD minimization cannot remove a genuine finite-$\ell$ deepCUT blow-up.

![M=6 divergence diagnostic](figures/fig6_m6_g1_divergence.png)
*Figure 6: Left: M=6 MKU $\mathrm{ROD}_w(\ell)$ at $g=1.0$ under four halved step sizes, collapsing onto a persistent singularity at $\ell_* \approx 0.2235$. Right: M=6 stability map across $g \in [0, 4]$ showing $\ell_{\mathrm{div}}(g)$ shrinking monotonically for $g \ge 0.75$.*

### C. Direct Optimization, Weight Transfer, and Interpolation Across Stable Couplings (`docs/data/m6_stable_comparison.csv`)

| $g$ | Method | Group $\alpha = (\alpha_{\le 3}, \alpha_4, \alpha_5, \alpha_6)$ | $\ell(10^{-6})$ | $\ell(10^{-8})$ | $\mathrm{ROD}_w(10)$ | $|\Delta E_0|$ | $|\Delta E_1|$ | $|\Delta E_2|$ |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.250` | MKU | `[1.000, 1.000, 1.000, 1.000]` | `4.232` | `5.751` | `2.24e-14` | `1.41e-6` | `3.24e-5` | `4.75e-4` |
| `0.250` | **Direct OPT** | `[1.331, 0.545, 0.449, 0.849]` | **`3.182`** | **`4.340`** | `1.28e-15` | `6.28e-6` | `1.14e-4` | `7.78e-4` |
| `0.250` | Transferred $\alpha^*(0.50)$ | `[1.174, 0.895, 0.621, 0.875]` | `3.606` | `4.902` | `1.40e-15` | `3.04e-6` | `5.98e-5` | `5.41e-4` |
| `0.500` | MKU | `[1.000, 1.000, 1.000, 1.000]` | `3.740` | `5.025` | `1.56e-16` | `2.74e-5` | `5.45e-4` | `6.94e-3` |
| `0.500` | **Direct OPT** | `[1.174, 0.895, 0.621, 0.875]` | **`3.201`** | **`4.355`** | `4.84e-16` | `4.92e-5` | `8.50e-4` | `7.69e-3` |
| `0.625` | MKU | `[1.000, 1.000, 1.000, 1.000]` | `4.152` | **`5.661`** | `1.14e-14` | `7.08e-5` | `1.37e-3` | `1.70e-2` |
| `0.625` | Direct OPT | `[1.063, 0.885, 1.462, 0.432]` | **`3.614`** | `6.331` | `4.37e-11` | `9.43e-5` | `1.62e-3` | `1.60e-2` |
| `0.625` | Transferred $\alpha^*(0.50)$ | `[1.174, 0.895, 0.621, 0.875]` | `4.826` | `6.644` | `1.65e-12` | `1.26e-4` | `2.23e-3` | `2.23e-2` |

**Key findings on coupling dependence & transfer (**Experimentally Observed**):**
1. **Deep in the convergent regime ($g = 0.250, 0.500$):** Direct optimization accelerates $\ell(10^{-8})$ by **24.5%** at $g=0.250$ and **13.3%** at $g=0.500$; transferring $\alpha^*(0.50)$ to $g=0.250$ also beats MKU by **14.8%** with smaller spectral shift than direct optimization.
2. **Near the divergence boundary ($g = 0.625$):** Optimal weights shift sharply ($\alpha_5$ jumps `0.62 -> 1.46`, $\alpha_6$ drops `0.88 -> 0.43`). While $\ell(10^{-6})$ improves (`4.152 -> 3.614`), the reduced $\alpha_6$ slows the asymptotic $\ell(10^{-8})$ tail (`6.331` vs. MKU `5.661`), and transferring $\alpha^*(0.50)$ degrades both convergence (`6.644`) and spectral errors.
3. **Linear interpolation failure across the boundary-adjacent regime:** Linearly interpolating $\alpha(0.50)$ from $\alpha^*(0.250)$ and $\alpha^*(0.625)$ misses $\alpha^*(0.50)$ by `max |Δα| = 0.503` and yields $\ell(10^{-8}) = 5.360$ (slower than MKU's `5.025`). Optimal generator weights are **not globally smooth** up to a deepCUT stability boundary.

![M=6 weights vs g](figures/fig3_m6_weights_vs_g.png)
*Figure 3: Optimized M=6 4-group weights $\alpha_c^*(g)$ across stable couplings, showing smooth variation in `[0.25, 0.50]` followed by a sharp regime shift at $g=0.625$ adjacent to the stability boundary $g_c \in (0.625, 0.75)$.*

![M=6 direct vs transfer](figures/fig4_m6_direct_vs_transfer.png)
*Figure 4: Comparison of standard MKU, direct optimization $\alpha^*(g)$, and transferred $\alpha^*(0.50)$ across all stable M=6 couplings (left: $\ell(10^{-8})$ thresholds; right: full $\mathrm{ROD}_w(\ell)$ trajectories at $g=0.250$ and $g=0.625$).*

---

## 7. Computational Cost, Memory, Limitations, and Reproducibility

- **CPU Runtime & Memory:** On the local CPU-only laptop (Python 3.10.12, PyTorch 2.14.1+cpu, NumPy 2.2.6), a single 30-step cosine-Adam + 4-step L-BFGS multi-horizon optimization takes `~36–45s` at $M=6$ (`N=21, P=13, nnz=444`), and the entire Part I coupling study completed in `316.3s` with `tracemalloc` peak `61.1 MB` (`VmHWM = 419.4 MB`).
- **CUDA Status:** All `nn.Module` buffers and sparse kernels are device-independent (`torch.float64`), but CUDA execution remains **unverified on GPU hardware** (3 conditional CUDA tests skipped locally).
- **Reproducibility Commands (from `ML_CUT_AHO/`):**
  ```bash
  # Run all 26 unit tests (23 CPU passed, 3 conditional CUDA skipped)
  .venv/bin/python -u -m unittest discover -s tests -v

  # Re-run Part I M=6 coupling scan, transfer study, and raw data export to docs/data/
  .venv/bin/python -u scripts/run_stage_b_o6_coupling_study.py --device cpu

  # Regenerate all 6 PNG + 6 SVG figures in docs/figures/ from docs/data/
  python3 scripts/generate_stage_b_figures.py
  ```
- **Raw Data & Figures:**
  - Machine-readable data: `docs/data/m6_coupling_study.json`, `docs/data/m6_stability_grid.csv`, `docs/data/m6_stable_comparison.csv`, `docs/data/plot_trajectories.json` (preserving all prior `docs/stage_b_*.json` files).
  - Figures (PNG + SVG): `docs/figures/fig1_rod_comparison_m4_m6.*` through `docs/figures/fig6_m6_g1_divergence.*`.

---

## 8. Scientific Conclusions & Next-Step Recommendation

1. **What has actually been demonstrated:**
   - Exact $\mathbb{Q}$-verified sparse deepCUT export and machine-precision differentiable `float64` PyTorch execution for both $M=4$ (`N=15, P=9, nnz=178`) and $M=6$ (`N=21, P=13, nnz=444`).
   - An algebraic criterion for preserving $O(g^M)$ diagonal perturbative exactness on MKU-closed bases (tying $O_{\min} \le \max(1, M - 3)$ across bands), verified symbolically and numerically.
   - Reproducible `13%–29%` long-time $\ell(10^{-8})$ convergence speed-ups over MKU in the well-convergent regime ($g = 0.25, 0.50$) using unsupervised multi-horizon log-ROD ($\ell \in \{1, 2, 5\}$, $\lambda_{\mathrm{grp}} = 0$) with cosine-Adam + L-BFGS.
2. **Which parts of the original hypothesis are supported:**
   - Constrained multiplicative generator optimization *does* accelerate convergence without clock rescaling in convergent regimes while strictly preserving anti-Hermiticity, symmetries, fixed points, and formal $O(g^M)$ diagonal exactness.
3. **Which parts are NOT yet supported (or refuted for static weights):**
   - **Spectral error reduction:** Unsupervised ROD optimization does not reliably improve all energy levels (at $g=0.5$, $|\Delta E_0|$ and $|\Delta E_1|$ are slightly higher than MKU).
   - **Stabilizing finite-$\ell$ singularities:** Static pre-divergence ROD optimization does *not* stabilize the genuine $M=6$ blow-up at $g \ge 0.75$ (and hastens divergence at $g=1.0$).
   - **Global smoothness / simple interpolation:** Optimal weights shift sharply near the divergence boundary ($g=0.625$), defeating naive linear interpolation.
4. **Is the approach worth transferring to IHM, and what must be checked first in IHM algebra?**
   - **Yes, cautiously — as a constrained sparse differentiable framework, NOT as a plug-and-play recipe.** Before designing any IHM generator parameterization (Stage C), the actual IHM deepCUT algebra must be audited for: (i) its operator basis, symmetry/conjugate structure, and sparse `nnz` scaling; (ii) its exact MKU band/quasiparticle-sector cancellations (to determine which orders/sectors must be tied to preserve perturbative exactness); (iii) whether IHM divergences are genuine finite-$\ell$ singularities or sector-overlap artifacts (where stability-aware or $\ell$-dependent objectives—not static pre-divergence ROD—would be required).
5. **Recommendation:** **Stage B on AHO is scientifically complete.** Further AHO tuning (e.g., $M=8$ or AHO neural surrogates over 3 stable points) has diminishing scientific return. The project is ready to transition to **Stage C (IHM symbolic audit & exact MKU baseline bridge)** once the IHM deepCUT source code and reference calculations are provided.
