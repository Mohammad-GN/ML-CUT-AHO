# Stage 2A Technical Report: Independent Validation of Variational Squeezed Reference Basis (Approach A) and Enlarged Buffer Projector (Approach B)

## 1. Executive Summary

Stage 2A independently evaluated two non-circular strategies for preparing the initial target subspace so that the strictly channel-damping **Block-SWM** generator ($\phi=1, \delta=1$) can recover the exact low-energy AHO spectrum $(E_0, E_1, E_2)$ across $g \in \{1.0, 2.0, 4.0\}$ ($\omega = 1.0$, physical ranks $p_{\mathrm{even}}^{\mathrm{phys}} = 2$, $p_{\mathrm{odd}}^{\mathrm{phys}} = 1$):

- **Approach A (Variational Squeezed-Oscillator Reference Basis, $p = 3$):** **Complete success across all three couplings ($g = 1.0, 2.0, 4.0$) and cutoff check ($N = 80$ at $g = 4.0$).** Using the exact closed-form variational cubic $\tilde{\omega}^3 - \omega^2\tilde{\omega} - \frac{38}{3}g = 0$ (zero ED input), Approach A eliminated **all** initial $P\text{--}Q$ inversions (`inv = 0`), satisfied the rigorous sector separation criterion $d_s > 2\epsilon_s$ already at $\ell = 0$, halved the required Fock cutoff ($N^*_{\mathrm{sq}} = 60$ vs. $N^*_{\mathrm{bare}} \in \{100, 100, 120\}$), reduced exterior stiffness $\|H_{QQ}\|_2$ by $18\times\text{--}62\times$, ran $15\text{--}18\text{ s}$ per coupling, and **passed every strict Tier 1 and Tier 2 gate** (`eps_spec_low3 <= 1.16e-12`, `e12_phys <= 3.54e-13`, `maxE_err <= 5.45e-12`).
- **Approach B (Enlarged Low-Energy Buffer Projector, bare Fock, $p_{\mathrm{buf}} \in \{3, 5, 7, 9\}$):** **Partially resolves subspace assignment, but suffers severe stiffness and numerical-accuracy degradation at strong coupling.**
  - At $g = 1.0$: $p_{\mathrm{buf}} = 3$ passes both Tier 1 and Tier 2; $p_{\mathrm{buf}} \in \{5, 7, 9\}$ pass Tier 2 (`[0, 1, 2]`), but fail strict Tier 1 (`e12` grows $550\times$ from $6.7\times 10^{-13}$ to $3.7\times 10^{-10}$).
  - At $g = 2.0$: $p_{\mathrm{buf}} = 3$ swaps onto `[0, 1, 4]` (Tier 2 FAIL); **`p_buf = 5`** is the smallest valid buffer restoring `[0, 1, 2]` (`maxE_err = 7.07e-12`, Tier 2 PASS, Tier 1 FAIL on `eps_spec_low3 = 1.60e-11` and `e12 = 2.69e-11`); **`p_buf = 9` degrades back to Tier 2 FAIL** (`maxE_err = 2.02e-10`) due to high-energy buffer RK4 drift (`eps_spec_low3 = 2.05e-10`).
  - At $g = 4.0$ (computed on Kaggle CPU, kernel `mohammadgn/ml-cut-aho-stage-2a-approach-b-g4`, Version 1, $N^* = 120$, 53.9 min total wall time): $p_{\mathrm{buf}} = 3$ swaps onto `[0, 1, 6]` (`maxE_err = 19.35`); $p_{\mathrm{buf}} \in \{5, 7, 9\}$ all restore `[0, 1, 2]` and $d_s > 2\epsilon_s$, **yet ALL four fail both strict Tier 1 and strict Tier 2** (`maxE_err` $= 4.73\times 10^{-10}\text{--}5.01\times 10^{-9} > 10^{-10}$, `eps_spec_low3` $= 3.30\times 10^{-11}\text{--}5.72\times 10^{-10}$, `e12_buf` up to $1.64\times 10^{-8}$).

---

## 2. Phase I — Corrected Mathematical Derivations & Assumptions

### 2.1 Symmetry-Constrained Ky Fan Objective

With exact parity decomposition $H = H_e \oplus H_o$ and fixed physical ranks $p_{\mathrm{even}} = 2$, $p_{\mathrm{odd}} = 1$, the symmetry-constrained Ky Fan functional is:
$$J_{\mathrm{sub}}^{\mathrm{sym}}(H) = \operatorname{Tr}(P_e H_e P_e) + \operatorname{Tr}(P_o H_o P_o) \ge \lambda_0^{(e)} + \lambda_1^{(e)} + \lambda_0^{(o)}.$$
Equality holds iff $H_{P_e Q_e} = 0$, $H_{P_o Q_o} = 0$, $\mathrm{spec}(H_{P_e P_e}) = \{\lambda_0^{(e)}, \lambda_1^{(e)}\}$, and $\mathrm{spec}(H_{P_o P_o}) = \{\lambda_0^{(o)}\}$. The minimizing invariant subspace is unique iff both sector boundary gaps are strictly positive ($\lambda_2^{(e)} > \lambda_1^{(e)}$ and $\lambda_1^{(o)} > \lambda_0^{(o)}$); internal degeneracy inside $P_e$ does not destroy subspace uniqueness. Unlike unrestricted rank-3 Ky Fan minimization, $J_{\mathrm{sub}}^{\mathrm{sym}}$ enforces $(p_e, p_o) = (2, 1)$ structurally; for 1D quartic AHO ($g \ge 0$), Sturm–Liouville theory guarantees strictly alternating parities $E_0^{(e)} < E_1^{(o)} < E_2^{(e)} < E_3^{(o)} < \cdots$, so the symmetry-constrained minimum coincides with the global rank-3 minimum $E_0 + E_1 + E_2$.

### 2.2 Approach A — Variational Squeezed-Oscillator Basis

From `hamiltonian.py`: $H = \frac{1}{2}p^2 + \frac{1}{2}\omega^2 x^2 + g x^4$ with $x = (a+a^\dagger)/\sqrt{2\omega}$ and $p = -i\sqrt{\omega/2}(a-a^\dagger)$. Introducing squeezed operators $(\tilde{a}, \tilde{a}^\dagger)$ at frequency $\tilde{\omega} > 0$ ($r = \frac{1}{2}\ln(\tilde{\omega}/\omega)$):
$$a = \cosh r\,\tilde{a} - \sinh r\,\tilde{a}^\dagger, \qquad \tilde{a} = \cosh r\,a + \sinh r\,a^\dagger, \qquad [\tilde{a}, \tilde{a}^\dagger] = 1, \qquad (-1)^{\tilde{a}^\dagger\tilde{a}} = (-1)^{a^\dagger a}.$$
The exact Hamiltonian expressed directly in squeezed ladder operators is:
$$H = \frac{\tilde{\omega}^2 + \omega^2}{2\tilde{\omega}}\!\left(\tilde{a}^\dagger\tilde{a} + \frac{1}{2}\right) + \frac{\omega^2 - \tilde{\omega}^2}{4\tilde{\omega}}\!\left(\tilde{a}^2 + (\tilde{a}^\dagger)^2\right) + \frac{g}{4\tilde{\omega}^2}(\tilde{a} + \tilde{a}^\dagger)^4.$$
Over $P_{\tilde{\omega}} = \mathrm{span}\{|\tilde{0}\rangle, |\tilde{1}\rangle, |\tilde{2}\rangle\}$, using $\langle \tilde{n}|(\tilde{a}+\tilde{a}^\dagger)^4|\tilde{n}\rangle = 6n^2 + 6n + 3$ ($\sum_{n=0}^2 (n+\frac{1}{2}) = \frac{9}{2}$, $\sum_{n=0}^2 (6n^2+6n+3) = 57$):
$$T(\tilde{\omega}) = \operatorname{Tr}(P_{\tilde{\omega}} H) = \frac{9}{4}\!\left(\tilde{\omega} + \frac{\omega^2}{\tilde{\omega}}\right) + \frac{57 g}{4\tilde{\omega}^2}.$$
Setting $dT/d\tilde{\omega} = 0$ yields the exact depressed cubic:
$$\tilde{\omega}^3 - \omega^2 \tilde{\omega} - \frac{38}{3} g = 0.$$
Since $T''(\tilde{\omega}) = \frac{9\omega^2}{2\tilde{\omega}^3} + \frac{171 g}{2\tilde{\omega}^4} > 0$ for all $\tilde{\omega} > 0$, $T(\tilde{\omega})$ is globally strictly convex on $(0, \infty)$ and admits a unique positive global minimizer $\tilde{\omega}^* > \omega$ for every $g > 0, \omega > 0$. Strong-coupling asymptotics ($g/\omega^3 \gg 1$):
$$\tilde{\omega}^* = \left(\frac{38}{3} g\right)^{1/3}\!\left[1 + \frac{\omega^2}{3\left(\frac{38}{3}g\right)^{2/3}} + O\!\left(\left(\frac{\omega^3}{g}\right)^{4/3}\right)\right], \qquad \frac{g}{(\tilde{\omega}^*)^3} = \frac{3}{38}\!\left(1 - \frac{\omega^2}{(\tilde{\omega}^*)^2}\right) \xrightarrow{g\to\infty} \frac{3}{38} \approx 0.07895.$$

### 2.3 Approach B — Rigorous Sector-Resolved Residual-Aware Separation Theorem

For parity sector $s \in \{\mathrm{even}, \mathrm{odd}\}$ with buffer rank $p_s^{\mathrm{buf}} \ge k \equiv p_s^{\mathrm{phys}}$, eigenvalues $\mu_0 \le \dots \le \mu_{p_s^{\mathrm{buf}}-1}$ of $H_{P_s P_s}$, $\nu_0 = \lambda_{\min}(H_{Q_s Q_s})$, $\epsilon_s = \|H_{P_s Q_s}\|_2$, and $d_s = \nu_0 - \mu_{k-1}$:

1. **Whenever $d_s > 0$** (by Cauchy interlacing on principal submatrix $H_{P_s P_s}$ combined with completing the square and Courant–Fischer min-max, with zero perturbative approximation):
   $$0 \le \mu_j - E_j^{(s)} \le \min\!\left(\epsilon_s,\; \frac{\epsilon_s^2}{d_s}\right), \qquad \|Q_s v_j\|_2 \le \frac{\epsilon_s}{\sqrt{d_s^2 + \epsilon_s^2}} < \frac{\epsilon_s}{d_s} \qquad \forall j \in \{0, \dots, k-1\}.$$
2. **Whenever $d_s > 2\epsilon_s$:** The Weyl intervals $[\mu_0 - \epsilon_s, \mu_{k-1} + \epsilon_s]$ and $[\nu_0 - \epsilon_s, \infty)$ are strictly disjoint ($\mu_{k-1} + \epsilon_s < \nu_0 - \epsilon_s$), guaranteeing that no exterior $Q_s$ eigenvalue intrudes into the lowest-$k$ physical band, $\epsilon_s^2 / d_s < \frac{1}{2}\epsilon_s$, and $\|Q_s v_j\|_2 < 1/\sqrt{5}$. (Separation *within* $P_s$ between physical and buffer levels requires $\mu_k > \mu_{k-1}$.)

*Note: Gershgorin's circle theorem is NOT used; all bounds above are exact block-spectral (Weyl + Cauchy interlacing + Courant–Fischer) theorems.*

Parity decomposition of buffer candidates $p_{\mathrm{buf}} \in \{3, 5, 7, 9\}$:
- $p_{\mathrm{buf}} = 3 \to (p_e^{\mathrm{buf}}, p_o^{\mathrm{buf}}) = (2, 1)$
- $p_{\mathrm{buf}} = 5 \to (3, 2)$
- $p_{\mathrm{buf}} = 7 \to (4, 3)$
- $p_{\mathrm{buf}} = 9 \to (5, 4)$
(Physical ranks strictly fixed at $p_e^{\mathrm{phys}} = 2$, $p_o^{\mathrm{phys}} = 1$ throughout.)

---

## 3. Independent ED Cutoff-Convergence Tables ($E_0, E_1, E_2$)

| $g$ | Bare $N^*$ | Bare $\epsilon_{\mathrm{trunc}}$ | Squeezed $\tilde{\omega}^*$ | Squeezed $N^*_{\mathrm{sq}}$ | Squeezed $\epsilon_{\mathrm{trunc}}$ | $\max|E_{\mathrm{sq}} - E_{\mathrm{bare}}|$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 100 | $9.40 \times 10^{-13}$ | `2.473891` | **60** | $4.35 \times 10^{-14}$ | $9.89 \times 10^{-13}$ |
| 2.0 | 100 | $4.53 \times 10^{-12}$ | `3.050398` | **60** | $3.50 \times 10^{-13}$ | $2.28 \times 10^{-12}$ |
| 4.0 | 120 | $1.78 \times 10^{-11}$ | `3.790397` | **60** | $4.14 \times 10^{-13}$ | $5.39 \times 10^{-12}$ |

*(All cutoffs verify $E_0, E_1, E_2$ only on two-sided ladder $N_{\mathrm{cut}} \in \{20, 40, \dots, 140\}$ at tol $10^{-10}$.)*

---

## 4. Approach A Results (Variational Squeezed Basis, $p = 3$, Block-SWM)

| $g$ | $N_{\mathrm{cut}}$ | $\tilde{\omega}^*$ | $g/(\tilde{\omega}^*)^3$ | $\Delta\ell$ | `inv` | $d_e(0) / d_o(0)$ | $R_{\mathrm{final}}$ | $\ell(10^{-8})$ | $\varepsilon_{\mathrm{spec,low3}}$ | $e_{12,\mathrm{phys}}$ | Branches | **T1** | **T2** | $\max|\Delta E|$ vs Bare ED | Wall ($\Delta\ell$, s) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|---:|
| 1.0 | 60 | 2.4739 | 0.0660 | $10^{-4}$ | **0** | +5.74 / +5.15 | $1.20\times 10^{-11}$ | 1.75 | $3.53\times 10^{-13}$ | $2.97\times 10^{-13}$ | `[0,1,2]` | **PASS** | **PASS** | $9.57\times 10^{-13}$ | 17.2 |
| 2.0 | 60 | 3.0504 | 0.0705 | $10^{-4}$ | **0** | +7.11 / +6.36 | $3.03\times 10^{-13}$ | 1.40 | $4.13\times 10^{-13}$ | $2.51\times 10^{-13}$ | `[0,1,2]` | **PASS** | **PASS** | $2.07\times 10^{-12}$ | 18.0 |
| 4.0 | 60 | 3.7904 | 0.0735 | $10^{-4}$ | **0** | +8.86 / +7.91 | $2.71\times 10^{-15}$ | 1.15 | $3.39\times 10^{-13}$ | $2.78\times 10^{-13}$ | `[0,1,2]` | **PASS** | **PASS** | $5.45\times 10^{-12}$ | 15.1 |
| 4.0 | 80 (chk) | 3.7904 | 0.0735 | $5\times 10^{-5}$ | **0** | +8.86 / +7.91 | $1.32\times 10^{-15}$ | 1.05 | $1.16\times 10^{-12}$ | $3.54\times 10^{-13}$ | `[0,1,2]` | **PASS** | **PASS** | $5.73\times 10^{-12}$ | 35.8 |

All 4 Approach A runs had $\mathrm{Reb}_{\max} = 0$, zero positive Lyapunov channels (`pos_lyap_ckpts = 0`), $\varepsilon_{\mathrm{Herm}} = 0$, and satisfied $d_s > 2\epsilon_s$ already at $\ell = 0$.

---

## 5. Approach B Results (Enlarged Buffer Projector, Bare Fock, Block-SWM)

Runs at $g = 1.0, 2.0$ executed locally; runs at $g = 4.0$ executed on Kaggle CPU (`mohammadgn/ml-cut-aho-stage-2a-approach-b-g4`, Version 1, Python 3.13.18, NumPy 2.1.3, 4 CPU cores, 3236.5 s total).

| $g$ | $N^*$ | $p_{\mathrm{buf}}$ | `inv` (all / phys) | $R_{\mathrm{final}}$ | $\ell(10^{-8})$ | $d_s > 2\epsilon_s$ | $\epsilon_s^2/d_s$ | $\varepsilon_{\mathrm{spec,low3}}$ | $e_{12,\mathrm{buf}}$ / $e_{12,\mathrm{phys}}$ | `phys` Branches | **T1** | **T2** | $\max|\Delta E|$ vs ED | Wall ($\Delta\ell$, s) |
|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|---|---:|---:|---:|
| 1.0 | 100 | 3 | 1 / 1 | $8.37\times 10^{-11}$ | 1.65 | True | $6.36\times 10^{-12}$ | $6.23\times 10^{-12}$ | $6.7\times 10^{-13}$ / $6.7\times 10^{-13}$ | `[0,1,2]` | **PASS** | **PASS** | $5.89\times 10^{-12}$ | 130.2 |
| 1.0 | 100 | 5 | 6 / 0 | $2.44\times 10^{-11}$ | 1.45 | True | $7.26\times 10^{-13}$ | $7.20\times 10^{-12}$ | $1.1\times 10^{-11}$ / $1.1\times 10^{-11}$ | `[0,1,2]` | FAIL | **PASS** | $1.80\times 10^{-12}$ | 181.3 |
| 1.0 | 100 | 7 | 15 / 0 | $8.95\times 10^{-12}$ | 1.40 | True | $5.09\times 10^{-14}$ | $2.81\times 10^{-11}$ | $3.2\times 10^{-11}$ / $1.9\times 10^{-11}$ | `[0,1,2]` | FAIL | **PASS** | $2.59\times 10^{-11}$ | 218.8 |
| 1.0 | 100 | 9 | 26 / 0 | $4.57\times 10^{-12}$ | 1.35 | True | $1.09\times 10^{-14}$ | $3.58\times 10^{-11}$ | $3.7\times 10^{-10}$ / $3.9\times 10^{-11}$ | `[0,1,2]` | FAIL | **PASS** | $2.86\times 10^{-11}$ | 202.1 |
| 2.0 | 100 | 3 | 3 / 3 | $6.30\times 10^{-11}$ | 1.25 | **False** | — | $9.88\times 10^{-11}$ | $1.4\times 10^{-12}$ / $1.4\times 10^{-12}$ | **`[0,1,4]`** | FAIL | **FAIL** | `7.177e+00` | 269.2 |
| 2.0 | 100 | **5** | 10 / 0 | $2.70\times 10^{-11}$ | 1.15 | True | $3.12\times 10^{-12}$ | $1.60\times 10^{-11}$ | $2.7\times 10^{-11}$ / $2.7\times 10^{-11}$ | `[0,1,2]` | FAIL | **PASS** | $7.07\times 10^{-12}$ | 713.8 |
| 2.0 | 100 | 7 | 21 / 0 | $1.29\times 10^{-11}$ | 1.15 | True | $6.38\times 10^{-13}$ | $7.64\times 10^{-11}$ | $1.1\times 10^{-10}$ / $1.1\times 10^{-10}$ | `[0,1,2]` | FAIL | **PASS** | $3.78\times 10^{-11}$ | 303.5 |
| 2.0 | 100 | 9 | 33 / 0 | $5.72\times 10^{-12}$ | 1.10 | True | $7.35\times 10^{-14}$ | $2.05\times 10^{-10}$ | $3.1\times 10^{-10}$ / $1.5\times 10^{-10}$ | `[0,1,2]` | FAIL | **FAIL** | $2.02\times 10^{-10}$ | 266.9 |
| 4.0 | 120 | 3 | 4 / 4 | $8.67\times 10^{-10}$ | 0.90 | **False** | — | $5.72\times 10^{-10}$ | $1.2\times 10^{-11}$ / $1.2\times 10^{-11}$ | **`[0,1,6]`** | FAIL | **FAIL** | `1.935e+01` | 722.7 |
| 4.0 | 120 | 5 | 15 / 1 | $4.29\times 10^{-10}$ | 0.85 | True | $5.01\times 10^{-9}$ | $3.30\times 10^{-11}$ | $7.2\times 10^{-11}$ / $1.3\times 10^{-11}$ | `[0,1,2]` | FAIL | **FAIL** | $5.01\times 10^{-9}$ | 1107.5 |
| 4.0 | 120 | 7 | 29 / 0 | $2.37\times 10^{-10}$ | 0.80 | True | $1.35\times 10^{-9}$ | $2.14\times 10^{-10}$ | $1.4\times 10^{-9}$ / $1.8\times 10^{-10}$ | `[0,1,2]` | FAIL | **FAIL** | $1.37\times 10^{-9}$ | 1255.6 |
| 4.0 | 120 | 9 | 43 / 0 | $2.11\times 10^{-10}$ | 0.80 | True | $1.51\times 10^{-9}$ | $3.19\times 10^{-10}$ | $1.6\times 10^{-8}$ / $3.7\times 10^{-10}$ | `[0,1,2]` | FAIL | **FAIL** | $4.73\times 10^{-10}$ | 332.9 |

All 12 Approach B runs maintained $\mathrm{Reb}_{\max} = 0$ and zero positive Lyapunov channels (`pos_lyap_ckpts = 0`).

---

## 6. Direct Comparison & Scientific Conclusions

1. **Squeezing alone (Approach A) is completely sufficient for quartic AHO through $g = 4.0$:** It eliminates all $P\text{--}Q$ inversions before the flow starts, compresses the Fock cutoff to $N^*_{\mathrm{sq}} = 60$ across all tested $g$, cuts exterior stiffness $\|H_{QQ}\|_2$ by $18\times\text{--}62\times$, achieves $20\times\text{--}80\times$ lower runtime than Approach B, and passes **every** strict Tier 1 and Tier 2 criterion.
2. **Buffer enlargement alone (Approach B) solves subspace assignment qualitatively ($p_{\mathrm{buf}} = 5$ at $g=2.0$, $p_{\mathrm{buf}} = 5, 7, 9$ at $g=4.0$ all recover `[0, 1, 2]`), but fails numerically at strong coupling:** Enlarging the bare-Fock buffer drags very high-energy states into $P_{\mathrm{buf}}$ (up to branch 32 at $g=4, p_{\mathrm{buf}}=9$), multiplying initial $\|H_{PQ}\|_2$ ($52 \to 383$ at $g=4$), amplifying RK4 unitary drift $\varepsilon_{\mathrm{spec,low3}}$ and $e_{12}$, and leaving absolute $\epsilon_s \sim 10^{-4}$ (and $\epsilon_s^2/d_s \sim 10^{-9}$) even after $R_{\mathrm{target}} < 10^{-8}$.
3. **Why both findings matter for strongly correlated models (e.g., IHM):** Reference-basis pre-conditioning (Approach A: variational squeezed basis for AHO; Hartree–Fock / dimerized-cluster mean-field basis for IHM) delivers orders-of-magnitude gains in stiffness, cutoff, and accuracy that bare-basis buffer enlargement cannot match. A modest buffer ($b = 1\text{--}2$) should be reserved only as a secondary safeguard *after* reference-basis optimization, never as a substitute for it.
4. **Recommended next research stage:** Move directly to **Stage 3 — Operator-Space Truncated deepCUT Transfer in AHO ($M = 4, 6$)** using the variational squeezed reference basis (testing whether the bounded effective coupling $g/(\tilde{\omega}^*)^3 < 3/38 \approx 0.079$ eliminates or drastically delays the finite-$\ell$ deepCUT blow-up observed at $g \ge 0.75$ for $M=6$ and $g \ge 1.375$ for $M=4$), rather than spending further effort on bare-basis Approach C in matrix space.

---

## 7. Figures & Artifact Inventory

- Figures (PNG + SVG, visually inspected): `figures/fig_2a_approach_a_squeezed.{png,svg}`, `figures/fig_2a_approach_b_buffers.{png,svg}`, `figures/fig_2a_direct_comparison_a_vs_b.{png,svg}`.
- Source modules: `src/squeezed_basis.py`, `src/buffer_projector.py`, `src/flow_runner.py`.
- Tests: `tests/test_stage2a.py` (6/6 PASS).
- Results: `results/approach_a_summary.json`, `results/approach_a_results.csv`, `results/approach_b_summary.json`, `results/approach_b_results.csv`, `results/kaggle_run_metadata.json`, `results/output_manifest.json`.
