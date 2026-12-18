# ML-CUT-AHO Architecture & Future DeepCUT Extension

## 1. Two-Stage Algebraic Separation

In `anharmonic_cut`, linear sign generators (MKU, Reduced) are pre-contracted into static bilinear structure constants $D_{kij}$, while `WegnerFlowEquationSystem` introduces a factored two-stage representation using an explicit anti-Hermitian generator basis $\{B_p\}$.

`ML_CUT_AHO` generalizes this two-stage separation so that **exact bosonic algebra** is performed once offline (via `anharmonic_cut` over $\mathbb{Q}$) and **trainable generator evaluation** is performed online as a differentiable tensor contraction:

1. **Canonical Hermitian basis** $\{A_k\}_{k=0}^{N-1}$ under `HermitianSymmetry` ($m_k \ge n_k$, even parity):
   $$A_k = \begin{cases} (a^\dagger)^{m_k} a^{m_k}, & m_k = n_k \; (w_k = 1), \\ (a^\dagger)^{m_k} a^{n_k} + (a^\dagger)^{n_k} a^{m_k}, & m_k > n_k \; (w_k = 2). \end{cases}$$
2. **Canonical anti-Hermitian generator basis** $\{B_p\}_{p=0}^{P-1}$ ($m_p > n_p$, even parity):
   $$B_p = (a^\dagger)^{m_p} a^{n_p} - (a^\dagger)^{n_p} a^{m_p}, \qquad B_p^\dagger = -B_p.$$
3. **Exact truncated commutator tensor** $\widetilde{D} \in \mathbb{R}^{N \times P \times N}$:
   $$[B_p, A_c] = \sum_{k=0}^{N-1} \widetilde{D}_{kpc}\, A_k \pmod{\text{truncation}}.$$
4. **General flow RHS** for any real-valued generator vector $\eta(h, \ell) \in \mathbb{R}^P$:
   $$\frac{dh_k}{d\ell} = \sum_{p=0}^{P-1} \sum_{c=0}^{N-1} \widetilde{D}_{kpc}\, \eta_p(h, \ell)\, h_c.$$

Because $B_p^\dagger = -B_p$, $(m_p + n_p) \equiv 0 \pmod 2$, and $\eta_p \in \mathbb{R}$, **anti-Hermiticity ($\eta^\dagger = -\eta$), parity symmetry, and real-valuedness are guaranteed identically by construction** for any neural network parameterizing $\eta_\theta(h, \ell) \in \mathbb{R}^P$.

---

## 2. Pilot Dataset: `DegreeTruncation(max_degree=4)`

The Milestone 1 export (`data/reference/degree4/`) uses non-perturbative `DegreeTruncation(max_degree=4)` (sCUT) with `MKUGenerator` and `HermitianSymmetry`:

- **Dimensions:** $N = 6$ ($3$ diagonal, $3$ off-diagonal), $P = 3$, $\widetilde{D} \in \mathbb{R}^{6 \times 3 \times 6}$ with `28` nonzero entries (all exact integers over $\mathbb{Q}$).
- **Hamiltonian basis $\{A_k\}$:**
  - $A_0 = 1$, $A_1 = a^\dagger a$, $A_2 = (a^\dagger)^2 a^2$ (diagonal, $w_k = 1$)
  - $A_3 = (a^\dagger)^2 + a^2$, $A_4 = (a^\dagger)^3 a + a^\dagger a^3$, $A_5 = (a^\dagger)^4 + a^4$ (off-diagonal, $w_k = 2$)
- **Generator basis $\{B_p\}$:**
  - $B_0 = (a^\dagger)^2 - a^2$ ($i_0 = 3$), $B_1 = (a^\dagger)^3 a - a^\dagger a^3$ ($i_1 = 4$), $B_2 = (a^\dagger)^4 - a^4$ ($i_2 = 5$).
- **MKU recovery:** Setting $\eta_p(h) = h_{i_p}$ recovers `anharmonic_cut`'s compiled MKU RHS to machine precision ($\le 1.8 \times 10^{-15}$ relative error).

---

## 3. Technical Note: Future Extension to `DeepCUTOrderTruncation(M=4)`

### 3.1 Why `DegreeTruncation(4)` and `DeepCUTOrderTruncation(4)` Are Not Equivalent
`DegreeTruncation(4)` is a non-perturbative **self-similar (sCUT)** truncation that retains only monomials with $m + n \le 4$ ($N = 6$ operators, $20$ combined bilinear MKU terms) and evaluates **all** commutators among them.

By contrast, `DeepCUTOrderTruncation(M=4)` is an **order-based** truncation defined by minimal perturbative coupling orders $O_{\min}(A_k)$:
1. **Operator basis closure:** Retains all canonical operators with $O_{\min}(A_k) \le 4$, yielding $N = 15$ operators (degrees up to $m + n = 10$, $P = 10$ off-diagonal operators, $111$ combined bilinear MKU terms).
2. **Pair-order commutator filtering (`keep_pair`):** Even when both $A_i$ and $A_j$ are in the $N=15$ basis, the commutator $[\eta[A_i], A_j]$ is retained **only if**
   $$O_{\min}(A_i) + O_{\min}(A_j) \le M = 4.$$
   Pairs with $O_{\min}(i) + O_{\min}(j) > 4$ are explicitly discarded even if their commutator produces monomials inside the $N = 15$ basis.

### 3.2 How the Tensor Export Bridge Extends to `DeepCUTOrderTruncation(M=4)`
Exporting the algebraic structure for `DeepCUTOrderTruncation(M=4)` requires two additions to the Milestone 1 bridge:

1. **Order metadata export:** Store `min_orders` ($O_{\min}(A_k) \in \{0, \dots, 4\}$ for $k = 0 \dots 14$) and `generator_min_orders` ($O_{\min}(B_p) = O_{\min}(A_{i_p}) \in \{1, \dots, 4\}$ for $p = 0 \dots 9$) in `model_coefficients.npz` and `basis_metadata.json`.
2. **Pair-order masking of $\widetilde{D}_{kpc}$:** When computing $[B_p, A_c] = \sum_k \widetilde{D}_{kpc} A_k$, apply the exact DeepCUT pair filter:
   $$\widetilde{D}^{(M=4)}_{kpc} = \begin{cases} \widetilde{D}^{\text{exact}}_{kpc}, & \text{if } O_{\min}(B_p) + O_{\min}(A_c) \le 4 \text{ and } A_k \text{ in basis}, \\ 0, & \text{otherwise.} \end{cases}$$

### 3.3 Perturbative-Order Restrictions on the Learned Generator $\eta_\theta$
Under `DeepCUTOrderTruncation(M=4)`, the pair filter $O_{\min}(B_p) + O_{\min}(A_c) \le 4$ is mathematically consistent **only if the learned generator component $\eta_{\theta, p}(h, \ell)$ respects the minimal perturbative order of $B_p$**, i.e.
$$\eta_{\theta, p}(h(\ell), \ell) = \mathcal{O}\bigl(g^{O_{\min}(B_p)}\bigr) \quad \text{as } g \to 0.$$

Specifically:
- **Order-preserving diagonal modulation (strictly valid):**
  $$\eta_{\theta, p}(h, \ell) = \alpha_{\theta, p}(h, \ell)\, h_{i_p}$$
  with bounded $\alpha_{\theta, p} = \mathcal{O}(1)$ as $g \to 0$ (e.g. $\alpha_{\theta, p} = 1 + c\tanh(\delta_{\theta, p})$) automatically preserves $O_{\min}(\eta_{\theta, p}) = O_{\min}(h_{i_p}) = O_{\min}(B_p)$ and preserves the fixed-point condition $\eta_\theta(H_{\text{diag}}, \ell) = 0$.
- **Order-preserving off-diagonal mixing (valid with triangular order mask):**
  $$\eta_{\theta, p}(h, \ell) = h_{i_p} + \sum_{q:\, O_{\min}(A_{i_q}) \ge O_{\min}(B_p)} \Delta M_{\theta, pq}(h, \ell)\, h_{i_q}.$$
  A lower-order off-diagonal term $h_{i_q}$ ($O_{\min}(i_q) < O_{\min}(B_p)$) must **not** enter $\eta_{\theta, p}$ linearly with $\mathcal{O}(1)$ weight, or it would inject lower-order contributions into $B_p$ and violate the pair-order truncation $O_{\min}(B_p) + O_{\min}(A_c) \le M$.
- **General nonlinear / Wegner-like terms:** Products of $h$ terms entering $\eta_{\theta, p}$ are perturbative-order consistent provided their summed minimal orders satisfy $\sum_r O_{\min}(h_{j_r}) \ge O_{\min}(B_p)$.

Enforcing these order masks structurally ensures an apples-to-apples comparison between MKU and ML-CUT under identical `DeepCUTOrderTruncation(4)` rules (and similarly under $O_{\max}$-pruned DeepCUT systems if explored later).
