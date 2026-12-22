# ML-CUT-AHO

**Machine Learning-Assisted Continuous Unitary Transformations (ML-CUT)** for the single-mode quartic anharmonic oscillator:

$$H = \frac{1}{2} p^2 + \frac{1}{2}\omega^2 x^2 + g x^4, \qquad \omega > 0,\; g \ge 0.$$

This is an independent research repository investigating whether a trainable, physically constrained anti-Hermitian CUT generator

$$\eta_\theta(h, \ell) = \sum_{p=0}^{P-1} \eta_{\theta, p}(h, \ell)\, B_p, \qquad B_p^\dagger = -B_p,$$

can reduce truncation-related spectral errors and/or improve the convergence efficiency of continuous unitary transformations relative to fixed generators (MKU, Reduced, Wegner).

> **Relationship to `anharmonic_cut`:** The existing sibling repository `../anharmonic_cut` is used strictly as a **read-only** symbolic reference dependency during offline tensor export and consistency verification. All runtime loaders and tensor RHS evaluators in `mlcut_aho` depend only on Python stdlib + NumPy.

---

## Current Status

- **Milestone 1 (Complete) — Exact CUT Tensor Export Bridge:** Exports the exact symbolic bosonic commutator tensor and basis metadata for the proof-of-concept pilot system **`DegreeTruncation(max_degree=4)`** with **`MKUGenerator`** and **`HermitianSymmetry`** ($N = 6$ Hermitian Hamiltonian operators, $P = 3$ anti-Hermitian generator operators, $\widetilde{D} \in \mathbb{R}^{6 \times 3 \times 6}$ with 28 nonzeros).
- **Milestone 2 (Complete) — Differentiable PyTorch CUT Baseline (CPU & CUDA-ready):** Device-independent `torch.float64` implementation of the tensor RHS, differentiable RK4 integration, ROD, and diagonal energy extraction using registered `nn.Module` buffers (`.to(device)`). Verified against NumPy and `anharmonic_cut` on CPU, with conditional CUDA tests ready for CUDA-enabled environments (e.g. Kaggle).
- **Stage B (Complete) — Order-Truncated DeepCUT ($M=4$ and $M=6$) Sparse Engine & Constrained Generator Optimization:**
  - Exact sparse `torch.float64` reproduction of `DeepCUTOrderTruncation(M=4)` ($N=15, P=9, \mathrm{nnz}=178$) and `DeepCUTOrderTruncation(M=6)` ($N=21, P=13, \mathrm{nnz}=444$) against `anharmonic_cut`.
  - Established the algebraic condition for preserving $O(g^M)$ diagonal perturbative exactness on MKU-closed bases (tying $O_{\min} \le \max(1, M-3)$ across bands), multi-horizon log-ROD optimization ($\ell \in \{1, 2, 5\}$), full $g \in [0, 4]$ stability screening at $M=6$, weight transfer, and finite-$\ell$ divergence diagnostics.
  - **Main report:** [docs/stage_b_final_assessment.md](docs/stage_b_final_assessment.md) | **Figures:** [docs/figures/](docs/figures/) | **Machine-readable data:** [docs/data/](docs/data/)
  - **Verified findings & limitations:** Multi-horizon 4-group optimization accelerates $\ell(10^{-8})$ by `13%–29%` in convergent regimes ($g = 0.25, 0.50$) while preserving formal $O(g^M)$ diagonal exactness, but does not uniformly reduce ED energy errors, does not stabilize the genuine $M=6$ finite-$\ell$ singularity for $g \ge 0.75$, and remains untested on CUDA hardware. No ML surrogate or IHM implementation has been started yet.

> **Important methodological note:** `DegreeTruncation(4)` (sCUT) is used here strictly as a minimal mathematical and computational proof of concept. It is **not** equivalent to `DeepCUTOrderTruncation(4)`. See [docs/architecture.md](docs/architecture.md) for the planned DeepCUT extension and its perturbative-order restrictions.

---

## Project Layout

```text
ML_CUT_AHO/
├── README.md
├── docs/
│   └── architecture.md              # Architecture & future DeepCUTOrderTruncation(4) note
├── mlcut_aho/
│   ├── __init__.py
│   ├── bridge.py                    # Read-only exact export bridge from anharmonic_cut
│   ├── data.py                      # Standalone loader (NumPy + stdlib only)
│   ├── rhs.py                       # Standalone NumPy tensor RHS, MKU eta, ROD, energies, RK4
│   └── torch_cut.py                 # Device-independent float64 PyTorch CUT baseline (CPU/CUDA)
├── scripts/
│   ├── export_degree4.py            # Reproducible CLI export script for Degree(4)
│   └── verify_torch_baseline.py     # CLI PyTorch baseline & autograd check (--device auto|cpu|cuda)
├── data/
│   └── reference/
│       └── degree4/
│           ├── commutator_tensor.npz
│           ├── model_coefficients.npz
│           └── basis_metadata.json
└── tests/
    ├── test_export_consistency.py   # Exact rational & numerical MKU consistency tests
    └── test_torch_baseline.py       # PyTorch CPU & conditional CUDA + autograd gradcheck tests
```

---

## Local Setup & Reproducibility

### Dedicated CPU-Only Local Environment (Ubuntu)

```bash
python3 -m venv .venv
.venv/bin/pip install numpy torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

### Running Export & Verification (from `ML_CUT_AHO/`)

```bash
# 1. Regenerate the exact Degree(4) tensor and metadata
.venv/bin/python scripts/export_degree4.py

# 2. Run all unit and numerical verification tests (Milestone 1 + Milestone 2)
.venv/bin/python -m unittest discover -s tests -v

# 3. Run the device-selectable PyTorch baseline check (auto, cpu, or cuda)
.venv/bin/python scripts/verify_torch_baseline.py --device auto
```

On a CUDA-enabled machine (e.g., Kaggle), the same code automatically selects CUDA under `--device auto` (or `--device cuda`) and executes the conditional CUDA test suite in `tests/test_torch_baseline.py` without any code changes.
