# Kaggle Bundle: ML-CUT-AHO Energy Spectra (`M = 2, 3, 4, 5, 6`)

Self-contained, private Kaggle execution bundle for the `DeepCUTOrderTruncation(M)` ($M = 2, \dots, 6$) energy-spectrum study over $g \in [0, 4]$. Has **zero** runtime dependency on `anharmonic_cut`.

## Bundle Contents

- `mlcut_aho/` — minimal runtime package (`__init__.py`, `data.py`, `rhs.py`, `torch_cut.py`, `optimize.py`, `sparse_cut.py`)
- `reference_data/deepcut_o{2,3,4,5,6}/` — exact exported sparse commutator tensors and metadata
- `reference_data/ed_reference.json` — precomputed converged ED reference ($g \in [0, 4]$ + boundary midpoints, max cutoff diff `< 4e-11`)
- `reference_data/m6_part1_seed.json` — verified M=6 `g = 0.25, 0.50, 0.625` optimized weights
- `run_resumable_energy_spectra.py` — resumable, checkpointed runner writing to `/kaggle/working/energy_spectra_out/`
- `smoke_test_and_benchmark.ipynb` — Kaggle environment check + float64 CPU/CUDA verification + M=6 `g=0.5` benchmark
- `energy_spectra_kaggle.ipynb` — main Kaggle notebook entry point
- `kernel-metadata.json` — private Kaggle kernel metadata template (replace `<YOUR_KAGGLE_USERNAME>`)
- `dataset-metadata.json` — private Kaggle dataset metadata template (for attaching `mlcut_aho/` + `reference_data/` to the notebook)
- `requirements.txt` — minimal runtime dependencies (`numpy`, `torch`, `matplotlib`)

## Local Kaggle CLI Authentication (Do NOT share `kaggle.json`)

1. Install the official Kaggle CLI into a dedicated tool environment (or `.venv` once approved):
   ```bash
   pip install kaggle
   ```
2. On Kaggle (`Account -> Settings -> API -> Create New Token`), download `kaggle.json` directly on your machine and place it at `~/.kaggle/kaggle.json` with strict permissions:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   kaggle config view
   ```
3. Replace `<YOUR_KAGGLE_USERNAME>` in `dataset-metadata.json` and `kernel-metadata.json` (both default to private!).
4. Upload the private dataset bundle, run the smoke-test notebook first, then push the main kernel:
   ```bash
   cd ML_CUT_AHO/kaggle/energy_spectra
   kaggle datasets create -p . --dir-mode zip
   kaggle kernels push -p .
   kaggle kernels status <YOUR_KAGGLE_USERNAME>/ml-cut-aho-energy-spectra
   kaggle kernels output <YOUR_KAGGLE_USERNAME>/ml-cut-aho-energy-spectra -p ../../docs/data/energy_spectra/kaggle_out
   ```
