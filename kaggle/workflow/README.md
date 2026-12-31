# Reusable Kaggle Execution Workflow for ML-CUT-AHO

This directory provides reusable tooling and operating rules for running computationally intensive ML-CUT-AHO experiments on Kaggle while protecting local laptop thermals.

## 1. Execution Policy: Local Laptop vs. Kaggle

| Environment | Approved Workloads |
|---|---|
| **Local laptop** | Code editing, static inspection, lightweight unit tests, small matrix checks ($N \le 60$ and short horizons), plotting, Git management, validation of downloaded artifacts. |
| **Kaggle CPU (4 cores, ~30 GB RAM, 12 h limit)** | Dense finite-matrix CUT / Block-SWM integrations at large cutoff ($N \ge 80$) or fine step sizes ($\Delta\ell \le 2.5\times 10^{-5}$), large parameter sweeps, heavy LAPACK eigensolver workloads, and any run likely to exceed laptop thermal limits. |
| **Kaggle GPU** | Only when benchmarked to benefit from CUDA (e.g., batched PyTorch neural-network training on large hypergraphs). Do **not** attach a GPU for CPU-bound LAPACK eigensolver workloads. |

Use the workload assessor before launching a new experiment:

```bash
python kaggle/workflow/kaggle_ops.py assess --n-cut 120 --n-steps 720000 --n-cases 4 --workload matrix_cpu
```

## 2. Standard End-to-End Kaggle Procedure

1. **Package minimal private dataset:**
   - Include only the required source files (`.py`, `.c`), reference ED data, pre-completed checkpoints to skip, `input_manifest.json` (modeled on `manifest_template.json`), and `dataset-metadata.json`.
   - **Never** include `.venv/`, `__pycache__/`, local `.so` binaries (compile `.c` natively on Kaggle), or credentials/tokens.
   - Always keep datasets and kernels **private** (`"is_private": "true"`; never pass `--public`).

2. **Upload or version dataset:**
   ```bash
   kaggle datasets create -p <dataset_upload_dir> -r zip
   # or for updates:
   kaggle datasets version -p <dataset_upload_dir> -r zip -m "Describe change"
   kaggle datasets status <owner>/<dataset-slug>
   ```
   Wait until status is `ready`.

3. **Push private kernel (once; never duplicate on timeout):**
   ```bash
   kaggle kernels push -p <kernel_dir>
   ```
   Record the exact returned kernel slug (note: Kaggle may hyphenate title tokens, e.g. `Stage 2A` -> `stage-2a`) and version in `active_kernel.json`.

4. **Monitor autonomously until terminal state:**
   ```bash
   python kaggle/workflow/kaggle_ops.py monitor <owner>/<kernel-slug> --interval 360 --log-file monitor.log
   ```
   Do not submit a duplicate run if a status request times out; check `status` again using the recorded slug.

5. **Resume after interruption:**
   - Design runners to save each `(coupling, parameter)` case atomically to `/kaggle/working/<out_dir>/` and skip any already-present valid JSON on restart.
   - If a run times out partially complete, download completed JSONs, add them to the next dataset version (or attach the prior kernel output via `kernel_sources`), and push a new version to run only the remaining cases.

6. **Download and checksum-validate outputs:**
   ```bash
   python kaggle/workflow/kaggle_ops.py download-validate <owner>/<kernel-slug> --dest <local_out_dir>
   ```
   A Kaggle run is **not** considered complete until every expected file in `output_manifest.json` is downloaded locally, non-empty, structurally valid (JSON/CSV), and SHA-256 verified.

## 3. Security & Preservation Rules

- Never commit `~/.config/kaggle/` or `~/.kaggle/kaggle.json` or print API tokens.
- Keep `kaggle/**/kaggle_out/` and temporary `dataset_upload/` artifacts out of Git unless explicitly curated as final scientific results.
