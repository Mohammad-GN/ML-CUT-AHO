#!/usr/bin/env python3
"""Export the exact sparse DeepCUTOrderTruncation(M=4) MKU tensor and metadata.

Usage (from ML_CUT_AHO/):
    .venv/bin/python scripts/export_deepcut_o4.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mlcut_aho.bridge import DEFAULT_REFERENCE_REPO, export_deepcut_order_mku


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export exact sparse DeepCUTOrderTruncation(M=4) MKU commutator tensor."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "reference" / "deepcut_o4",
        help="Destination directory for exported .npz and .json files.",
    )
    parser.add_argument(
        "--reference-repo",
        type=Path,
        default=DEFAULT_REFERENCE_REPO,
        help="Path to the read-only anharmonic_cut repository.",
    )
    args = parser.parse_args()

    summary = export_deepcut_order_mku(
        output_dir=args.output_dir,
        max_order=4,
        reference_repo=args.reference_repo,
    )

    print("DeepCUTOrderTruncation(M=4) sparse export completed successfully.")
    print(f"  Output directory : {summary.output_dir}")
    print(f"  Hamiltonian basis: N = {summary.num_operators} (diagonal: {summary.num_diagonal})")
    print(f"  Generator basis  : P = {summary.num_generators}")
    print(
        f"  Sparse D_tilde   : shape = ({summary.num_operators}, {summary.num_generators}, "
        f"{summary.num_operators}), nnz = {summary.nnz_commutator_tensor}"
    )
    print(f"  Files written    :")
    print(f"    - {summary.tensor_path}")
    print(f"    - {summary.model_path}")
    print(f"    - {summary.metadata_path}")


if __name__ == "__main__":
    main()
