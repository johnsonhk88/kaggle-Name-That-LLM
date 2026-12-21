#!/usr/bin/env python3
"""Package a fine-tuned Qwen3.5-9B bundle for Kaggle Models / Datasets.

Copies only the files inference needs (adapter weights + head + metadata) into a
clean staging folder, makes them world-readable, and writes a zip of the folder.
Training scratch (`_trainer/`, `.ipynb_checkpoints/`, old zips) is left behind.

Example:
    python tools/package_kaggle_model.py \
        outputs/finetune/qwen35-9b/local-fold0 \
        --name ntl-qwen35-9b-lora \
        --out /tmp/ntl-upload \
        --kaggle-id yourname/ntl-qwen35-9b-lora
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import zipfile
from pathlib import Path

EXPECTED_LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
BASE_MODEL = "Qwen/Qwen3.5-9B-Base"
TFIDF_OOF = 0.315
REQUIRED = [
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "head.pt",
    "label_map.json",
]
OPTIONAL = [
    "metrics.json",
    "train_config.json",
    "README.md",
    "confusion_matrix.png",
]


def check_bundle(run_dir: Path) -> None:
    missing = [rel for rel in REQUIRED if not (run_dir / rel).is_file()]
    if missing:
        raise SystemExit(f"{run_dir} is missing required files: {missing}")

    adapter_cfg = json.loads((run_dir / "adapter/adapter_config.json").read_text())
    base = adapter_cfg.get("base_model_name_or_path")
    if base != BASE_MODEL:
        raise SystemExit(
            f"adapter_config.json base_model_name_or_path is {base!r}; expected {BASE_MODEL!r}"
        )

    labels = json.loads((run_dir / "label_map.json").read_text())
    if labels != EXPECTED_LABELS:
        raise SystemExit(
            "label_map.json is not the exact 18 official labels; "
            f"got {labels!r}"
        )

    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        val_ba = metrics.get("val_ba")
        probe_ba = metrics.get("probe_ba")
        print(f"metrics: val_ba={val_ba} probe_ba={probe_ba} fold={metrics.get('fold')}")
        if isinstance(val_ba, (int, float)) and val_ba < TFIDF_OOF:
            print(
                f"WARNING: val_ba {val_ba:.4f} is below the TF-IDF reference {TFIDF_OOF:.4f}; "
                "this artifact is not a candidate for the submit path.",
                file=sys.stderr,
            )


def copy_clean(run_dir: Path, stage_dir: Path) -> list[Path]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "adapter").mkdir(parents=True)

    copied: list[Path] = []
    for rel in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
        src = run_dir / rel
        dst = stage_dir / rel
        shutil.copy2(src, dst)
        copied.append(dst)
    for rel in ["head.pt", "label_map.json", *OPTIONAL]:
        src = run_dir / rel
        if not src.is_file():
            continue
        dst = stage_dir / rel
        shutil.copy2(src, dst)
        copied.append(dst)

    for path in stage_dir.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    return copied


def write_zip(stage_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file() and path.name != "dataset-metadata.json":
                zf.write(path, path.relative_to(stage_dir.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="e.g. outputs/finetune/qwen35-9b/local-fold0")
    parser.add_argument("--name", default="ntl-qwen35-9b-lora", help="folder/slug name")
    parser.add_argument("--out", type=Path, default=Path("/tmp/ntl-upload"), help="output parent dir")
    parser.add_argument(
        "--kaggle-id",
        default="",
        help="optional owner/slug; writes dataset-metadata.json in the staging folder",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"not a directory: {run_dir}")
    check_bundle(run_dir)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir / args.name
    zip_path = out_dir / f"{args.name}.zip"

    copied = copy_clean(run_dir, stage_dir)
    write_zip(stage_dir, zip_path)

    if args.kaggle_id:
        if "/" not in args.kaggle_id:
            raise SystemExit("--kaggle-id must look like owner/slug")
        meta = {
            "title": args.name,
            "id": args.kaggle_id,
            "licenses": [{"name": "Apache 2.0"}],
        }
        (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"staged folder: {stage_dir}")
    for path in copied:
        rel = path.relative_to(stage_dir)
        print(f"  {rel}  {path.stat().st_size / 1e6:.2f} MB")
    print(f"zip: {zip_path}  {zip_path.stat().st_size / 1e6:.2f} MB")
    print()
    print("Upload the UNZIPPED folder (or use the zip with Kaggle's web upload):")
    print(f"  {stage_dir}")
    if args.kaggle_id:
        print("Kaggle Dataset CLI:")
        print(f"  kaggle datasets create -p {stage_dir}")
        print(f"  # update later: kaggle datasets version -p {stage_dir} -m 'new artifact'")
    else:
        print("Kaggle Dataset CLI (optional):")
        print(f"  kaggle datasets init -p {stage_dir}")
        print("  # edit dataset-metadata.json (title, id, licenses), then:")
        print(f"  kaggle datasets create -p {stage_dir}")


if __name__ == "__main__":
    main()
