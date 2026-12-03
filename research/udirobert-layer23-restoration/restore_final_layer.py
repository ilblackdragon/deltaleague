"""Restore Qwen3.5 layer 23 from s3lite into the published s3d checkpoint."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

MODEL_ID = "qwen35-08b-v1"
PARENT_ID = "d0120ae6-20e2-4cd8-a73e-136470311df5"
CONTROL_ID = "721f0989-3fb7-417c-9571-75a21c32171b"
WEIGHTS = "model.safetensors"
LAYER = "model.language_model.layers.23."
MODEL_FILES = (
    "chat_template.jinja",
    "config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def build(parent: Path, control: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError(output)
    for directory, expected in ((parent, PARENT_ID), (control, CONTROL_ID)):
        meta = json.loads((directory / "delta-model.json").read_text())
        if meta["id"] != expected or meta["model_id"] != MODEL_ID:
            raise ValueError(f"{directory}: expected {MODEL_ID} version {expected}")

    with (
        safe_open(parent / WEIGHTS, framework="pt") as original,
        safe_open(control / WEIGHTS, framework="pt") as transplanted,
    ):
        keys = transplanted.keys()
        if original.keys() != keys:
            raise ValueError("Checkpoint tensor keys differ")
        restored = [key for key in keys if key.startswith(LAYER)]
        if len(restored) != 11:
            raise ValueError(f"Expected 11 final-layer tensors, found {len(restored)}")

        tensors = {key: transplanted.get_tensor(key) for key in keys}
        changed = 0
        for key in restored:
            source, target = original.get_tensor(key), tensors[key]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f"Incompatible shape or dtype: {key}")
            changed += not source.equal(target)
            tensors[key] = source
        if not changed:
            raise ValueError("The control and parent already have identical final layers")

        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staged = Path(temp) / "candidate"
            staged.mkdir()
            for name in MODEL_FILES:
                shutil.copyfile(control / name, staged / name)
            save_file(tensors, staged / WEIGHTS, metadata=transplanted.metadata())
            staged.rename(output)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    changed = build(args.parent, args.control, args.output)
    print(f"Restored layer 23: {changed} of 11 tensors changed; candidate at {args.output}")


if __name__ == "__main__":
    main()
