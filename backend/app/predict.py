"""Predict emotion for one audio file with the exported ONNX model.

Examples (run from ``backend/``):

    python -m app.predict clip.wav
    python -m app.predict clip.wav --model bilstm__cremad --json
    python -m app.predict --check

``--check`` sends a 2-second 220 Hz tone. It only proves the model loads and
returns a probability distribution. A tone has no emotion label, and the
printed emotion is not a test-set score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .inference import Registry, run_prediction


def synthetic_check_wav(sr: int = 16000, seconds: float = 2.0) -> bytes:
    import io
    import soundfile as sf

    t = np.arange(int(sr * seconds)) / sr
    tone = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV")
    return buf.getvalue()


def format_text(result: dict, meta: dict, source: str) -> str:
    lines = [
        f"source: {source}",
        f"model: {result['model']}",
        f"duration_seconds: {result['duration_seconds']}",
        f"windows: {result['windows']}",
        f"emotion: {result['emotion']}",
        f"confidence: {result['confidence']:.4f}",
        "probabilities:",
    ]
    for name, prob in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {name:10s} {prob:.4f}")
    acc, uar = meta.get("test_accuracy"), meta.get("test_uar")
    if isinstance(acc, (int, float)) and isinstance(uar, (int, float)):
        trained_on = {"cremad": "CREMA-D", "ravdess": "RAVDESS", "combined": "RAVDESS+CREMA-D"}.get(
            meta.get("train_dataset"), meta.get("train_dataset") or "its training set"
        )
        lines.append(
            "note: this file is not the test set. "
            f"Reported speaker-independent scores for this model are "
            f"accuracy {acc:.3f} and UAR {uar:.3f} on {trained_on}."
        )
    if result.get("synthetic_check"):
        lines.append("note: synthetic tone, no emotion label. Do not read the emotion as accuracy.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", help="WAV, FLAC, or OGG file")
    parser.add_argument("--model", help="model id (default: highest reported test UAR)")
    parser.add_argument("--model-dir", type=Path, help="folder of .onnx and .json files")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--check", action="store_true", help="run a synthetic tone; not an accuracy check")
    args = parser.parse_args(argv)
    if bool(args.audio) == bool(args.check):
        parser.error("Pass an audio file or --check, not both.")

    registry = Registry(args.model_dir) if args.model_dir else Registry()
    registry.load()
    if not registry.models:
        print("No ONNX model found. Export one, or set --model-dir / MODEL_DIR.", file=sys.stderr)
        return 1
    model_id = args.model or registry.default
    if model_id not in registry.models:
        print(f"Unknown model {model_id!r}. Loaded: {', '.join(registry.models)}", file=sys.stderr)
        return 2

    if args.check:
        data = synthetic_check_wav()
        source = "synthetic 220 Hz tone (no emotion label)"
    else:
        path = Path(args.audio)
        if not path.is_file():
            print(f"File not found: {path}", file=sys.stderr)
            return 2
        data = path.read_bytes()
        source = str(path)

    try:
        result = run_prediction(registry.models[model_id], data)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    result["source"] = source
    if args.check:
        result["synthetic_check"] = True
        result["label"] = None

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print(format_text(result, registry.models[model_id].meta, source))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
