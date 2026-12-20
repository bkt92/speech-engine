#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSET_DIR="$ROOT_DIR/assets/kitten-tts-2-nano"
HF_BASE="https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/main"

mkdir -p "$ASSET_DIR"

echo "Downloading KittenTTS 2 Nano EN assets into $ASSET_DIR ..."
curl -fL "$HF_BASE/kitten_tts_2_nano_en.onnx" -o "$ASSET_DIR/kitten_tts_2_nano_en.onnx"
curl -fL "$HF_BASE/voices_en.npz" -o "$ASSET_DIR/voices_en.npz"
curl -fL "$HF_BASE/vocab.json" -o "$ASSET_DIR/vocab.json"
curl -fL "$HF_BASE/g2p/cmu_misaki_us.json" -o "$ASSET_DIR/cmu_misaki_us.json"

python3 - "$ASSET_DIR" <<'PY'
import gzip, json, os, sys

asset_dir = sys.argv[1]
json_path = os.path.join(asset_dir, "cmu_misaki_us.json")
gz_path = os.path.join(asset_dir, "cmu_misaki_us.tsv.gz")
with open(json_path, "r", encoding="utf-8") as f:
    cmu = json.load(f)
lines = "\n".join(f"{k}\t{v}" for k, v in sorted(cmu.items())).encode("utf-8")
with gzip.open(gz_path, "wb", compresslevel=9) as out:
    out.write(lines)
os.remove(json_path)
print("Compressed lexicon ->", gz_path, os.path.getsize(gz_path), "bytes")
PY

ls -lh "$ASSET_DIR"
