#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSET_DIR="$ROOT_DIR/assets/pocket-tts-7m"
VOICE_DIR="$ASSET_DIR/voices"

MODEL_VARIANT="${POCKET_MODEL_VARIANT:-english_7m_refl_2026-10}"
MODEL_REV="a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
VOICE_REV="0fc18535ef60b43603130f82832a2b6dbbe6b04b"
HF_BASE="https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve"

# All 19 commercial-safe English voices (6x CC0: marius, javert, caro_davy, bill_boerst,
# peter_yearsley, stuart_bell; 13x CC-BY-4.0: alba, anna, vera, fantine, eponine, azelma,
# mary, jane, eve, charles, paul, george, michael).
VOICES=(
    alba
    caro_davy
    anna
    vera
    fantine
    eponine
    azelma
    mary
    jane
    eve
    marius
    javert
    bill_boerst
    peter_yearsley
    stuart_bell
    charles
    paul
    george
    michael
)

mkdir -p "$VOICE_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Pocket TTS 7M ($MODEL_VARIANT) into $ASSET_DIR ..."
curl -fL "$HF_BASE/$MODEL_REV/languages/$MODEL_VARIANT/model.safetensors" -o "$TMP_DIR/model_full.safetensors"
curl -fL "$HF_BASE/$MODEL_REV/languages/$MODEL_VARIANT/tokenizer.json" -o "$ASSET_DIR/tokenizer.json"

for v in "${VOICES[@]}"; do
    echo "  voice: $v"
    curl -fL "$HF_BASE/$VOICE_REV/languages/$MODEL_VARIANT/embeddings/${v}.safetensors" -o "$TMP_DIR/${v}.safetensors"
done

# Strip unused mimi.encoder* / mimi.downsample* weights (voice-cloning encoder) and
# store model + voice KV caches in compact BF16 safetensors (pure stdlib Python).
python3 - "$TMP_DIR" "$ASSET_DIR" "${VOICES[@]}" <<'PY'
import json
import os
import struct
import sys

tmp_dir = sys.argv[1]
asset_dir = sys.argv[2]
voices = sys.argv[3:]


def read_safetensors(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        meta = header.pop("__metadata__", None)
        tensors = {}
        for name, info in header.items():
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            tensors[name] = (info["dtype"], info["shape"], f.read(end - start))
    return meta, tensors


def f32_bytes_to_bf16_bytes(raw):
    # Round-to-nearest-even FP32 -> BF16
    n = len(raw) // 4
    vals = struct.unpack(f"<{n}I", raw)
    out = bytearray(n * 2)
    for i, u in enumerate(vals):
        # Preserve NaN; otherwise round-to-nearest-even on lower 16 bits
        if (u & 0x7FFFFFFF) > 0x7F800000:
            bf = (u >> 16) | 0x0040
        else:
            rounding_bias = 0x7FFF + ((u >> 16) & 1)
            bf = ((u + rounding_bias) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, bf)
    return bytes(out)


def write_safetensors(path, meta, tensors):
    header = {}
    if meta:
        header["__metadata__"] = meta
    offset = 0
    chunks = []
    for name in sorted(tensors.keys()):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


# 1. Strip unused speaker-encoder tensors from model.safetensors and pack to BF16
meta, tensors = read_safetensors(os.path.join(tmp_dir, "model_full.safetensors"))
kept = {}
for name, (dtype, shape, data) in tensors.items():
    if (
        name.startswith("mimi.encoder")
        or name.startswith("mimi.downsample")
        or name.startswith("mimi_speaker.")
        or "flow.w_s_t" in name
        or "quantizer.vq" in name
        or "quantizer.logvar_proj" in name
        or name == "flow_lm.condition_provider.conditioners.speaker_wavs.learnt_padding"
    ):
        continue
    if dtype == "F32":
        kept[name] = ("BF16", shape, f32_bytes_to_bf16_bytes(data))
    else:
        kept[name] = (dtype, shape, data)

out_model = os.path.join(asset_dir, "model.safetensors")
write_safetensors(out_model, meta, kept)
print(
    f"Packed model: {len(kept)} tensors -> {os.path.getsize(out_model) / 1048576:.2f} MB"
)

# 2. Pack voice KV caches to BF16
total_voice_bytes = 0
for v in voices:
    v_meta, v_tensors = read_safetensors(os.path.join(tmp_dir, f"{v}.safetensors"))
    v_kept = {}
    for name, (dtype, shape, data) in v_tensors.items():
        if dtype == "F32":
            v_kept[name] = ("BF16", shape, f32_bytes_to_bf16_bytes(data))
        else:
            v_kept[name] = (dtype, shape, data)
    out_voice = os.path.join(asset_dir, "voices", f"{v}.safetensors")
    write_safetensors(out_voice, v_meta, v_kept)
    total_voice_bytes += os.path.getsize(out_voice)

print(f"Packed {len(voices)} voices -> {total_voice_bytes / 1048576:.2f} MB total")
PY

ls -lh "$ASSET_DIR" "$VOICE_DIR"
