#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSET_DIR="$ROOT_DIR/assets/donglao-tts"
VOICE_DIR="$ASSET_DIR/voices"

MODEL_REV="c1ee7ccbbcf1e2ae9e91283182537b2b1774d6e1"
MODEL_URL="https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf/resolve/$MODEL_REV/student-q8_0.gguf"

VOICES_REV="8c022f904769549a0ea710f7550abb6fa3faf800"
VOICES_NPZ_URL="https://raw.githubusercontent.com/DongLaoAI/donglao-tts/$VOICES_REV/src/donglaotts/voices/voices.npz"

SEA_G2P_WHL_URL="https://files.pythonhosted.org/packages/a5/32/69112c905322361d0ea3b17383f5a14cc2eccf02ab31e0236da7cfb26d81/sea_g2p-0.10.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"

# 10 curated Vietnamese voices (4 North, 4 South, 2 Central; balanced female/male)
# + 4 curated English voices (2 female, 2 male) = 14 voices (~200 KB total).
VOICES=(
    # Vietnamese - North (Bac)
    bich-tinh
    anh-tram
    an-hoang
    anh-hien
    # Vietnamese - South (Nam)
    an-duyen
    cam-tu
    anh-trung
    hieu-tan
    # Vietnamese - Central (Trung)
    ha-ly
    khoi-vi
    # English
    bella-irwin
    lucy-young
    ethan-vance
    isaac-turner
)

mkdir -p "$VOICE_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading DongLao-TTS student-q8_0.gguf (~60 MiB) ..."
curl -fL "$MODEL_URL" -o "$TMP_DIR/student-q8_0-full.gguf"

echo "Downloading DongLao-TTS built-in voices pack (~8 MiB) ..."
curl -fL "$VOICES_NPZ_URL" -o "$TMP_DIR/voices.npz"

echo "Downloading sea-g2p 0.10.0 wheel (~27 MiB) to build stripped VI+EN dictionary ..."
curl -fL "$SEA_G2P_WHL_URL" -o "$TMP_DIR/sea_g2p.whl"

python3 - "$TMP_DIR" "$ASSET_DIR" "$VOICE_DIR" "${VOICES[@]}" <<'PY'
import gzip
import os
import struct
import sys
import zipfile

tmp_dir = sys.argv[1]
asset_dir = sys.argv[2]
voice_dir = sys.argv[3]
wanted_voices = sys.argv[4:]


def quantize_f16_bytes_to_q8(raw):
    # Pure stdlib fallback if numpy is not installed; uses fast numpy path when available.
    try:
        import numpy as np

        v = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(-1, 32)
        amax = np.max(np.abs(v), axis=1, keepdims=True)
        d = (amax / 127.0).astype(np.float16)
        d_f32 = d.astype(np.float32)
        safe = np.where(d_f32 != 0.0, d_f32, 1.0)
        inv = np.where(d_f32 != 0.0, 1.0 / safe, 0.0)
        q = np.clip(np.rint(v * inv), -127, 127).astype(np.int8)
        out = np.empty((v.shape[0], 34), dtype=np.uint8)
        out[:, :2] = d.view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q.view(np.uint8)
        return out.tobytes()
    except ImportError:
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        out = bytearray((n // 32) * 34)
        for b in range(n // 32):
            blk = vals[b * 32 : (b + 1) * 32]
            amax = max(abs(x) for x in blk)
            d_u = struct.unpack("<H", struct.pack("<e", amax / 127.0 if amax > 0 else 0.0))[0]
            d_q = struct.unpack("<e", struct.pack("<H", d_u))[0]
            inv = (1.0 / d_q) if d_q != 0.0 else 0.0
            off = b * 34
            struct.pack_into("<H", out, off, d_u)
            for j, x in enumerate(blk):
                q = max(-127, min(127, round(x * inv)))
                out[off + 2 + j] = q & 0xFF
        return bytes(out)


# 0. Optimize student-q8_0.gguf:
#    - Drop unused `rope_cos` and `rope_sin` tables (2.00 MiB F32; computed on startup in Rust).
#    - Quantize `dec.up0.weight` F16 -> Q8_0 (18.00 -> 9.56 MiB; stays Q8_0 in RAM; ~54-56 dB waveform SNR).
#    - Keep flow head (`head.*`) and small decoder layers in F16 for transparent quality.
with open(os.path.join(tmp_dir, "student-q8_0-full.gguf"), "rb") as f:
    gdata = f.read()

pos = 0


def take(n):
    global pos
    b = gdata[pos : pos + n]
    pos += n
    return b


def u32():
    return struct.unpack("<I", take(4))[0]


def u64():
    return struct.unpack("<Q", take(8))[0]


def rstr():
    n = u64()
    return take(n).decode("utf-8")


SIZES = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8]


def read_meta():
    start = pos
    k = rstr()
    ty = u32()
    if ty == 8:
        rstr()
    elif ty == 9:
        it = u32()
        n = u64()
        if it == 8:
            for _ in range(n):
                rstr()
        else:
            take(n * SIZES[it])
    else:
        take(SIZES[ty])
    return k, gdata[start:pos]


magic = take(4)
ver = u32()
if magic != b"GGUF" or ver not in (2, 3):
    raise RuntimeError(f"Unexpected GGUF header: {magic!r} v{ver}")
nt = u64()
nm = u64()
meta_raw = [read_meta() for _ in range(nm)]
tensors = [(rstr(), [u64() for _ in range(u32())], u32(), u64()) for _ in range(nt)]
align = 64
data_base = (pos + align - 1) // align * align

drop_tensors = {"rope_cos", "rope_sin"}
kept_tensors = []
blobs = []
cur_off = 0
for name, dims, ty, off in tensors:
    n = 1
    for d in dims:
        n *= d
    sz = {0: n * 4, 1: n * 2, 26: n * 4, 8: (n // 32) * 34}[ty]
    if name in drop_tensors:
        continue
    blob = gdata[data_base + off : data_base + off + sz]
    new_ty = ty
    if name == "dec.up0.weight" and ty == 1 and dims[0] % 32 == 0:
        blob = quantize_f16_bytes_to_q8(blob)
        new_ty = 8
    pad = (-cur_off) % align
    if pad:
        blobs.append(b"\x00" * pad)
        cur_off += pad
    kept_tensors.append((name, dims, new_ty, cur_off))
    blobs.append(blob)
    cur_off += len(blob)

hdr = bytearray(b"GGUF" + struct.pack("<IQQ", ver, len(kept_tensors), len(meta_raw)))
for _, mr in meta_raw:
    hdr.extend(mr)
for name, dims, ty, off in kept_tensors:
    nb = name.encode("utf-8")
    hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
    for d in dims:
        hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", ty, off))
hdr.extend(b"\x00" * ((-len(hdr)) % align))

out_model = os.path.join(asset_dir, "student-q8_0.gguf")
with open(out_model, "wb") as f:
    f.write(hdr)
    for b in blobs:
        f.write(b)
print(
    f"Optimized GGUF: {len(gdata) / 1048576:.2f} MiB -> {os.path.getsize(out_model) / 1048576:.2f} MiB "
    f"({len(tensors)} -> {len(kept_tensors)} tensors; dropped rope_cos/sin + dec.up0 Q8_0)"
)

# 1. Extract the 14 selected voice .npy latents (~14 KB each, ~200 KB total).
with zipfile.ZipFile(os.path.join(tmp_dir, "voices.npz")) as z:
    total_voice_bytes = 0
    for vid in wanted_voices:
        entry = f"{vid}.npy"
        data = z.read(entry)
        out_path = os.path.join(voice_dir, entry)
        with open(out_path, "wb") as f:
            f.write(data)
        total_voice_bytes += len(data)
print(f"Extracted {len(wanted_voices)} voices -> {total_voice_bytes / 1024:.1f} KiB total")

# 2. Strip unused Thai (kind=3,4) and Indonesian (kind=5) sections from sea_g2p.bin,
#    preserving 100% of Vietnamese + English entries (`merged` + `common`), then gzip -9.
with zipfile.ZipFile(os.path.join(tmp_dir, "sea_g2p.whl")) as z:
    raw = z.read("sea_g2p/sea_g2p.bin")

magic, ver, sc, mc, cc, so_pos, m_pos, c_pos, sec_cnt, sec_pos = struct.unpack(
    "<4sIIIIIIIII", raw[:40]
)
if magic != b"SEAP" or ver < 2:
    raise RuntimeError(f"Unexpected sea_g2p.bin header: {magic!r} v{ver}")

base = 48


def get_str(sid):
    off = struct.unpack_from("<I", raw, so_pos + sid * 4)[0]
    start = base + off
    end = raw.index(0, start)
    return raw[start:end]


pool = bytearray()
offsets = []
str_map = {}


def intern(b):
    idx = str_map.get(b)
    if idx is not None:
        return idx
    idx = len(offsets)
    offsets.append(len(pool))
    pool.extend(b)
    pool.append(0)
    str_map[b] = idx
    return idx


merged = []
for i in range(mc):
    k, v = struct.unpack_from("<II", raw, m_pos + i * 8)
    merged.append((intern(get_str(k)), intern(get_str(v))))

common = []
for i in range(cc):
    k, v1, v2 = struct.unpack_from("<III", raw, c_pos + i * 12)
    common.append((intern(get_str(k)), intern(get_str(v1)), intern(get_str(v2))))

out = bytearray(48)
out.extend(pool)
new_so_pos = len(out)
for o in offsets:
    out.extend(struct.pack("<I", o))
new_m_pos = len(out)
for k, v in merged:
    out.extend(struct.pack("<II", k, v))
new_c_pos = len(out)
for k, v1, v2 in common:
    out.extend(struct.pack("<III", k, v1, v2))
new_sec_pos = len(out)
struct.pack_into(
    "<4sIIIIIIIII",
    out,
    0,
    b"SEAP",
    2,
    len(offsets),
    len(merged),
    len(common),
    new_so_pos,
    new_m_pos,
    new_c_pos,
    0,
    new_sec_pos,
)

gz_path = os.path.join(asset_dir, "sea_g2p_vi_en.bin.gz")
with open(gz_path, "wb") as raw_f:
    with gzip.GzipFile(filename="sea_g2p_vi_en.bin", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
        gz_f.write(out)

print(
    f"Packed sea_g2p_vi_en.bin.gz: {len(raw) / 1048576:.2f} MiB full -> "
    f"{len(out) / 1048576:.2f} MiB VI+EN -> {os.path.getsize(gz_path) / 1048576:.2f} MiB gzip"
)
PY

ls -lh "$ASSET_DIR" "$VOICE_DIR"
