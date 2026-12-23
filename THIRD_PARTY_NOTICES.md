# Third-Party Notices & Attributions

This repository's own Rust source code is dual-licensed under **MIT OR Apache-2.0** (see `LICENSE-MIT` and `LICENSE-APACHE`).
When building `sd_kitten` or `sd_pocket`, the fetch scripts download third-party pretrained model weights, lexicons, and voice embeddings from their respective upstream repositories. All third-party code, models, and voices remain under their original licenses as documented below.

---

## 1. Kyutai Labs — Pocket TTS (`sd_pocket`)

- **Reference Rust implementation (`src/pocket_text.rs`, YAML model config & streaming inference flow)**:
  - Upstream: https://github.com/kyutai-labs/pocket-tts
  - License: **MIT License** (Copyright Kyutai Labs)
- **Model weights (`english_7m_refl_2026-10`) & `tokenizer.json`**:
  - Upstream: https://huggingface.co/kyutai/pocket-tts-without-voice-cloning
  - License: **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/)
  - **Modifications performed by `scripts/fetch_pocket_model.sh`**: Removes unused speaker-encoder tensors (`mimi.encoder*`, `mimi.downsample*`, `mimi_speaker.*`, `flow.w_s_t`, `quantizer.vq`, `quantizer.logvar_proj`, `speaker_wavs.learnt_padding`) and converts remaining FP32 tensors to `BF16` safetensors for compact CPU deployment.
- **Prohibited Use (Kyutai Labs)**:
  - Use of Kyutai's Pocket TTS models must comply with all applicable laws and regulations and must not result in, involve, or facilitate any illegal, harmful, deceptive, fraudulent, or unauthorized activity, including voice impersonation or cloning without explicit and lawful consent, misinformation/disinformation, fraudulent calls, or unlawful/harmful/abusive/privacy-invasive content.

### Pocket TTS Precomputed English Voices (19 Voices)

All 19 English voices fetched by `scripts/fetch_pocket_model.sh` come from https://huggingface.co/kyutai/pocket-tts-without-voice-cloning (originally derived from https://huggingface.co/kyutai/tts-voices) and are converted from FP32 KV-cache tensors to `BF16` safetensors:

| Voices | Upstream Origin | License |
| --- | --- | --- |
| `Alba` | Alba MacKenna (`kyutai/tts-voices/alba-mackenna/casual.wav`) | **CC BY 4.0** |
| `Anna`, `Vera`, `Fantine`, `Eponine`, `Azelma`, `Mary`, `Jane`, `Eve`, `Charles`, `Paul`, `George`, `Michael` | CSTR VCTK Corpus — University of Edinburgh (https://datashare.ed.ac.uk/handle/10283/3443), cleaned via `kyutai/tts-voices/vctk` (ai-coustics) | **CC BY 4.0** |
| `Marius`, `Javert` | Unmute Voice Donation Project (https://unmute.sh/voice-donation) | **CC0 1.0** |
| `Caro_Davy`, `Bill_Boerst`, `Peter_Yearsley`, `Stuart_Bell` | Voice-Zero / LibriVox (https://github.com/OwenTyme/voice-zero) | **CC0 1.0** |

Non-commercial (`CC BY-NC 4.0`) voices from Expresso (`cosette`) and EARS (`jean`) are deliberately excluded.

---

## 2. `xn-ptts` & `xn` (Gradium AI / Laurent Mazare)

- Upstream: https://github.com/gradium-ai/xn-ptts (and small-model fork https://github.com/gabrieldemarmiesse/xn-ptts)
- License: **MIT OR Apache-2.0**

---

## 3. KittenML — KittenTTS 2 Nano (`sd_kitten`)

- **Model weights (`kitten_tts_2_nano_en.onnx`), voice pack (`voices_en.npz`), `vocab.json`, and G2P lexicon (`cmu_misaki_us.json`)**:
  - Upstream: https://huggingface.co/KittenML/kitten-tts-2-nano
  - License: **Apache License 2.0**
  - **Modifications performed by `scripts/fetch_kitten_model.sh`**: Converts `g2p/cmu_misaki_us.json` into a sorted gzip-compressed TSV file (`cmu_misaki_us.tsv.gz`) for compact embedding.
- **Upstream lexicon origins**:
  - CMU Pronouncing Dictionary — **BSD-2-Clause**
  - Misaki G2P — **Apache License 2.0**

---

## 4. DongLaoAI — DongLao-TTS (`sd_donglao`)

- **Pure-Rust student runtime (`src/donglao_rt/`)**:
  - Adapted from `rust/src/` in https://github.com/DongLaoAI/donglao-tts (tag `v1.0.4`)
  - License: **MIT License**
  - **Modifications**: Removed unused voice-cloning encoder and reference test harness; added `Gguf::from_static` and `Voice::from_npy_bytes` for embedded single-binary operation.
- **Model weights (`student-q8_0.gguf`) & 14 curated built-in synthetic voice prompts**:
  - Model upstream: https://huggingface.co/DongLao/DongLao-TTS-v1-q8_0-gguf (rev `c1ee7ccbbcf1e2ae9e91283182537b2b1774d6e1`)
  - Voices upstream: https://github.com/DongLaoAI/donglao-tts (`src/donglaotts/voices/voices.npz`, rev `8c022f904769549a0ea710f7550abb6fa3faf800`)
  - **Modifications performed by `scripts/fetch_donglao_model.sh`**: Drops unused `rope_cos` and `rope_sin` tables (2.00 MiB F32; computed on startup in Rust) and quantizes `dec.up0.weight` from `F16` to `Q8_0` (18.00 → 9.56 MiB; ~54–56 dB waveform SNR), shrinking the GGUF from 60.41 MiB to 49.97 MiB while preserving `head.*` and the remaining decoder layers in `F16`.
  - License: **MIT License** (training datasets: DongLaoAudio-Vi-5000h Apache-2.0, DongLaoAudio-Vi-En-2000h CC BY 4.0, HiFiTTS-2 CC BY 4.0)
- **Text front end (`sea-g2p` / `sea-g2p-rs` v0.10.0)**:
  - Upstream: https://github.com/pnnbao97/sea-g2p (tag `v0.10.0`)
  - License: **Apache License 2.0**
  - **Modifications performed by `scripts/fetch_donglao_model.sh`**: Strips unused Thai (`SECTION_TH`, `SECTION_TH_FREQ`) and Indonesian (`SECTION_ID`) tables from `sea_g2p.bin` while keeping 100% of Vietnamese + English entries (`merged` + `common`), then compresses the dictionary with gzip (`sea_g2p_vi_en.bin.gz`).
- **Design acknowledgement**: The thread pool and SIMD GEMV approach in `donglao-tts/rust` credits [VieNeu-TTS-Rust](https://github.com/vuisme/VieNeu-TTS-Rust) (**Apache-2.0**).

---

## 5. Core Rust Dependencies & Protocols

All Rust crate dependencies declared in `Cargo.toml` (`ort`, `tokenizers`, `ptts`, `xn`, `sea-g2p-rs`, `memmap2`, `ureq`, `rustls`, `rustls-native-certs`, `flate2`, `serde`, `serde_json`, `serde_yaml`, `half`, `rand`, `rand_distr`, `regex`) are distributed under permissive open-source licenses (predominantly MIT, Apache-2.0, and ISC).

- **Speech Dispatcher 0.12+ Output Module Protocol**: Implemented independently in Rust against the public protocol specification (`src/protocol.rs`); no GPL code from `speech-dispatcher` is copied.
- **Wyoming Protocol**: Implemented independently in Rust against the public Rhasspy / Open Home Foundation Wyoming JSONL+TCP wire format (`src/wyoming.rs`).
