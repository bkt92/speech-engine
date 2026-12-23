# Native Speech Dispatcher Output Modules (`sd_wyoming`, `sd_openai`, `sd_kitten`, `sd_pocket` & `sd_donglao`)

> **English** | [Tiếng Việt](README.vi.md)

A suite of native Rust output modules for **Speech Dispatcher (0.12+)**, shipping five binaries built on a shared Speech Dispatcher protocol engine and streaming audio playback pipeline:

1. **`sd_wyoming`** — Connects directly over TCP to one or more **Wyoming TTS servers** (Piper, NGHI-TTS, etc.).
2. **`sd_openai`** — Connects over HTTP/HTTPS (pure-Rust `rustls` using the OS CA store via `rustls-native-certs`, supporting custom/internal CAs) to one or more **OpenAI-compatible TTS APIs** (`POST /v1/audio/speech`, including OpenAI, Kokoro-FastAPI, OpenedAI-Speech, Speaches, Edge-TTS-OpenAI, vLLM-Omni, etc.).
3. **`sd_kitten`** — **Fully offline** TTS module embedding **`KittenML/kitten-tts-2-nano` (17M ONNX int8)**, 10 natural 24 kHz English voices, and a self-contained English G2P engine (124,915-entry CMU-Misaki lexicon + number/date/time/currency/unit normalizer + morphological/LTS fallback) — no server, no Python, no `espeak-ng`, suitable as a drop-in system voice replacement on Linux.
4. **`sd_pocket`** — **100% pure-Rust offline** TTS module built on `xn-ptts`, embedding **Kyutai Pocket TTS 7M REFL (`english_7m_refl_2026-10`, 6.9M parameters)**, its Rust `tokenizer.json`, and 19 commercial-safe 24 kHz English voices (CC0 / CC BY 4.0) — **no server, no Python, no `espeak-ng`, and not even `libonnxruntime.so`**. True frame-by-frame streaming (80 ms frames) delivers ~10 ms time-to-first-audio and ~22x real-time speed on a laptop CPU.
5. **`sd_donglao`** — **100% pure-Rust offline Vietnamese + English (code-switching)** TTS module built on the DongLao-TTS student GGUF runtime (`src/donglao_rt/`) and `sea-g2p-rs`, embedding an optimized **`student-q8_0.gguf` (49.97 MiB)**, a stripped VI+EN `sea-g2p` dictionary (`14.43 MiB` gzip, unpacked once to cache for `mmap`), and **14 curated 24 kHz voices (10 Vietnamese across North/South/Central + 4 English, ~193.5 KiB)** — no server, no Python, no C++/ggml, no ONNX Runtime.

## Shared Features Across All 5 Modules

- **Full Speech Dispatcher 0.12 protocol support**: `INIT`, `AUDIO`, `LOGLEVEL`, `SET`, `LIST VOICES [lang [variant]]`, `SPEAK`, `CHAR`, `KEY`, `SOUND_ICON`, `STOP`, `PAUSE`, `DEBUG ON/OFF`, `QUIT`.
- **Instant cancellation (`STOP` / `PAUSE`)**: immediately aborts synthesis/network I/O and terminates the active audio player (`pw-play` / `paplay` / `aplay`), emitting exactly one `703 STOP` or `704 PAUSED` event.
- **Click-free continuous playback**: keeps `pw-play`/`paplay` alive across consecutive utterances (`audio_idle_timeout_ms`) and trims excessive leading/trailing silence with 5 ms micro-fades (`trim_silence`).
- **SSML & entity handling**: strips SSML tags (`<speak>`, `<break/>`, etc.) and decodes XML entities (`&amp;`, `&lt;`, `&quot;`, `&#39;`, etc.).
- **Clean protocol `stdout`**: all diagnostics are written strictly to `stderr` or the custom log file when `DEBUG ON <path>` is enabled.

## `sd_donglao` (Embedded DongLao-TTS v1 — Vietnamese + English, Pure Rust)

- **Self-contained pure-Rust binary (~70 MB)**: powered by the minimal `DongLaoAI/donglao-tts` GGUF CPU runtime (`src/donglao_rt/`, AVX2/AVX-512 runtime dispatch) and `sea-g2p-rs` v0.10.0 — no Python, no C++/ggml, no `libonnxruntime.so`, no `espeak-ng`.
- **Optimized footprint with zero audible loss**:
  - `student-q8_0.gguf` trimmed **60.41 MiB → 49.97 MiB (-17.3%)** by dropping unused `rope_cos`/`rope_sin` tables (2.00 MiB F32, computed at startup) and quantizing `dec.up0.weight` `F16 → Q8_0` (18.00 → 9.56 MiB, **53.9–56.0 dB waveform SNR**, correlation `1.000`, **~19.8x real-time** on 4 CPU threads). Flow head (`head.*`) and remaining decoder layers stay in `F16`.
  - `sea_g2p.bin` stripped of unused Thai and Indonesian tables (**59.92 MiB → 47.77 MiB VI+EN → 14.43 MiB gzip**), extracted once to `~/.cache/speech-dispatcher/sd_donglao/` for `mmap`.
- **14 curated 24 kHz voices (~193.5 KiB total; every voice supports VI, EN, and code-switching)**:
  - Vietnamese — North (4): `bich-tinh` (F, default), `anh-tram` (F), `an-hoang` (M), `anh-hien` (M)
  - Vietnamese — South (4): `an-duyen` (F), `cam-tu` (F), `anh-trung` (M), `hieu-tan` (M)
  - Vietnamese — Central (2): `ha-ly` (F), `khoi-vi` (M)
  - English (4): `bella-irwin` (F), `lucy-young` (F), `ethan-vance` (M), `isaac-turner` (M)
- **Speech Dispatcher drop-in**: language-aware `voice_type` mapping (`FEMALE1..3`, `MALE1..3`, `CHILD_*`), streaming WSOLA speed/rate adjustment, instant mid-sentence `STOP`/`PAUSE` cancellation, shared `tts_rules.conf` support, and `donglao.conf` overrides (`model_path`, `g2p_dict_path`, `voices_dir`).

## `sd_pocket` (Embedded Kyutai Pocket TTS 7M REFL — Pure Rust)

- **Zero-dependency single binary (~29 MB)**: powered by `xn-ptts` (`ptts` + `xn`, AVX2/FMA SIMD on `x86-64-v3`), embedding `english_7m_refl_2026-10` (4.3M FlowLM drifting + 2.6M Mimi decoder, packed in BF16 at ~13.1 MB), pure-Rust `tokenizer.json`, and 19 English voices (~9.6 MB). Requires only standard `libc`/`libm`.
- **True real-time streaming & low latency**: FlowLM generates latents concurrently with the Mimi decoder thread, pushing PCM to the audio sink from the very first decoded frame (~10 ms TTFB, ~22x real-time on an AMD Ryzen 5 5500U, supporting both `int8` `Q8_0` and `f32` inference).
- **19 natural English voices (24 kHz, 100% CC0 / CC BY 4.0)**:
  - Female (10): `Alba`, `Caro_Davy`, `Anna`, `Vera`, `Fantine`, `Eponine`, `Azelma`, `Mary`, `Jane`, `Eve`
  - Male (9): `Marius`, `Javert`, `Bill_Boerst`, `Peter_Yearsley`, `Stuart_Bell`, `Charles`, `Paul`, `George`, `Michael`
- **Drop-in `espeak-ng` replacement**: maps Speech Dispatcher `voice_type` (`FEMALE1..3`, `CHILD_FEMALE`, `MALE1..3`, `CHILD_MALE`), supports `rate` (`-100..100`) via pitch-preserving streaming WSOLA time-stretching, and cancels mid-sentence on `STOP`/`PAUSE`.
- **Configurable via `pocket.conf`**: toggle `quantize = true/false`, configure built-in text normalization (`normalize = en` with `normalize_rules = all` via `ptts::preprocess` by default, or `kitten` / `off`), tune `temperature`, `eos_threshold`, `threads`, or override `config_path` / `model_path` / `tokenizer_path` / `voices_dir` to run other Pocket TTS variants (`english_7m_2026-10`, `2M`, `18M`) or custom `.safetensors` voices.

## Shared Custom Pronunciation & Normalization Rules (`sd_pocket` & `sd_kitten`)

Both `sd_pocket` and `sd_kitten` automatically load shared custom replacement rules from `~/.config/speech-dispatcher/modules/tts_rules.conf` (and also support inline `[rules]` blocks inside `pocket.conf` / `kitten.conf`):

```ini
[rules]
k8s = Kubernetes                        # case-insensitive whole-word match
=Go = Go language                       # case-sensitive whole-word match
*-> = to                                # literal substring match
re:\bPR#(\d+)\b = pull request $1       # regex with capture groups
post:forty-two = forty two              # run AFTER built-in text normalizer
```

## `sd_kitten` (Embedded KittenTTS 2 Nano v2 17M — ONNX CPU)

- **Single self-contained binary (~24 MB)**: embeds `kitten_tts_2_nano_en.onnx` (int8, 17M params), `voices_en.npz` (10 voices at 24 kHz), `vocab.json`, and gzip-compressed CMU-Misaki lexicon (`cmu_misaki_us.tsv.gz`) running on CPU via ONNX Runtime (`libonnxruntime.so`) — no server, no Python, no `espeak-ng`.
- **10 natural English voices (24 kHz)**:
  - Female: `Eleanor`, `Martha`, `Serena`, `Iris`, `Grace`, `Edith`
  - Male: `Danny`, `Max`, `Otis`, `Vincent`
- **Drop-in `espeak-ng` replacement**: maps Speech Dispatcher `voice_type` (`FEMALE1..3`, `MALE1..3`, `CHILD_FEMALE`, `CHILD_MALE`) and native synthesis speed from `rate` (`-100..100`).
- **Sentence pipelining**: splits long text along sentence/clause boundaries (<= 350 phonemes/chunk) and synthesizes the next sentence in the background while the current one plays.
- **Configurable via `kitten.conf`**: customize `default_voice`, `threads`, `speed`, or point `model_path`/`voices_path` to external `int4` or other language builds.

## `sd_wyoming` & `sd_openai`

- **Multi-server auto-discovery & failover**: queries all configured servers in parallel on `INIT`, fails over in declaration order if an upstream fails before audio begins, and supports explicit `server:voice` routing, `prefix_mode` (`failover` | `duplicate` | `always`), and `language_filter`.
- **`sd_openai`**: supports both streaming raw `pcm` and `wav` (streaming RIFF/WAVE header parsing), automatic voice discovery via `GET /v1/audio/voices`, `api_key = env:OPENAI_API_KEY`, `rate` -> `speed` mapping, and custom `instructions`.

## Project Layout

```text
.
├── Cargo.toml
├── LICENSE-MIT
├── LICENSE-APACHE
├── THIRD_PARTY_NOTICES.md
├── assets/                    # Downloaded via scripts/fetch_*_model.sh (gitignored)
│   ├── kitten-tts-2-nano/     # KittenTTS 2 Nano ONNX int8 (17M), voices_en.npz, vocab.json, cmu_misaki_us.tsv.gz
│   └── pocket-tts-7m/         # Pocket TTS 7M REFL BF16 (13.1 MB), tokenizer.json, 19 voice .safetensors
├── config/
│   ├── wyoming.conf.example   # Multi-server config template for sd_wyoming
│   ├── openai.conf.example    # Multi-server config template for sd_openai
│   ├── kitten.conf.example    # Config template for sd_kitten
│   ├── pocket.conf.example    # Config template for sd_pocket
│   └── tts_rules.conf.example # Shared custom normalization/pronunciation rules (sd_pocket & sd_kitten)
├── scripts/
│   ├── install.sh             # Fetch assets (if missing), build, and install (all | wyoming | openai | kitten | pocket)
│   ├── fetch_kitten_model.sh  # Download & pack KittenTTS 2 Nano EN assets from Hugging Face
│   └── fetch_pocket_model.sh  # Download & pack Pocket TTS 7M REFL assets from Hugging Face
├── src/
│   ├── main.rs                # sd_wyoming binary
│   ├── bin/sd_openai.rs       # sd_openai binary
│   ├── bin/sd_kitten.rs       # sd_kitten binary (embedded KittenTTS 2 Nano)
│   ├── bin/sd_pocket.rs       # sd_pocket binary (embedded Pocket TTS 7M REFL)
│   ├── lib.rs
│   ├── backend.rs             # Shared TtsBackend trait
│   ├── protocol.rs            # Speech Dispatcher 0.12 protocol state machine
│   ├── audio.rs               # Persistent pw-play / paplay / aplay runner with instant kill
│   ├── pcm.rs                 # Streaming silence trimmer & micro-fade
│   ├── wav.rs                 # Streaming WAV/PCM demuxer & frame alignment
│   ├── ssml.rs                # SSML stripping, XML entity decoding, CHAR/KEY normalization
│   ├── text_rules.rs          # Shared custom pre/post normalization rules (word, literal, regex)
│   ├── logger.rs              # stderr / debug-file logger
│   ├── config.rs              # wyoming.conf parser
│   ├── wyoming.rs             # Wyoming TCP client
│   ├── registry.rs            # Multi-server voice registry & failover
│   ├── wyoming_backend.rs     # WyomingBackend: TtsBackend
│   ├── openai_config.rs       # openai.conf parser
│   ├── openai.rs              # OpenAiBackend: TtsBackend (HTTP/HTTPS streaming)
│   ├── kitten_config.rs       # kitten.conf parser
│   ├── kitten_g2p.rs          # Text normalizer + CMU-Misaki G2P + LTS fallback + tokenizer
│   ├── kitten.rs              # KittenBackend: TtsBackend (embedded ONNX Runtime)
│   ├── pocket_config.rs       # pocket.conf parser
│   ├── pocket_text.rs         # Text normalization & <=50-token sentence chunker for Pocket TTS
│   ├── pocket_model.rs        # Pocket TTS engine on xn-ptts (f32 / int8 Q8_0 + Mimi streaming)
│   └── pocket.rs              # PocketBackend: TtsBackend + streaming WSOLA time-stretcher
└── tests/
    ├── integration_tests.rs   # End-to-end sd_wyoming tests with mock TCP server
    ├── openai_tests.rs        # End-to-end sd_openai tests with mock HTTP server
    ├── kitten_tests.rs        # End-to-end sd_kitten tests with real KittenTTS 2 Nano model
    └── pocket_tests.rs        # End-to-end sd_pocket tests with real Pocket TTS 7M REFL model
```

## Build & Installation

> **Model weights notice**: Pretrained model weights (~46 MB total) are not committed to git. `./scripts/install.sh` **automatically downloads them from upstream Hugging Face repositories** if `assets/` is missing. If you build manually with `cargo build --release` or run `cargo test`, fetch the assets first:
>
> ```bash
> ./scripts/fetch_pocket_model.sh   # Fetch Pocket TTS 7M REFL + 19 English voices (CC0 / CC BY 4.0)
> ./scripts/fetch_kitten_model.sh   # Fetch KittenTTS 2 Nano EN + CMU-Misaki lexicon
> ./scripts/fetch_donglao_model.sh  # Fetch & optimize DongLao-TTS q8_0 + VI/EN sea-g2p + 14 voices
> ```

### Quick Install (auto-fetches missing models, builds, and installs)

```bash
./scripts/install.sh          # Install all 5 modules (wyoming, openai, kitten, pocket, donglao)
./scripts/install.sh donglao  # Install sd_donglao only
./scripts/install.sh pocket   # Install sd_pocket only
./scripts/install.sh kitten   # Install sd_kitten only
./scripts/install.sh wyoming  # Install sd_wyoming only
./scripts/install.sh openai   # Install sd_openai only
```

*(Note: `.cargo/config.toml` enables `x86-64-v3` AVX2/FMA kernels on x86_64. For older x86_64 CPUs without AVX2, build with `RUSTFLAGS="-C target-cpu=x86-64-v2"`.)*

### Register in `~/.config/speech-dispatcher/speechd.conf`

```conf
AddModule "donglao" "sd_donglao" "donglao.conf"
AddModule "pocket"  "sd_pocket"  "pocket.conf"
AddModule "kitten"  "sd_kitten"  "kitten.conf"
AddModule "wyoming" "sd_wyoming" "wyoming.conf"
AddModule "openai"  "sd_openai"  "openai.conf"

# Optional: use Pocket TTS 7M (EN) and DongLao-TTS (VI) as default system voices
DefaultModule pocket
LanguageDefaultModule "en" "pocket"
LanguageDefaultModule "vi" "donglao"
```

Restart Speech Dispatcher and test:

```bash
systemctl --user restart speech-dispatcher

# Test DongLao-TTS (offline Vietnamese + English, pure Rust)
spd-say -o donglao -L
spd-say -o donglao -l vi "Xin chào! DongLao TTS đang chạy hoàn toàn offline."
spd-say -o donglao -y an-duyen "Xin chào, let's start the meeting at nine."

# Test Pocket TTS 7M REFL (offline, 100% pure Rust)
spd-say -o pocket -L
spd-say -o pocket "Hello! Kyutai Pocket TTS 7M is now your system voice."
spd-say -o pocket -y Marius "This is Marius speaking with the embedded seven million model."
spd-say -o pocket -t male1 "Testing Speech Dispatcher voice type mapping."

# Test KittenTTS 2 Nano (offline, no server / no espeak-ng)
spd-say -o kitten -L
spd-say -o kitten "Hello! Kitten TTS Nano version two is now your system voice."
spd-say -o kitten -y Danny "This is Danny speaking with the embedded neural model."
spd-say -o kitten -t male1 "Testing Speech Dispatcher voice type mapping."

# Test Wyoming / OpenAI
spd-say -o wyoming -L
spd-say -o openai -L
```

## Testing & Debugging

Run the full unit and integration test suite:

```bash
cargo test --release
```

Run a module interactively in a terminal to inspect Speech Dispatcher protocol I/O:

```bash
./target/release/sd_pocket ~/.config/speech-dispatcher/modules/pocket.conf
./target/release/sd_kitten ~/.config/speech-dispatcher/modules/kitten.conf
```

## License & Credits

The Rust source code in this repository is dual-licensed under **MIT OR Apache-2.0** (see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE), Copyright © 2026 Bùi Khắc Tú / `bkt92`).

Third-party pretrained models, voices, and libraries are fetched from their upstream repositories and remain under their respective original licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete attributions, modification notices, and acceptable-use terms):

- **Kyutai Labs — Pocket TTS**: reference code from [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts) (**MIT**); `english_7m_refl_2026-10` weights from [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) (**CC BY 4.0**, subject to Kyutai's *Prohibited Use* terms); 19 English voices comprising 6 **CC0** voices (`Unmute Voice Donation`, `Voice-Zero`) and 13 **CC BY 4.0** voices (`Alba MacKenna`, `CSTR VCTK Corpus`).
- **`xn-ptts` & `xn`** (Gradium AI / Laurent Mazare & fork `gabrieldemarmiesse/xn-ptts`): **MIT OR Apache-2.0**.
- **KittenML — KittenTTS 2 Nano**: [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) (**Apache-2.0**), using the CMU Pronouncing Dictionary (**BSD-2-Clause**) & Misaki G2P (**Apache-2.0**).
