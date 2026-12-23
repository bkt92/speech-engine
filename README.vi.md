# Native Speech Dispatcher Output Modules (`sd_wyoming`, `sd_openai`, `sd_kitten`, `sd_pocket` & `sd_donglao`)

> [English](README.md) | **Tiếng Việt**

Bộ native output module viết bằng Rust cho **Speech Dispatcher (0.12+)**, gồm 5 binary dùng chung lõi giao thức Speech Dispatcher và bộ phát âm thanh streaming:

1. **`sd_wyoming`** — Kết nối TCP trực tiếp tới một hoặc nhiều **Wyoming TTS server** (Piper, NGHI-TTS, v.v.).
2. **`sd_openai`** — Kết nối HTTP/HTTPS (thuần Rust `rustls` dùng trực tiếp kho chứng chỉ CA của hệ điều hành qua `rustls-native-certs`, tự cập nhật theo OS và hỗ trợ CA nội bộ) tới một hoặc nhiều **OpenAI-compatible TTS API** (`POST /v1/audio/speech`, hỗ trợ OpenAI chính thức, Kokoro-FastAPI, OpenedAI-Speech, Speaches, Edge-TTS-OpenAI, vLLM-Omni, v.v.).
3. **`sd_kitten`** — Module TTS **offline hoàn toàn, nhúng sẵn model `KittenML/kitten-tts-2-nano` (17M ONNX int8)** cùng 10 giọng đọc tiếng Anh 24 kHz và bộ G2P tiếng Anh tự chứa (từ điển CMU-Misaki 124.915 từ + chuẩn hóa số/ngày/giờ/tiền tệ/đơn vị + quy tắc hình thái/LTS), không cần server, không cần Python, không cần `espeak-ng` — phù hợp thay thế trực tiếp `espeak-ng` làm giọng đọc mặc định cho hệ thống Linux.
4. **`sd_pocket`** — Module TTS **offline 100% thuần Rust (`xn-ptts`), nhúng sẵn model `Kyutai Pocket TTS 7M REFL` (`english_7m_refl_2026-10`, 6.9M tham số)** cùng tokenizer và 19 giọng đọc tiếng Anh 24 kHz (100% CC0 / CC BY 4.0) — **không cần server, không cần Python, không cần `espeak-ng`, thậm chí không cần `libonnxruntime.so`**. Streaming thực theo từng frame 80 ms cho độ trễ đầu ra ~10 ms (~22x real-time trên CPU laptop).
5. **`sd_donglao`** — Module TTS **offline 100% thuần Rust cho tiếng Việt + tiếng Anh (code-switching)**, chạy trên runtime GGUF tối giản của `DongLaoAI/donglao-tts` (`src/donglao_rt/`) và `sea-g2p-rs`, nhúng sẵn **`student-q8_0.gguf` đã tối ưu (49.97 MiB)**, từ điển `sea-g2p` đã lọc chỉ giữ Việt + Anh (**14.43 MiB gzip**, tự giải nén 1 lần vào cache để `mmap`) và **14 giọng đọc 24 kHz (10 giọng Việt Bắc/Nam/Trung + 4 giọng Anh, ~193.5 KiB)**.

## Tính năng chung của cả 5 module

- **Tương thích đầy đủ giao thức Speech Dispatcher 0.12**: `INIT`, `AUDIO`, `LOGLEVEL`, `SET`, `LIST VOICES [lang [variant]]`, `SPEAK`, `CHAR`, `KEY`, `SOUND_ICON`, `STOP`, `PAUSE`, `DEBUG ON/OFF`, `QUIT`.
- **Ngắt tiếng tức thì (`STOP` / `PAUSE`)**:
  - Hủy ngay lập tức quá trình tổng hợp/kết nối và `kill()` tiến trình phát âm thanh (`pw-play` / `paplay` / `aplay`), phát đúng 1 mã `703 STOP` hoặc `704 PAUSED`.
- **Giữ luồng âm thanh mượt mà**: giữ tiến trình `pw-play`/`paplay` sống trong vài giây giữa các câu liên tiếp (`audio_idle_timeout_ms`) và cắt khoảng lặng thừa kèm micro-fade 5 ms (`trim_silence`).
- **Xử lý SSML chuẩn**: tự bỏ thẻ SSML (`<speak>`, `<break/>`...) và giải mã XML entities (`&amp;`, `&lt;`, `&quot;`, `&#39;`...).
- **Không rò rỉ log ra `stdout`**: toàn bộ log debug ghi ra `stderr` hoặc file log khi bật `DEBUG ON <path>`.

## Tính năng riêng của `sd_donglao` (DongLao-TTS v1 nhúng sẵn — Tiếng Việt + Tiếng Anh, thuần Rust)

- **1 binary tự chứa thuần Rust (~70 MB)**: không cần Python, không cần C++/ggml, không cần `libonnxruntime.so`, không cần `espeak-ng`. Tự chọn kernel AVX2/AVX-512 lúc chạy.
- **Tối ưu gọn nhẹ mà vẫn giữ chất lượng**:
  - `student-q8_0.gguf`: **60.41 MiB → 49.97 MiB (-17.3%)** bằng cách bỏ bảng `rope_cos`/`rope_sin` thừa (2.00 MiB F32, tự tính khi khởi động) và lượng tử hóa `dec.up0.weight` `F16 → Q8_0` (18.00 → 9.56 MiB, giữ **SNR waveform 53.9–56.0 dB**, tương quan `1.000`, tốc độ **~19.8x real-time** trên 4 luồng CPU). Giữ nguyên `head.*` và các lớp decoder nhỏ ở `F16` để tránh suy hao tự hồi quy.
  - `sea_g2p.bin`: loại bỏ bảng tiếng Thái và Indonesia (**59.92 MiB → 47.77 MiB Việt+Anh → 14.43 MiB gzip**), giữ nguyên 100% từ vựng Việt + Anh, tự giải nén 1 lần vào `~/.cache/speech-dispatcher/sd_donglao/` để `mmap`.
- **14 giọng đọc 24 kHz tuyển chọn (~193.5 KiB, mọi giọng đều đọc được song ngữ Việt-Anh)**:
  - Tiếng Việt — Bắc (4): `bich-tinh` (nữ, mặc định), `anh-tram` (nữ), `an-hoang` (nam), `anh-hien` (nam)
  - Tiếng Việt — Nam (4): `an-duyen` (nữ), `cam-tu` (nữ), `anh-trung` (nam), `hieu-tan` (nam)
  - Tiếng Việt — Trung (2): `ha-ly` (nữ), `khoi-vi` (nam)
  - Tiếng Anh (4): `bella-irwin` (nữ), `lucy-young` (nữ), `ethan-vance` (nam), `isaac-turner` (nam)
- **Tương thích drop-in Speech Dispatcher**: ánh xạ `voice_type` tự động theo ngôn ngữ (`vi`/`en`), điều chỉnh tốc độ `rate` bằng WSOLA giữ cao độ, hủy `STOP`/`PAUSE` tức thì ngay giữa câu, hỗ trợ `tts_rules.conf` dùng chung và tùy chọn ghi đè `model_path` / `g2p_dict_path` / `voices_dir` trong `donglao.conf`.

## Tính năng riêng của `sd_kitten` (KittenTTS 2 Nano v2 17M nhúng sẵn)

- **1 binary tự chứa hoàn toàn**: nhúng trực tiếp `kitten_tts_2_nano_en.onnx` (int8, 17M tham số), `voices_en.npz` (10 giọng đọc 24 kHz), `vocab.json`, từ điển CMU-Misaki nén gzip (`cmu_misaki_us.tsv.gz`) và ONNX Runtime CPU — không cần server, không cần file model rời, không phụ thuộc `espeak-ng`.
- **10 giọng đọc tiếng Anh tự nhiên (24 kHz)**:
  - Nữ: `Eleanor`, `Martha`, `Serena`, `Iris`, `Grace`, `Edith`
  - Nam: `Danny`, `Max`, `Otis`, `Vincent`
- **Tương thích drop-in thay thế `espeak-ng`**: tự động ánh xạ `voice_type` chuẩn của Speech Dispatcher (`FEMALE1..3`, `MALE1..3`, `CHILD_FEMALE`, `CHILD_MALE`) và tốc độ `rate` (`-100..100`) sang giọng và tốc độ tương ứng.
- **Độ trễ thấp & tách câu tự động**: văn bản dài tự động chia theo ranh giới câu (<= 350 phoneme/chunk) và phát streaming từng câu ngay khi tổng hợp xong.
- **Tùy biến linh hoạt qua `kitten.conf`**: chọn `default_voice`, số luồng CPU `threads`, tốc độ `speed`, hoặc tùy chọn trỏ `model_path`/`voices_path` ra file ngoài nếu muốn dùng bản `int4` hay ngôn ngữ khác.

## Tính năng riêng của `sd_pocket` (Kyutai Pocket TTS 7M REFL nhúng sẵn, thuần Rust)

- **1 binary tự chứa tuyệt đối (~29 MB, không cần cả `libonnxruntime.so`)**: xây dựng trực tiếp trên runtime thuần Rust `xn-ptts` (`ptts` + `xn`, AVX2/FMA SIMD), nhúng sẵn trọng số `english_7m_refl_2026-10` (6.9M tham số: 4.3M FlowLM drifting + 2.6M Mimi decoder, nén BF16 ~13.1 MB), `tokenizer.json` thuần Rust và toàn bộ 19 giọng đọc tiếng Anh 24 kHz (CC0 / CC BY 4.0).
- **Streaming thực theo từng frame & siêu nhanh trên CPU**: FlowLM sinh latent song song với luồng Mimi decode và đẩy PCM thẳng ra `pw-play`/`paplay` ngay từ khung âm đầu tiên (~10 ms TTFB, ~22x nhanh hơn thời gian thực trên Ryzen 5 5500U, hỗ trợ lượng tử hóa `int8` `Q8_0` hoặc `f32`).
- **19 giọng đọc tiếng Anh tự nhiên (24 kHz, 100% CC0 / CC BY 4.0)**:
  - Nữ (10): `Alba`, `Caro_Davy`, `Anna`, `Vera`, `Fantine`, `Eponine`, `Azelma`, `Mary`, `Jane`, `Eve`
  - Nam (9): `Marius`, `Javert`, `Bill_Boerst`, `Peter_Yearsley`, `Stuart_Bell`, `Charles`, `Paul`, `George`, `Michael`
- **Tương thích drop-in thay thế `espeak-ng`**: ánh xạ `voice_type` (`FEMALE1..3`, `CHILD_FEMALE`, `MALE1..3`, `CHILD_MALE`), hỗ trợ thay đổi tốc độ `rate` (`-100..100`) qua bộ giãn thời gian WSOLA giữ nguyên cao độ giọng, và cắt dừng `STOP`/`PAUSE` tức thì ngay giữa câu.
- **Mở rộng dễ dàng qua `pocket.conf`**: chọn `quantize = true/false`, bật chuẩn hóa văn bản (`normalize = en` + `normalize_rules = all` qua `ptts::preprocess` theo mặc định, hoặc `kitten` / `off`), chỉnh `temperature`, `eos_threshold`, `threads`, hoặc trỏ `model_path` / `config_path` / `voices_dir` ra ngoài để dùng bản `english_7m_2026-10`, `2M`, `18M` hoặc thêm file giọng `.safetensors` tùy thích.

## Custom Rule chuẩn hóa & phát âm dùng chung (`sd_pocket` & `sd_kitten`)

Cả `sd_pocket` lẫn `sd_kitten` đều tự động nạp file rule dùng chung tại `~/.config/speech-dispatcher/modules/tts_rules.conf` (và hỗ trợ thêm mục `[rules]` trực tiếp trong `pocket.conf` / `kitten.conf`):

```ini
[rules]
k8s = Kubernetes                        # khớp nguyên từ, không phân biệt hoa thường
=Go = Go language                       # khớp nguyên từ, phân biệt hoa thường
*-> = to                                # khớp chuỗi nguyên văn (ký hiệu, toán tử...)
re:\bPR#(\d+)\b = pull request $1       # regex có hỗ trợ nhóm bắt $1, $2
post:forty-two = forty two              # chạy SAU bộ chuẩn hóa tích hợp
```

## Tính năng riêng của `sd_wyoming` & `sd_openai`

- **Đa server + tự động pull giọng đọc + failover**: truy vấn song song khi `INIT`, tự failover theo thứ tự khai báo nếu server đầu lỗi trước khi phát âm thanh, hỗ trợ `tên_server:tên_giọng`, `prefix_mode` (`failover` | `duplicate` | `always`) và `language_filter`.
- **`sd_openai`**: hỗ trợ cả `response_format = pcm` lẫn `wav` (tự động parse RIFF/WAVE header trên dòng streaming), tự động pull giọng từ `GET /v1/audio/voices`, hỗ trợ `api_key = env:OPENAI_API_KEY`, ánh xạ `rate` -> `speed` và `instructions`.

## Cấu trúc dự án

```text
.
├── Cargo.toml
├── LICENSE-MIT
├── LICENSE-APACHE
├── THIRD_PARTY_NOTICES.md
├── assets/                    # Tải về qua scripts/fetch_*_model.sh (không commit vào git)
│   ├── kitten-tts-2-nano/     # Model ONNX int8 (17M), voices_en.npz, vocab.json, cmu_misaki_us.tsv.gz
│   └── pocket-tts-7m/         # Model Pocket TTS 7M REFL BF16 (13.1M), tokenizer.json, 19 giọng .safetensors
├── config/
│   ├── wyoming.conf.example   # Cấu hình mẫu đa server cho sd_wyoming
│   ├── openai.conf.example    # Cấu hình mẫu đa server cho sd_openai
│   ├── kitten.conf.example    # Cấu hình mẫu cho sd_kitten
│   ├── pocket.conf.example    # Cấu hình mẫu cho sd_pocket
│   └── tts_rules.conf.example # Custom rule chuẩn hóa/phát âm dùng chung (sd_pocket & sd_kitten)
├── scripts/
│   ├── install.sh             # Script build và cài đặt (all | wyoming | openai | kitten | pocket)
│   ├── fetch_kitten_model.sh  # Tải lại bộ assets KittenTTS 2 Nano EN từ Hugging Face
│   └── fetch_pocket_model.sh  # Tải & đóng gói bộ assets Pocket TTS 7M REFL từ Hugging Face
├── src/
│   ├── main.rs                # Binary sd_wyoming
│   ├── bin/sd_openai.rs       # Binary sd_openai
│   ├── bin/sd_kitten.rs       # Binary sd_kitten (nhúng sẵn model KittenTTS 2 Nano)
│   ├── bin/sd_pocket.rs       # Binary sd_pocket (nhúng sẵn model Pocket TTS 7M REFL)
│   ├── lib.rs
│   ├── backend.rs             # Trait TtsBackend dùng chung
│   ├── protocol.rs            # State machine giao thức Speech Dispatcher 0.12
│   ├── audio.rs               # Quản lý pw-play / paplay / aplay và kill tức thì
│   ├── pcm.rs                 # Streaming silence trimmer & micro-fade
│   ├── wav.rs                 # Streaming WAV/PCM demuxer & căn chỉnh frame
│   ├── ssml.rs                # Lọc SSML, decode XML entities, chuẩn hóa CHAR/KEY
│   ├── text_rules.rs          # Custom rule chuẩn hóa/phát âm dùng chung (từ, chuỗi, regex)
│   ├── logger.rs              # Logger ghi stderr / debug file
│   ├── config.rs              # Parser wyoming.conf
│   ├── wyoming.rs             # Wyoming TCP client
│   ├── registry.rs            # Voice registry & failover cho Wyoming
│   ├── wyoming_backend.rs     # WyomingBackend: TtsBackend
│   ├── openai_config.rs       # Parser openai.conf
│   ├── openai.rs              # OpenAiBackend: TtsBackend (HTTP/HTTPS streaming)
│   ├── kitten_config.rs       # Parser kitten.conf
│   ├── kitten_g2p.rs          # Text normalizer + CMU-Misaki G2P + LTS fallback + tokenizer
│   ├── kitten.rs              # KittenBackend: TtsBackend (ONNX Runtime embedded)
│   ├── pocket_config.rs       # Parser pocket.conf
│   ├── pocket_text.rs         # Chuẩn hóa văn bản & chia câu <=50 token cho Pocket TTS
│   ├── pocket_model.rs        # Engine Pocket TTS trên xn-ptts (f32 / int8 Q8_0 + Mimi streaming)
│   └── pocket.rs              # PocketBackend: TtsBackend + WSOLA time-stretch
└── tests/
    ├── integration_tests.rs   # Test end-to-end sd_wyoming với mock TCP server
    ├── openai_tests.rs        # Test end-to-end sd_openai với mock HTTP server
    ├── kitten_tests.rs        # Test end-to-end sd_kitten với model KittenTTS 2 Nano thật
    └── pocket_tests.rs        # Test end-to-end sd_pocket với model Pocket TTS 7M REFL thật
```

## Build và cài đặt

> **Lưu ý về file model**: Repo git không chứa sẵn trọng số model (~46 MB). Script `./scripts/install.sh` sẽ **tự động tải model từ repo gốc trên Hugging Face** nếu chưa có trong `assets/`. Nếu bạn muốn tự build thủ công bằng `cargo build --release` hoặc chạy `cargo test`, hãy tải assets trước:
>
> ```bash
> ./scripts/fetch_pocket_model.sh   # Tải Pocket TTS 7M REFL + 19 giọng tiếng Anh (CC0 / CC BY 4.0)
> ./scripts/fetch_kitten_model.sh   # Tải KittenTTS 2 Nano EN + từ điển CMU-Misaki
> ./scripts/fetch_donglao_model.sh  # Tải & tối ưu DongLao-TTS q8_0 + sea-g2p Việt/Anh + 14 giọng
> ```

### Cách nhanh (tự tải model nếu thiếu, build và cài đặt)

```bash
./scripts/install.sh          # Cài cả 5 module (wyoming, openai, kitten, pocket, donglao)
./scripts/install.sh donglao  # Chỉ cài sd_donglao
./scripts/install.sh pocket   # Chỉ cài sd_pocket
./scripts/install.sh kitten   # Chỉ cài sd_kitten
./scripts/install.sh wyoming  # Chỉ cài sd_wyoming
./scripts/install.sh openai   # Chỉ cài sd_openai
```

### Đăng ký trong `~/.config/speech-dispatcher/speechd.conf`

```conf
AddModule "donglao" "sd_donglao" "donglao.conf"
AddModule "pocket"  "sd_pocket"  "pocket.conf"
AddModule "kitten"  "sd_kitten"  "kitten.conf"
AddModule "wyoming" "sd_wyoming" "wyoming.conf"
AddModule "openai"  "sd_openai"  "openai.conf"

# Dùng Pocket TTS 7M (EN) và DongLao-TTS (VI) làm giọng mặc định của hệ thống:
DefaultModule pocket
LanguageDefaultModule "en" "pocket"
LanguageDefaultModule "vi" "donglao"
```

Khởi động lại và kiểm tra:

```bash
systemctl --user restart speech-dispatcher

# Kiểm tra DongLao-TTS (offline tiếng Việt + tiếng Anh, thuần Rust)
spd-say -o donglao -L
spd-say -o donglao -l vi "Xin chào! DongLao TTS đang chạy hoàn toàn offline."
spd-say -o donglao -y an-duyen "Xin chào, let's start the meeting at nine."

# Kiểm tra Pocket TTS 7M REFL (offline 100% thuần Rust)
spd-say -o pocket -L
spd-say -o pocket "Hello! Kyutai Pocket TTS 7M is now your system voice."
spd-say -o pocket -y Marius "This is Marius speaking with the embedded seven million model."
spd-say -o pocket -t male1 "Testing Speech Dispatcher voice type mapping."

# Kiểm tra KittenTTS 2 Nano (offline, không cần server / espeak-ng)
spd-say -o kitten -L
spd-say -o kitten "Hello! Kitten TTS Nano version two is now your system voice."
spd-say -o kitten -y Danny "This is Danny speaking with the embedded neural model."
spd-say -o kitten -t male1 "Testing Speech Dispatcher voice type mapping."

# Kiểm tra Wyoming / OpenAI
spd-say -o wyoming -L
spd-say -o openai -L
```

## Kiểm thử & Debug nhanh

Chạy toàn bộ unit & integration test:

```bash
cargo test --release
```

Chạy thử trực tiếp binary trong terminal:

```bash
./target/release/sd_pocket ~/.config/speech-dispatcher/modules/pocket.conf
./target/release/sd_kitten ~/.config/speech-dispatcher/modules/kitten.conf
```

## Giấy phép & Ghi nhận bản quyền (License & Credits)

Mã nguồn Rust của dự án này được phát hành theo giấy phép kép **MIT OR Apache-2.0** (xem [LICENSE-MIT](LICENSE-MIT) và [LICENSE-APACHE](LICENSE-APACHE), Copyright © 2026 Bùi Khắc Tú / `bkt92`).

Các model, giọng nói và thư viện bên thứ ba được tải về từ repo gốc và giữ nguyên giấy phép gốc của tác giả (chi tiết đầy đủ và ghi chú chỉnh sửa xem tại [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

- **Kyutai Labs — Pocket TTS**: mã nguồn tham chiếu [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts) (**MIT**); trọng số `english_7m_refl_2026-10` từ [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) (**CC BY 4.0**, kèm điều khoản *Prohibited Use* của Kyutai); 19 giọng tiếng Anh gồm 6 giọng **CC0** (`Unmute Voice Donation`, `Voice-Zero`) và 13 giọng **CC BY 4.0** (`Alba MacKenna`, `CSTR VCTK Corpus`).
- **`xn-ptts` & `xn`** (Gradium AI / Laurent Mazare & fork `gabrieldemarmiesse/xn-ptts`): **MIT OR Apache-2.0**.
- **KittenML — KittenTTS 2 Nano**: [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) (**Apache-2.0**), kết hợp từ điển CMU Pronouncing Dictionary (**BSD-2-Clause**) & Misaki G2P (**Apache-2.0**).
