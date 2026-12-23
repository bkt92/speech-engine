#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODULE_DIR="/usr/lib/speech-dispatcher-modules"
USER_CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/speech-dispatcher"

INSTALL_WYOMING=1
INSTALL_OPENAI=1
INSTALL_KITTEN=1
INSTALL_POCKET=1
INSTALL_DONGLAO=1

case "${1:-all}" in
    --wyoming|wyoming)
        INSTALL_OPENAI=0
        INSTALL_KITTEN=0
        INSTALL_POCKET=0
        INSTALL_DONGLAO=0
        ;;
    --openai|openai)
        INSTALL_WYOMING=0
        INSTALL_KITTEN=0
        INSTALL_POCKET=0
        INSTALL_DONGLAO=0
        ;;
    --kitten|kitten)
        INSTALL_WYOMING=0
        INSTALL_OPENAI=0
        INSTALL_POCKET=0
        INSTALL_DONGLAO=0
        ;;
    --pocket|pocket)
        INSTALL_WYOMING=0
        INSTALL_OPENAI=0
        INSTALL_KITTEN=0
        INSTALL_DONGLAO=0
        ;;
    --donglao|donglao)
        INSTALL_WYOMING=0
        INSTALL_OPENAI=0
        INSTALL_KITTEN=0
        INSTALL_POCKET=0
        ;;
    --all|all|"")
        ;;
    *)
        echo "Usage: $0 [all|wyoming|openai|kitten|pocket|donglao]" >&2
        exit 1
        ;;
esac

BUILD_BINS=()
if [[ "$INSTALL_WYOMING" -eq 1 ]]; then
    BUILD_BINS+=(--bin sd_wyoming)
fi
if [[ "$INSTALL_OPENAI" -eq 1 ]]; then
    BUILD_BINS+=(--bin sd_openai)
fi
if [[ "$INSTALL_KITTEN" -eq 1 ]]; then
    if [[ ! -f "$ROOT_DIR/assets/kitten-tts-2-nano/kitten_tts_2_nano_en.onnx" ]]; then
        echo "[0/3] Fetching KittenTTS 2 Nano assets from Hugging Face..."
        "$ROOT_DIR/scripts/fetch_kitten_model.sh"
    fi
    BUILD_BINS+=(--bin sd_kitten)
fi
if [[ "$INSTALL_POCKET" -eq 1 ]]; then
    if [[ ! -f "$ROOT_DIR/assets/pocket-tts-7m/model.safetensors" ]]; then
        echo "[0/3] Fetching Pocket TTS 7M REFL assets from Hugging Face..."
        "$ROOT_DIR/scripts/fetch_pocket_model.sh"
    fi
    BUILD_BINS+=(--bin sd_pocket)
fi
if [[ "$INSTALL_DONGLAO" -eq 1 ]]; then
    if [[ ! -f "$ROOT_DIR/assets/donglao-tts/student-q8_0.gguf" ]]; then
        echo "[0/3] Fetching DongLao-TTS student-q8_0 + VI/EN assets..."
        "$ROOT_DIR/scripts/fetch_donglao_model.sh"
    fi
    BUILD_BINS+=(--bin sd_donglao)
fi

echo "[1/3] Building release binaries..."
cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" "${BUILD_BINS[@]}"

mkdir -p "$USER_CONF_DIR/modules"

echo "[2/3] Installing binaries into $MODULE_DIR (requires sudo)..."
if [[ "$INSTALL_WYOMING" -eq 1 ]]; then
    sudo install -Dm755 "$ROOT_DIR/target/release/sd_wyoming" "$MODULE_DIR/sd_wyoming"
fi
if [[ "$INSTALL_OPENAI" -eq 1 ]]; then
    sudo install -Dm755 "$ROOT_DIR/target/release/sd_openai" "$MODULE_DIR/sd_openai"
fi
if [[ "$INSTALL_KITTEN" -eq 1 ]]; then
    sudo install -Dm755 "$ROOT_DIR/target/release/sd_kitten" "$MODULE_DIR/sd_kitten"
fi
if [[ "$INSTALL_POCKET" -eq 1 ]]; then
    sudo install -Dm755 "$ROOT_DIR/target/release/sd_pocket" "$MODULE_DIR/sd_pocket"
fi
if [[ "$INSTALL_DONGLAO" -eq 1 ]]; then
    sudo install -Dm755 "$ROOT_DIR/target/release/sd_donglao" "$MODULE_DIR/sd_donglao"
fi

echo "[3/3] Ensuring user config files exist..."
if [[ "$INSTALL_WYOMING" -eq 1 ]]; then
    WYOMING_CONF="$USER_CONF_DIR/modules/wyoming.conf"
    if [[ ! -f "$WYOMING_CONF" ]]; then
        cp "$ROOT_DIR/config/wyoming.conf.example" "$WYOMING_CONF"
        echo "Created $WYOMING_CONF"
    else
        echo "Kept existing $WYOMING_CONF"
    fi
fi

if [[ "$INSTALL_OPENAI" -eq 1 ]]; then
    OPENAI_CONF="$USER_CONF_DIR/modules/openai.conf"
    if [[ ! -f "$OPENAI_CONF" ]]; then
        cp "$ROOT_DIR/config/openai.conf.example" "$OPENAI_CONF"
        echo "Created $OPENAI_CONF"
    else
        echo "Kept existing $OPENAI_CONF"
    fi
fi

if [[ "$INSTALL_KITTEN" -eq 1 ]]; then
    KITTEN_CONF="$USER_CONF_DIR/modules/kitten.conf"
    if [[ ! -f "$KITTEN_CONF" ]]; then
        cp "$ROOT_DIR/config/kitten.conf.example" "$KITTEN_CONF"
        echo "Created $KITTEN_CONF"
    else
        echo "Kept existing $KITTEN_CONF"
    fi
fi

if [[ "$INSTALL_POCKET" -eq 1 ]]; then
    POCKET_CONF="$USER_CONF_DIR/modules/pocket.conf"
    if [[ ! -f "$POCKET_CONF" ]]; then
        cp "$ROOT_DIR/config/pocket.conf.example" "$POCKET_CONF"
        echo "Created $POCKET_CONF"
    else
        echo "Kept existing $POCKET_CONF"
    fi
fi

if [[ "$INSTALL_DONGLAO" -eq 1 ]]; then
    DONGLAO_CONF="$USER_CONF_DIR/modules/donglao.conf"
    if [[ ! -f "$DONGLAO_CONF" ]]; then
        cp "$ROOT_DIR/config/donglao.conf.example" "$DONGLAO_CONF"
        echo "Created $DONGLAO_CONF"
    else
        echo "Kept existing $DONGLAO_CONF"
    fi
fi

if [[ "$INSTALL_KITTEN" -eq 1 || "$INSTALL_POCKET" -eq 1 || "$INSTALL_DONGLAO" -eq 1 ]]; then
    RULES_CONF="$USER_CONF_DIR/modules/tts_rules.conf"
    if [[ ! -f "$RULES_CONF" ]]; then
        cp "$ROOT_DIR/config/tts_rules.conf.example" "$RULES_CONF"
        echo "Created $RULES_CONF"
    else
        echo "Kept existing $RULES_CONF"
    fi
fi

cat <<'EOF'

Hoàn tất cài đặt! Tiếp theo:
1. Thêm vào ~/.config/speech-dispatcher/speechd.conf:
     AddModule "wyoming" "sd_wyoming" "wyoming.conf"
     AddModule "openai"  "sd_openai"  "openai.conf"
     AddModule "kitten"  "sd_kitten"  "kitten.conf"
     AddModule "pocket"  "sd_pocket"  "pocket.conf"
     AddModule "donglao" "sd_donglao" "donglao.conf"

     # Chọn module mặc định (ví dụ dùng pocket hoặc kitten thay thế espeak-ng cho hệ thống):
     DefaultModule pocket
     LanguageDefaultModule "en" "pocket"
     LanguageDefaultModule "vi" "donglao"
2. Khởi động lại Speech Dispatcher:
     systemctl --user restart speech-dispatcher
3. Kiểm tra:
     spd-say -o donglao -L
     spd-say -o donglao -l vi "Xin chào! DongLao TTS đang chạy hoàn toàn offline."
     spd-say -o pocket  -L
     spd-say -o pocket  "Hello! Kyutai Pocket TTS 7M is running locally in pure Rust."
     spd-say -o kitten  -L
     spd-say -o wyoming -L
     spd-say -o openai  -L
EOF
