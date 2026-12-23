use sd_wyoming::audio::{ProcessAudioBackend, ProcessAudioOptions};
use sd_wyoming::donglao::{DongLaoBackend, EmbeddedDongLaoAssets, EmbeddedDongLaoVoice};
use sd_wyoming::donglao_config::DongLaoConfig;
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::run_protocol_with_backend;
use std::env;
use std::io::{self, BufReader};
use std::sync::Arc;

// 10 curated Vietnamese voices (4 North, 4 South, 2 Central; balanced female/male)
// + 4 curated English voices (2 female, 2 male) = 14 voices (~193.5 KiB total).
const EMBEDDED_VOICES: &[EmbeddedDongLaoVoice] = &[
    // Vietnamese - North (bac)
    EmbeddedDongLaoVoice {
        id: "bich-tinh",
        display_name: "bich-tinh",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../../assets/donglao-tts/voices/bich-tinh.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "anh-tram",
        display_name: "anh-tram",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../../assets/donglao-tts/voices/anh-tram.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "an-hoang",
        display_name: "an-hoang",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../../assets/donglao-tts/voices/an-hoang.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "anh-hien",
        display_name: "anh-hien",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../../assets/donglao-tts/voices/anh-hien.npy"),
    },
    // Vietnamese - South (nam)
    EmbeddedDongLaoVoice {
        id: "an-duyen",
        display_name: "an-duyen",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../../assets/donglao-tts/voices/an-duyen.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "cam-tu",
        display_name: "cam-tu",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../../assets/donglao-tts/voices/cam-tu.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "anh-trung",
        display_name: "anh-trung",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../../assets/donglao-tts/voices/anh-trung.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "hieu-tan",
        display_name: "hieu-tan",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../../assets/donglao-tts/voices/hieu-tan.npy"),
    },
    // Vietnamese - Central (trung)
    EmbeddedDongLaoVoice {
        id: "ha-ly",
        display_name: "ha-ly",
        short_lang: "vi",
        variant: "trung",
        npy: include_bytes!("../../assets/donglao-tts/voices/ha-ly.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "khoi-vi",
        display_name: "khoi-vi",
        short_lang: "vi",
        variant: "trung",
        npy: include_bytes!("../../assets/donglao-tts/voices/khoi-vi.npy"),
    },
    // English
    EmbeddedDongLaoVoice {
        id: "bella-irwin",
        display_name: "bella-irwin",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../../assets/donglao-tts/voices/bella-irwin.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "lucy-young",
        display_name: "lucy-young",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../../assets/donglao-tts/voices/lucy-young.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "ethan-vance",
        display_name: "ethan-vance",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../../assets/donglao-tts/voices/ethan-vance.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "isaac-turner",
        display_name: "isaac-turner",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../../assets/donglao-tts/voices/isaac-turner.npy"),
    },
];

const EMBEDDED_ASSETS: EmbeddedDongLaoAssets = EmbeddedDongLaoAssets {
    model_gguf: include_bytes!("../../assets/donglao-tts/student-q8_0.gguf"),
    g2p_dict_gz: include_bytes!("../../assets/donglao-tts/sea_g2p_vi_en.bin.gz"),
    voices: EMBEDDED_VOICES,
};

fn main() {
    let cli_config = env::args().nth(1);
    let config_path = DongLaoConfig::resolve_path(cli_config.as_deref());
    let config = DongLaoConfig::load_from_path(config_path.as_deref());

    let logger = Arc::new(Logger::with_name("sd_donglao", config.log_level));
    if let Some(ref p) = config_path {
        logger.info(&format!("using config file: {}", p.display()));
    } else {
        logger.info("no config file found; using embedded DongLao-TTS q8_0 defaults");
    }

    let audio = Arc::new(ProcessAudioBackend::with_options(ProcessAudioOptions {
        kind: config.audio_player,
        prebuffer_ms: config.prebuffer_ms,
        idle_timeout_ms: config.audio_idle_timeout_ms,
        trim_silence: config.trim_silence,
    }));
    let backend = Arc::new(DongLaoBackend::new(config, EMBEDDED_ASSETS));
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();

    run_protocol_with_backend(stdin, stdout, backend, audio, logger);
}
