use sd_wyoming::audio::{ProcessAudioBackend, ProcessAudioOptions};
use sd_wyoming::logger::Logger;
use sd_wyoming::pocket::{EmbeddedPocketAssets, EmbeddedPocketVoice, PocketBackend};
use sd_wyoming::pocket_config::PocketConfig;
use sd_wyoming::protocol::run_protocol_with_backend;
use std::env;
use std::io::{self, BufReader};
use std::sync::Arc;

const EMBEDDED_VOICES: &[EmbeddedPocketVoice] = &[
    // Female (10): Alba (CC-BY), Caro_Davy (CC0), Anna/Vera/Fantine/Eponine/Azelma/Mary/Jane/Eve (VCTK CC-BY)
    EmbeddedPocketVoice {
        key: "alba",
        display_name: "Alba",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/alba.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "caro_davy",
        display_name: "Caro_Davy",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/caro_davy.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "anna",
        display_name: "Anna",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/anna.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "vera",
        display_name: "Vera",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/vera.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "fantine",
        display_name: "Fantine",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/fantine.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "eponine",
        display_name: "Eponine",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/eponine.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "azelma",
        display_name: "Azelma",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/azelma.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "mary",
        display_name: "Mary",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/mary.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "jane",
        display_name: "Jane",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/jane.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "eve",
        display_name: "Eve",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/eve.safetensors"),
    },
    // Male (9): Marius/Javert/Bill_Boerst/Peter_Yearsley/Stuart_Bell (CC0), Charles/Paul/George/Michael (VCTK CC-BY)
    EmbeddedPocketVoice {
        key: "marius",
        display_name: "Marius",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/marius.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "javert",
        display_name: "Javert",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/javert.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "bill_boerst",
        display_name: "Bill_Boerst",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/bill_boerst.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "peter_yearsley",
        display_name: "Peter_Yearsley",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/peter_yearsley.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "stuart_bell",
        display_name: "Stuart_Bell",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/stuart_bell.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "charles",
        display_name: "Charles",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/charles.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "paul",
        display_name: "Paul",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/paul.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "george",
        display_name: "George",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/george.safetensors"),
    },
    EmbeddedPocketVoice {
        key: "michael",
        display_name: "Michael",
        safetensors: include_bytes!("../../assets/pocket-tts-7m/voices/michael.safetensors"),
    },
];

const EMBEDDED_ASSETS: EmbeddedPocketAssets = EmbeddedPocketAssets {
    model_safetensors: include_bytes!("../../assets/pocket-tts-7m/model.safetensors"),
    tokenizer_json: include_bytes!("../../assets/pocket-tts-7m/tokenizer.json"),
    voices: EMBEDDED_VOICES,
};

fn main() {
    let cli_config = env::args().nth(1);
    let config_path = PocketConfig::resolve_path(cli_config.as_deref());
    let config = PocketConfig::load_from_path(config_path.as_deref());

    let logger = Arc::new(Logger::with_name("sd_pocket", config.log_level));
    if let Some(ref p) = config_path {
        logger.info(&format!("using config file: {}", p.display()));
    } else {
        logger.info("no config file found; using embedded Pocket TTS 7M REFL defaults");
    }

    let audio = Arc::new(ProcessAudioBackend::with_options(ProcessAudioOptions {
        kind: config.audio_player,
        prebuffer_ms: config.prebuffer_ms,
        idle_timeout_ms: config.audio_idle_timeout_ms,
        trim_silence: config.trim_silence,
    }));
    let backend = Arc::new(PocketBackend::new(config, EMBEDDED_ASSETS));
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();

    run_protocol_with_backend(stdin, stdout, backend, audio, logger);
}
