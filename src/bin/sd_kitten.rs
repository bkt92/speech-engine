use sd_wyoming::audio::{ProcessAudioBackend, ProcessAudioOptions};
use sd_wyoming::kitten::{EmbeddedKittenAssets, KittenBackend};
use sd_wyoming::kitten_config::KittenConfig;
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::run_protocol_with_backend;
use std::env;
use std::io::{self, BufReader};
use std::sync::Arc;

const EMBEDDED_ASSETS: EmbeddedKittenAssets = EmbeddedKittenAssets {
    model_onnx: include_bytes!("../../assets/kitten-tts-2-nano/kitten_tts_2_nano_en.onnx"),
    voices_npz: include_bytes!("../../assets/kitten-tts-2-nano/voices_en.npz"),
    vocab_json: include_str!("../../assets/kitten-tts-2-nano/vocab.json"),
    lexicon_tsv_gz: include_bytes!("../../assets/kitten-tts-2-nano/cmu_misaki_us.tsv.gz"),
};

fn main() {
    let cli_config = env::args().nth(1);
    let config_path = KittenConfig::resolve_path(cli_config.as_deref());
    let config = KittenConfig::load_from_path(config_path.as_deref());

    let logger = Arc::new(Logger::with_name("sd_kitten", config.log_level));
    if let Some(ref p) = config_path {
        logger.info(&format!("using config file: {}", p.display()));
    } else {
        logger.info("no config file found; using embedded KittenTTS 2 Nano EN defaults");
    }

    let audio = Arc::new(ProcessAudioBackend::with_options(ProcessAudioOptions {
        kind: config.audio_player,
        prebuffer_ms: config.prebuffer_ms,
        idle_timeout_ms: config.audio_idle_timeout_ms,
        trim_silence: config.trim_silence,
    }));
    let backend = Arc::new(KittenBackend::new(config, EMBEDDED_ASSETS));
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();

    run_protocol_with_backend(stdin, stdout, backend, audio, logger);
}
