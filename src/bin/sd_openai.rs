use sd_wyoming::audio::{ProcessAudioBackend, ProcessAudioOptions};
use sd_wyoming::logger::Logger;
use sd_wyoming::openai::OpenAiBackend;
use sd_wyoming::openai_config::OpenAiConfig;
use sd_wyoming::protocol::run_protocol_with_backend;
use std::env;
use std::io::{self, BufReader};
use std::sync::Arc;

fn main() {
    let cli_config = env::args().nth(1);
    let config_path = OpenAiConfig::resolve_path(cli_config.as_deref());
    let config = OpenAiConfig::load_from_path(config_path.as_deref());

    let logger = Arc::new(Logger::with_name("sd_openai", config.log_level));
    if let Some(ref p) = config_path {
        logger.info(&format!("using config file: {}", p.display()));
    } else {
        logger.info("no config file found; using default OpenAI TTS server http://127.0.0.1:8880/v1");
    }

    let audio = Arc::new(ProcessAudioBackend::with_options(ProcessAudioOptions {
        kind: config.audio_player,
        prebuffer_ms: config.prebuffer_ms,
        idle_timeout_ms: config.audio_idle_timeout_ms,
        trim_silence: config.trim_silence,
    }));
    let backend = Arc::new(OpenAiBackend::new(config));
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();

    run_protocol_with_backend(stdin, stdout, backend, audio, logger);
}
