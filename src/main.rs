use sd_wyoming::audio::{ProcessAudioBackend, ProcessAudioOptions};
use sd_wyoming::config::Config;
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::run_protocol;
use std::env;
use std::io::{self, BufReader};
use std::sync::Arc;

fn main() {
    let cli_config = env::args().nth(1);
    let config_path = Config::resolve_path(cli_config.as_deref());
    let config = Config::load_from_path(config_path.as_deref());

    let logger = Arc::new(Logger::new(config.log_level));
    if let Some(ref p) = config_path {
        logger.info(&format!("using config file: {}", p.display()));
    } else {
        logger.info("no config file found; using default Wyoming server 127.0.0.1:10200");
    }

    let audio = Arc::new(ProcessAudioBackend::with_options(ProcessAudioOptions {
        kind: config.audio_player,
        prebuffer_ms: config.prebuffer_ms,
        idle_timeout_ms: config.audio_idle_timeout_ms,
        trim_silence: config.trim_silence,
    }));
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();

    run_protocol(stdin, stdout, config, audio, logger);
}
