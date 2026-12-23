use sd_wyoming::audio::{AudioBackend, AudioError, AudioSink};
use sd_wyoming::backend::{SynthesisOutcome, TtsBackend};
use sd_wyoming::donglao::{DongLaoBackend, EmbeddedDongLaoAssets, EmbeddedDongLaoVoice, DONGLAO_SAMPLE_RATE};
use sd_wyoming::donglao_config::DongLaoConfig;
use sd_wyoming::logger::Logger;
use sd_wyoming::protocol::SpeechSettings;
use sd_wyoming::wyoming::AudioFormat;
use std::sync::{Arc, Mutex};

const TEST_VOICES: &[EmbeddedDongLaoVoice] = &[
    EmbeddedDongLaoVoice {
        id: "bich-tinh",
        display_name: "bich-tinh",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../assets/donglao-tts/voices/bich-tinh.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "an-duyen",
        display_name: "an-duyen",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../assets/donglao-tts/voices/an-duyen.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "ha-ly",
        display_name: "ha-ly",
        short_lang: "vi",
        variant: "trung",
        npy: include_bytes!("../assets/donglao-tts/voices/ha-ly.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "an-hoang",
        display_name: "an-hoang",
        short_lang: "vi",
        variant: "bac",
        npy: include_bytes!("../assets/donglao-tts/voices/an-hoang.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "anh-trung",
        display_name: "anh-trung",
        short_lang: "vi",
        variant: "nam",
        npy: include_bytes!("../assets/donglao-tts/voices/anh-trung.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "khoi-vi",
        display_name: "khoi-vi",
        short_lang: "vi",
        variant: "trung",
        npy: include_bytes!("../assets/donglao-tts/voices/khoi-vi.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "bella-irwin",
        display_name: "bella-irwin",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../assets/donglao-tts/voices/bella-irwin.npy"),
    },
    EmbeddedDongLaoVoice {
        id: "ethan-vance",
        display_name: "ethan-vance",
        short_lang: "en",
        variant: "none",
        npy: include_bytes!("../assets/donglao-tts/voices/ethan-vance.npy"),
    },
];

const TEST_ASSETS: EmbeddedDongLaoAssets = EmbeddedDongLaoAssets {
    model_gguf: include_bytes!("../assets/donglao-tts/student-q8_0.gguf"),
    g2p_dict_gz: include_bytes!("../assets/donglao-tts/sea_g2p_vi_en.bin.gz"),
    voices: TEST_VOICES,
};

struct RecordingAudio {
    format: Mutex<Option<AudioFormat>>,
    bytes: Arc<Mutex<Vec<u8>>>,
}

impl RecordingAudio {
    fn new() -> Self {
        Self {
            format: Mutex::new(None),
            bytes: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn total_bytes(&self) -> usize {
        self.bytes.lock().unwrap().len()
    }
}

struct RecordingSink {
    bytes: Arc<Mutex<Vec<u8>>>,
}

impl AudioSink for RecordingSink {
    fn write_pcm(&mut self, pcm: &[u8], is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if is_cancelled() {
            return Err(AudioError::Cancelled);
        }
        self.bytes.lock().unwrap().extend_from_slice(pcm);
        Ok(())
    }

    fn finish(self: Box<Self>, is_cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
        if is_cancelled() {
            return Err(AudioError::Cancelled);
        }
        Ok(())
    }
}

impl AudioBackend for RecordingAudio {
    fn open(&self, format: AudioFormat, _volume: i32) -> Result<Box<dyn AudioSink>, AudioError> {
        *self.format.lock().unwrap() = Some(format);
        Ok(Box::new(RecordingSink {
            bytes: Arc::clone(&self.bytes),
        }))
    }

    fn abort_active(&self) {}
}

#[test]
fn donglao_real_synthesis_vi_en_and_codeswitch() {
    let mut cfg = DongLaoConfig::default();
    cfg.disable_default_custom_rules = true;
    cfg.threads = 4;
    let backend = DongLaoBackend::new(cfg, TEST_ASSETS);
    let logger = Logger::with_name("test_donglao", 0);

    let summary = backend.discover(&logger);
    assert_eq!(summary.reachable_servers, 1);
    assert_eq!(summary.total_voices, TEST_VOICES.len());

    let vi_voices = backend.list_voices(Some("vi"), None);
    assert_eq!(vi_voices.len(), 6);
    let en_voices = backend.list_voices(Some("en"), None);
    assert_eq!(en_voices.len(), 2);
    let bac_voices = backend.list_voices(Some("vi"), Some("bac"));
    assert_eq!(bac_voices.len(), 2);

    // 1. Vietnamese sentence (North female default)
    let audio_vi = RecordingAudio::new();
    let mut settings = SpeechSettings::default();
    settings.language = Some("vi".to_string());
    let outcome = backend.synthesize_and_play(
        "Xin chào các bạn, hôm nay trời Hà Nội rất đẹp.",
        &settings,
        &|| false,
        &audio_vi,
        &logger,
    );
    assert_eq!(outcome, SynthesisOutcome::Completed);
    assert_eq!(
        *audio_vi.format.lock().unwrap(),
        Some(AudioFormat {
            rate: DONGLAO_SAMPLE_RATE,
            width: 2,
            channels: 1
        })
    );
    assert!(audio_vi.total_bytes() > DONGLAO_SAMPLE_RATE as usize); // > 0.5s audio

    // 2. Code-switching sentence (South female voice)
    let samples = backend
        .synthesize_samples(
            "Xin chào, let's start the meeting at nine.",
            Some("an-duyen"),
            1.0,
            &logger,
        )
        .expect("code-switch synthesis failed");
    assert!(samples.len() > DONGLAO_SAMPLE_RATE as usize);
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    assert!(rms > 0.01, "expected audible RMS energy, got {rms}");

    // 3. English sentence with language-aware voice_type mapping
    let audio_en = RecordingAudio::new();
    let mut en_settings = SpeechSettings::default();
    en_settings.language = Some("en".to_string());
    en_settings.voice_type = Some("MALE1".to_string());
    let en_outcome = backend.synthesize_and_play(
        "Hello! This is a quick test of the English voice.",
        &en_settings,
        &|| false,
        &audio_en,
        &logger,
    );
    assert_eq!(en_outcome, SynthesisOutcome::Completed);
    assert!(audio_en.total_bytes() > DONGLAO_SAMPLE_RATE as usize / 2);

    // 4. Instant cancellation check
    let audio_cancel = RecordingAudio::new();
    let cancel_outcome = backend.synthesize_and_play(
        "Câu này sẽ bị hủy ngay lập tức.",
        &settings,
        &|| true,
        &audio_cancel,
        &logger,
    );
    assert_eq!(cancel_outcome, SynthesisOutcome::Cancelled);
    assert_eq!(audio_cancel.total_bytes(), 0);
}
