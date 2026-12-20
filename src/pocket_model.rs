//! Core Pocket TTS inference engine built on `xn-ptts` (`ptts` + `xn`) and `tokenizers`.
//!
//! Supports both f32 (`xn::Unquantized<f32, xn::CpuDevice>`) and int8 (`xn::quantized::Q80F32`)
//! CPU backends, embedded BF16/F32 safetensors or GGUF weights, and both Kyutai KV-cache voice
//! states and `xn-ptts` voice embeddings.

use crate::kitten_g2p::normalize_english_text;
use crate::pocket_config::PocketNormalizeMode;
use crate::pocket_text::{
    prepare_text_prompt, split_into_best_sentences, PocketTextOptions, PocketTextTokenizer,
};
use crate::text_rules::CustomRules;
use ptts::flow_lm::{FlowLMState, FlowType, StepInput};
use ptts::preprocess::{Normalize as PttsNormalize, Rules as PttsRules};
use ptts::transformer::{LayerAttentionState, StreamingMHAState, StreamingTransformerState};
use ptts::tts_model::{TTSConfig, TTSModel, TTSState};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Mutex};
use xn::{BackendQ, Tensor, WithDTypeF};

/// Built-in YAML architecture config for `english_7m_refl_2026-10` (6.9M params: 4.3M FlowLM + 2.6M Mimi decoder).
pub const EMBEDDED_7M_REFL_YAML: &str = r#"
default_temperature: 0.3
default_eos_threshold: -1.0
replace_characters:
  '–': ','
  '—': ','
  '’': "'"
  '‘': "'"

flow_lm:
  insert_bos_before_voice: true
  dtype: float32
  flow:
    depth: 4
    dim: 192
    type: drifting
  transformer:
    d_model: 224
    hidden_scale: 1
    max_period: 10000
    num_heads: 8
    num_layers: 8
    attn_dim: 512
    num_kv_heads: 2
  lookup_table:
    dim: 224
    n_bins: 4000
    tokenizer: tokenizers
    tokenizer_path: tokenizer.json
    rank: 64
  z_dim: 64
mimi:
  dtype: float32
  sample_rate: 24000
  inner_dim: 32
  outer_dim: 128
  channels: 1
  frame_rate: 12.5
  seanet:
    dimension: 512
    channels: 1
    n_filters: 64
    n_residual_layers: 1
    ratios:
    - 6
    - 5
    - 4
    kernel_size: 7
    residual_kernel_size: 3
    last_kernel_size: 3
    dilation_base: 2
    pad_mode: constant
    compress: 2
  transformer:
    d_model: 512
    num_heads: 8
    num_layers: 2
    layer_scale: 0.01
    context: 250
    dim_feedforward: 2048
    input_dimension: 512
    output_dimensions:
    - 512
  quantizer:
    dimension: 32
    output_dimension: 128
  decoder_seanet:
    dimension: 128
    channels: 1
    n_filters: 32
    n_residual_layers: 1
    ratios:
    - 6
    - 5
    - 4
    kernel_size: 3
    residual_kernel_size: 3
    last_kernel_size: 3
    dilation_base: 2
    pad_mode: constant
    compress: 2
  decoder_transformer:
    d_model: 128
    num_heads: 4
    num_layers: 12
    layer_scale: 0.01
    context: 50
    dim_feedforward: 384
    input_dimension: 128
    output_dimensions:
    - 128
"#;

const SPEAKER_SINK: &str = "flow_lm.condition_provider.conditioners.speaker_wavs.sink";
const TOKENS_PER_SECOND_ESTIMATE: f64 = 3.0;
const GEN_SECONDS_PADDING: f64 = 2.0;
const MIN_FRAMES_BEFORE_EOS: usize = 6;
const DEFAULT_EOS_THRESHOLD: f32 = -4.0;

pub trait CpuBackend: BackendQ<B = xn::CpuDevice> {}
impl<Q: BackendQ<B = xn::CpuDevice>> CpuBackend for Q {}

#[derive(Debug, Clone, Deserialize)]
pub struct FlowConfig {
    pub dim: usize,
    pub depth: usize,
    #[serde(rename = "type", default)]
    pub kind: FlowType,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FlowLMTransformerConfig {
    pub hidden_scale: usize,
    pub max_period: f64,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub attn_dim: Option<usize>,
    #[serde(default)]
    pub num_kv_heads: Option<usize>,
    #[serde(default)]
    pub dim_feedforward: Option<usize>,
}

impl FlowLMTransformerConfig {
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads.unwrap_or(self.num_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.attn_dim.unwrap_or(self.d_model) / self.num_heads
    }

    pub fn dim_feedforward(&self) -> usize {
        self.dim_feedforward
            .unwrap_or(self.d_model * self.hidden_scale)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LookupTableConfig {
    pub dim: usize,
    pub n_bins: usize,
    #[serde(default)]
    pub rank: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FlowLMConfig {
    pub flow: FlowConfig,
    pub transformer: FlowLMTransformerConfig,
    pub lookup_table: LookupTableConfig,
    #[serde(default)]
    pub insert_bos_before_voice: bool,
    #[serde(default)]
    pub z_dim: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SEANetConfig {
    pub dimension: usize,
    pub channels: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub residual_kernel_size: usize,
    pub last_kernel_size: usize,
    pub dilation_base: usize,
    pub pad_mode: String,
    pub compress: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MimiTransformerConfig {
    pub d_model: usize,
    pub input_dimension: usize,
    pub output_dimensions: Vec<usize>,
    pub num_heads: usize,
    pub num_layers: usize,
    pub layer_scale: f64,
    pub context: usize,
    #[serde(default = "default_max_period")]
    pub max_period: f64,
    pub dim_feedforward: usize,
}

fn default_max_period() -> f64 {
    10000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizerConfig {
    pub dimension: usize,
    pub output_dimension: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MimiConfig {
    pub sample_rate: usize,
    pub channels: usize,
    pub frame_rate: f64,
    pub seanet: SEANetConfig,
    pub transformer: MimiTransformerConfig,
    pub quantizer: QuantizerConfig,
    #[serde(default)]
    pub inner_dim: Option<usize>,
    #[serde(default)]
    pub outer_dim: Option<usize>,
    #[serde(default)]
    pub decoder_seanet: Option<SEANetConfig>,
    #[serde(default)]
    pub decoder_transformer: Option<MimiTransformerConfig>,
}

impl MimiConfig {
    pub fn decoder_seanet(&self) -> &SEANetConfig {
        self.decoder_seanet.as_ref().unwrap_or(&self.seanet)
    }

    pub fn decoder_transformer(&self) -> &MimiTransformerConfig {
        self.decoder_transformer
            .as_ref()
            .unwrap_or(&self.transformer)
    }

    fn has_own_decoder(&self) -> bool {
        self.decoder_seanet.is_some() || self.decoder_transformer.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelYamlConfig {
    pub flow_lm: FlowLMConfig,
    pub mimi: MimiConfig,
    #[serde(default)]
    pub pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    pub remove_semicolons: bool,
    #[serde(default = "default_true")]
    pub append_terminal_punctuation: bool,
    #[serde(default = "default_true")]
    pub capitalize_first_letter: bool,
    #[serde(default)]
    pub replace_characters: BTreeMap<String, Option<String>>,
    #[serde(default)]
    pub model_recommended_frames_after_eos: Option<usize>,
    #[serde(default = "default_temperature")]
    pub default_temperature: f32,
    #[serde(default = "default_eos_threshold")]
    pub default_eos_threshold: f32,
}

fn default_true() -> bool {
    true
}

fn default_temperature() -> f32 {
    0.3
}

fn default_eos_threshold() -> f32 {
    DEFAULT_EOS_THRESHOLD
}

impl ModelYamlConfig {
    pub fn parse(yaml: &str) -> Result<Self, String> {
        let cfg: Self = serde_yaml::from_str(yaml)
            .map_err(|e| format!("failed to parse Pocket TTS YAML config: {}", e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        let mimi = &self.mimi;
        let dec_dim = mimi.decoder_seanet().dimension;
        if mimi.outer_dim.map_or(false, |d| d != dec_dim) {
            return Err("mimi.outer_dim must match decoder seanet dimension".to_string());
        }
        if mimi.channels != 1 || mimi.seanet.channels != 1 || mimi.decoder_seanet().channels != 1 {
            return Err("only mono Mimi models are supported".to_string());
        }
        if mimi.decoder_seanet().ratios != mimi.seanet.ratios {
            return Err("mimi.decoder_seanet.ratios must match mimi.seanet.ratios".to_string());
        }
        for key in self.replace_characters.keys() {
            if key.chars().count() != 1 {
                return Err(format!(
                    "replace_characters keys must be single chars, got {:?}",
                    key
                ));
            }
        }
        Ok(())
    }

    pub fn text_options(&self) -> PocketTextOptions {
        let replace_characters = self
            .replace_characters
            .iter()
            .filter_map(|(k, v)| {
                k.chars()
                    .next()
                    .map(|c| (c, v.clone().unwrap_or_default()))
            })
            .collect();
        PocketTextOptions {
            pad_with_spaces_for_short_inputs: self.pad_with_spaces_for_short_inputs,
            remove_semicolons: self.remove_semicolons,
            append_terminal_punctuation: self.append_terminal_punctuation,
            capitalize_first_letter: self.capitalize_first_letter,
            replace_characters,
        }
    }

    fn mimi_to_ptts(
        &self,
        seanet: &SEANetConfig,
        transformer: &MimiTransformerConfig,
    ) -> serde_json::Value {
        let mimi = &self.mimi;
        serde_json::json!({
            "channels": mimi.channels,
            "sample_rate": mimi.sample_rate,
            "frame_rate": mimi.frame_rate,
            "dimension": seanet.dimension,
            "quantizer_dimension": mimi.quantizer.dimension,
            "quantizer_output_dimension": mimi.quantizer.output_dimension,
            "n_filters": seanet.n_filters,
            "n_residual_layers": seanet.n_residual_layers,
            "ratios": seanet.ratios,
            "kernel_size": seanet.kernel_size,
            "last_kernel_size": seanet.last_kernel_size,
            "residual_kernel_size": seanet.residual_kernel_size,
            "dilation_base": seanet.dilation_base,
            "compress": seanet.compress,
            "transformer_d_model": transformer.d_model,
            "transformer_num_heads": transformer.num_heads,
            "transformer_num_layers": transformer.num_layers,
            "transformer_layer_scale": transformer.layer_scale,
            "transformer_context": transformer.context.saturating_sub(1),
            "transformer_max_period": transformer.max_period,
            "transformer_dim_feedforward": transformer.dim_feedforward,
            "downsample_channel_wise": false,
            "inner_dim": mimi.inner_dim,
        })
    }

    pub fn to_ptts(&self, decode_steps: usize, eos_threshold: f32) -> Result<TTSConfig, String> {
        let flow_lm = &self.flow_lm;
        let mimi = &self.mimi;
        let mut config = serde_json::json!({
            "flow_lm": {
                "d_model": flow_lm.transformer.d_model,
                "num_heads": flow_lm.transformer.num_heads,
                "num_layers": flow_lm.transformer.num_layers,
                "dim_feedforward": flow_lm.transformer.dim_feedforward(),
                "max_period": flow_lm.transformer.max_period,
                "n_bins": flow_lm.lookup_table.n_bins,
                "lut_dim": flow_lm.lookup_table.dim,
                "flow_dim": flow_lm.flow.dim,
                "flow_depth": flow_lm.flow.depth,
                "ldim": mimi.quantizer.dimension,
                "flow_type": flow_lm.flow.kind,
                "z_dim": flow_lm.z_dim,
                "attn_dim": flow_lm.transformer.attn_dim,
                "num_kv_heads": flow_lm.transformer.num_kv_heads,
                "lut_rank": flow_lm.lookup_table.rank,
            },
            "mimi": self.mimi_to_ptts(mimi.decoder_seanet(), mimi.decoder_transformer()),
            "lsd_decode_steps": decode_steps,
            "eos_threshold": eos_threshold,
            "model_id": null,
        });
        if mimi.has_own_decoder() {
            config["speaker_mimi"] = serde_json::json!({
                "prefix": "mimi",
                "mimi": self.mimi_to_ptts(&mimi.seanet, &mimi.transformer),
            });
        }
        if flow_lm.insert_bos_before_voice {
            config["prefix_sinks"] = serde_json::json!({ "speaker_wavs": {} });
            config["cfg_null_audio_empty"] = serde_json::json!(true);
        }
        serde_json::from_value(config)
            .map_err(|e| format!("failed to build xn-ptts TTSConfig: {}", e))
    }
}

/// Pure-Rust Hugging Face `tokenizer.json` wrapper implementing both `PocketTextTokenizer` and `ptts::Tokenizer`.
pub struct PocketTokenizer {
    inner: tokenizers::Tokenizer,
}

impl PocketTokenizer {
    pub fn from_bytes(bytes: &[u8], expected_bins: usize) -> Result<Self, String> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| format!("failed to load tokenizer.json from bytes: {}", e))?;
        let vocab_size = inner.get_vocab_size(true);
        if vocab_size != expected_bins {
            return Err(format!(
                "tokenizer vocab size {} does not match config n_bins {}",
                vocab_size, expected_bins
            ));
        }
        Ok(Self { inner })
    }

    pub fn from_file(path: &Path, expected_bins: usize) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read tokenizer '{}': {}", path.display(), e))?;
        Self::from_bytes(&raw, expected_bins)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let enc = self
            .inner
            .encode(text, true)
            .map_err(|e| format!("tokenizer encode failed: {}", e))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.inner
            .decode(ids, true)
            .map_err(|e| format!("tokenizer decode failed: {}", e))
    }
}

impl PocketTextTokenizer for PocketTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        PocketTokenizer::encode(self, text)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        PocketTokenizer::decode(self, tokens)
    }
}

struct SharedPttsTokenizer(Arc<PocketTokenizer>);

impl ptts::Tokenizer for SharedPttsTokenizer {
    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        self.0.encode(text).map_err(xn::Error::msg)
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.0.decode(tokens).map_err(xn::Error::msg)
    }
}

/// Gaussian noise generator matching `kyutai-labs/pocket-tts/rust/src/rng.rs`.
struct NoiseRng {
    rng: rand::rngs::StdRng,
    normal: Normal<f32>,
    clamp: Option<f32>,
}

impl NoiseRng {
    fn new(seed: u64, temperature: f32, clamp: Option<f32>) -> Result<Self, String> {
        let normal = Normal::new(0.0, temperature.max(0.0).sqrt())
            .map_err(|e| format!("invalid temperature {}: {}", temperature, e))?;
        Ok(Self {
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            normal,
            clamp,
        })
    }

    fn draw(&mut self) -> f32 {
        let Some(clamp) = self.clamp else {
            return self.normal.sample(&mut self.rng);
        };
        if clamp <= 0.0 || self.normal.std_dev() == 0.0 {
            return 0.0;
        }
        for _ in 0..10_000 {
            let value = self.normal.sample(&mut self.rng);
            if value.abs() <= clamp {
                return value;
            }
        }
        rand::Rng::random_range(&mut self.rng, -clamp..=clamp)
    }
}

impl ptts::flow_lm::Rng for NoiseRng {
    fn sample(&mut self) -> f32 {
        self.draw()
    }
}

/// Remap Kyutai Pocket TTS checkpoint tensor names to `xn-ptts` names.
fn remap_key(name: &str) -> Option<String> {
    let name = ptts::loader::remap_key(name)?;
    if name == "flow_lm.bos_before_voice" {
        return Some(SPEAKER_SINK.to_string());
    }
    Some(name)
}

/// Weights source: either embedded static bytes or a path on disk.
pub enum WeightsSource<'a> {
    Bytes(&'a [u8]),
    File(&'a Path),
}

fn load_vb(source: WeightsSource<'_>) -> Result<xn::nn::VB<xn::CpuDevice>, String> {
    match source {
        WeightsSource::Bytes(bytes) => {
            let is_gguf = bytes.len() >= 4 && &bytes[..4] == b"GGUF";
            if is_gguf {
                xn::nn::VB::load_gguf_with_key_map(
                    std::io::Cursor::new(bytes.to_vec()),
                    xn::CPU,
                    remap_key,
                )
                .map_err(|e| format!("failed to load embedded GGUF weights: {}", e))
            } else {
                xn::nn::VB::from_bytes_with_key_map(vec![bytes.to_vec()], xn::CPU, remap_key)
                    .map_err(|e| format!("failed to load embedded safetensors weights: {}", e))
            }
        }
        WeightsSource::File(path) => {
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .map_or(false, |ext| ext.eq_ignore_ascii_case("gguf"));
            if is_gguf {
                let file = fs::File::open(path)
                    .map_err(|e| format!("cannot open '{}': {}", path.display(), e))?;
                xn::nn::VB::load_gguf_with_key_map(BufReader::new(file), xn::CPU, remap_key)
                    .map_err(|e| format!("failed to load GGUF '{}': {}", path.display(), e))
            } else {
                xn::nn::VB::load_with_key_map(&[path], xn::CPU, remap_key)
                    .map_err(|e| format!("failed to load safetensors '{}': {}", path.display(), e))
            }
        }
    }
}

/// Runtime synthesis hyperparameters and text normalization policy.
#[derive(Clone, Debug)]
pub struct ModelLoadParams {
    pub temperature: Option<f32>,
    pub eos_threshold: Option<f32>,
    pub noise_clamp: Option<f32>,
    pub seed: u64,
    pub normalize: PocketNormalizeMode,
    pub normalize_rules: PttsRules,
    pub custom_rules: CustomRules,
}

/// Normalize text for Pocket TTS using pre-rules -> built-in normalizer (`ptts::preprocess` or `kitten`) -> post-rules.
pub fn normalize_for_pocket(
    text: &str,
    mode: PocketNormalizeMode,
    ptts_rules: PttsRules,
    custom_rules: &CustomRules,
) -> String {
    let pre = custom_rules.apply_pre(text);
    let mid = match mode {
        PocketNormalizeMode::Ptts(lang) => PttsNormalize::for_lang(lang)
            .with_rules(ptts_rules)
            .apply(&pre)
            .into_owned(),
        PocketNormalizeMode::Kitten => normalize_english_text(&pre),
        PocketNormalizeMode::Off => pre,
    };
    custom_rules.apply_post(&mid)
}

/// Error returned by streaming generation callback.
#[derive(Debug)]
pub enum StreamError {
    Cancelled,
    Other(String),
}

/// Precomputed FlowLM attention KV-cache state for a single voice.
pub struct VoiceState<Q: CpuBackend> {
    transformer_state: StreamingTransformerState<Q::T, Q::B>,
}

impl<Q: CpuBackend> VoiceState<Q> {
    pub fn len(&self) -> usize {
        match self.transformer_state.layer_states.first() {
            Some(LayerAttentionState::FlowLm(state)) => state.current_end,
            _ => 0,
        }
    }
}

/// Concrete Pocket TTS model parameterized by CPU weight quantization `Q`.
pub struct PocketModel<Q: CpuBackend> {
    yaml_cfg: ModelYamlConfig,
    model: TTSModel<Q>,
    tokenizer: Arc<PocketTokenizer>,
    text_options: PocketTextOptions,
    normalize_mode: PocketNormalizeMode,
    normalize_rules: PttsRules,
    custom_rules: CustomRules,
    rng: Mutex<NoiseRng>,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    voice_cache: Mutex<HashMap<String, Arc<VoiceState<Q>>>>,
}

impl<Q: CpuBackend> PocketModel<Q> {
    pub fn load(
        yaml_cfg: ModelYamlConfig,
        weights: WeightsSource<'_>,
        tokenizer: Arc<PocketTokenizer>,
        params: ModelLoadParams,
    ) -> Result<Self, String> {
        let decode_steps = match yaml_cfg.flow_lm.flow.kind {
            FlowType::Drifting | FlowType::Pointwise => 1,
            FlowType::Lsd | FlowType::FlowMatching => 1,
        };
        let eos_threshold = params
            .eos_threshold
            .unwrap_or(yaml_cfg.default_eos_threshold);
        let ptts_cfg = yaml_cfg.to_ptts(decode_steps, eos_threshold)?;
        let vb = load_vb(weights)?;
        let model = TTSModel::<Q>::load(
            &vb.root(),
            Box::new(SharedPttsTokenizer(Arc::clone(&tokenizer))),
            &ptts_cfg,
            &HashMap::new(),
        )
        .map_err(|e| format!("failed to initialize xn-ptts TTSModel: {}", e))?;

        let temperature = params.temperature.unwrap_or(yaml_cfg.default_temperature);
        let rng = NoiseRng::new(params.seed, temperature, params.noise_clamp)?;
        let text_options = yaml_cfg.text_options();
        let tr = &yaml_cfg.flow_lm.transformer;

        Ok(Self {
            num_layers: tr.num_layers,
            num_kv_heads: tr.num_kv_heads(),
            head_dim: tr.head_dim(),
            yaml_cfg,
            model,
            tokenizer,
            text_options,
            normalize_mode: params.normalize,
            normalize_rules: params.normalize_rules,
            custom_rules: params.custom_rules,
            rng: Mutex::new(rng),
            voice_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.yaml_cfg.mimi.sample_rate as u32
    }

    pub fn get_or_load_voice(
        &self,
        voice_key: &str,
        bytes: &[u8],
    ) -> Result<Arc<VoiceState<Q>>, String> {
        {
            let cache = self.voice_cache.lock().unwrap();
            if let Some(vs) = cache.get(voice_key) {
                return Ok(Arc::clone(vs));
            }
        }
        let state = Arc::new(self.parse_voice_bytes(bytes, voice_key)?);
        let mut cache = self.voice_cache.lock().unwrap();
        cache.insert(voice_key.to_string(), Arc::clone(&state));
        Ok(state)
    }

    /// Load either a Kyutai KV-cache `.safetensors` or an `xn-ptts` embedding `.safetensors`.
    fn parse_voice_bytes(&self, bytes: &[u8], label: &str) -> Result<VoiceState<Q>, String> {
        let parsed = SafetensorsSlice::parse(bytes, label)?;
        if parsed
            .tensors
            .contains_key("transformer.layers.0.self_attn/cache")
        {
            return self.import_kv_cache_state(&parsed, label);
        }

        // Fallback: xn-ptts `emb` / `audio_prompt` / `speaker_wavs` voice embedding
        let emb_f32 = ptts::loader::load_voice_emb_from_bytes(
            bytes,
            None,
            self.model.speaker_proj(),
            self.model.device(),
        )
        .map_err(|e| format!("failed to load voice embedding '{}': {}", label, e))?;
        let emb_q = emb_f32
            .to::<Q::T>()
            .map_err(|e| format!("failed to cast voice embedding '{}': {}", label, e))?;
        let frames = emb_q
            .dim(1usize)
            .map_err(|e| format!("invalid voice embedding dims for '{}': {}", label, e))?;
        let mut state = self
            .model
            .init_flow_lm_state(1, self.model.voice_prompt_len(frames))
            .map_err(|e| format!("failed to init FlowLM state for '{}': {}", label, e))?;
        self.model
            .prompt_audio(&mut state, &emb_q)
            .map_err(|e| format!("failed to prompt voice '{}': {}", label, e))?;
        Ok(VoiceState {
            transformer_state: state.flow_lm_state.transformer_state,
        })
    }

    fn import_kv_cache_state(
        &self,
        file: &SafetensorsSlice<'_>,
        label: &str,
    ) -> Result<VoiceState<Q>, String> {
        let mut layer_states = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let module = format!("transformer.layers.{}.self_attn", i);
            let cache_name = format!("{}/cache", module);
            let (cache, shape) = file.read_f32(&cache_name)?;
            if shape.len() != 5 || shape[0] != 2 {
                return Err(format!(
                    "voice '{}' tensor {} has shape {:?}, expected [2, 1, T, {}, {}]",
                    label, cache_name, shape, self.num_kv_heads, self.head_dim
                ));
            }
            let (b, capacity, h, d) = (shape[1], shape[2], shape[3], shape[4]);
            if b != 1 || h != self.num_kv_heads || d != self.head_dim {
                return Err(format!(
                    "voice '{}' tensor {} has shape {:?}, model needs [2, 1, _, {}, {}]",
                    label, cache_name, shape, self.num_kv_heads, self.head_dim
                ));
            }

            let offset_name = format!("{}/offset", module);
            let current_end_name = format!("{}/current_end", module);
            let used = if file.tensors.contains_key(&offset_name) {
                file.read_i64(&offset_name)?
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize
            } else if let Some(info) = file.tensors.get(&current_end_name) {
                info.shape.first().copied().unwrap_or(0)
            } else {
                capacity
            };
            if used > capacity {
                return Err(format!(
                    "voice '{}' offset {} exceeds cache capacity {}",
                    label, used, capacity
                ));
            }

            let per_pos = h * d;
            let plane = capacity * per_pos;
            let slice_to_tensor = |start: usize| -> Result<Tensor<Q::T, Q::B>, String> {
                let data: Vec<Q::T> = cache[start..start + used * per_pos]
                    .iter()
                    .map(|&v| Q::T::from_f32(v))
                    .collect();
                Tensor::from_vec(data, (1, used, h, d), self.model.device())
                    .map_err(|e| format!("failed to build KV cache tensor: {}", e))
            };

            layer_states.push(LayerAttentionState::FlowLm(StreamingMHAState {
                k_cache: slice_to_tensor(0)?,
                v_cache: slice_to_tensor(plane)?,
                current_end: used,
            }));
        }
        Ok(VoiceState {
            transformer_state: StreamingTransformerState { layer_states },
        })
    }

    fn estimate_max_gen_len(&self, token_count: usize) -> usize {
        let gen_len_sec = token_count as f64 / TOKENS_PER_SECOND_ESTIMATE + GEN_SECONDS_PADDING;
        (gen_len_sec * self.yaml_cfg.mimi.frame_rate).ceil() as usize
    }

    /// Stream audio chunks for `text` using `voice`, checking `is_cancelled` at every step.
    pub fn generate_audio_stream(
        &self,
        voice: &VoiceState<Q>,
        text: &str,
        max_tokens: usize,
        frames_after_eos: Option<usize>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<(), StreamError> + Send),
    ) -> Result<(), StreamError> {
        let normalized = normalize_for_pocket(
            text,
            self.normalize_mode,
            self.normalize_rules,
            &self.custom_rules,
        );
        if normalized.trim().is_empty() {
            return Ok(());
        }

        let frames_after_eos =
            frames_after_eos.or(self.yaml_cfg.model_recommended_frames_after_eos);
        let chunks = split_into_best_sentences(
            self.tokenizer.as_ref(),
            &normalized,
            max_tokens,
            &self.text_options,
        )
        .map_err(StreamError::Other)?;

        for chunk in chunks {
            if is_cancelled() {
                return Err(StreamError::Cancelled);
            }
            let (prepared, frames_guess) =
                prepare_text_prompt(&chunk, &self.text_options).map_err(StreamError::Other)?;
            let frames = frames_after_eos.unwrap_or(frames_guess + 2);
            self.generate_short_text(voice, &prepared, frames, is_cancelled, on_chunk)?;
        }
        Ok(())
    }

    fn generate_short_text(
        &self,
        voice: &VoiceState<Q>,
        text: &str,
        frames_after_eos: usize,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<(), StreamError> + Send),
    ) -> Result<(), StreamError> {
        let tokens = self.tokenizer.encode(text).map_err(StreamError::Other)?;
        if tokens.is_empty() {
            return Ok(());
        }
        let max_gen_len = self.estimate_max_gen_len(tokens.len());
        let seq_budget = voice.len() + tokens.len() + max_gen_len;
        let transformer_state = voice
            .transformer_state
            .with_seq_budget(seq_budget)
            .map_err(|e| StreamError::Other(format!("failed to allocate seq budget: {}", e)))?;
        let mut state = TTSState {
            flow_lm_state: FlowLMState {
                transformer_state,
                conditions: None,
            },
        };

        if is_cancelled() {
            return Err(StreamError::Cancelled);
        }

        self.model
            .prompt_text(&mut state, &tokens)
            .map_err(|e| StreamError::Other(format!("FlowLM prompt_text failed: {}", e)))?;

        if is_cancelled() {
            return Err(StreamError::Cancelled);
        }

        let stop_flag = AtomicBool::new(false);
        let (latent_tx, latent_rx) = std::sync::mpsc::channel::<Option<Tensor<Q::T, Q::B>>>();

        let (gen_res, dec_res) = std::thread::scope(|s| {
            let stop_ref = &stop_flag;
            let decoder = s.spawn(move || {
                let res = self.decode_worker(latent_rx, is_cancelled, stop_ref, on_chunk);
                if res.is_err() {
                    stop_ref.store(true, Ordering::SeqCst);
                }
                res
            });

            let gen_res = self.autoregressive_generation(
                &mut state,
                max_gen_len,
                frames_after_eos,
                &latent_tx,
                is_cancelled,
                &stop_flag,
            );
            let _ = latent_tx.send(None);
            let dec_res = decoder
                .join()
                .unwrap_or_else(|_| Err(StreamError::Other("Mimi decoder thread panicked".into())));
            (gen_res, dec_res)
        });

        match (gen_res, dec_res) {
            (Err(StreamError::Cancelled), _) | (_, Err(StreamError::Cancelled)) => {
                Err(StreamError::Cancelled)
            }
            (Err(e), _) | (_, Err(e)) => Err(e),
            (Ok(()), Ok(())) => Ok(()),
        }
    }

    fn autoregressive_generation(
        &self,
        state: &mut TTSState<Q>,
        max_gen_len: usize,
        frames_after_eos: usize,
        latent_tx: &std::sync::mpsc::Sender<Option<Tensor<Q::T, Q::B>>>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        stop_flag: &AtomicBool,
    ) -> Result<(), StreamError> {
        let mut previous: Option<Tensor<Q::T, Q::B>> = None;
        let mut eos_step = None;

        for generation_step in 0..max_gen_len {
            if stop_flag.load(Ordering::SeqCst) || is_cancelled() {
                stop_flag.store(true, Ordering::SeqCst);
                return Err(StreamError::Cancelled);
            }
            let input = match &previous {
                None => StepInput::Bos { batch: 1 },
                Some(latent) => StepInput::Latent(latent),
            };
            let (latent, is_eos) = {
                let mut rng = self.rng.lock().unwrap_or_else(|e| e.into_inner());
                self.model
                    .generate_step(state, input, &mut *rng)
                    .map_err(|e| StreamError::Other(format!("FlowLM generate_step failed: {}", e)))?
            };
            if is_eos && eos_step.is_none() && generation_step >= MIN_FRAMES_BEFORE_EOS {
                eos_step = Some(generation_step);
            }
            if eos_step.map_or(false, |es| generation_step >= es + frames_after_eos) {
                break;
            }
            if latent_tx.send(Some(latent.clone())).is_err() {
                break;
            }
            previous = Some(latent);
        }
        Ok(())
    }

    fn decode_worker(
        &self,
        latent_rx: std::sync::mpsc::Receiver<Option<Tensor<Q::T, Q::B>>>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        stop_flag: &AtomicBool,
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<(), StreamError> + Send),
    ) -> Result<(), StreamError> {
        let mut mimi_state = self
            .model
            .init_mimi_state(1)
            .map_err(|e| StreamError::Other(format!("failed to init Mimi state: {}", e)))?;
        // 5 ms linear fade-in on the first samples of a fresh Mimi state to suppress startup click.
        let fade_len = (self.sample_rate() as usize) / 200;
        let mut fade_in = true;

        while let Ok(Some(latent)) = latent_rx.recv() {
            if stop_flag.load(Ordering::SeqCst) || is_cancelled() {
                stop_flag.store(true, Ordering::SeqCst);
                return Err(StreamError::Cancelled);
            }

            let mut latents = vec![latent];
            let mut finished = false;
            loop {
                match latent_rx.try_recv() {
                    Ok(Some(l)) => latents.push(l),
                    Ok(None) | Err(TryRecvError::Disconnected) => {
                        finished = true;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
            }

            let refs: Vec<&Tensor<Q::T, Q::B>> = latents.iter().collect();
            let batch = Tensor::cat(&refs, 1)
                .map_err(|e| StreamError::Other(format!("latent cat failed: {}", e)))?;
            let audio = self
                .model
                .decode_latent(&batch, &mut mimi_state)
                .map_err(|e| StreamError::Other(format!("Mimi decode_latent failed: {}", e)))?;
            let mut pcm = audio
                .to_vec()
                .map_err(|e| StreamError::Other(format!("audio to_vec failed: {}", e)))?;

            if fade_in {
                let n = fade_len.min(pcm.len());
                for (i, sample) in pcm[..n].iter_mut().enumerate() {
                    *sample *= if fade_len > 1 {
                        i as f32 / (fade_len - 1) as f32
                    } else {
                        0.0
                    };
                }
                fade_in = false;
            }

            if stop_flag.load(Ordering::SeqCst) || is_cancelled() {
                stop_flag.store(true, Ordering::SeqCst);
                return Err(StreamError::Cancelled);
            }

            on_chunk(&pcm)?;

            if finished {
                break;
            }
        }
        Ok(())
    }
}

/// Type-erased wrapper selecting f32 or int8 (`Q80F32`) CPU inference at runtime.
pub enum AnyPocketModel {
    F32(PocketModel<xn::Unquantized<f32, xn::CpuDevice>>),
    Q8(PocketModel<xn::quantized::Q80F32>),
}

impl AnyPocketModel {
    pub fn load(
        quantize: bool,
        yaml_cfg: ModelYamlConfig,
        weights: WeightsSource<'_>,
        tokenizer: Arc<PocketTokenizer>,
        params: ModelLoadParams,
    ) -> Result<Self, String> {
        if quantize {
            Ok(Self::Q8(PocketModel::load(
                yaml_cfg, weights, tokenizer, params,
            )?))
        } else {
            Ok(Self::F32(PocketModel::load(
                yaml_cfg, weights, tokenizer, params,
            )?))
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match self {
            Self::F32(m) => m.sample_rate(),
            Self::Q8(m) => m.sample_rate(),
        }
    }

    pub fn synthesize_stream(
        &self,
        voice_key: &str,
        voice_bytes: &[u8],
        text: &str,
        max_tokens: usize,
        frames_after_eos: Option<usize>,
        is_cancelled: &(dyn Fn() -> bool + Sync),
        on_chunk: &mut (dyn FnMut(&[f32]) -> Result<(), StreamError> + Send),
    ) -> Result<(), StreamError> {
        match self {
            Self::F32(m) => {
                let voice = m
                    .get_or_load_voice(voice_key, voice_bytes)
                    .map_err(StreamError::Other)?;
                m.generate_audio_stream(
                    &voice,
                    text,
                    max_tokens,
                    frames_after_eos,
                    is_cancelled,
                    on_chunk,
                )
            }
            Self::Q8(m) => {
                let voice = m
                    .get_or_load_voice(voice_key, voice_bytes)
                    .map_err(StreamError::Other)?;
                m.generate_audio_stream(
                    &voice,
                    text,
                    max_tokens,
                    frames_after_eos,
                    is_cancelled,
                    on_chunk,
                )
            }
        }
    }
}

/// Minimal in-memory safetensors reader for voice KV-cache files (supports F32, BF16, F16, I64, I32).
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafetensorsSlice<'a> {
    data: &'a [u8],
    tensors: HashMap<String, TensorEntry>,
}

impl<'a> SafetensorsSlice<'a> {
    fn parse(bytes: &'a [u8], label: &str) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err(format!("'{}' is too small to be a safetensors file", label));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| format!("'{}' has overflowing safetensors header length", label))?;
        if data_start > bytes.len() {
            return Err(format!(
                "'{}' safetensors header length {} exceeds file size {}",
                label,
                header_len,
                bytes.len()
            ));
        }
        let header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..data_start])
                .map_err(|e| format!("'{}' has invalid safetensors header JSON: {}", label, e))?;
        let data = &bytes[data_start..];
        let mut tensors = HashMap::new();
        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing dtype for '{}' in '{}'", name, label))?
                .to_string();
            let shape = val
                .get("shape")
                .and_then(|v| v.as_array())
                .and_then(|arr| {
                    arr.iter()
                        .map(|d| d.as_u64().map(|x| x as usize))
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or_else(|| format!("missing shape for '{}' in '{}'", name, label))?;
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing data_offsets for '{}' in '{}'", name, label))?;
            let start = offsets
                .first()
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("bad start offset for '{}' in '{}'", name, label))?
                as usize;
            let end = offsets
                .get(1)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("bad end offset for '{}' in '{}'", name, label))?
                as usize;
            if end < start || end > data.len() {
                return Err(format!(
                    "out-of-bounds offsets {}..{} for '{}' in '{}'",
                    start, end, name, label
                ));
            }
            tensors.insert(
                name,
                TensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self { data, tensors })
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let raw = &self.data[entry.start..entry.end];
        let vals = match entry.dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => {
                return Err(format!(
                    "tensor '{}' has unsupported float dtype '{}'",
                    name, other
                ))
            }
        };
        Ok((vals, entry.shape.clone()))
    }

    fn read_i64(&self, name: &str) -> Result<Vec<i64>, String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let raw = &self.data[entry.start..entry.end];
        match entry.dtype.as_str() {
            "I64" => Ok(raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect()),
            "I32" => Ok(raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                .collect()),
            other => Err(format!(
                "tensor '{}' has unsupported integer dtype '{}'",
                name, other
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_7m_refl_yaml_parses_and_converts_to_ptts() {
        let cfg = ModelYamlConfig::parse(EMBEDDED_7M_REFL_YAML).expect("parse 7M REFL yaml");
        assert_eq!(cfg.mimi.sample_rate, 24000);
        assert_eq!(cfg.flow_lm.transformer.num_layers, 8);
        assert_eq!(cfg.flow_lm.transformer.num_kv_heads(), 2);
        assert_eq!(cfg.flow_lm.transformer.head_dim(), 64);
        assert_eq!(cfg.flow_lm.flow.kind, FlowType::Drifting);

        let ptts_cfg = cfg.to_ptts(1, -1.0).expect("convert to ptts TTSConfig");
        assert_eq!(ptts_cfg.mimi.dimension, 128);
        assert_eq!(ptts_cfg.mimi.transformer_context, 49);
        assert_eq!(ptts_cfg.flow_lm.lut_rank, Some(64));
        assert_eq!(ptts_cfg.flow_lm.z_dim, Some(64));
        assert_eq!(ptts_cfg.speaker_mimi.as_ref().unwrap().mimi.dimension, 512);
    }

    #[test]
    fn pocket_normalization_applies_ptts_all_and_custom_rules() {
        let rules = CustomRules::parse(
            r#"
            k8s = Kubernetes
            re:\bPR#(\d+)\b = pull request $1
            "#,
        )
        .unwrap();
        let out = normalize_for_pocket(
            "Deploy k8s PR#42 at 3:45pm for $12.50 🚀",
            PocketNormalizeMode::Ptts(ptts::preprocess::Lang::En),
            PttsRules::ALL,
            &rules,
        );
        assert!(out.contains("Kubernetes"), "expected Kubernetes in {:?}", out);
        assert!(
            out.contains("pull request 42"),
            "expected custom regex expansion in {:?}",
            out
        );
        assert!(
            out.contains("3-45 PM"),
            "expected ptts time normalization in {:?}",
            out
        );
        assert!(
            out.contains("12 dollars and 50 cents"),
            "expected ptts currency normalization in {:?}",
            out
        );
        assert!(!out.contains('🚀'), "expected emoji removed in {:?}", out);

        // Also verify `normalize = kitten` mode shares the same custom rules.
        let out_kitten = normalize_for_pocket(
            "Deploy k8s PR#42 for $12.50",
            PocketNormalizeMode::Kitten,
            PttsRules::ALL,
            &rules,
        );
        assert!(
            out_kitten.contains("Kubernetes") && out_kitten.contains("forty-two"),
            "unexpected kitten-mode output: {:?}",
            out_kitten
        );
    }
}
