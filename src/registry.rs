use crate::config::{normalize_lang_prefix, Config, PrefixMode, ServerConfig};
use crate::logger::Logger;
use crate::wyoming::{describe_voices, RemoteVoice};
use std::collections::{HashMap, HashSet};
use std::thread;

/// A concrete server endpoint capable of synthesizing a voice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceEndpoint {
    pub server_name: String,
    pub addr: String,
    pub remote_voice_name: String,
    pub full_lang: String,
    pub short_lang: String,
    pub speaker: Option<String>,
}

/// Entry exposed in Speech Dispatcher `LIST VOICES`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedVoice {
    pub display_name: String,
    pub short_lang: String,
    pub variant: String,
}

#[derive(Clone, Debug)]
pub struct DiscoverySummary {
    pub total_servers: usize,
    pub reachable_servers: usize,
    pub total_voices: usize,
}

/// Multi-server voice registry with failover priority and explicit `server:voice` routing.
pub struct VoiceRegistry {
    /// Listed voices in deterministic config order for `LIST VOICES`.
    listed: Vec<ListedVoice>,
    /// Lookup from `voice_name` (and `server:voice_name`) -> ordered failover endpoints.
    routes: HashMap<String, Vec<VoiceEndpoint>>,
    /// Configured servers for direct fallback if discovery found no voices.
    servers: Vec<ServerConfig>,
    default_voice: Option<String>,
    summary: DiscoverySummary,
}

impl VoiceRegistry {
    pub fn discover(config: &Config, logger: &Logger) -> Self {
        let server_results: Vec<(ServerConfig, Option<Vec<RemoteVoice>>)> = thread::scope(|s| {
            let handles: Vec<_> = config
                .servers
                .iter()
                .map(|srv| {
                    let srv_clone = srv.clone();
                    let connect_to = config.connect_timeout;
                    let desc_to = config.describe_timeout;
                    s.spawn(move || {
                        match describe_voices(&srv_clone.addr, connect_to, desc_to) {
                            Ok(voices) => {
                                logger.info(&format!(
                                    "discovered {} voices from '{}' ({})",
                                    voices.len(),
                                    srv_clone.name,
                                    srv_clone.addr
                                ));
                                (srv_clone, Some(voices))
                            }
                            Err(e) => {
                                logger.warn(&format!(
                                    "failed to query Wyoming server '{}' ({}): {}",
                                    srv_clone.name, srv_clone.addr, e
                                ));
                                (srv_clone, None)
                            }
                        }
                    })
                })
                .collect();

            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        Self::from_discovery(config, server_results)
    }

    pub fn from_discovery(
        config: &Config,
        server_results: Vec<(ServerConfig, Option<Vec<RemoteVoice>>)>,
    ) -> Self {
        let total_servers = server_results.len();
        let mut reachable_servers = 0usize;

        // First collect filtered endpoints per voice name while preserving server priority order.
        let mut voice_order: Vec<String> = Vec::new();
        let mut by_voice: HashMap<String, Vec<VoiceEndpoint>> = HashMap::new();
        let mut routes: HashMap<String, Vec<VoiceEndpoint>> = HashMap::new();

        for (srv, maybe_voices) in server_results {
            let Some(voices) = maybe_voices else {
                continue;
            };
            reachable_servers += 1;

            for rv in voices {
                if config.only_installed && !rv.installed {
                    continue;
                }

                let full_lang = pick_matching_language(config, &rv.languages);
                let Some(full_lang) = full_lang else {
                    continue;
                };
                let short_lang = normalize_lang_prefix(&full_lang);
                let short_lang = if short_lang.is_empty() {
                    "en".to_string()
                } else {
                    short_lang
                };

                let endpoint = VoiceEndpoint {
                    server_name: srv.name.clone(),
                    addr: srv.addr.clone(),
                    remote_voice_name: rv.name.clone(),
                    full_lang,
                    short_lang,
                    speaker: None,
                };

                // Always allow explicit `server:voice` routing.
                let prefixed_key = format!("{}:{}", srv.name, rv.name);
                routes.insert(prefixed_key, vec![endpoint.clone()]);

                // Track under bare `voice_name` for failover routing.
                if !by_voice.contains_key(&rv.name) {
                    voice_order.push(rv.name.clone());
                }
                let list = by_voice.entry(rv.name.clone()).or_default();
                if !list.iter().any(|e| e.server_name == endpoint.server_name) {
                    list.push(endpoint);
                }
            }
        }

        // Register bare voice failover routes and build `LIST VOICES` table.
        let mut listed = Vec::new();
        let mut seen_display = HashSet::new();

        for vname in &voice_order {
            if let Some(endpoints) = by_voice.get(vname) {
                routes.insert(vname.clone(), endpoints.clone());

                match config.prefix_mode {
                    PrefixMode::Failover => {
                        if let Some(first) = endpoints.first() {
                            if seen_display.insert(vname.clone()) {
                                listed.push(ListedVoice {
                                    display_name: vname.clone(),
                                    short_lang: first.short_lang.clone(),
                                    variant: "none".to_string(),
                                });
                            }
                        }
                    }
                    PrefixMode::Duplicate => {
                        if endpoints.len() <= 1 {
                            if let Some(first) = endpoints.first() {
                                if seen_display.insert(vname.clone()) {
                                    listed.push(ListedVoice {
                                        display_name: vname.clone(),
                                        short_lang: first.short_lang.clone(),
                                        variant: "none".to_string(),
                                    });
                                }
                            }
                        } else {
                            // Expose both failover name and explicit server-pinned entries.
                            if let Some(first) = endpoints.first() {
                                if seen_display.insert(vname.clone()) {
                                    listed.push(ListedVoice {
                                        display_name: vname.clone(),
                                        short_lang: first.short_lang.clone(),
                                        variant: "none".to_string(),
                                    });
                                }
                            }
                            for ep in endpoints {
                                let key = format!("{}:{}", ep.server_name, vname);
                                if seen_display.insert(key.clone()) {
                                    listed.push(ListedVoice {
                                        display_name: key,
                                        short_lang: ep.short_lang.clone(),
                                        variant: "none".to_string(),
                                    });
                                }
                            }
                        }
                    }
                    PrefixMode::Always => {
                        for ep in endpoints {
                            let key = format!("{}:{}", ep.server_name, vname);
                            if seen_display.insert(key.clone()) {
                                listed.push(ListedVoice {
                                    display_name: key,
                                    short_lang: ep.short_lang.clone(),
                                    variant: "none".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        let summary = DiscoverySummary {
            total_servers,
            reachable_servers,
            total_voices: listed.len(),
        };

        Self {
            listed,
            routes,
            servers: config.servers.clone(),
            default_voice: config.default_voice.clone(),
            summary,
        }
    }

    pub fn summary(&self) -> &DiscoverySummary {
        &self.summary
    }

    pub fn is_empty(&self) -> bool {
        self.listed.is_empty()
    }

    /// Filter listed voices for `LIST VOICES [lang [variant]]`.
    pub fn list_voices(&self, lang_filter: Option<&str>, variant_filter: Option<&str>) -> Vec<&ListedVoice> {
        let req_lang = lang_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*")
            .map(normalize_lang_prefix);

        let req_variant = variant_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL") && *s != "*");

        self.listed
            .iter()
            .filter(|v| {
                let lang_ok = match &req_lang {
                    Some(l) => v.short_lang.eq_ignore_ascii_case(l),
                    None => true,
                };
                let var_ok = match req_variant {
                    Some(var) => v.variant.eq_ignore_ascii_case(var),
                    None => true,
                };
                lang_ok && var_ok
            })
            .collect()
    }

    /// Resolve an ordered list of failover endpoints for a synthesis request.
    ///
    /// Resolution priority:
    /// 1. Explicit `synthesis_voice` (supports `server:voice`, `voice@speaker`, or `voice`).
    /// 2. First voice matching requested `language`.
    /// 3. Configured `default_voice`.
    /// 4. First discovered voice in the registry.
    /// 5. Direct fallback to configured servers (in case discovery ran while servers were offline).
    pub fn resolve_targets(
        &self,
        requested_voice: Option<&str>,
        requested_language: Option<&str>,
    ) -> Vec<VoiceEndpoint> {
        // 1. Explicit voice match
        if let Some(raw_voice) = requested_voice
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let (base_voice, speaker) = split_speaker(raw_voice);

            if let Some(endpoints) = self.routes.get(base_voice) {
                return attach_speaker(endpoints, speaker);
            }

            // Explicit `server:voice` even if not cached in `routes` (e.g. server booted later)
            if let Some((srv_name, remote_voice)) = base_voice.split_once(':') {
                if let Some(srv) = self.servers.iter().find(|s| s.name == srv_name) {
                    let lang = requested_language
                        .map(str::trim)
                        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
                        .unwrap_or("");
                    return vec![VoiceEndpoint {
                        server_name: srv.name.clone(),
                        addr: srv.addr.clone(),
                        remote_voice_name: remote_voice.to_string(),
                        full_lang: lang.to_string(),
                        short_lang: normalize_lang_prefix(lang),
                        speaker: speaker.map(str::to_string),
                    }];
                }
            }
        }

        // 2. Language match (prefer configured `default_voice` if it matches the language)
        if let Some(lang) = requested_language
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
        {
            let req_short = normalize_lang_prefix(lang);
            if let Some(ref def) = self.default_voice {
                if let Some(eps) = self.routes.get(def) {
                    if eps.iter().any(|e| e.short_lang.eq_ignore_ascii_case(&req_short)) {
                        return eps.clone();
                    }
                }
            }
            if let Some(first_lang_match) = self
                .listed
                .iter()
                .find(|v| v.short_lang.eq_ignore_ascii_case(&req_short))
            {
                if let Some(eps) = self.routes.get(&first_lang_match.display_name) {
                    return eps.clone();
                }
            }
        }

        // 3. Configured default_voice
        if let Some(ref def) = self.default_voice {
            if let Some(eps) = self.routes.get(def) {
                return eps.clone();
            }
        }

        // 4. First discovered voice
        if let Some(first) = self.listed.first() {
            if let Some(eps) = self.routes.get(&first.display_name) {
                return eps.clone();
            }
        }

        // 5. Fallback directly to configured servers (let server pick its default voice)
        let fallback_voice = requested_voice
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
            .or(self.default_voice.as_deref())
            .unwrap_or("");
        let fallback_lang = requested_language
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("NULL"))
            .unwrap_or("");

        self.servers
            .iter()
            .map(|srv| VoiceEndpoint {
                server_name: srv.name.clone(),
                addr: srv.addr.clone(),
                remote_voice_name: fallback_voice.to_string(),
                full_lang: fallback_lang.to_string(),
                short_lang: normalize_lang_prefix(fallback_lang),
                speaker: None,
            })
            .collect()
    }
}

fn pick_matching_language(config: &Config, languages: &[String]) -> Option<String> {
    if languages.is_empty() {
        return if config.language_filter.is_empty() {
            Some("en".to_string())
        } else {
            None
        };
    }
    languages
        .iter()
        .find(|lang| config.language_allowed(lang))
        .cloned()
}

fn split_speaker(voice: &str) -> (&str, Option<&str>) {
    match voice.rsplit_once('@') {
        Some((base, sp)) if !base.is_empty() && !sp.is_empty() => (base, Some(sp)),
        _ => (voice, None),
    }
}

fn attach_speaker(endpoints: &[VoiceEndpoint], speaker: Option<&str>) -> Vec<VoiceEndpoint> {
    endpoints
        .iter()
        .map(|ep| {
            let mut cloned = ep.clone();
            if let Some(sp) = speaker {
                cloned.speaker = Some(sp.to_string());
            }
            cloned
        })
        .collect()
}
