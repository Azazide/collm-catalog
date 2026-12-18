// SPDX-License-Identifier: AGPL-3.0-only
//! `mlx.json`: the MLX chat models Collm's MLX build offers, read from Hugging Face.
//!
//! An MLX model is a folder, not one file: its configuration, its weights (one file or several parts),
//! its tokenizer and its chat template. So an entry lists every file of the folder with its size and
//! SHA-256, and the app downloads them all into one model. The ordinary build reads `catalog.json` and
//! never this file; this one is told apart by `"engine":"mlx"`.
//!
//! A repository is taken when it is tagged `mlx` and labelled a text-generation model on Hugging Face,
//! anyone can download it, its architecture is one the engine loads (`model_types` in `mlx.toml`), its
//! weights are not quantized in a way the engine does not read, its folder is whole (the configuration,
//! a tokenizer, every part the weights' index names) and it has a chat template. A file kept in LFS has
//! its SHA-256 from Hugging Face; a small one kept in git (a JSON configuration) is read and hashed here.
//!
//! A full read also takes the sizes and the safety block (`safety.rs`: code in the folder or its configurations, a
//! pickle format, Hugging Face's scan, the licence class); a repository the scan flags is left out. A model's other
//! quantizations by its owner are searched for when the model or one of them is read in full, on a run that reads
//! everything again, and otherwise carried over from the last catalog (the weekly run finds a new one within a week).

use crate::classify::{self, Signals};
use crate::describe;
use crate::exclusions::{Exclusions, InflatedLikes, check_repos};
use crate::hf::{Hf, HfError, Repo, TreeEntry, encode_path};
use crate::kept;
use crate::model::{Health, carry, is_repo_id};
use crate::run::{self, Entry, keep_old};
use crate::safety::{self, Evidence, Safety};
use crate::select::{Reason, split_id};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};

pub use crate::run::Stats;

pub const FORMAT: u32 = 1;
/// What tells this file from `catalog.json`: the app's MLX build reads only a file that says it.
pub const ENGINE: &str = "mlx";
/// The version of the rules an entry was made under (see `model::RULES`); a change reads again the
/// entries [`RULE_CHANGES`] says it touched, every one for a version it does not name. Version 10 added the fields of a full
/// read (`params`, `safety`, ...) and names no change, so every entry is read once more. Version 11 reads the window an
/// Inkling 2 states only as `text_config.model_max_length`. Version 12 offers a Qwen4 folder that keeps its vision tower with
/// pictures (`qwen4_moe` joined `vision_model_types`). Version 13 added `min_downloads_30d` and `likes_over_downloads`; they judge the list and
/// the entries as they stand, so no entry is read again. Version 14: `exclude_name_words` and `exclude_bare`, the same.
/// Version 15: `min_downloads_30d` judges the other quantizations of a taken model too, the same.
pub const RULES: u32 = 15;

impl Entry for MlxModel {
    fn name(&self) -> &str {
        &self.model_name
    }
    fn failing_since(&self) -> Option<&str> {
        self.failing_since.as_deref()
    }
    fn set_failing_since(&mut self, since: Option<String>) {
        self.failing_since = since;
    }
    fn safety(&self) -> Option<&Safety> {
        self.safety.as_ref()
    }
    fn description_mut(&mut self) -> &mut String {
        &mut self.description
    }
}

/// What each version of [`RULES`] changed (`model::Touched`).
pub const RULE_CHANGES: &[(u32, crate::model::Touched)] = &[
    (11, crate::model::Touched::Architectures(&["inkling2", "inkling2_loop"])),
    (12, crate::model::Touched::Architectures(&["qwen4_moe", "qwen4_moe_text"])),
    (13, crate::model::Touched::Architectures(&[])),
    (14, crate::model::Touched::Architectures(&[])),
    (15, crate::model::Touched::Architectures(&[])),
];

/// Whether the weights are named in a layout the engine's port of the architecture cannot load. Inkling 2 loads from mlx-lm
/// conversions and from Thinking Machines' own repositories (mlx-swift-lm's `Inkling2Checkpoint`); an mlx-vlm conversion keeps the
/// text model under `language_model.model.` and its head under `language_model.lm_head.`, which that port does not read
/// (`keyNotFound language_model.final_input.query`), so such a folder is never offered.
pub fn unreadable_layout(architecture: &str, weight_names: &[&str]) -> bool {
    // The port strips `model.` and reads `language_model.*` (mlx-lm's `model.language_model.*`), or converts Thinking Machines'
    // `model.llm.*`; a text model laid out as `model.layers` / `model.final_input` has no `language_model` and fails the same way.
    matches!(architecture, "inkling2" | "inkling2_loop")
        && !weight_names.iter().any(|name| name.starts_with("model.language_model.") || name.starts_with("model.llm."))
}

/// Whether a README's first statement is only what a conversion tool or a quantizer's card writes about every model it
/// makes ("… was converted to MLX format from … using mlx-lm", "Model creator: … Original model: …"): it says nothing
/// of the model, and each one names its own repository, so the shared-blurb rule never sees two alike.
pub fn is_conversion_blurb(text: &str) -> bool {
    let lower = text.to_lowercase();
    lower.contains("converted to mlx format")
        || lower.starts_with("model creator:")
        || lower.starts_with("compatibility:")
        || (lower.contains("model creator:") && lower.contains("original model:"))
}

/// The repository a conversion blurb names as its source ("… converted to MLX format from `owner/name` …").
fn converted_from(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let at = lower.find("mlx format from ")? + "mlx format from ".len();
    let rest = text.get(at..)?;
    let word = rest.split_whitespace().next()?.trim_end_matches(['.', ',', ';', ')']);
    is_repo_id(word).then(|| word.to_string())
}

/// What stands for a conversion blurb: the note of what the model was made from (its `base_model` tags, else the
/// source the blurb names), or nothing.
fn instead_of_blurb(blurb: &str, note: Option<String>) -> String {
    note.or_else(|| {
        converted_from(blurb).and_then(|base| describe::base_model_note(&[format!("base_model:quantized:{base}")]))
    })
    .unwrap_or_default()
}

/// A small file kept in git is read whole to be hashed, never more than this.
const SMALL_FILE_LIMIT: u64 = 32 * 1024 * 1024;
/// A configuration is read to be understood; more than this is not a configuration.
const CONFIG_LIMIT: u64 = 4 * 1024 * 1024;

/// What `mlx.toml` holds. An unknown key is an error.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlxCurated {
    #[serde(default)]
    pub external: Vec<crate::model::ExternalCard>,
    #[serde(default = "default_max_models")]
    pub max_models: usize,
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    #[serde(default = "default_max_list_pages")]
    pub max_list_pages: usize,
    /// The largest folder offered, in bytes; none when 0.
    #[serde(default)]
    pub max_bytes: u64,
    /// The architectures (`model_type` of `config.json`) the engine loads for text.
    pub model_types: Vec<String>,
    /// The architectures it loads as models that see images: a folder with a vision tower (`vision_config`) and an
    /// image processor (`preprocessor_config.json` or `processor_config.json`) of one of these sees images.
    #[serde(default)]
    pub vision_model_types: Vec<String>,
    /// The bit widths of quantized weights the engine reads (unquantized weights are always read).
    #[serde(default = "default_bits")]
    pub bits: Vec<u64>,
    /// The other quantizations of the models taken, by their owners, that are added on top of `max_models`, at most.
    #[serde(default = "default_max_siblings")]
    pub max_siblings: usize,
    #[serde(default)]
    pub pinned: Vec<String>,
    #[serde(default)]
    pub exclude_developers: Vec<String>,
    #[serde(default)]
    pub exclude_name_words: Vec<String>,
    /// Repositories never listed, as "owner/name" in any case: stronger than `pinned` and `[[mark]]`.
    #[serde(default)]
    pub exclude_repos: Vec<String>,
    /// Leave out an entry whose `safety.code` is true (it needs code of the repository to run). A `[[mark]]`ed one stays.
    #[serde(default)]
    pub exclude_code: bool,
    /// Leave out an entry whose `safety.pickle` is true. A `[[mark]]`ed one stays.
    #[serde(default)]
    pub exclude_pickle: bool,
    /// Leave out an entry whose `safety.scan` and `safety.license` are both `unknown`. A `[[mark]]`ed one stays.
    #[serde(default)]
    pub exclude_unverified: bool,
    /// Drop a model from the list that has fewer downloads over 30 days; 0 is off. Pinned and marked ones are not judged
    /// by it; the other quantizations of a taken model are, each by its own downloads.
    #[serde(default)]
    pub min_downloads_30d: u64,
    #[serde(default)]
    pub likes_over_downloads: Option<InflatedLikes>,
    /// Drop a model from the list with no README and no likes. Pinned and marked ones are not judged.
    #[serde(default)]
    pub exclude_bare: bool,
    /// The models the app's author ran in Collm: each entry's `collm` mark (`[[mark]]` in mlx.toml). A marked repository
    /// is always listed, as a pinned one is.
    #[serde(default, rename = "mark")]
    pub marks: Vec<MarkEntry>,
}

/// One `[[mark]]` of mlx.toml: a repository and the mark its entry carries.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkEntry {
    pub repo: String,
    pub level: String,
    pub checked: String,
    #[serde(default)]
    pub note: Option<String>,
}

/// The app's author's mark that a model was run in Collm (`tested`) or tuned for it (`tuned`), as the app reads it
/// (`web-app/src/lib/collmMark.ts`: a level it knows, a real calendar day, a note of one short plain line, or no mark at all).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollmMark {
    pub level: String,
    pub checked: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The levels the app knows.
pub const MARK_LEVELS: [&str; 2] = ["tested", "tuned"];
/// The longest note the app shows (`MARK_NOTE_MAX`).
pub const MARK_NOTE_MAX: usize = 160;

fn is_calendar_day(day: &str) -> bool {
    let b = day.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let num = |r: std::ops::Range<usize>| day[r].parse::<u32>().ok();
    let (Some(y), Some(m), Some(d)) = (num(0..4), num(5..7), num(8..10)) else { return false };
    if !day[0..4].bytes().chain(day[5..7].bytes()).chain(day[8..10].bytes()).all(|c| c.is_ascii_digit()) {
        return false;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&d)
}

/// A character that has no place in a one-line note: control characters and the marks that reorder text on screen.
fn not_plain(c: char) -> bool {
    c.is_control() || matches!(c, '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

impl CollmMark {
    /// What the app would refuse in it (it drops the whole mark then).
    pub fn problems(&self) -> Vec<String> {
        let mut found = Vec::new();
        if !MARK_LEVELS.contains(&self.level.as_str()) {
            found.push(format!("the level `{}` is not tested or tuned", self.level));
        }
        if !is_calendar_day(&self.checked) {
            found.push(format!("`{}` is not a day written YYYY-MM-DD", self.checked));
        }
        if let Some(note) = &self.note {
            if note.chars().any(not_plain) {
                found.push("the note is not one line of plain text".to_string());
            }
            if note.trim().chars().count() > MARK_NOTE_MAX || note.trim().is_empty() {
                found.push(format!("the note is empty or longer than {MARK_NOTE_MAX} characters"));
            }
        }
        found
    }
}

impl MarkEntry {
    pub fn mark(&self) -> CollmMark {
        CollmMark {
            level: self.level.clone(),
            checked: self.checked.clone(),
            note: self.note.as_ref().map(|n| n.trim().to_string()),
        }
    }
}

fn default_max_models() -> usize {
    300
}
fn default_max_candidates() -> usize {
    900
}
fn default_max_list_pages() -> usize {
    3
}
fn default_max_siblings() -> usize {
    1200
}
/// The parameter count of a folder, or `None` for a quantized one: the Hub counts the elements of its safetensors, and a
/// quantized weight is packed several to an element (an 8-bit Inkling 2 Mini of 26 billion parameters counted 6.9 billion), so
/// that count is no parameter count. An unquantized folder's elements are its parameters.
fn known_params(bits: Option<u64>, total: Option<u64>) -> Option<u64> {
    if bits.is_some() { None } else { total }
}

fn default_bits() -> Vec<u64> {
    vec![2, 3, 4, 5, 6, 8]
}

impl MlxCurated {
    pub fn parse(text: &str) -> Result<MlxCurated, String> {
        let mut curated: MlxCurated = toml::from_str(text).map_err(|e| format!("mlx.toml: {e}"))?;
        check_repos("mlx.toml", &curated.exclude_repos)?;
        let mut seen = HashSet::new();
        for entry in &curated.marks {
            if !is_repo_id(&entry.repo) {
                return Err(format!("mlx.toml: the mark of `{}`: not owner/name", entry.repo));
            }
            if !seen.insert(entry.repo.to_lowercase()) {
                return Err(format!("mlx.toml: `{}` is marked twice", entry.repo));
            }
            let problems = entry.mark().problems();
            if !problems.is_empty() {
                return Err(format!("mlx.toml: the mark of `{}`: {}", entry.repo, problems.join("; ")));
            }
        }
        crate::model::exclude_external(
            &curated.external,
            &curated.pinned,
            &mut curated.exclude_repos,
            seen,
            &["mlx-serve", "mlx-lm", "custom-mlx"],
        )?;
        Ok(curated)
    }

    /// The repositories always listed: the pinned ones, then the marked ones not pinned already; never one on `exclude_repos`.
    pub fn always_listed(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.pinned.iter().filter(|id| !self.exclusions().names(id)).cloned().collect();
        for entry in &self.marks {
            if !self.exclusions().names(&entry.repo) && !ids.iter().any(|id| id.eq_ignore_ascii_case(&entry.repo)) {
                ids.push(entry.repo.clone());
            }
        }
        ids
    }

    /// Whether the repository is pinned or marked (and not excluded): the size limit does not judge those, so a model
    /// too big for most machines can still be listed on purpose.
    pub fn is_always_listed(&self, id: &str) -> bool {
        self.always_listed().iter().any(|listed| listed.eq_ignore_ascii_case(id))
    }

    pub fn exclusions(&self) -> Exclusions<'_> {
        Exclusions {
            repos: &self.exclude_repos,
            code: self.exclude_code,
            pickle: self.exclude_pickle,
            unverified: self.exclude_unverified,
            min_downloads_30d: self.min_downloads_30d,
            inflated_likes: self.likes_over_downloads,
            bare: self.exclude_bare,
        }
    }

    /// Why the entry's own safety block keeps it out. A marked repository is never left out by these rules.
    pub fn safety_exclusion(&self, model: &MlxModel) -> Option<Reason> {
        self.safety_exclusion_of(&model.model_name, model.safety.as_ref()?)
    }

    fn safety_exclusion_of(&self, id: &str, safety: &Safety) -> Option<Reason> {
        let marked = self.marks.iter().any(|m| m.repo.eq_ignore_ascii_case(id));
        self.exclusions().safety(safety, marked)
    }

    fn loads(&self, model_type: &str) -> bool {
        self.model_types.iter().any(|t| t.eq_ignore_ascii_case(model_type)) || self.sees(model_type)
    }

    fn sees(&self, model_type: &str) -> bool {
        self.vision_model_types.iter().any(|t| t.eq_ignore_ascii_case(model_type))
    }
}

/// Whether a part of a repository's name says only how it was quantized or packed (`4bit`, `bf16`, `mlx`, `dwq`,
/// `gs32`, `q4`, `mxfp4`). The app groups a model's repositories by the same words (`variantFamily`).
fn is_quant_word(word: &str) -> bool {
    let w = word.to_ascii_lowercase();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let after = |prefix: &str| w.strip_prefix(prefix).is_some_and(digits);
    matches!(w.as_str(), "bf16" | "fp16" | "f16" | "fp32" | "mlx" | "dwq" | "mixed")
        || w.strip_suffix("bits").or_else(|| w.strip_suffix("bit")).is_some_and(digits)
        || after("gs")
        || after("q")
        || after("mxfp")
        || after("nvfp")
}

/// A repository's name without its quantization's words at the end: what its quantizations share.
pub fn family_name(name: &str) -> &str {
    let mut rest = name;
    for _ in 0..6 {
        let Some(at) = rest.rfind(['-', '_']) else { break };
        let (head, word) = (&rest[..at], &rest[at + 1..]);
        if is_quant_word(word) {
            rest = head;
        } else if matches!(word.to_ascii_lowercase().as_str(), "bit" | "bits")
            && let Some(before) = head.rfind(['-', '_'])
            && head[before + 1..].bytes().all(|b| b.is_ascii_digit())
            && before + 1 < head.len()
        {
            rest = &head[..before];
        } else {
            break;
        }
    }
    if rest.is_empty() { name } else { rest }
}

/// The model a repository is a quantization of: its owner and its name without the quantization's words, lowercased.
pub fn variant_family(repo: &str) -> String {
    match split_id(repo) {
        Some((owner, name)) => format!("{owner}/{}", family_name(name)).to_lowercase(),
        None => repo.to_lowercase(),
    }
}

/// The file names of a model folder the app takes (`models/mlx.rs` of Collm says the same): the weights,
/// their index, the configuration and the tokenizer's files. Anything else in a repository (a README,
/// pictures, other formats) is not downloaded.
pub fn wanted(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    // A hidden file (`._model.safetensors`, what a Mac's copy leaves beside a file) is never one of them.
    !lower.starts_with('.') && lower.ends_with(".safetensors")
        || matches!(
            lower.as_str(),
            "config.json"
                | "generation_config.json"
                | "model.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "added_tokens.json"
                | "vocab.json"
                | "merges.txt"
                | "tokenizer.model"
                | "chat_template.jinja"
                | "chat_template.json"
                // The image processor of a model that sees images.
                | "preprocessor_config.json"
                | "processor_config.json"
        )
}

const TOKENIZERS: &[&str] = &["tokenizer.json", "tokenizer.model", "vocab.json"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlxCatalog {
    pub format: u32,
    pub engine: String,
    #[serde(default)]
    pub rules: u32,
    pub models: Vec<MlxModel>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external: Vec<crate::model::ExternalCard>,
}

/// One repository that holds an MLX chat model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MlxModel {
    pub model_name: String,
    pub developer: String,
    /// The commit every `path` below points at.
    pub sha: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    pub downloads: u64,
    /// Downloads since the repository was made; left out when Hugging Face did not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloads_all_time: Option<u64>,
    pub likes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pipeline_tag: Option<String>,
    /// The repository the model was made from (`describe::base_model`): the app finds a model by its maker with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// `model_type` of `config.json`.
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    /// The bit width of quantized weights; left out for unquantized ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits: Option<u64>,
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub readme: String,
    /// The whole folder, bytes.
    pub size: u64,
    /// Every file of the folder, by name.
    pub files: Vec<FolderFile>,
    /// The app's author's mark that it was run in Collm (`[[mark]]` of mlx.toml, set by `apply_marks`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collm: Option<CollmMark>,
    /// The model's parameters, quantized weights counted as the weights they hold (`safetensors.total`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<u64>,
    /// The parameters a mixture of experts reads per token, when its name states them (`safety::active_params`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
    /// What the folder or its configurations can run, and what the scan and the licence say (`safety.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety: Option<safety::Safety>,
    /// The day (UTC) the entry was first kept after an error reading its repository (`kept.rs`); the app ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failing_since: Option<String>,
}

/// One file of a model folder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FolderFile {
    /// Its name in the folder (the repository's top level).
    pub name: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

impl MlxCatalog {
    pub fn empty() -> Self {
        MlxCatalog {
            format: FORMAT,
            engine: ENGINE.to_string(),
            rules: RULES,
            models: Vec::new(),
            external: Vec::new(),
        }
    }

    /// What the next run starts from (as `Catalog::carried`).
    pub fn carried(&self, refresh: bool) -> MlxCatalog {
        self.carried_under(refresh, RULES, RULE_CHANGES)
    }

    /// As [`MlxCatalog::carried`], with the warnings about a change that names an architecture neither an entry nor
    /// `known` (the architectures `mlx.toml` lists) has.
    pub fn carried_checked(&self, refresh: bool, known: &[String]) -> (MlxCatalog, Vec<String>) {
        self.carried_with(refresh, RULES, RULE_CHANGES, known)
    }

    fn carried_under(&self, refresh: bool, now: u32, changes: &[(u32, crate::model::Touched)]) -> MlxCatalog {
        self.carried_with(refresh, now, changes, &[]).0
    }

    fn carried_with(
        &self,
        refresh: bool,
        now: u32,
        changes: &[(u32, crate::model::Touched)],
        known: &[String],
    ) -> (MlxCatalog, Vec<String>) {
        let (models, warnings) =
            carry(&self.models, |m| m.architecture.as_str(), refresh, self.rules, now, changes, known);
        let mut carried = MlxCatalog::empty();
        carried.models = models;
        (carried, warnings)
    }

    /// The catalog a file holds, or an empty one when it is not an MLX catalog of this format.
    pub fn from_text(text: &str) -> MlxCatalog {
        MlxCatalog::try_from_text(text).unwrap_or_else(|_| MlxCatalog::empty())
    }

    /// The catalog a file holds, or why it is not one (see `Catalog::try_from_text`).
    pub fn try_from_text(text: &str) -> Result<MlxCatalog, String> {
        match serde_json::from_str::<MlxCatalog>(text) {
            Ok(catalog) if catalog.format == FORMAT && catalog.engine == ENGINE => Ok(catalog),
            Ok(catalog) => Err(format!(
                "format {} of engine `{}` is not the MLX catalog this program writes",
                catalog.format, catalog.engine
            )),
            Err(e) => Err(e.to_string()),
        }
    }

    /// What share of the entries have a SHA-256 on every file and a licence (see `model::Health`).
    pub fn health(&self) -> Option<Health> {
        Health::of(self.models.iter().map(|m| (m.all_hashed(), m.license.is_some())))
    }

    /// Gives each model the mark mlx.toml has for it, and takes away any other (a mark removed there is removed here). Says
    /// which marked repositories are not in the catalog.
    /// Takes the parameter count off quantized entries (see [`known_params`]): entries carried over from a run made before
    /// the rule still hold the packed count.
    pub fn forget_packed_params(&mut self) {
        for model in &mut self.models {
            model.params = known_params(model.bits, model.params);
        }
    }

    pub fn apply_marks(&mut self, marks: &[MarkEntry]) -> Vec<String> {
        for model in &mut self.models {
            model.collm = marks.iter().find(|m| m.repo.eq_ignore_ascii_case(&model.model_name)).map(MarkEntry::mark);
        }
        marks
            .iter()
            .filter(|m| !self.models.iter().any(|model| model.model_name.eq_ignore_ascii_case(&m.repo)))
            .map(|m| m.repo.clone())
            .collect()
    }

    /// Takes out the models whose data is not well formed, and says which and why.
    pub fn drop_malformed(&mut self) -> Vec<(String, Vec<String>)> {
        let mut dropped = Vec::new();
        let mut seen = HashSet::new();
        self.models.retain(|model| {
            let mut problems = model.problems();
            if !seen.insert(model.model_name.to_lowercase()) {
                problems.push("listed twice".to_string());
            }
            if problems.is_empty() {
                true
            } else {
                dropped.push((model.model_name.clone(), problems));
                false
            }
        });
        dropped
    }
}

impl MlxModel {
    /// Whether every file has a well formed SHA-256.
    pub fn all_hashed(&self) -> bool {
        self.files.iter().all(|f| f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()))
    }

    /// What is wrong with the entry, as the app and a download would meet it.
    pub fn problems(&self) -> Vec<String> {
        let mut found = Vec::new();
        if !is_repo_id(&self.model_name) {
            found.push(format!("`{}` is not owner/name", self.model_name));
            return found;
        }
        let owner = self.model_name.split('/').next().unwrap_or_default();
        if !self.developer.eq_ignore_ascii_case(owner) {
            found.push(format!("owner {} is not {owner}", self.developer));
        }
        if self.sha.len() != 40 || !self.sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            found.push("the commit is not a 40-digit hash".to_string());
            return found;
        }
        if let Some(mark) = &self.collm {
            found.extend(mark.problems().into_iter().map(|p| format!("its mark: {p}")));
        }
        let at = format!("https://huggingface.co/{}/resolve/{}/", self.model_name, self.sha);
        let names: HashSet<String> = self.files.iter().map(|f| f.name.to_ascii_lowercase()).collect();
        if !names.contains("config.json") {
            found.push("no config.json".to_string());
        }
        if !names.iter().any(|n| n.ends_with(".safetensors")) {
            found.push("no weights".to_string());
        }
        if !TOKENIZERS.iter().any(|t| names.contains(*t)) {
            found.push("no tokenizer".to_string());
        }
        if names.len() != self.files.len() {
            found.push("a file is listed twice".to_string());
        }
        for file in &self.files {
            let plain = !file.name.is_empty()
                && !file.name.contains(['/', '\\'])
                && !file.name.starts_with('.')
                && !file.name.chars().any(char::is_control);
            if !plain || !wanted(&file.name) {
                found.push(format!("`{}` is not a file of a model folder", file.name));
                continue;
            }
            if file.size == 0 {
                found.push(format!("{}: no size", file.name));
            }
            if file.sha256.len() != 64 || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                found.push(format!("{}: no SHA-256", file.name));
            }
            if file.path != format!("{at}{}", encode_path(&file.name)) {
                found.push(format!("{}: the address {} is not the file at this commit", file.name, file.path));
            }
        }
        if self.size != self.files.iter().map(|f| f.size).sum::<u64>() {
            found.push("the size is not the sum of the files".to_string());
        }
        if !self.readme.is_empty() && self.readme != format!("{at}README.md") {
            found.push("the README is not this repository's at this commit".to_string());
        }
        found
    }
}

/// The file as text: one model per line.
pub fn render(catalog: &MlxCatalog) -> String {
    let mut out = format!(
        "{{\"format\":{},\"engine\":{},\"rules\":{},\"models\":[\n",
        catalog.format,
        serde_json::to_string(&catalog.engine).expect("a string serializes"),
        catalog.rules
    );
    for (i, model) in catalog.models.iter().enumerate() {
        out.push_str(&serde_json::to_string(model).expect("a model serializes"));
        out.push_str(if i + 1 < catalog.models.len() { ",\n" } else { "\n" });
    }
    crate::model::finish_json(&mut out, &catalog.external);
    out
}

enum Outcome {
    Reused(MlxModel),
    Fetched { model: MlxModel, note: Option<String> },
    Rejected(Reason),
}

/// How many repositories are read at once. Each read is a dozen small requests that mostly wait on the network; the
/// pacing by Hugging Face's rate limit (`hf.rs`) holds for all of them together.
const READERS: usize = 8;

/// [`process`] for several repositories at once, the outcomes in their order.
fn process_batch<'a>(
    hf: &(dyn Hf + Sync),
    curated: &MlxCurated,
    claims: &classify::MakerClaims,
    jobs: impl Iterator<Item = (&'a Repo, Option<&'a MlxModel>)>,
) -> Vec<Result<Outcome, HfError>> {
    let jobs: Vec<_> = jobs.collect();
    if jobs.len() == 1 {
        return vec![process(hf, curated, claims, jobs[0].0, jobs[0].1)];
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> =
            jobs.into_iter().map(|(repo, old)| scope.spawn(move || process(hf, curated, claims, repo, old))).collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| Err(HfError("reading the repository failed (a reader panicked)".into())))
            })
            .collect()
    })
}

/// What the list entry alone rules out.
fn prefilter(curated: &MlxCurated, repo: &Repo) -> Result<(), Reason> {
    let Some((owner, _)) = split_id(&repo.id) else {
        return Err(Reason::ExcludedName);
    };
    if !repo.gated.is_open() {
        return Err(Reason::Gated);
    }
    if repo.disabled {
        return Err(Reason::Disabled);
    }
    if repo.private {
        return Err(Reason::Private);
    }
    // A chat model, or one that sees images and answers in text; an unlabelled one is judged by its template.
    if let Some(tag) = repo.pipeline_tag.as_deref()
        && !matches!(tag, "text-generation" | "image-text-to-text")
    {
        return Err(Reason::NotAChatPipeline);
    }
    if curated.exclude_developers.iter().any(|d| d.eq_ignore_ascii_case(owner)) {
        return Err(Reason::ExcludedDeveloper);
    }
    if curated.exclusions().names(&repo.id) {
        return Err(Reason::ExcludedRepo);
    }
    if crate::exclusions::name_has_words(&curated.exclude_name_words, &repo.id) {
        return Err(Reason::ExcludedName);
    }
    // What the list read from `config.json`; the file itself decides when the list says nothing.
    if let Some(model_type) = repo.config.as_ref().and_then(|c| c.model_type.as_deref())
        && !curated.loads(model_type)
    {
        return Err(Reason::ExcludedArchitecture);
    }
    Ok(())
}

pub fn build(
    hf: &(dyn Hf + Sync),
    curated: &MlxCurated,
    previous: &MlxCatalog,
    log: &mut dyn FnMut(String),
) -> Result<(MlxCatalog, Stats), HfError> {
    build_with(hf, curated, previous, previous, false, &kept::today(), log)
}

/// Whether an entry of the last catalog is still one the curated lists let in (a carried sibling is not judged by a list
/// entry, so the lists' own rules are asked again).
fn still_allowed(curated: &MlxCurated, model: &MlxModel) -> bool {
    let Some((owner, _)) = split_id(&model.model_name) else { return false };
    curated.loads(&model.architecture)
        && !curated.exclusions().names(&model.model_name)
        && curated.safety_exclusion(model).is_none()
        && !curated.exclude_developers.iter().any(|d| d.eq_ignore_ascii_case(owner))
        && !crate::exclusions::name_has_words(&curated.exclude_name_words, &model.model_name)
        && (curated.max_bytes == 0 || model.size <= curated.max_bytes || curated.is_always_listed(&model.model_name))
}

/// [`build`] with what it takes from outside (as `assemble::build_with`): `previous` is what may be reused as it is,
/// `fallback` every entry of the last catalog (what a failed read keeps), `refresh` whether everything is read again, and
/// `today` the UTC day.
pub fn build_with(
    hf: &(dyn Hf + Sync),
    curated: &MlxCurated,
    previous: &MlxCatalog,
    fallback: &MlxCatalog,
    refresh: bool,
    today: &str,
    log: &mut dyn FnMut(String),
) -> Result<(MlxCatalog, Stats), HfError> {
    let before: HashMap<String, &MlxModel> = previous.models.iter().map(|m| (m.model_name.to_lowercase(), m)).collect();
    let last: HashMap<String, &MlxModel> = fallback.models.iter().map(|m| (m.model_name.to_lowercase(), m)).collect();
    let always = curated.always_listed();
    let pinned: HashSet<String> = always.iter().map(|id| id.to_lowercase()).collect();
    let mut stats = Stats::default();
    let mut seen: HashSet<String> = HashSet::new();
    let mut models: Vec<MlxModel> = Vec::new();
    let mut notes: HashMap<String, String> = HashMap::new();
    let claims = classify::MakerClaims::default();
    let mut queue: VecDeque<Repo> = VecDeque::new();
    // A pinned repository the list's pages showed is read from them; the rest are asked for one by one when the list is done.
    let mut late: VecDeque<&String> = always.iter().collect();
    // The families with a model read in full: only those can have a quantization the last catalog does not know.
    let mut fresh_families: HashSet<String> = HashSet::new();
    let (mut taken, mut looked_into) = (0usize, 0usize);

    let (mut cursor, mut pages, mut list_done): (Option<String>, usize, bool) = (None, 0, false);
    loop {
        // A batch of repositories to read at once. A repository that would pass the limits if every one before it were
        // taken waits for the batch's outcome, so the result is the one reading them one by one gives.
        let mut batch: Vec<(Repo, bool)> = Vec::new();
        let mut pending = 0usize;
        while batch.len() < READERS {
            if taken + pending >= curated.max_models || looked_into >= curated.max_candidates {
                if !batch.is_empty() {
                    break;
                }
                queue.clear();
                list_done = true;
            }
            let repo = match queue.pop_front() {
                Some(repo) => repo,
                None => {
                    if !list_done && pages < curated.max_list_pages {
                        let page = hf.mlx_list_page(cursor.as_deref())?;
                        pages += 1;
                        stats.listed += page.repos.len();
                        stats.unreadable += page.skipped;
                        list_done = page.next.is_none();
                        cursor = page.next;
                        queue.extend(page.repos);
                        continue;
                    }
                    let Some(id) = late.pop_front() else { break };
                    if seen.contains(&id.to_lowercase()) {
                        continue;
                    }
                    match hf.mlx_repo(id) {
                        Ok(repo) => {
                            stats.note_rename(log, id, &repo.id);
                            repo
                        }
                        Err(e) => {
                            stats.read_failed(log, id, &e.to_string());
                            let key = id.to_lowercase();
                            match before.get(&key).or_else(|| last.get(&key)) {
                                Some(old) => {
                                    seen.insert(key);
                                    models.extend(keep_old(*old, today, &mut stats, log));
                                }
                                None => stats.failed += 1,
                            }
                            continue;
                        }
                    }
                }
            };
            let key = repo.id.to_lowercase();
            if seen.contains(&key) {
                continue;
            }
            if let Err(reason) = prefilter(curated, &repo) {
                stats.reject(log, &repo.id, reason);
                continue;
            }
            let is_pinned = pinned.contains(&key);
            if !is_pinned && let Some(reason) = curated.exclusions().popularity(&repo, today) {
                stats.reject(log, &repo.id, reason);
                continue;
            }
            seen.insert(key);
            stats.examined += 1;
            if !is_pinned {
                looked_into += 1;
                pending += 1;
            }
            batch.push((repo, is_pinned));
        }
        if batch.is_empty() {
            break;
        }
        let outcomes = process_batch(
            hf,
            curated,
            &claims,
            batch.iter().map(|(repo, _)| (repo, before.get(&repo.id.to_lowercase()).copied())),
        );
        for ((repo, is_pinned), outcome) in batch.into_iter().zip(outcomes) {
            let key = repo.id.to_lowercase();
            // As in `assemble.rs`: a listed repository with neither a README nor a like is left out.
            let outcome = match outcome {
                Ok(Outcome::Reused(m) | Outcome::Fetched { model: m, .. })
                    if !is_pinned && curated.exclusions().bare(!m.readme.is_empty(), m.likes) =>
                {
                    Ok(Outcome::Rejected(Reason::Bare))
                }
                other => other,
            };
            match outcome {
                Ok(Outcome::Reused(model)) => {
                    if let Some(note) = describe::base_model_note(&repo.tags) {
                        notes.insert(key.clone(), note);
                    }
                    stats.reused += 1;
                    taken += usize::from(!is_pinned);
                    models.push(model);
                }
                Ok(Outcome::Fetched { model, note }) => {
                    stats.fetched += 1;
                    fresh_families.insert(variant_family(&model.model_name));
                    if let Some(note) = note {
                        notes.insert(key.clone(), note);
                    }
                    taken += usize::from(!is_pinned);
                    let place =
                        if is_pinned { "pinned".to_string() } else { format!("{taken}/{}", curated.max_models) };
                    log(format!("[{place}] read {}: {} files, {} bytes", repo.id, model.files.len(), model.size));
                    models.push(model);
                }
                Ok(Outcome::Rejected(reason)) => stats.reject(log, &repo.id, reason),
                Err(e) => {
                    stats.read_failed(log, &repo.id, &e.to_string());
                    match before.get(&key).or_else(|| last.get(&key)) {
                        Some(old) => {
                            taken += usize::from(!is_pinned);
                            models.extend(keep_old(*old, today, &mut stats, log));
                        }
                        None => stats.failed += 1,
                    }
                }
            }
        }
    }

    // A model is offered with all its quantizations by its owner, not only those downloads put in the list: one search
    // per model for the owner's repositories of the same name, each judged as any other, on top of the limit. The search
    // is made when everything is read again and for a family with a model read in full; for any other the last catalog's
    // other quantizations are carried over, and a new one by an owner that is not among the most downloaded waits for the
    // weekly run that reads everything.
    let mut families: Vec<(String, String, String)> = Vec::new();
    for model in &models {
        let family = variant_family(&model.model_name);
        if !families.iter().any(|(key, _, _)| key == &family)
            && let Some((owner, name)) = split_id(&model.model_name)
        {
            families.push((family, owner.to_string(), family_name(name).to_string()));
        }
    }
    let mut siblings = 0usize;
    for (family, owner, name) in families {
        if siblings >= curated.max_siblings {
            break;
        }
        if !refresh && !fresh_families.contains(&family) {
            stats.families_carried += 1;
            for old in previous.models.iter().filter(|m| variant_family(&m.model_name) == family) {
                let key = old.model_name.to_lowercase();
                if siblings >= curated.max_siblings
                    || seen.contains(&key)
                    || !still_allowed(curated, old)
                    || (!pinned.contains(&key) && old.downloads < curated.min_downloads_30d)
                {
                    continue;
                }
                seen.insert(key);
                let mut model = old.clone();
                model.failing_since = None;
                stats.reused += 1;
                siblings += 1;
                models.push(model);
            }
            continue;
        }
        let found = match hf.mlx_search(&owner, &name) {
            Ok(found) => found,
            Err(e) => {
                log(format!("the other quantizations of {owner}/{name}: {e}"));
                continue;
            }
        };
        let mut candidates: VecDeque<Repo> = VecDeque::new();
        for repo in found {
            let key = repo.id.to_lowercase();
            if seen.contains(&key) || variant_family(&repo.id) != family {
                continue;
            }
            seen.insert(key);
            if let Err(reason) = prefilter(curated, &repo) {
                stats.reject(log, &repo.id, reason);
                continue;
            }
            // Each quantization by its own downloads: a 4-bit build everyone takes does not carry a 5-bit one nobody does.
            if !pinned.contains(&repo.id.to_lowercase()) && repo.downloads < curated.min_downloads_30d {
                stats.reject(log, &repo.id, Reason::TooFewDownloads);
                continue;
            }
            candidates.push_back(repo);
        }
        // Read in batches no larger than the room left, so the limit holds as it does read one by one.
        while siblings < curated.max_siblings && !candidates.is_empty() {
            let room = (curated.max_siblings - siblings).min(READERS);
            let batch: Vec<Repo> = candidates.drain(..room.min(candidates.len())).collect();
            stats.examined += batch.len();
            let outcomes = process_batch(
                hf,
                curated,
                &claims,
                batch.iter().map(|repo| (repo, before.get(&repo.id.to_lowercase()).copied())),
            );
            for (repo, outcome) in batch.into_iter().zip(outcomes) {
                let key = repo.id.to_lowercase();
                match outcome {
                    Ok(Outcome::Reused(model)) => {
                        if let Some(note) = describe::base_model_note(&repo.tags) {
                            notes.insert(key.clone(), note);
                        }
                        stats.reused += 1;
                        siblings += 1;
                        models.push(model);
                    }
                    Ok(Outcome::Fetched { model, note }) => {
                        stats.fetched += 1;
                        siblings += 1;
                        if let Some(note) = note {
                            notes.insert(key, note);
                        }
                        log(format!(
                            "[variant {siblings}] read {}: {} files, {} bytes",
                            repo.id,
                            model.files.len(),
                            model.size
                        ));
                        models.push(model);
                    }
                    Ok(Outcome::Rejected(reason)) => stats.reject(log, &repo.id, reason),
                    Err(e) => {
                        stats.read_failed(log, &repo.id, &e.to_string());
                        match before.get(&key).or_else(|| last.get(&key)) {
                            Some(old) => models.extend(keep_old(*old, today, &mut stats, log)),
                            None => stats.failed += 1,
                        }
                    }
                }
            }
        }
    }

    // An entry kept after an error or carried over was not judged by `process`: the exclusions apply to it as well.
    let marked = |id: &str| curated.marks.iter().any(|m| m.repo.eq_ignore_ascii_case(id));
    run::drop_excluded(&mut models, &curated.exclusions(), marked, &mut stats, log);
    stats.find_missing_pins(&always, models.iter().map(Entry::name));
    // A text the quantizations of one model share is that model's, not a blurb; one quantization with no text takes
    // its family's.
    run::drop_shared_blurbs(&mut models, &notes, variant_family);
    run::fill_from_family(&mut models, variant_family);
    models.sort_by_key(|m| m.model_name.to_lowercase());
    Ok((
        MlxCatalog {
            format: FORMAT,
            engine: ENGINE.to_string(),
            rules: RULES,
            models,
            external: curated.external.clone(),
        },
        stats,
    ))
}

/// The JSON of a small file, or nothing when it is not JSON.
fn json_of(bytes: &[u8]) -> Option<serde_json::Value> {
    serde_json::from_slice(bytes).ok()
}

/// The chat template a tokenizer configuration holds: a text, or the `default` of a named list.
fn template_in(value: &serde_json::Value) -> Option<String> {
    match value.get("chat_template")? {
        serde_json::Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        serde_json::Value::Array(list) => list
            .iter()
            .find(|t| t.get("name").and_then(|n| n.as_str()) == Some("default"))
            .or_else(|| list.first())
            .and_then(|t| t.get("template"))
            .and_then(|t| t.as_str())
            .filter(|t| !t.trim().is_empty())
            .map(str::to_string),
        _ => None,
    }
}

/// The window a configuration states, for a model or the text part of one: `max_position_embeddings`, else
/// `model_max_length` (Inkling 2 states its window only so, in `text_config`). A default the configuration leaves unsaid
/// (Gemma 3's text part) is not guessed.
fn context_of(config: &serde_json::Value) -> Option<u64> {
    let field = |v: &serde_json::Value, key: &str| v.get(key).and_then(|n| n.as_u64()).filter(|n| *n > 0);
    let text = config.get("text_config");
    ["max_position_embeddings", "model_max_length"]
        .iter()
        .find_map(|key| field(config, key).or_else(|| text.and_then(|t| field(t, key))))
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn process(
    hf: &dyn Hf,
    curated: &MlxCurated,
    claims: &classify::MakerClaims,
    repo: &Repo,
    old: Option<&MlxModel>,
) -> Result<Outcome, HfError> {
    let Some(rev) = repo.sha.clone() else {
        return Ok(Outcome::Rejected(Reason::NoCommit));
    };
    if let Some(old) = old.filter(|o| o.sha == rev) {
        if !curated.loads(&old.architecture) {
            return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
        }
        if let Some(reason) = curated.safety_exclusion(old) {
            return Ok(Outcome::Rejected(reason));
        }
        let mut model = old.clone();
        model.downloads = repo.downloads;
        if repo.downloads_all_time.is_some() {
            model.downloads_all_time = repo.downloads_all_time;
        }
        model.likes = repo.likes;
        model.failing_since = None;
        // The list's tags are this commit's: an entry made before the field had it gets it without being read again.
        if let Some(base) = describe::base_model(&repo.tags) {
            model.base_model = Some(base);
        }
        // An entry left with no description (its README's paragraph was a blurb) says what it was made from.
        if model.description.is_empty()
            && let Some(note) = describe::base_model_note(&repo.tags)
        {
            model.description = note;
        }
        return Ok(Outcome::Reused(model));
    }
    let Some((developer, _)) = split_id(&repo.id) else {
        return Ok(Outcome::Rejected(Reason::ExcludedName));
    };
    let id = repo.id.as_str();

    // The folder: the files of the top level a model folder holds.
    let tree = hf.tree(id, &rev)?;
    let entries: Vec<&TreeEntry> =
        tree.iter().filter(|e| e.kind == "file" && !e.path.contains('/') && wanted(&e.path)).collect();
    let has = |name: &str| entries.iter().any(|e| e.path.eq_ignore_ascii_case(name));
    if !entries.iter().any(|e| e.path.to_ascii_lowercase().ends_with(".safetensors")) {
        return Ok(Outcome::Rejected(Reason::NoWholeFile));
    }
    if !has("config.json") || !TOKENIZERS.iter().any(|t| has(t)) {
        return Ok(Outcome::Rejected(Reason::MissingFiles));
    }

    // The small files are read once: to be understood and to be hashed.
    let mut bodies: HashMap<String, Vec<u8>> = HashMap::new();
    let mut read = |name: &str, limit: u64| -> Result<Option<Vec<u8>>, HfError> {
        if let Some(body) = bodies.get(name) {
            return Ok(Some(body.clone()));
        }
        let body = hf.small_file(id, &rev, name, limit)?;
        if let Some(body) = &body {
            bodies.insert(name.to_string(), body.clone());
        }
        Ok(body)
    };

    let Some(config) = read("config.json", CONFIG_LIMIT)?.as_deref().and_then(json_of) else {
        return Ok(Outcome::Rejected(Reason::MissingFiles));
    };
    let Some(architecture) = config.get("model_type").and_then(|t| t.as_str()).map(str::to_string) else {
        return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
    };
    if !curated.loads(&architecture) {
        return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
    }
    // A model that sees images, as the engine loads one (`Engine.takesImages`); an architecture the engine loads only
    // that way is no text model without its vision tower and processor.
    let vision = curated.sees(&architecture)
        && config.get("vision_config").is_some_and(|v| v.is_object())
        && (has("preprocessor_config.json") || has("processor_config.json"));
    if !vision && !curated.model_types.iter().any(|t| t.eq_ignore_ascii_case(&architecture)) {
        return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
    }
    let quantization = config.get("quantization").or_else(|| config.get("quantization_config"));
    // A mode named for one layer only (a mixed build) must be one the engine reads too, not only the top-level one.
    if let Some(layers) = quantization.and_then(|q| q.as_object()) {
        let readable = |mode: &str| matches!(mode, "affine" | "mxfp4" | "nvfp4" | "mxfp8");
        if layers.values().filter_map(|layer| layer.get("mode").and_then(|m| m.as_str())).any(|mode| !readable(mode)) {
            return Ok(Outcome::Rejected(Reason::UnsupportedQuantization));
        }
    }
    let bits = match quantization {
        None => None,
        Some(q) => {
            let mode = q.get("mode").and_then(|m| m.as_str()).unwrap_or("affine");
            match (mode, q.get("bits").and_then(|b| b.as_u64())) {
                ("affine", Some(bits)) if curated.bits.contains(&bits) => Some(bits),
                // The engine's microscaling floats (mlx-swift's `QuantizationMode`): their width is the mode's own.
                ("mxfp4" | "nvfp4", _) => Some(4),
                ("mxfp8", _) => Some(8),
                _ => return Ok(Outcome::Rejected(Reason::UnsupportedQuantization)),
            }
        }
    };

    // Every part the weights' index names is in the folder.
    if has("model.safetensors.index.json") {
        let Some(index) = read("model.safetensors.index.json", SMALL_FILE_LIMIT)?.as_deref().and_then(json_of) else {
            return Ok(Outcome::Rejected(Reason::MissingFiles));
        };
        let parts: HashSet<&str> = index
            .get("weight_map")
            .and_then(|m| m.as_object())
            .map(|m| m.values().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        if parts.is_empty() || !parts.iter().all(|part| has(part)) {
            return Ok(Outcome::Rejected(Reason::MissingFiles));
        }
        let names: Vec<&str> = index
            .get("weight_map")
            .and_then(|m| m.as_object())
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default();
        if unreadable_layout(&architecture, &names) {
            return Ok(Outcome::Rejected(Reason::UnreadableLayout));
        }
    }

    // The chat template: the tokenizer's configuration, or a file of its own.
    let mut template = None;
    if has("tokenizer_config.json") {
        template = read("tokenizer_config.json", SMALL_FILE_LIMIT)?
            .as_deref()
            .and_then(json_of)
            .as_ref()
            .and_then(template_in);
    }
    if template.is_none() && has("chat_template.jinja") {
        template = read("chat_template.jinja", SMALL_FILE_LIMIT)?
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .filter(|t| !t.trim().is_empty());
    }
    if template.is_none() && has("chat_template.json") {
        template =
            read("chat_template.json", SMALL_FILE_LIMIT)?.as_deref().and_then(json_of).as_ref().and_then(template_in);
    }
    let Some(template) = template else {
        return Ok(Outcome::Rejected(Reason::NoChatTemplate));
    };

    // Each file with its size and SHA-256: Hugging Face's for a file in LFS, this program's for one in git.
    let mut files = Vec::with_capacity(entries.len());
    for entry in &entries {
        let (size, sha256) = match &entry.lfs {
            Some(lfs) => (if lfs.size > 0 { lfs.size } else { entry.size.unwrap_or(0) }, lfs.oid.to_ascii_lowercase()),
            None => match read(&entry.path, SMALL_FILE_LIMIT)? {
                Some(body) => (body.len() as u64, hex(&body)),
                None => return Ok(Outcome::Rejected(Reason::MissingFiles)),
            },
        };
        files.push(FolderFile {
            name: entry.path.clone(),
            path: format!("https://huggingface.co/{id}/resolve/{rev}/{}", encode_path(&entry.path)),
            size,
            sha256,
        });
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    let size: u64 = files.iter().map(|f| f.size).sum();
    if curated.max_bytes > 0 && size > curated.max_bytes && !curated.is_always_listed(id) {
        return Ok(Outcome::Rejected(Reason::TooLarge));
    }

    // The scan comes with the answer for a repository asked for on its own, else it is one request more; one it cannot
    // give leaves the scan `unknown`. Code is looked for in the tree, the tags and every configuration read above.
    let scan = repo.security_repo_status.clone().or_else(|| hf.security(id).ok().flatten());
    let configs: Vec<serde_json::Value> = [
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
    ]
    .iter()
    .filter_map(|name| bodies.get(*name))
    .filter_map(|body| json_of(body))
    .collect();
    let license_id = repo
        .card_data
        .as_ref()
        .and_then(|c| c.license())
        .or_else(|| safety::license_from_tags(&repo.tags).map(str::to_string));
    let Ok(safety) = safety::assess(&Evidence {
        tree: &tree,
        tags: &repo.tags,
        configs: &configs,
        license: license_id.as_deref(),
        scan: scan.as_ref(),
    }) else {
        return Ok(Outcome::Rejected(Reason::Flagged));
    };
    if let Some(reason) = curated.safety_exclusion_of(id, &safety) {
        return Ok(Outcome::Rejected(reason));
    }
    let params = known_params(bits, safety::params(repo.safetensors.as_ref().and_then(|s| s.total)));

    let readme = hf.readme(id, &rev)?;
    let note = describe::base_model_note(&repo.tags);
    let first = readme.as_deref().map(describe::description).unwrap_or_default();
    let description = if is_conversion_blurb(&first) {
        instead_of_blurb(&first, note.clone())
    } else {
        Some(first).filter(|text| !text.is_empty()).or_else(|| note.clone()).unwrap_or_default()
    };
    let capabilities = {
        let tools = classify::template_takes_tools(&template);
        let mut found = classify::capabilities(&Signals {
            id,
            tags: &repo.tags,
            pipeline_tag: repo.pipeline_tag.as_deref(),
            tools: Some(tools),
            // Sound and video are never offered: the engine takes text and pictures. Vision is the folder's.
            has_projector: false,
            readme: readme.as_deref(),
            maker_says_agent: tools && claims.says_agent(hf, &repo.tags),
            experts: Some(classify::config_has_experts(&config)),
        });
        if vision {
            found.push(classify::VISION.to_string());
            found.sort();
        }
        found
    };
    let active_params =
        capabilities.iter().any(|c| c == classify::MOE).then(|| safety::active_params(id, params)).flatten();
    Ok(Outcome::Fetched {
        model: MlxModel {
            model_name: repo.id.clone(),
            base_model: describe::base_model(&repo.tags),
            developer: developer.to_string(),
            sha: rev.clone(),
            description,
            downloads: repo.downloads,
            downloads_all_time: repo.downloads_all_time,
            likes: repo.likes,
            created_at: repo.created_at.clone(),
            updated_at: repo.last_modified.clone(),
            license: repo.card_data.as_ref().and_then(|c| c.license()).and_then(|l| describe::label(&l)),
            pipeline_tag: repo.pipeline_tag.as_deref().and_then(describe::label),
            architecture,
            context_length: context_of(&config),
            bits,
            capabilities,
            readme: readme.map(|_| format!("https://huggingface.co/{id}/resolve/{rev}/README.md")).unwrap_or_default(),
            size,
            files,
            collm: None,
            params,
            active_params,
            safety: Some(safety),
            failing_since: None,
        },
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::{FileIssue, Lfs, ListPage, RepoConfig, RepoSecurity, SafetensorsInfo};
    use std::sync::Mutex;

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
    const WEIGHTS_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const TEMPLATE: &str = "{% for m in messages %}{{ m.content }}{% endfor %}{% if tools %}{{ tools }}{% endif %}";

    /// Hugging Face answered from memory: one repository per id, its files by name.
    #[derive(Default)]
    struct Fake {
        repos: Vec<Repo>,
        /// Repositories the list does not give (too few downloads), found only by a search of their owner.
        unlisted: Vec<Repo>,
        files: HashMap<(String, String), Vec<u8>>,
        lfs: HashMap<(String, String), (u64, String)>,
        /// READMEs by repository; any other has a plain one.
        readmes: HashMap<String, String>,
        asked: Mutex<Vec<String>>,
        /// Repositories whose tree does not answer.
        tree_fails: HashSet<String>,
        /// The scan of a repository, for the ones whose answer does not carry it.
        security: HashMap<String, RepoSecurity>,
    }

    impl Fake {
        fn with(mut self, id: &str, model_type: &str, files: &[(&str, &str)], weights: &[&str]) -> Self {
            self.repos.push(Repo {
                id: id.to_string(),
                downloads: 10,
                sha: Some(SHA.to_string()),
                pipeline_tag: Some("text-generation".into()),
                config: Some(RepoConfig { model_type: Some(model_type.to_string()) }),
                ..Repo::default()
            });
            for (name, body) in files {
                self.files.insert((id.to_string(), name.to_string()), body.as_bytes().to_vec());
            }
            for name in weights {
                self.lfs.insert((id.to_string(), name.to_string()), (1000, WEIGHTS_SHA.to_string()));
            }
            self
        }
    }

    impl Hf for Fake {
        fn list_page(&self, _: Option<&str>) -> Result<ListPage, HfError> {
            unreachable!("the MLX catalog never reads the GGUF list")
        }
        fn repo(&self, _: &str) -> Result<Repo, HfError> {
            unreachable!()
        }
        fn mlx_list_page(&self, _: Option<&str>) -> Result<ListPage, HfError> {
            let listed = self.repos.iter().filter(|r| !self.unlisted.iter().any(|u| u.id == r.id)).cloned().collect();
            Ok(ListPage { repos: listed, next: None, skipped: 0 })
        }
        fn mlx_search(&self, author: &str, text: &str) -> Result<Vec<Repo>, HfError> {
            self.asked.lock().unwrap().push(format!("search {author} {text}"));
            Ok(self
                .repos
                .iter()
                .filter(|r| {
                    r.id.starts_with(&format!("{author}/")) && r.id.to_lowercase().contains(&text.to_lowercase())
                })
                .cloned()
                .collect())
        }
        fn tree(&self, id: &str, _: &str) -> Result<Vec<TreeEntry>, HfError> {
            self.asked.lock().unwrap().push(format!("tree {id}"));
            if self.tree_fails.contains(id) {
                return Err(HfError(format!("{id}: HTTP 503")));
            }
            let mut out = Vec::new();
            for ((repo, name), body) in &self.files {
                if repo == id {
                    out.push(TreeEntry {
                        kind: "file".into(),
                        path: name.clone(),
                        size: Some(body.len() as u64),
                        lfs: None,
                    });
                }
            }
            for ((repo, name), (size, oid)) in &self.lfs {
                if repo == id {
                    out.push(TreeEntry {
                        kind: "file".into(),
                        path: name.clone(),
                        size: Some(*size),
                        lfs: Some(Lfs { oid: oid.clone(), size: *size }),
                    });
                }
            }
            out.push(TreeEntry { kind: "file".into(), path: "README.md".into(), size: Some(5), lfs: None });
            out.push(TreeEntry { kind: "file".into(), path: "sub/model.safetensors".into(), size: Some(5), lfs: None });
            Ok(out)
        }
        fn security(&self, id: &str) -> Result<Option<RepoSecurity>, HfError> {
            self.asked.lock().unwrap().push(format!("security {id}"));
            Ok(self.security.get(id).cloned())
        }
        fn readme(&self, id: &str, _: &str) -> Result<Option<String>, HfError> {
            self.asked.lock().unwrap().push(format!("readme {id}"));
            Ok(Some(self.readmes.get(id).cloned().unwrap_or_else(|| {
                "# A model\n\nA small model that answers questions about the weather in plain words.\n".into()
            })))
        }
        fn small_file(&self, id: &str, _: &str, path: &str, limit: u64) -> Result<Option<Vec<u8>>, HfError> {
            self.asked.lock().unwrap().push(format!("file {id} {path}"));
            match self.files.get(&(id.to_string(), path.to_string())) {
                Some(body) if body.len() as u64 > limit => Err(HfError("too large".into())),
                other => Ok(other.cloned()),
            }
        }
    }

    #[test]
    fn external_cards_are_links_outside_the_installable_list() {
        let curated = MlxCurated::parse(include_str!("../mlx.toml")).unwrap();
        let catalog = MlxCatalog::try_from_text(include_str!("../mlx.json")).unwrap();
        assert_eq!(catalog.external, curated.external);
        for card in &catalog.external {
            assert!(curated.exclusions().names(&card.model_name));
            assert!(!catalog.models.iter().any(|m| m.model_name.eq_ignore_ascii_case(&card.model_name)));
        }
        assert_eq!(MlxCatalog::try_from_text(&render(&catalog)).unwrap(), catalog);
    }

    fn curated() -> MlxCurated {
        MlxCurated::parse("model_types = [\"qwen3\", \"llama\"]\nvision_model_types = [\"qwen2_5_vl\", \"qwen3\"]\n")
            .unwrap()
    }

    fn config(extra: &str) -> String {
        format!("{{\"model_type\":\"qwen3\",\"max_position_embeddings\":40960{extra}}}")
    }

    fn tokenizer_config() -> String {
        serde_json::json!({ "chat_template": TEMPLATE }).to_string()
    }

    fn run(fake: &Fake) -> (MlxCatalog, Stats) {
        build(fake, &curated(), &MlxCatalog::empty(), &mut |_| {}).unwrap()
    }

    #[test]
    fn a_whole_folder_becomes_an_entry_with_every_file_s_size_and_sha256() {
        let cfg = config(",\"quantization\":{\"group_size\":64,\"bits\":4}");
        let tok = tokenizer_config();
        let fake = Fake::default().with(
            "mlx-community/Tiny-4bit",
            "qwen3",
            &[("config.json", &cfg), ("tokenizer_config.json", &tok), ("tokenizer.json", "{}")],
            &["model.safetensors"],
        );
        let (mut catalog, stats) = run(&fake);
        assert_eq!(stats.fetched, 1, "{stats:?}");
        assert!(catalog.drop_malformed().is_empty());
        let model = &catalog.models[0];
        assert_eq!(model.architecture, "qwen3");
        assert_eq!(model.bits, Some(4));
        assert_eq!(model.context_length, Some(40960));
        assert!(model.capabilities.contains(&"tools".to_string()), "{:?}", model.capabilities);
        let names: Vec<&str> = model.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
            "no README, nothing below the top"
        );
        let config_file = &model.files[0];
        assert_eq!(config_file.sha256, hex(cfg.as_bytes()), "a file in git is hashed here");
        assert_eq!(config_file.size, cfg.len() as u64);
        assert_eq!(
            config_file.path,
            format!("https://huggingface.co/mlx-community/Tiny-4bit/resolve/{SHA}/config.json")
        );
        assert_eq!(model.files[1].sha256, WEIGHTS_SHA, "a file in LFS has Hugging Face's");
        assert_eq!(model.size, model.files.iter().map(|f| f.size).sum::<u64>());
        // Read once, though it is both understood and hashed.
        assert_eq!(fake.asked.lock().unwrap().iter().filter(|a| a.ends_with(" config.json")).count(), 1);
        let text = render(&catalog);
        assert!(text.starts_with(&format!("{{\"format\":1,\"engine\":\"mlx\",\"rules\":{RULES},\"models\":[\n")));
        assert_eq!(MlxCatalog::from_text(&text), catalog);
    }

    #[test]
    fn what_the_engine_cannot_run_or_the_folder_lacks_is_left_out_and_said_why() {
        let tok = tokenizer_config();
        let base = [("tokenizer_config.json", tok.as_str()), ("tokenizer.json", "{}")];
        let with = |fake: Fake, id: &str, model_type: &str, cfg: &str, more: &[(&str, &str)], weights: &[&str]| {
            let mut files = vec![("config.json", cfg)];
            files.extend(base.iter().copied());
            files.extend(more.iter().copied());
            fake.with(id, model_type, &files, weights)
        };
        let gemma = "{\"model_type\":\"gemma9\"}";
        let one_bit = config(",\"quantization\":{\"bits\":1}");
        // A mode the engine has no kernel for.
        let mx = config(",\"quantization\":{\"bits\":4,\"mode\":\"oq\"}");
        let index =
            "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\"}}";
        let plain = config("");
        let fake = Fake::default();
        let fake = with(fake, "a/unknown-arch", "gemma9", gemma, &[], &["model.safetensors"]);
        let fake = with(fake, "a/one-bit", "qwen3", &one_bit, &[], &["model.safetensors"]);
        let fake = with(fake, "a/mx", "qwen3", &mx, &[], &["model.safetensors"]);
        let fake = with(
            fake,
            "a/missing-part",
            "qwen3",
            &plain,
            &[("model.safetensors.index.json", index)],
            &["model-00001-of-00002.safetensors"],
        );
        let fake = with(fake, "a/no-weights", "qwen3", &plain, &[], &[]);
        let fake = fake.with(
            "a/no-template",
            "qwen3",
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("tokenizer_config.json", "{}")],
            &["model.safetensors"],
        );
        let fake = fake.with("a/no-tokenizer", "qwen3", &[("config.json", &plain)], &["model.safetensors"]);
        let (catalog, stats) = run(&fake);
        assert!(catalog.models.is_empty(), "{:?}", catalog.models);
        let count = |r: Reason| stats.rejected.get(&r).copied().unwrap_or(0);
        assert_eq!(count(Reason::ExcludedArchitecture), 1);
        assert_eq!(count(Reason::UnsupportedQuantization), 2);
        assert_eq!(count(Reason::MissingFiles), 2);
        assert_eq!(count(Reason::NoWholeFile), 1);
        assert_eq!(count(Reason::NoChatTemplate), 1);
        // The architecture the list read is enough to pass a repository by without a request.
        assert!(!fake.asked.lock().unwrap().iter().any(|a| a.contains("unknown-arch")));
    }

    #[test]
    fn a_folder_that_sees_images_is_offered_with_vision_and_one_without_its_processor_is_not() {
        let tok = tokenizer_config();
        let vl = r#"{"model_type":"qwen2_5_vl","vision_config":{"depth":32},"text_config":{"max_position_embeddings":32768}}"#;
        let mut fake = Fake::default()
            .with(
                "o/Sees-4bit",
                "qwen2_5_vl",
                &[
                    ("config.json", vl),
                    ("tokenizer.json", "{}"),
                    ("tokenizer_config.json", &tok),
                    ("preprocessor_config.json", "{}"),
                ],
                &["model.safetensors"],
            )
            .with(
                "o/Blind-4bit",
                "qwen2_5_vl",
                &[("config.json", vl), ("tokenizer.json", "{}"), ("tokenizer_config.json", &tok)],
                &["model.safetensors"],
            )
            .with(
                "o/Text-4bit",
                "qwen3",
                &[("config.json", &config("")), ("tokenizer.json", "{}"), ("tokenizer_config.json", &tok)],
                &["model.safetensors"],
            )
            .with(
                "o/Talks-4bit",
                "qwen3",
                &[("config.json", &config("")), ("tokenizer.json", "{}"), ("tokenizer_config.json", &tok)],
                &["model.safetensors"],
            );
        // Hugging Face labels a model that sees images `image-text-to-text`; one that speaks is no chat model here.
        fake.repos[0].pipeline_tag = Some("image-text-to-text".into());
        fake.repos[3].pipeline_tag = Some("text-to-speech".into());
        let (catalog, stats) = run(&fake);
        let names: Vec<&str> = catalog.models.iter().map(|m| m.model_name.as_str()).collect();
        assert_eq!(names, ["o/Sees-4bit", "o/Text-4bit"], "{stats:?}");
        let sees = &catalog.models[0];
        assert!(sees.capabilities.contains(&"vision".to_string()), "{:?}", sees.capabilities);
        assert!(sees.files.iter().any(|f| f.name == "preprocessor_config.json"));
        assert!(!catalog.models[1].capabilities.contains(&"vision".to_string()));
        assert_eq!(
            stats.rejected.get(&Reason::ExcludedArchitecture).copied(),
            Some(1),
            "a vision architecture without its processor"
        );
        assert_eq!(stats.rejected.get(&Reason::NotAChatPipeline).copied(), Some(1));
    }

    // "google" found no Gemma: the one who quantized a model is not its maker; the repository it was made from is.
    #[test]
    fn an_entry_names_the_repository_it_was_made_from_and_an_unchanged_one_gets_it_from_the_list() {
        let plain = config("");
        let files: &[(&str, &str)] =
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)];
        let mut fake = Fake::default().with("o/Gemma-4bit", "qwen3", files, &["model.safetensors"]);
        fake.repos[0].tags = vec![
            "base_model:google/gemma-4-26B-A4B-it".into(),
            "base_model:quantized:google/gemma-4-26B-A4B-it".into(),
        ];
        let (first, _) = run(&fake);
        assert_eq!(first.models[0].base_model.as_deref(), Some("google/gemma-4-26B-A4B-it"));
        assert!(render(&first).contains(r#""base_model":"google/gemma-4-26B-A4B-it""#));
        // An entry carried from a catalog made before the field: the list's tags fill it, nothing is read again.
        let mut older = first.clone();
        older.models[0].base_model = None;
        fake.asked.lock().unwrap().clear();
        let (again, stats) = build(&fake, &curated(), &older.carried(false), &mut |_| {}).unwrap();
        assert_eq!(stats.reused, 1);
        assert_eq!(again.models[0].base_model.as_deref(), Some("google/gemma-4-26B-A4B-it"));
    }

    #[test]
    fn a_template_of_its_own_file_counts_and_an_unchanged_repository_costs_no_request() {
        let plain = config("");
        let fake = Fake::default().with(
            "o/Model",
            "qwen3",
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)],
            &["model.safetensors"],
        );
        let (first, _) = run(&fake);
        assert_eq!(first.models.len(), 1);
        fake.asked.lock().unwrap().clear();
        let (again, stats) = build(&fake, &curated(), &first.carried(false), &mut |_| {}).unwrap();
        assert_eq!(stats.reused, 1);
        // Only the search for the model's other quantizations: nothing of the repository is read again.
        assert!(
            fake.asked.lock().unwrap().iter().all(|a| a.starts_with("search ")),
            "{:?}",
            fake.asked.lock().unwrap()
        );
        assert_eq!(again.models, first.models);
        // Another rule version reads it again.
        let mut older = first.clone();
        older.rules = 0;
        assert!(older.carried(false).models.is_empty());
        // A version that touched only Inkling 2 reads again only Inkling 2 entries; the rest are carried over.
        let mut inkling = first.models[0].clone();
        inkling.model_name = "o/Inkling".into();
        inkling.architecture = "inkling2".into();
        let mixed = MlxCatalog { models: vec![first.models[0].clone(), inkling], ..first.clone() };
        let next = RULES + 1;
        let touched = [(next, crate::model::Touched::Architectures(&["inkling2", "inkling2_loop"]))];
        // `inkling2_loop` is a type mlx.toml names (the run passes those as known); no entry has it yet.
        let (carried, warnings) = mixed.carried_with(false, next, &touched, &["inkling2_loop".to_string()]);
        assert_eq!(carried.models, vec![first.models[0].clone()]);
        assert!(warnings.is_empty(), "{warnings:?}");
        // A name neither an entry nor mlx.toml has (a typo) reads everything, with a warning.
        let (all, warned) = mixed.carried_with(false, next, &touched, &[]);
        assert!(all.models.is_empty());
        assert_eq!(warned.len(), 1);
        assert!(mixed.carried_under(true, next, &touched).models.is_empty(), "--refresh reads everything");
        assert!(mixed.carried_under(false, next, &[]).models.is_empty(), "an unnamed version reads everything");
        assert_eq!(mixed.carried_under(false, RULES, &[]).models, mixed.models, "the same rules carry everything");
    }

    #[test]
    fn an_entry_that_leaves_its_commit_or_names_a_foreign_file_is_malformed() {
        let file = |name: &str| FolderFile {
            name: name.to_string(),
            path: format!("https://huggingface.co/o/m/resolve/{SHA}/{}", encode_path(name)),
            size: 1,
            sha256: WEIGHTS_SHA.to_string(),
        };
        let good = MlxModel {
            model_name: "o/m".into(),
            base_model: None,
            developer: "o".into(),
            sha: SHA.into(),
            description: String::new(),
            downloads: 0,
            likes: 0,
            created_at: None,
            updated_at: None,
            license: None,
            pipeline_tag: None,
            architecture: "qwen3".into(),
            context_length: None,
            bits: None,
            capabilities: vec![],
            readme: String::new(),
            size: 3,
            files: vec![file("config.json"), file("model.safetensors"), file("tokenizer.json")],
            collm: None,
            ..MlxModel::default()
        };
        assert!(good.problems().is_empty(), "{:?}", good.problems());
        // A mark the app would drop is a problem of the entry (the app reads it whole or not at all).
        let mut marked = good.clone();
        marked.collm = Some(CollmMark {
            level: "tested".into(),
            checked: "2026-11-23".into(),
            note: Some("Runs in Collm.".into()),
        });
        assert!(marked.problems().is_empty(), "{:?}", marked.problems());
        marked.collm = Some(CollmMark { level: "loved".into(), checked: "2026-02-30".into(), note: None });
        assert_eq!(marked.problems().len(), 2, "{:?}", marked.problems());
        let mut elsewhere = good.clone();
        elsewhere.files[1].path = "https://example.com/model.safetensors".into();
        assert!(elsewhere.problems().iter().any(|p| p.contains("not the file at this commit")));
        let mut foreign = good.clone();
        foreign.files.push(file("run.sh"));
        foreign.size += 1;
        assert!(foreign.problems().iter().any(|p| p.contains("not a file of a model folder")));
        let mut climbing = good.clone();
        climbing.files[0].name = "../config.json".into();
        assert!(!climbing.problems().is_empty());
        let mut unhashed = good.clone();
        unhashed.files[2].sha256 = "abc".into();
        assert!(unhashed.problems().iter().any(|p| p.contains("SHA-256")));
        let mut wrong_sum = good;
        wrong_sum.size = 99;
        assert!(wrong_sum.problems().iter().any(|p| p.contains("sum")));
    }

    #[test]
    fn the_shipped_mlx_toml_reads_and_names_the_engine_s_architectures() {
        let shipped = MlxCurated::parse(include_str!("../mlx.toml")).unwrap();
        assert!(shipped.loads("qwen3") && shipped.loads("llama") && !shipped.loads("bert"));
        assert_eq!(shipped.bits, default_bits());
        assert!(MlxCurated::parse("model_types = []\nmax_model = 3\n").is_err(), "an unknown key is an error");
    }

    #[test]
    fn a_conversion_blurb_gives_way_to_what_the_model_was_made_from() {
        let blurb = "This model mlx-community/Qwen3-4B-4bit was converted to MLX format from Qwen/Qwen3-4B using mlx-lm version 0.26.2.";
        assert!(is_conversion_blurb(blurb));
        assert!(is_conversion_blurb("The Model a/b was converted to MLX format from c/d using mlx-lm version 0.20."));
        assert!(is_conversion_blurb(
            "Model creator: Qwen Original model: Qwen3-4B MLX quantization: provided by LM Studio team"
        ));
        assert!(is_conversion_blurb("Compatibility: Apple Silicon Macs Model creator: Qwen Original model: Qwen3-4B"));
        assert!(!is_conversion_blurb("A small model that answers questions about the weather."));
        // The tags' note first; the source the blurb names when there are none; nothing when neither says.
        let tags = describe::base_model_note(&["base_model:finetune:x/Base".to_string()]);
        assert_eq!(instead_of_blurb(blurb, tags.clone()), tags.unwrap());
        let named = instead_of_blurb(blurb, None);
        assert!(named.contains("Qwen/Qwen3-4B") && !named.contains("mlx-lm"), "{named}");
        assert_eq!(instead_of_blurb("Model creator: Qwen Original model: Qwen3-4B", None), "");
    }

    #[test]
    fn a_hidden_file_is_no_file_of_a_model_folder() {
        assert!(wanted("model.safetensors") && !wanted("._model.safetensors") && !wanted(".config.json"));
    }

    #[test]
    fn a_name_loses_only_how_it_was_quantized() {
        for (name, family) in [
            ("Qwen3-Coder-Next-MLX-4bit", "Qwen3-Coder-Next"),
            ("Qwen3-Coder-Next-mxfp4", "Qwen3-Coder-Next"),
            ("LFM2.5-24B-A2B-MLX-bf16", "LFM2.5-24B-A2B"),
            ("Model-DWQ-3bit", "Model"),
            ("Model-6bit-gs32", "Model"),
            ("Model-4-bit", "Model"),
            ("gemma-3-270m-it-qat-4bit", "gemma-3-270m-it-qat"),
            ("Qwen3-Coder-30B-A3B-Instruct", "Qwen3-Coder-30B-A3B-Instruct"),
            ("MLX", "MLX"),
        ] {
            assert_eq!(family_name(name), family, "{name}");
        }
        assert_eq!(variant_family("Owner/Qwen3-4B-8bit"), variant_family("owner/qwen3-4b-bf16"));
    }

    #[test]
    fn a_model_is_offered_with_its_owner_s_other_quantizations_and_the_engine_s_microscaling_floats() {
        let tok = tokenizer_config();
        let affine = |bits: u32| config(&format!(",\"quantization\":{{\"group_size\":64,\"bits\":{bits}}}"));
        let (four, three) = (affine(4), affine(3));
        let mx = config(",\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"mxfp4\"}");
        let odd = config(",\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"oq\"}");
        let files = |cfg: &str| {
            vec![
                ("config.json", cfg.to_string()),
                ("tokenizer.json", "{}".to_string()),
                ("tokenizer_config.json", tok.clone()),
            ]
        };
        let with = |fake: Fake, id: &str, cfg: &str| {
            let owned = files(cfg);
            let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
            fake.with(id, "qwen3", &refs, &["model.safetensors"])
        };
        let mut fake = with(Fake::default(), "o/Big-4bit", &four);
        fake = with(fake, "o/Big-3bit", &three);
        fake = with(fake, "o/Big-mxfp4", &mx);
        fake = with(fake, "o/Big-q4", &odd);
        fake = with(fake, "o/Bigger-4bit", &four);
        fake = with(fake, "x/Big-3bit", &three);
        let unlisted: Vec<Repo> = fake.repos.iter().filter(|r| r.id != "o/Big-4bit").cloned().collect();
        fake.unlisted = unlisted;
        let (catalog, stats) = run(&fake);
        let names: Vec<&str> = catalog.models.iter().map(|m| m.model_name.as_str()).collect();
        // The owner's other quantizations of the model, the float one too; not another model of a longer name, not
        // another owner's, not a mode the engine does not read.
        assert_eq!(names, ["o/Big-3bit", "o/Big-4bit", "o/Big-mxfp4"], "{stats:?}");
        assert_eq!(catalog.models[2].bits, Some(4));
        assert!(fake.asked.lock().unwrap().contains(&"search o Big".to_string()), "{:?}", fake.asked.lock().unwrap());
        assert_eq!(stats.rejected.get(&Reason::UnsupportedQuantization).copied(), Some(1));
    }

    #[test]
    fn a_download_floor_judges_the_models_of_the_list_and_their_other_quantizations_but_never_a_pinned_one() {
        let tok = tokenizer_config();
        let cfg = config(",\"quantization\":{\"group_size\":64,\"bits\":4}");
        let owned = [("config.json", cfg), ("tokenizer.json", "{}".to_string()), ("tokenizer_config.json", tok)];
        let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
        let mut fake = Fake::default();
        for id in ["o/Big-4bit", "o/Big-3bit", "p/Tiny-4bit", "q/Pinned-4bit"] {
            fake = fake.with(id, "qwen3", &refs, &["model.safetensors"]);
        }
        for repo in &mut fake.repos {
            repo.downloads = if repo.id == "o/Big-4bit" { 5000 } else { 10 };
        }
        // The 3-bit one is not on the list: only the search of its owner finds it.
        fake.unlisted = fake.repos.iter().filter(|r| r.id == "o/Big-3bit").cloned().collect();
        let curated = with_toml("min_downloads_30d = 1000\npinned = [\"q/Pinned-4bit\"]\n");
        let (catalog, stats) = build(&fake, &curated, &MlxCatalog::empty(), &mut |_| {}).unwrap();
        // The 3-bit build nobody downloads goes, though its 4-bit build is taken.
        assert_eq!(names(&catalog), ["o/Big-4bit", "q/Pinned-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::TooFewDownloads), Some(&2));
        let (all, _) = build(&fake, &with_toml(""), &MlxCatalog::empty(), &mut |_| {}).unwrap();
        assert_eq!(all.models.len(), 4, "off by default");
        // A night that does not search the family again carries the last catalog's other quantizations: the floor holds
        // there too.
        let (carried, _) = build_with(&fake, &curated, &all, &all, false, &kept::today(), &mut |_| {}).unwrap();
        assert!(!names(&carried).contains(&"o/Big-3bit"), "{:?}", names(&carried));
        assert!(names(&carried).contains(&"o/Big-4bit") && names(&carried).contains(&"q/Pinned-4bit"));
    }

    #[test]
    fn the_likes_rule_reads_from_the_toml_and_is_judged_on_the_list_with_the_given_day() {
        let tok = tokenizer_config();
        let cfg = config(",\"quantization\":{\"group_size\":64,\"bits\":4}");
        let owned = [("config.json", cfg), ("tokenizer.json", "{}".to_string()), ("tokenizer_config.json", tok)];
        let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
        let mut fake = Fake::default().with("o/Hyped-4bit", "qwen3", &refs, &["model.safetensors"]);
        fake.repos[0].downloads = 300;
        fake.repos[0].likes = 40;
        fake.repos[0].created_at = Some("2026-11-20T00:00:00.000Z".into());
        let curated = with_toml("likes_over_downloads = { min_likes = 15, max_downloads = 2000, max_age_days = 90 }\n");
        let day = |today: &str| {
            build_with(&fake, &curated, &MlxCatalog::empty(), &MlxCatalog::empty(), false, today, &mut |_| {}).unwrap()
        };
        let (young, stats) = day("2026-12-08");
        assert!(young.models.is_empty());
        assert_eq!(stats.rejected.get(&Reason::InflatedLikes), Some(&1));
        assert_eq!(day("2027-06-01").0.models.len(), 1, "no longer young");
    }

    #[test]
    fn a_conversion_is_an_agent_when_the_readme_of_the_model_it_quantizes_says_so() {
        let cfg = config(",\"quantization\":{\"group_size\":64,\"bits\":4}");
        let tok = tokenizer_config();
        let folder = [("config.json", cfg.as_str()), ("tokenizer_config.json", tok.as_str()), ("tokenizer.json", "{}")];
        let mut fake = Fake::default()
            .with("conv/Helper-30B-4bit", "qwen3", &folder, &["model.safetensors"])
            .with("conv/Helper-30B-8bit", "qwen3", &folder, &["model.safetensors"])
            .with("tune/Helper-30B-Tuned-4bit", "qwen3", &folder, &["model.safetensors"]);
        let quantized = vec!["base_model:quantized:Maker/Helper-30B".to_string()];
        fake.repos[0].tags = quantized.clone();
        fake.repos[1].tags = quantized;
        fake.repos[2].tags = vec!["base_model:finetune:Maker/Helper-30B".to_string()];
        fake.readmes.insert(
            "Maker/Helper-30B".into(),
            "# Helper-30B\n\nAgentic coding: it does tool calling and function calling for agents.\n".into(),
        );

        let (catalog, _) = run(&fake);

        let caps = |id: &str| catalog.models.iter().find(|m| m.model_name == id).unwrap().capabilities.clone();
        assert_eq!(
            caps("conv/Helper-30B-4bit"),
            ["agent", "tools"],
            "the converter's card says nothing; the maker's does"
        );
        assert_eq!(caps("conv/Helper-30B-8bit"), ["agent", "tools"]);
        assert_eq!(caps("tune/Helper-30B-Tuned-4bit"), ["tools"], "a fine-tune is another model");
        let reads = fake.asked.lock().unwrap().iter().filter(|a| *a == "readme Maker/Helper-30B").count();
        assert_eq!(reads, 1, "one read for every quantization");
    }

    #[test]
    fn a_gguf_catalog_is_not_read_as_an_mlx_one() {
        assert!(MlxCatalog::from_text("{\"format\":1,\"rules\":3,\"models\":[]}").models.is_empty());
        assert!(MlxCatalog::from_text("{\"format\":1,\"engine\":\"gguf\",\"rules\":1,\"models\":[]}").engine == ENGINE);
    }

    // The owner (2026-11-23): "Проверено в Collm" in the app was empty: the catalog carried no marks.
    #[test]
    fn marks_are_read_checked_and_listed() {
        let base = "model_types = [\"qwen3\"]\n";
        let good = MlxCurated::parse(&format!(
            "{base}pinned = [\"a/pinned\"]\n[[mark]]\nrepo = \"nace-ai/Qwen3.5-9B-MLX-Q5\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\nnote = \"Agent runs.\"\n[[mark]]\nrepo = \"A/Pinned\"\nlevel = \"tuned\"\nchecked = \"2024-02-29\"\n"
        ))
        .unwrap();
        assert_eq!(good.marks.len(), 2);
        assert_eq!(good.always_listed(), vec!["a/pinned".to_string(), "nace-ai/Qwen3.5-9B-MLX-Q5".to_string()]);
        for (bad, why) in [
            ("repo = \"x\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"", "not owner/name"),
            ("repo = \"o/m\"\nlevel = \"great\"\nchecked = \"2026-11-23\"", "not tested or tuned"),
            ("repo = \"o/m\"\nlevel = \"tested\"\nchecked = \"2026-02-30\"", "YYYY-MM-DD"),
            ("repo = \"o/m\"\nlevel = \"tested\"\nchecked = \"23.11.2026\"", "YYYY-MM-DD"),
            ("repo = \"o/m\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\nnote = \"a\\nb\"", "plain text"),
            ("repo = \"o/m\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\nsomething = 1", "unknown field"),
        ] {
            let err = MlxCurated::parse(&format!("{base}[[mark]]\n{bad}\n")).unwrap_err();
            assert!(err.contains(why), "{bad}: {err}");
        }
        let long = "x".repeat(MARK_NOTE_MAX + 1);
        let err = MlxCurated::parse(&format!(
            "{base}[[mark]]\nrepo = \"o/m\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\nnote = \"{long}\"\n"
        ))
        .unwrap_err();
        assert!(err.contains("longer than"), "{err}");
        let twice = MlxCurated::parse(&format!(
            "{base}[[mark]]\nrepo = \"o/m\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\n[[mark]]\nrepo = \"O/M\"\nlevel = \"tested\"\nchecked = \"2026-11-23\"\n"
        ))
        .unwrap_err();
        assert!(twice.contains("marked twice"), "{twice}");
    }

    #[test]
    fn marks_are_put_on_their_entries_and_taken_off_the_others() {
        let entry = |name: &str| MlxModel {
            model_name: name.into(),
            base_model: None,
            developer: name.split('/').next().unwrap().into(),
            sha: SHA.into(),
            description: String::new(),
            downloads: 0,
            likes: 0,
            created_at: None,
            updated_at: None,
            license: None,
            pipeline_tag: None,
            architecture: "qwen3".into(),
            context_length: None,
            bits: None,
            capabilities: vec![],
            readme: String::new(),
            size: 3,
            files: vec![],
            // An old mark that mlx.toml no longer has.
            collm: Some(CollmMark { level: "tested".into(), checked: "2026-01-01".into(), note: None }),
            ..MlxModel::default()
        };
        let mut catalog =
            MlxCatalog { models: vec![entry("nace-ai/Qwen3.5-9B-MLX-Q5"), entry("o/other")], ..MlxCatalog::empty() };
        let marks = vec![
            MarkEntry {
                repo: "NACE-AI/qwen3.5-9b-mlx-q5".into(),
                level: "tested".into(),
                checked: "2026-11-23".into(),
                note: Some(" Agent runs. ".into()),
            },
            MarkEntry { repo: "o/gone".into(), level: "tested".into(), checked: "2026-11-23".into(), note: None },
        ];
        assert_eq!(catalog.apply_marks(&marks), vec!["o/gone".to_string()]);
        assert_eq!(
            catalog.models[0].collm,
            Some(CollmMark { level: "tested".into(), checked: "2026-11-23".into(), note: Some("Agent runs.".into()) })
        );
        assert_eq!(catalog.models[1].collm, None, "a mark taken out of mlx.toml is taken off");
        let text = render(&catalog);
        assert!(text.contains(r#""collm":{"level":"tested","checked":"2026-11-23","note":"Agent runs."}"#), "{text}");
        assert!(!text.lines().nth(2).unwrap_or_default().contains("collm"), "no mark, no key");
        assert_eq!(MlxCatalog::from_text(&text).models[0].collm, catalog.models[0].collm);
    }

    /// The mlx.toml the workflow runs with parses, and every repository it marks is in the mlx.json beside it.
    #[test]
    fn the_shipped_marks_parse_and_name_listed_models() {
        let curated = MlxCurated::parse(include_str!("../mlx.toml")).unwrap();
        assert!(!curated.marks.is_empty());
        let mut catalog = MlxCatalog::from_text(include_str!("../mlx.json"));
        assert_eq!(catalog.apply_marks(&curated.marks), Vec::<String>::new());
        assert!(catalog.drop_malformed().is_empty());
    }

    #[test]
    fn an_inkling_conversion_in_mlx_vlm_layout_is_not_offered_and_others_are() {
        let vlm = [
            "language_model.model.final_input.query",
            "language_model.lm_head.weight",
            "vision_tower.blocks.0.attn.qkv.weight",
        ];
        assert!(unreadable_layout("inkling2_loop", &vlm));
        assert!(unreadable_layout("inkling2", &vlm));
        let mlx_lm =
            ["model.language_model.final_input.query", "lm_head.weight", "model.vision_tower.blocks.0.attn.qkv.weight"];
        assert!(!unreadable_layout("inkling2_loop", &mlx_lm));
        // A text layout with no language_model (`model.final_input`): the port reads `language_model.final_input` and fails.
        let text_only = ["model.final_input.query", "model.layers.0.self_attn.q_proj.weight", "lm_head.weight"];
        assert!(unreadable_layout("inkling2_loop", &text_only));
        let original = ["model.llm.attn_res.output_query", "model.llm.unembed.weight"];
        assert!(!unreadable_layout("inkling2_loop", &original));
        // Another architecture keeps its own rules.
        assert!(!unreadable_layout("qwen3_5", &vlm));
    }

    #[test]
    fn a_quantized_folder_has_no_parameter_count_the_hub_counts_packed_values() {
        let quantized = config(",\"num_experts\":128,\"quantization\":{\"group_size\":64,\"bits\":8}");
        let tok = tokenizer_config();
        let owned = [("config.json", quantized), ("tokenizer.json", "{}".to_string()), ("tokenizer_config.json", tok)];
        let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
        let mut fake = Fake::default().with("o/Moe-26B-A4B-8bit", "qwen3", &refs, &["model.safetensors"]);
        // What the Hub said of a real 8-bit Inkling 2 Mini of 26 billion parameters.
        fake.repos[0].safetensors = Some(SafetensorsInfo { total: Some(6_896_142_848) });
        let (catalog, _) = run(&fake);
        let model = &catalog.models[0];
        assert_eq!(model.bits, Some(8));
        assert_eq!(model.params, None, "a packed count is no parameter count");
        assert_eq!(model.active_params, Some(4_000_000_000), "the name still says the active size");
        // An entry carried from a run made before the rule loses the packed count; an unquantized one keeps its own.
        let mut carried = catalog.clone();
        carried.models[0].params = Some(6_896_142_848);
        let mut plain = carried.models[0].clone();
        plain.model_name = "o/Dense-8B-bf16".into();
        plain.bits = None;
        plain.params = Some(8_000_000_000);
        carried.models.push(plain);
        carried.forget_packed_params();
        assert_eq!((carried.models[0].params, carried.models[1].params), (None, Some(8_000_000_000)));
    }

    #[test]
    fn a_full_read_takes_the_parameters_the_active_size_the_downloads_and_the_safety_block() {
        let moe =
            config(",\"num_experts\":128,\"num_experts_per_tok\":8,\"auto_map\":{\"AutoModel\":\"modeling_x.X\"}");
        let tok = tokenizer_config();
        let folder = |cfg: &str| {
            vec![
                ("config.json", cfg.to_string()),
                ("tokenizer.json", "{}".to_string()),
                ("tokenizer_config.json", tok.clone()),
            ]
        };
        let owned = folder(&moe);
        let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
        let mut fake = Fake::default().with("o/Moe-30B-A3B-4bit", "qwen3", &refs, &["model.safetensors"]);
        let plain = folder(&config(""));
        let plain: Vec<(&str, &str)> = plain.iter().map(|(a, b)| (*a, b.as_str())).collect();
        fake = fake.with("o/Dense-8B-4bit", "qwen3", &plain, &["model.safetensors"]);
        fake.files.insert(("o/Dense-8B-4bit".into(), "pytorch_model.bin".into()), b"x".to_vec());
        fake.repos[0].safetensors = Some(SafetensorsInfo { total: Some(30_532_122_624) });
        fake.repos[0].downloads_all_time = Some(5_000);
        fake.repos[0].tags = vec!["license:apache-2.0".into()];
        fake.repos[1].safetensors = Some(SafetensorsInfo { total: Some(8_000_000_000) });
        fake.security.insert("o/Moe-30B-A3B-4bit".into(), RepoSecurity { scans_done: true, files_with_issues: vec![] });
        let (catalog, stats) = run(&fake);
        assert_eq!(stats.fetched, 2, "{stats:?}");
        let moe = catalog.models.iter().find(|m| m.model_name == "o/Moe-30B-A3B-4bit").unwrap();
        assert_eq!(
            (moe.params, moe.active_params, moe.downloads_all_time),
            (Some(30_532_122_624), Some(3_000_000_000), Some(5_000))
        );
        let safety = moe.safety.unwrap();
        assert!(safety.code, "auto_map in config.json");
        assert!(!safety.pickle);
        assert_eq!((safety.scan, safety.license), (crate::safety::Scan::Safe, crate::safety::LicenseClass::Open));
        let dense = catalog.models.iter().find(|m| m.model_name == "o/Dense-8B-4bit").unwrap();
        assert_eq!((dense.params, dense.active_params), (Some(8_000_000_000), None));
        let safety = dense.safety.unwrap();
        assert!(safety.pickle && !safety.code, "a .bin in the tree, no code");
        assert_eq!(safety.scan, crate::safety::Scan::Unknown);
        let text = render(&catalog);
        assert_eq!(MlxCatalog::from_text(&text), catalog);
        assert_eq!(render(&catalog), text);
    }

    #[test]
    fn a_folder_the_scan_flags_is_left_out_and_a_renewed_count_reaches_an_unchanged_one() {
        let plain = config("");
        let files: &[(&str, &str)] =
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)];
        let mut fake = Fake::default().with("o/Bad-4bit", "qwen3", files, &["model.safetensors"]).with(
            "o/Good-4bit",
            "qwen3",
            files,
            &["model.safetensors"],
        );
        fake.security.insert(
            "o/Bad-4bit".into(),
            RepoSecurity {
                scans_done: true,
                files_with_issues: vec![FileIssue { path: "model.safetensors".into(), level: "unsafe".into() }],
            },
        );
        let (first, stats) = run(&fake);
        let names: Vec<&str> = first.models.iter().map(|m| m.model_name.as_str()).collect();
        assert_eq!(names, ["o/Good-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::Flagged), Some(&1));
        fake.repos[1].downloads_all_time = Some(77);
        fake.asked.lock().unwrap().clear();
        let (again, stats) = build(&fake, &curated(), &first.carried(false), &mut |_| {}).unwrap();
        assert_eq!((stats.reused, stats.fetched), (1, 0));
        assert_eq!(again.models[0].downloads_all_time, Some(77));
        assert_eq!(again.models[0].safety, first.models[0].safety, "what the full read found is carried over");
        assert!(
            !fake.asked.lock().unwrap().iter().any(|a| a == "security o/Good-4bit"),
            "the scan of an unchanged repository is not asked again"
        );
    }

    #[test]
    fn other_quantizations_are_searched_for_on_a_full_read_and_carried_over_otherwise() {
        let plain = config("");
        let files: &[(&str, &str)] =
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)];
        let mut fake = Fake::default().with("o/Big-4bit", "qwen3", files, &["model.safetensors"]).with(
            "o/Big-3bit",
            "qwen3",
            files,
            &["model.safetensors"],
        );
        fake.unlisted = vec![fake.repos[1].clone()];
        let (first, _) = run(&fake);
        let names = |c: &MlxCatalog| c.models.iter().map(|m| m.model_name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&first), ["o/Big-3bit", "o/Big-4bit"]);
        assert!(fake.asked.lock().unwrap().contains(&"search o Big".to_string()));

        // Nothing of the family was read in full: no search, and the sibling stays.
        fake.asked.lock().unwrap().clear();
        let (again, stats) = build(&fake, &curated(), &first.carried(false), &mut |_| {}).unwrap();
        assert_eq!(names(&again), names(&first));
        assert!(
            !fake.asked.lock().unwrap().iter().any(|a| a.starts_with("search ")),
            "{:?}",
            fake.asked.lock().unwrap()
        );
        assert_eq!((stats.fetched, stats.reused, stats.families_carried), (0, 2, 1));

        // A request to read everything searches again, though the fallback holds the last catalog.
        fake.asked.lock().unwrap().clear();
        let (_, stats) =
            build_with(&fake, &curated(), &MlxCatalog::empty(), &first, true, "2026-12-05", &mut |_| {}).unwrap();
        assert!(fake.asked.lock().unwrap().contains(&"search o Big".to_string()));
        assert_eq!(stats.families_carried, 0);

        // A carried sibling goes when the choices no longer let it in.
        let narrow = MlxCurated::parse("model_types = [\"qwen3\"]\nexclude_name_words = [\"3bit\"]\n").unwrap();
        let (narrowed, _) = build(&fake, &narrow, &first.carried(false), &mut |_| {}).unwrap();
        assert_eq!(names(&narrowed), ["o/Big-4bit"]);
    }

    #[test]
    fn an_entry_kept_after_errors_is_dropped_after_a_week_and_a_pinned_one_that_cannot_be_read_is_no_model() {
        let plain = config("");
        let files: &[(&str, &str)] =
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)];
        let mut fake = Fake::default().with("o/A-4bit", "qwen3", files, &["model.safetensors"]);
        let (first, _) = run(&fake);
        fake.repos[0].sha = Some("fedcba9876543210fedcba9876543210fedcba98".into());
        fake.tree_fails.insert("o/A-4bit".into());
        let night = |fake: &Fake, previous: &MlxCatalog, day: &str| {
            build_with(fake, &curated(), previous, previous, false, day, &mut |_| {}).unwrap()
        };
        let (one, stats) = night(&fake, &first, "2026-11-28");
        assert_eq!((stats.kept_after_error, one.models.len()), (1, 1));
        assert_eq!(one.models[0].failing_since.as_deref(), Some("2026-11-28"));
        let (still, _) = night(&fake, &one, "2026-12-04");
        assert_eq!(still.models[0].failing_since.as_deref(), Some("2026-11-28"));
        let (gone, stats) = night(&fake, &still, "2026-12-05");
        assert!(gone.models.is_empty());
        assert_eq!(stats.expired, 1);
        fake.tree_fails.clear();
        let (healed, _) = night(&fake, &still, "2026-12-05");
        assert_eq!(healed.models[0].failing_since, None);

        // Pinned: the list shows one, and the other, which the list does not, is asked for on its own and does not answer.
        let pinned =
            MlxCurated::parse("model_types = [\"qwen3\"]\npinned = [\"o/A-4bit\", \"o/Elsewhere-4bit\"]\n").unwrap();
        let fake = Fake::default().with("o/A-4bit", "qwen3", files, &["model.safetensors"]);
        let (catalog, _) = build(&fake, &pinned, &MlxCatalog::empty(), &mut |_| {}).unwrap();
        assert_eq!(catalog.models.len(), 1, "the other pinned one does not exist (the fake has no mlx_repo for it)");
    }

    /// Five repositories: one that wants code, one with a pickle, one with neither scan nor licence, one with only the scan
    /// unknown (a licence is stated) and a clean one.
    fn exclusion_fake() -> Fake {
        let tok = tokenizer_config();
        let plain = config("");
        let wants_code = config(",\"auto_map\":{\"AutoModel\":\"modeling_x.X\"}");
        let folder = |cfg: &str| {
            vec![
                ("config.json", cfg.to_string()),
                ("tokenizer.json", "{}".to_string()),
                ("tokenizer_config.json", tok.clone()),
            ]
        };
        let mut fake = Fake::default();
        for (id, cfg) in [
            ("o/Code-4bit", &wants_code),
            ("o/Pick-4bit", &plain),
            ("o/Unk-4bit", &plain),
            ("o/Half-4bit", &plain),
            ("o/Clean-4bit", &plain),
        ] {
            let owned = folder(cfg);
            let refs: Vec<(&str, &str)> = owned.iter().map(|(a, b)| (*a, b.as_str())).collect();
            fake = fake.with(id, "qwen3", &refs, &["model.safetensors"]);
        }
        fake.files.insert(("o/Pick-4bit".into(), "pytorch_model.bin".into()), b"x".to_vec());
        for repo in &mut fake.repos {
            if repo.id != "o/Unk-4bit" {
                repo.tags = vec!["license:apache-2.0".into()];
            }
        }
        // Every one but Half and Unk has a finished, clean scan.
        for id in ["o/Code-4bit", "o/Pick-4bit", "o/Clean-4bit"] {
            fake.security.insert(id.into(), RepoSecurity { scans_done: true, files_with_issues: vec![] });
        }
        fake
    }

    fn names(catalog: &MlxCatalog) -> Vec<&str> {
        catalog.models.iter().map(|m| m.model_name.as_str()).collect()
    }

    fn with_toml(extra: &str) -> MlxCurated {
        MlxCurated::parse(&format!("model_types = [\"qwen3\"]\n{extra}")).unwrap()
    }

    #[test]
    fn the_size_limit_spares_a_pinned_or_marked_repository_and_nothing_else() {
        let extra = "max_bytes = 100\npinned = [\"o/Big-4bit\"]\n";
        let curated = with_toml(&format!(
            "{extra}exclude_repos = [\"o/Gone-4bit\"]\n[[mark]]\nrepo = \"o/Marked-4bit\"\nlevel = \"tested\"\nchecked = \"2026-12-01\"\n"
        ));
        assert!(curated.is_always_listed("O/BIG-4bit"), "a pin is found in any case");
        assert!(curated.is_always_listed("o/Marked-4bit"));
        assert!(!curated.is_always_listed("o/Other-4bit"));
        assert!(!curated.is_always_listed("o/Gone-4bit"));
    }

    #[test]
    fn the_three_safety_rules_each_leave_out_their_own_entries_only() {
        let fake = exclusion_fake();
        let all = |c: &MlxCurated| build(&fake, c, &MlxCatalog::empty(), &mut |_| {}).unwrap();
        let (none, _) = all(&with_toml(""));
        assert_eq!(names(&none), ["o/Clean-4bit", "o/Code-4bit", "o/Half-4bit", "o/Pick-4bit", "o/Unk-4bit"]);

        let (c, stats) = all(&with_toml("exclude_code = true\n"));
        assert_eq!(names(&c), ["o/Clean-4bit", "o/Half-4bit", "o/Pick-4bit", "o/Unk-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::ExcludedCode), Some(&1));

        let (c, stats) = all(&with_toml("exclude_pickle = true\n"));
        assert_eq!(names(&c), ["o/Clean-4bit", "o/Code-4bit", "o/Half-4bit", "o/Unk-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::ExcludedPickle), Some(&1));

        // Both unknown at once: Unk. Half has an unknown scan but a licence, so it stays.
        let (c, stats) = all(&with_toml("exclude_unverified = true\n"));
        assert_eq!(names(&c), ["o/Clean-4bit", "o/Code-4bit", "o/Half-4bit", "o/Pick-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::ExcludedUnverified), Some(&1));
    }

    #[test]
    fn a_marked_repository_stays_under_the_safety_rules_and_exclude_repos_beats_pins_and_marks() {
        let fake = exclusion_fake();
        let mark = |repo: &str| format!("[[mark]]\nrepo = \"{repo}\"\nlevel = \"tested\"\nchecked = \"2026-12-01\"\n");
        let rules = "exclude_code = true\nexclude_pickle = true\nexclude_unverified = true\n";
        let toml = format!(
            "{rules}exclude_repos = [\"O/CLEAN-4bit\"]\npinned = [\"o/Clean-4bit\"]\n{}{}{}{}",
            mark("o/Code-4bit"),
            mark("o/Pick-4bit"),
            mark("o/Unk-4bit"),
            mark("o/Clean-4bit")
        );
        let curated = MlxCurated::parse(&format!("model_types = [\"qwen3\"]\n{toml}")).unwrap();
        let mut log = Vec::new();
        let (catalog, stats) = build(&fake, &curated, &MlxCatalog::empty(), &mut |l| log.push(l)).unwrap();
        // The three marked ones stay under the three rules; the clean one, pinned and marked, is gone by name.
        assert_eq!(names(&catalog), ["o/Code-4bit", "o/Half-4bit", "o/Pick-4bit", "o/Unk-4bit"]);
        assert_eq!(stats.rejected.get(&Reason::ExcludedRepo), Some(&1));
        assert!(log.iter().any(|l| l.contains("o/Clean-4bit") && l.contains("exclude_repos")), "{log:?}");
    }

    #[test]
    fn a_pinned_repository_that_is_not_in_the_catalog_is_reported_with_why() {
        let fake = exclusion_fake();
        let curated = with_toml("exclude_code = true\npinned = [\"o/Code-4bit\", \"o/Clean-4bit\", \"o/Gone-4bit\"]\n");
        let (_, stats) = build(&fake, &curated, &MlxCatalog::empty(), &mut |_| {}).unwrap();
        let missing: Vec<&str> = stats.missing_pins.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(missing, ["o/Code-4bit", "o/Gone-4bit"]);
        assert!(stats.missing_pins[0].1.contains("exclude_code"), "{:?}", stats.missing_pins);
    }

    #[test]
    fn the_rules_also_reach_an_unchanged_entry_and_one_carried_over_or_kept_after_an_error() {
        let fake = exclusion_fake();
        let (first, _) = build(&fake, &with_toml(""), &MlxCatalog::empty(), &mut |_| {}).unwrap();
        // Same commits: every entry is reused, and the rule still applies to it.
        let rules = with_toml(
            "exclude_code = true\nexclude_pickle = true\nexclude_unverified = true\nexclude_repos = [\"o/Half-4bit\"]\n",
        );
        let (again, stats) = build(&fake, &rules, &first.carried(false), &mut |_| {}).unwrap();
        assert_eq!(names(&again), ["o/Clean-4bit"]);
        assert_eq!(stats.reused, 1);
        // An entry kept after a failed read is judged as well.
        let mut broken = exclusion_fake();
        broken.tree_fails.insert("o/Code-4bit".into());
        for repo in &mut broken.repos {
            repo.sha = Some("fedcba9876543210fedcba9876543210fedcba98".into());
        }
        let (kept, _) =
            build(&broken, &with_toml("exclude_code = true\n"), &first.carried(false), &mut |_| {}).unwrap();
        assert!(!names(&kept).contains(&"o/Code-4bit"), "{:?}", names(&kept));
    }

    /// Read several at a time, the catalog is the one reading one by one gives: the first `max_models` that pass, in the
    /// list's order, with the ones refused in between not counted.
    #[test]
    fn reading_in_batches_keeps_the_limit_and_the_list_s_order() {
        let plain = config("");
        let files: &[(&str, &str)] =
            &[("config.json", &plain), ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)];
        let mut fake = Fake::default();
        for i in 0..20 {
            fake = fake.with(&format!("o{i:02}/M{i:02}-4bit"), "qwen3", files, &["model.safetensors"]);
        }
        // Every third one has no tokenizer: refused after its folder is read.
        for i in (0..20).step_by(3) {
            fake.files.remove(&(format!("o{i:02}/M{i:02}-4bit"), "tokenizer.json".to_string()));
        }
        let curated = MlxCurated::parse("model_types = [\"qwen3\"]\nmax_models = 9\nmax_siblings = 0\n").unwrap();
        let (catalog, stats) = build(&fake, &curated, &MlxCatalog::empty(), &mut |_| {}).unwrap();
        let expected: Vec<String> =
            (0..20).filter(|i| i % 3 != 0).take(9).map(|i| format!("o{i:02}/M{i:02}-4bit")).collect();
        assert_eq!(names(&catalog), expected);
        assert_eq!(stats.rejected.get(&Reason::MissingFiles), Some(&5), "only those before the ninth taken were read");
        assert!(
            !fake.asked.lock().unwrap().iter().any(|a| a.starts_with("tree o14") || a.starts_with("tree o15")),
            "nothing past the limit is read"
        );
    }

    #[test]
    fn the_window_is_read_from_model_max_length_when_no_position_count_is_given() {
        let inkling = serde_json::json!({"model_type": "inkling2_loop", "text_config": {"model_max_length": 1048576, "sliding_window_size": 1024}});
        assert_eq!(context_of(&inkling), Some(1_048_576));
        let both = serde_json::json!({"max_position_embeddings": 40960, "text_config": {"model_max_length": 7}});
        assert_eq!(context_of(&both), Some(40960));
        let gemma3 = serde_json::json!({"model_type": "gemma3", "text_config": {"sliding_window": 1024}});
        assert_eq!(context_of(&gemma3), None, "a default left unsaid is not guessed");
    }
}
