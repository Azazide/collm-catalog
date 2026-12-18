// SPDX-License-Identifier: AGPL-3.0-only
//! The shape of `catalog.json`, the one file Collm reads.
//!
//! A change to a field name or meaning bumps [`FORMAT`]; the app refuses a file whose `format` it
//! does not know rather than guessing. A field added that the app may ignore (`downloads_all_time`, `params`,
//! `active_params`, `safety`, `failing_since`) is optional and does not.

use crate::safety::Safety;
use serde::{Deserialize, Serialize};

pub const FORMAT: u32 = 1;

/// The version of the rules that decide what a repository's entry says (which file is a model, a draft
/// or not a model, what a description is, what a template taking tools is). An entry carried over from
/// a catalog made under other rules is read again, so a change to a rule reaches every model at the
/// next run and not only those whose repository changed. Bump it with any such change, and say in
/// [`RULE_CHANGES`] what it touched. The app ignores it: it reads `format` and `models`. Version 8 added the fields read in a
/// full read (`params`, `safety`, ...) and names no change, so every entry is read once more.
pub const RULES: u32 = 12;

/// What each version of [`RULES`] changed (see [`Touched`]). Versions not named here touched every entry.
/// Version 9 added the exclusion keys (`exclude_repos`, `exclude_code`, ..., `min_downloads_30d`); they judge entries as they stand.
/// Version 12 named the architectures that are always a mixture of experts (`classify::MOE_ARCHITECTURES`): their entries
/// are read again.
/// Version 11 left out patch files (`files::is_patch`), judged the parameter count by the largest file (`safety::params_for`)
/// and reads every entry again, so the weights cut into parts that version 10's code began to list reach the old entries too.
/// Version 10 matched `exclude_name_words` by words and added `exclude_bare`; neither needs an entry read again.
pub const RULE_CHANGES: &[(u32, Touched)] = &[
    (9, Touched::Architectures(&[])),
    (10, Touched::Architectures(&[])),
    (12, Touched::Architectures(crate::classify::MOE_ARCHITECTURES)),
];

/// Which entries a new version of the rules can change: every one, or only those of some
/// architectures (`model_type` of an MLX config, `general.architecture` of a GGUF). An entry of an
/// architecture no newer version touched is carried over as it is; the rest are read again. A rule
/// that lets in repositories it used to leave out needs no reading again: those were never in the
/// catalog, and a repository not in it is always read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Touched {
    Every,
    Architectures(&'static [&'static str]),
}

/// What a catalog made under rules `made_under` has to read again under `now`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reread {
    Nothing,
    Every,
    /// The entries of these architectures.
    Architectures(Vec<&'static str>),
}

impl Reread {
    /// Whether an entry of `architecture` is read again. An entry that names none (an old one, or a projector's) cannot be
    /// told from the rest, so a change to any architecture reads it again.
    pub fn covers(&self, architecture: &str) -> bool {
        match self {
            Reread::Nothing => false,
            Reread::Every => true,
            Reread::Architectures(names) => {
                architecture.is_empty() || names.iter().any(|name| name.eq_ignore_ascii_case(architecture))
            }
        }
    }
}

/// Every version after `made_under` up to `now` adds what it touched; one that is not in `changes`
/// (or a catalog of no rules, or of newer ones) reads everything again.
pub fn reread(made_under: u32, now: u32, changes: &[(u32, Touched)]) -> Reread {
    if made_under == now {
        return Reread::Nothing;
    }
    if made_under == 0 || made_under > now {
        return Reread::Every;
    }
    let mut names: Vec<&'static str> = Vec::new();
    for version in made_under + 1..=now {
        match changes.iter().find(|(v, _)| *v == version).map(|(_, touched)| *touched) {
            Some(Touched::Architectures(touched)) => {
                for name in touched {
                    if !names.contains(name) {
                        names.push(name);
                    }
                }
            }
            Some(Touched::Every) | None => return Reread::Every,
        }
    }
    Reread::Architectures(names)
}

/// As [`reread`], but an architecture a change names that is neither in `known` (the entries' own, the curated lists') nor
/// spelt as one of them is taken for a mistake (a typo, a GGUF name written for the MLX file): reading only the entries it
/// matches would read none, so every entry is read again, and the warning says which name it was.
pub fn reread_checked(
    made_under: u32,
    now: u32,
    changes: &[(u32, Touched)],
    known: &[String],
) -> (Reread, Vec<String>) {
    match reread(made_under, now, changes) {
        Reread::Architectures(names) => {
            let unknown: Vec<&str> =
                names.iter().copied().filter(|name| !known.iter().any(|k| k.eq_ignore_ascii_case(name))).collect();
            if unknown.is_empty() {
                (Reread::Architectures(names), Vec::new())
            } else {
                let warning = format!(
                    "RULE_CHANGES names {} that no entry or curated list has: every entry is read again",
                    unknown.join(", ")
                );
                (Reread::Every, vec![warning])
            }
        }
        other => (other, Vec::new()),
    }
}

/// The entries a run starts from: `models` less those to be read again (all of them by request, else what
/// [`reread_checked`] says), and the warnings it gave. `known` adds the architectures a curated list names to those of the entries.
pub fn carry<M: Clone>(
    models: &[M],
    architecture: impl Fn(&M) -> &str,
    refresh: bool,
    made_under: u32,
    now: u32,
    changes: &[(u32, Touched)],
    known: &[String],
) -> (Vec<M>, Vec<String>) {
    if refresh {
        return (Vec::new(), Vec::new());
    }
    let mut every: Vec<String> = known.to_vec();
    every.extend(models.iter().map(|m| architecture(m).to_string()).filter(|a| !a.is_empty()));
    let (again, warnings) = reread_checked(made_under, now, changes, &every);
    (models.iter().filter(|m| !again.covers(architecture(m))).cloned().collect(), warnings)
}

/// A Hugging Face link for a model requiring an external runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalCard {
    pub runtime: String,
    pub display_name: String,
    pub model_name: String,
    pub base_model: String,
    pub description: String,
    pub architecture: String,
    pub capabilities: Vec<String>,
}

pub(crate) fn exclude_external(
    cards: &[ExternalCard],
    pinned: &[String],
    excluded: &mut Vec<String>,
    mut seen: std::collections::HashSet<String>,
    runtimes: &[&str],
) -> Result<(), String> {
    for card in cards {
        let repo = &card.model_name;
        if !is_repo_id(repo)
            || card.display_name.trim().is_empty()
            || !is_repo_id(&card.base_model)
            || !runtimes.contains(&card.runtime.as_str())
            || !seen.insert(repo.to_lowercase())
            || pinned.iter().any(|id| id.eq_ignore_ascii_case(repo))
        {
            return Err(format!("invalid or conflicting external card {repo}"));
        }
        // Do not offer a partial or unsupported download when the same repository turns up in discovery.
        excluded.push(repo.clone());
    }
    Ok(())
}

pub(crate) fn finish_json(out: &mut String, cards: &[ExternalCard]) {
    out.push(']');
    if !cards.is_empty() {
        out.push_str(",\"external\":");
        out.push_str(&serde_json::to_string(cards).expect("external cards serialize"));
    }
    out.push_str("}\n");
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub format: u32,
    /// The rules the models were made under; 0 for a file that names none.
    #[serde(default)]
    pub rules: u32,
    pub models: Vec<Model>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external: Vec<ExternalCard>,
}

impl Catalog {
    pub fn empty() -> Self {
        Catalog { format: FORMAT, rules: RULES, models: Vec::new(), external: Vec::new() }
    }

    /// What the next run starts from: this catalog's models, less those to be read again: every one
    /// by request (`refresh`), or those a newer version of the [`RULES`] touched ([`reread`]).
    pub fn carried(&self, refresh: bool) -> Catalog {
        self.carried_checked(refresh).0
    }

    /// As [`Catalog::carried`], with the warnings about a change that names an architecture nothing has.
    pub fn carried_checked(&self, refresh: bool) -> (Catalog, Vec<String>) {
        self.carried_under(refresh, RULES, RULE_CHANGES)
    }

    /// As [`Catalog::carried_checked`], under the rules `now` and their `changes`.
    pub fn carried_under(&self, refresh: bool, now: u32, changes: &[(u32, Touched)]) -> (Catalog, Vec<String>) {
        let (models, warnings) =
            carry(&self.models, |m| m.architecture.as_str(), refresh, self.rules, now, changes, &[]);
        let mut carried = Catalog::empty();
        carried.models = models;
        (carried, warnings)
    }

    /// Takes out the models whose data is not well formed (see [`Model::problems`]) and says which,
    /// and why: one repository's odd data must not stop the catalog, nor go into it.
    pub fn drop_malformed(&mut self) -> Vec<(String, Vec<String>)> {
        let mut dropped = Vec::new();
        let mut seen = std::collections::HashSet::new();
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

    /// The catalog a file holds, or an empty one when the text is not a catalog of this format: a
    /// damaged or foreign file costs a full read of Hugging Face, nothing more.
    pub fn from_text(text: &str) -> Catalog {
        Catalog::try_from_text(text).unwrap_or_else(|_| Catalog::empty())
    }

    /// The catalog a file holds, or why it is not one: the run stops on a damaged last file (it would measure
    /// itself against nothing), unless it reads everything again anyway (`--refresh`).
    pub fn try_from_text(text: &str) -> Result<Catalog, String> {
        match serde_json::from_str::<Catalog>(text) {
            Ok(catalog) if catalog.format == FORMAT => Ok(catalog),
            Ok(catalog) => Err(format!("format {} is not the {FORMAT} this program writes", catalog.format)),
            Err(e) => Err(e.to_string()),
        }
    }

    /// What share of the entries have a SHA-256 on every file and a licence (`None` for no entries).
    pub fn health(&self) -> Option<Health> {
        Health::of(self.models.iter().map(|m| (m.all_hashed(), m.license.is_some())))
    }
}

/// How whole the data of a catalog is: the shares of its entries with a SHA-256 on every file and with a licence. A run
/// that makes either much lower than the last file did is a failed read, not news (Hugging Face stopped saying the
/// hashes, a card's format changed), whatever the number of entries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Health {
    pub hashed: f64,
    pub licensed: f64,
}

impl Health {
    /// From one `(hashed, licensed)` pair per entry.
    pub fn of(entries: impl Iterator<Item = (bool, bool)>) -> Option<Health> {
        let (mut total, mut hashed, mut licensed) = (0usize, 0usize, 0usize);
        for (h, l) in entries {
            total += 1;
            hashed += usize::from(h);
            licensed += usize::from(l);
        }
        (total > 0).then(|| Health { hashed: hashed as f64 / total as f64, licensed: licensed as f64 / total as f64 })
    }
}

/// `Err` when a share fell by more than `points` (a fraction: 0.2 is 20 points) against the last catalog's. Nothing to
/// compare with is no failure.
pub fn check_health(previous: Option<Health>, next: Option<Health>, points: f64) -> Result<(), String> {
    let (Some(previous), Some(next)) = (previous, next) else { return Ok(()) };
    for (what, before, after) in
        [("SHA-256 on every file", previous.hashed, next.hashed), ("a licence", previous.licensed, next.licensed)]
    {
        if before - after > points + 1e-9 {
            return Err(format!(
                "{:.0}% of the new catalog's entries have {what} against {:.0}% of the last one's; \
                 a fall of more than {:.0} points is taken for a failed run (use --force to publish it)",
                after * 100.0,
                before * 100.0,
                points * 100.0
            ));
        }
    }
    Ok(())
}

/// One Hugging Face repository that holds GGUF chat models.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// The repository, `owner/name`: `unsloth/gemma-4-12b-it-GGUF`. Two owners may name a repository the
    /// same, so the name alone does not tell models apart.
    pub model_name: String,
    /// The repository owner: `unsloth`.
    pub developer: String,
    /// The commit the files below were read at. Every `path` points at it, so a later push to the
    /// repository cannot make a download fail its hash.
    pub sha: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Downloads over the last 30 days, as Hugging Face counts them.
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
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    /// What the model can do, from `vision`, `tools`, `code` and `agent`, sorted. Every chat model is
    /// a chat model, so that has no entry; "agent and coding" is `agent` and `code` together. How each
    /// is decided is in `classify.rs` and the README.
    pub capabilities: Vec<String>,
    /// The model's README at the same commit; left out when the repository has none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub readme: String,
    /// Every weights file that runs on its own and is whole, smallest first.
    pub quants: Vec<File>,
    /// The drafts for speculative decoding (`mtp`, `dspark`, `dflash`, `eagle3`) that pair with a
    /// model above: files no one runs alone, so they are not among the `quants`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drafts: Vec<File>,
    /// Weights files cut into `-00001-of-0000N` parts, each with every part (all of them, or the group is left out). The
    /// app takes the first part's address; llama.cpp finds the rest beside it. Left out when there is none, so a reader
    /// that does not know the field sees the same file as before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub split_quants: Vec<SplitFile>,
    /// Vision projectors (`mmproj-…`).
    pub mmproj_models: Vec<File>,
    /// The model's parameters, from the header of its first file (`gguf.total`); left out for a repository whose summary is a
    /// projector's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<u64>,
    /// The parameters a mixture of experts reads per token, when its name states them (`safety::active_params`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
    /// What the repository holds that can run code, and what the scan and the licence say (`safety.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety: Option<Safety>,
    /// The day (UTC, `YYYY-MM-DD`) the entry was first kept after an error reading its repository; an entry kept for
    /// [`crate::kept::KEPT_DAYS`] days is dropped. Left out while the repository reads well. The app ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failing_since: Option<String>,
}

impl Model {
    /// Whether every file has a well formed SHA-256.
    pub fn all_hashed(&self) -> bool {
        self.quants.iter().chain(&self.drafts).chain(&self.mmproj_models).all(File::is_hashed)
            && self.split_quants.iter().flat_map(|s| &s.parts).all(File::is_hashed)
    }

    pub fn repo_id(&self) -> String {
        self.model_name.clone()
    }

    /// What is wrong with the entry, as the app and a download would meet it: a name that is not
    /// `owner/name`, a commit that is not a full hash, no file to download, a file with no size or no
    /// SHA-256, an address that is not on Hugging Face under this repository and commit.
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
        let at = format!("https://huggingface.co/{}/resolve/{}/", self.model_name, self.sha);
        if self.quants.is_empty() && self.split_quants.is_empty() {
            found.push("no file to download".to_string());
        }
        for split in &self.split_quants {
            if split.parts.len() < 2 || split.size != split.parts.iter().map(|p| p.size).sum::<u64>() {
                found.push(format!("split file {}: the parts do not add up", split.model_id));
            }
            for part in &split.parts {
                if let Some(problem) = part.problem(&at) {
                    found.push(format!("split file {}: {problem}", part.model_id));
                }
            }
        }
        for (kind, files) in [("file", &self.quants), ("draft", &self.drafts), ("projector", &self.mmproj_models)] {
            for file in files {
                if let Some(problem) = file.problem(&at) {
                    found.push(format!("{kind} {}: {problem}", file.model_id));
                }
            }
        }
        if !self.readme.is_empty() && self.readme != format!("{at}README.md") {
            found.push("the README is not this repository's at this commit".to_string());
        }
        found
    }
}

/// `owner/name` of a repository: letters, digits, `.`, `_` and `-`, each part not longer than Hugging
/// Face allows (96 characters).
pub fn is_repo_id(text: &str) -> bool {
    let part = |p: &str| {
        !p.is_empty()
            && p.len() <= 96
            && p.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    text.split_once('/').is_some_and(|(owner, name)| part(owner) && part(name))
}

/// A weights file cut into parts: `model_id` is the name without the part number, `size` the sum of the parts, and
/// `parts` every part in order (the first one is the file llama.cpp is given).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitFile {
    pub model_id: String,
    pub size: u64,
    pub parts: Vec<File>,
}

/// One downloadable file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct File {
    /// The path in the repository without `.gguf`: `Q4_K_M/model-Q4_K_M`.
    pub model_id: String,
    pub path: String,
    /// Bytes.
    pub size: u64,
    /// SHA-256 of the file, hex, when Hugging Face states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

impl File {
    pub fn is_hashed(&self) -> bool {
        self.sha256.as_deref().is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    }

    /// What is wrong with the file, given the address every file of its model starts with.
    fn problem(&self, at: &str) -> Option<String> {
        if self.model_id.is_empty() {
            return Some("no name".to_string());
        }
        if self.size == 0 {
            return Some("no size".to_string());
        }
        if !self.sha256.as_deref().is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())) {
            return Some("no SHA-256".to_string());
        }
        let Some(tail) = self.path.strip_prefix(at) else {
            return Some(format!("the address {} is not under {at}", self.path));
        };
        let plain = !tail.is_empty()
            && !tail.contains("//")
            && tail
                .split('/')
                .all(|s| !s.is_empty() && s != "." && s != ".." && s != "%2e" && s != "%2E" && s != "%2e%2e")
            && !tail.chars().any(|c| c.is_control() || c == '\\' || c == ' ');
        (!plain).then(|| format!("the address {} leaves the commit", self.path))
    }
}

/// The file as text: one model per line, so a day's change reads as a diff and the file stays small.
pub fn render(catalog: &Catalog) -> String {
    let mut out = String::new();
    out.push_str(&format!("{{\"format\":{},\"rules\":{},\"models\":[\n", catalog.format, catalog.rules));
    for (i, model) in catalog.models.iter().enumerate() {
        out.push_str(&serde_json::to_string(model).expect("a model serializes"));
        out.push_str(if i + 1 < catalog.models.len() { ",\n" } else { "\n" });
    }
    finish_json(&mut out, &catalog.external);
    out
}

/// A catalog with fewer models than this is a failed run, whatever the last one held: the shrink guard
/// alone lets a catalog lose a third of itself a night, five nights running.
pub fn check_floor(next: usize, floor: usize) -> Result<(), String> {
    if next < floor {
        return Err(format!(
            "the new catalog has {next} models, fewer than the {floor} a good run gives (use --force to publish it)"
        ));
    }
    Ok(())
}

/// A run that would publish a catalog much smaller than the last one is a failed run (Hugging Face
/// answered badly, a filter broke), not news. `Err` says why the file must not be replaced.
pub fn check_shrink(previous: usize, next: usize, keep_ratio: f64) -> Result<(), String> {
    if next == 0 {
        return Err("the new catalog has no models".to_string());
    }
    if previous >= 20 && (next as f64) < (previous as f64) * keep_ratio {
        return Err(format!(
            "the new catalog has {next} models and the last one {previous}; \
             a drop below {:.0}% is taken for a failed run (use --force to publish it)",
            keep_ratio * 100.0
        ));
    }
    Ok(())
}

/// Whether the new catalog kept enough of the last one's models. The GGUF list takes the top `max_models` by downloads,
/// so a run that loses many models fills up with others and does not shrink: this catches what [`check_shrink`] cannot.
pub fn check_churn<'a>(
    previous: impl Iterator<Item = &'a str>,
    next: impl Iterator<Item = &'a str>,
    keep_ratio: f64,
) -> Result<(), String> {
    let next: std::collections::HashSet<String> = next.map(str::to_lowercase).collect();
    let (mut total, mut kept) = (0usize, 0usize);
    for name in previous {
        total += 1;
        kept += usize::from(next.contains(&name.to_lowercase()));
    }
    if total >= 20 && (kept as f64) < (total as f64) * keep_ratio {
        return Err(format!(
            "only {kept} of the last catalog's {total} models are still in it; \
             losing over {:.0}% at once is taken for a failed run (use --force to publish it)",
            (1.0 - keep_ratio) * 100.0
        ));
    }
    Ok(())
}

#[cfg(test)]
mod rule_tests {
    use super::*;

    #[test]
    fn a_catalog_that_swapped_most_of_its_models_is_a_failed_run_even_at_the_same_size() {
        let old: Vec<String> = (0..100).map(|i| format!("o/m{i}")).collect();
        let swapped: Vec<String> =
            (0..100).map(|i| if i < 60 { format!("o/M{i}") } else { format!("x/n{i}") }).collect();
        let mostly: Vec<String> =
            (0..100).map(|i| if i < 75 { format!("o/M{i}") } else { format!("x/n{i}") }).collect();
        fn names(v: &[String]) -> Vec<&str> {
            v.iter().map(String::as_str).collect()
        }
        let (o, s, m) = (names(&old), names(&swapped), names(&mostly));
        assert!(check_churn(o.iter().copied(), s.iter().copied(), 0.7).unwrap_err().contains("60 of"));
        assert!(check_churn(o.iter().copied(), m.iter().copied(), 0.7).is_ok(), "names are matched in any case");
        assert!(check_churn(o[..10].iter().copied(), [].into_iter(), 0.7).is_ok(), "too few to judge");
    }

    const INKLING: Touched = Touched::Architectures(&["inkling2", "inkling2_loop"]);

    #[test]
    fn a_rules_change_rereads_only_the_architectures_it_touched() {
        let changes = [(10, INKLING), (11, Touched::Architectures(&["qwen3", "inkling2"]))];
        assert_eq!(reread(10, 10, &changes), Reread::Nothing);
        assert_eq!(reread(9, 10, &changes), Reread::Architectures(vec!["inkling2", "inkling2_loop"]));
        assert_eq!(reread(9, 11, &changes), Reread::Architectures(vec!["inkling2", "inkling2_loop", "qwen3"]));
        assert!(reread(9, 10, &changes).covers("Inkling2"), "model_type is matched without case");
        assert!(!reread(9, 10, &changes).covers("qwen3"));
    }

    #[test]
    fn a_version_that_says_nothing_or_touched_every_entry_rereads_everything() {
        assert_eq!(reread(8, 10, &[(10, INKLING)]), Reread::Every, "9 is not named");
        assert_eq!(reread(9, 10, &[(10, Touched::Every)]), Reread::Every);
        assert_eq!(reread(0, 10, &[(10, INKLING)]), Reread::Every, "a file that names no rules");
        assert_eq!(reread(11, 10, &[(10, INKLING)]), Reread::Every, "a file of newer rules");
        assert!(Reread::Every.covers("anything") && !Reread::Nothing.covers("anything"));
    }
}
