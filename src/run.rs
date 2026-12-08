// SPDX-License-Identifier: AGPL-3.0-only
//! What the GGUF run (`assemble.rs`) and the MLX run (`mlx.rs`) share: the counts, an entry kept after a failed read,
//! the README blurbs many repositories paste, the exclusions applied to entries that were not read, and the pinned
//! repositories that did not make it.

use crate::describe;
use crate::exclusions::Exclusions;
use crate::kept;
use crate::model::Model;
use crate::safety::Safety;
use crate::select::Reason;
use std::collections::{BTreeMap, HashMap, HashSet};

/// What a run did, for its log.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub listed: usize,
    /// List entries that could not be read at all.
    pub unreadable: usize,
    /// Repositories that were looked into, that is, that got past the list's own filters.
    pub examined: usize,
    pub reused: usize,
    pub fetched: usize,
    pub kept_after_error: usize,
    /// Entries kept after errors for [`kept::KEPT_DAYS`] days, and dropped now.
    pub expired: usize,
    pub failed: usize,
    /// MLX: families whose other quantizations were carried over, not searched for.
    pub families_carried: usize,
    pub rejected: BTreeMap<Reason, usize>,
    /// Why a repository was not taken, by its lowercased name: the last refusal or read error.
    pub why: HashMap<String, String>,
    /// Pinned or marked repositories that are not in the catalog, with why.
    pub missing_pins: Vec<(String, String)>,
}

impl Stats {
    /// Counts a refusal. The ones the owner's lists decide are also told in the log.
    pub fn reject(&mut self, log: &mut dyn FnMut(String), id: &str, reason: Reason) {
        *self.rejected.entry(reason).or_default() += 1;
        self.why.insert(id.to_lowercase(), reason.text().to_string());
        if reason.is_owners_choice() {
            log(format!("{id}: left out: {}", reason.text()));
        }
    }

    /// A repository that could not be read.
    pub fn read_failed(&mut self, log: &mut dyn FnMut(String), id: &str, error: &str) {
        log(format!("{id}: {error}"));
        self.why.insert(id.to_lowercase(), error.to_string());
    }

    /// A pinned repository Hugging Face answers for under another name was renamed: the pin should say the new one.
    pub fn note_rename(&mut self, log: &mut dyn FnMut(String), pinned: &str, now: &str) {
        if !pinned.eq_ignore_ascii_case(now) {
            log(format!("pinned {pinned} is now {now}"));
            self.why.insert(pinned.to_lowercase(), format!("renamed to {now}; pin that name"));
        }
    }

    /// Fills [`Stats::missing_pins`]: each of `always` that is not among `names`.
    pub fn find_missing_pins<'a>(&mut self, always: &[String], names: impl Iterator<Item = &'a str>) {
        let have: HashSet<String> = names.map(str::to_lowercase).collect();
        self.missing_pins = always
            .iter()
            .filter(|id| !have.contains(&id.to_lowercase()))
            .map(|id| {
                let why = self.why.get(&id.to_lowercase()).cloned().unwrap_or_else(|| "never read".to_string());
                (id.clone(), why)
            })
            .collect();
    }
}

/// What the shared steps need of an entry of either catalog.
pub trait Entry: Clone {
    fn name(&self) -> &str;
    fn failing_since(&self) -> Option<&str>;
    fn set_failing_since(&mut self, since: Option<String>);
    fn safety(&self) -> Option<&Safety>;
    fn description_mut(&mut self) -> &mut String;
}

impl Entry for Model {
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

/// The entry of a repository that failed to read, as it stands one more night: with the day its failures began, or
/// not at all when they began [`kept::KEPT_DAYS`] days ago.
pub fn keep_old<M: Entry>(old: &M, today: &str, stats: &mut Stats, log: &mut dyn FnMut(String)) -> Option<M> {
    match kept::keep_after_error(old.failing_since(), today) {
        Some(since) => {
            stats.kept_after_error += 1;
            let mut model = old.clone();
            model.set_failing_since(Some(since));
            Some(model)
        }
        None => {
            stats.expired += 1;
            log(format!(
                "{}: unreadable since {}, left out after {} days",
                old.name(),
                old.failing_since().unwrap_or("?"),
                kept::KEPT_DAYS
            ));
            None
        }
    }
}

/// A paragraph that opens the README of this many repositories is a blurb, not a statement about a model.
pub const SHARED_BLURB: usize = 3;

/// A description that opens the READMEs of [`SHARED_BLURB`] or more models (`family` tells one model from another: the
/// quantizations of one model share its text rightly) is replaced by what the model was made from (`notes`, by lowercased
/// name), or by nothing. A note is never counted: many quantizations of one model rightly say the same.
pub fn drop_shared_blurbs<M: Entry>(
    models: &mut [M],
    notes: &HashMap<String, String>,
    family: impl Fn(&str) -> String,
) {
    let counted = |text: &str| !text.is_empty() && !describe::is_note(text);
    let mut families: HashMap<String, HashSet<String>> = HashMap::new();
    for model in models.iter_mut() {
        let of = family(model.name());
        let text = model.description_mut();
        if counted(text) {
            families.entry(text.clone()).or_default().insert(of);
        }
    }
    for model in models.iter_mut() {
        let key = model.name().to_lowercase();
        let text = model.description_mut();
        if counted(text) && families[text.as_str()].len() >= SHARED_BLURB {
            *text = notes.get(&key).cloned().unwrap_or_default();
        }
    }
}

/// An entry with no description takes one another of its `family` has (the first by name that is not a note).
pub fn fill_from_family<M: Entry>(models: &mut [M], family: impl Fn(&str) -> String) {
    let mut texts: HashMap<String, (String, String)> = HashMap::new();
    for model in models.iter_mut() {
        let (name, of) = (model.name().to_lowercase(), family(model.name()));
        let text = model.description_mut().clone();
        if !text.is_empty() && !describe::is_note(&text) {
            let slot = texts.entry(of).or_insert_with(|| (name.clone(), text.clone()));
            if name < slot.0 {
                *slot = (name, text);
            }
        }
    }
    for model in models.iter_mut() {
        let of = family(model.name());
        let text = model.description_mut();
        if text.is_empty()
            && let Some((_, found)) = texts.get(&of)
        {
            *text = found.clone();
        }
    }
}

/// The exclusions for entries no read judged (kept after an error, carried over): a name on `exclude_repos`, or the
/// entry's own safety block. `spared` says which repositories the safety rules leave alone (MLX's marked ones).
pub fn drop_excluded<M: Entry>(
    models: &mut Vec<M>,
    rules: &Exclusions,
    spared: impl Fn(&str) -> bool,
    stats: &mut Stats,
    log: &mut dyn FnMut(String),
) {
    models.retain(|m| {
        let reason = if rules.names(m.name()) {
            Some(Reason::ExcludedRepo)
        } else {
            m.safety().and_then(|s| rules.safety(s, spared(m.name())))
        };
        if let Some(reason) = reason {
            stats.reject(log, m.name(), reason);
        }
        reason.is_none()
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, text: &str) -> Model {
        Model { model_name: name.into(), description: text.into(), ..Model::default() }
    }

    fn family(name: &str) -> String {
        name.rsplit_once('-').map_or(name, |(head, _)| head).to_lowercase()
    }

    fn texts(models: &[Model]) -> Vec<&str> {
        models.iter().map(|m| m.description.as_str()).collect()
    }

    #[test]
    fn a_text_three_quantizations_of_one_model_share_is_kept_and_one_three_models_share_is_dropped() {
        let mut one = vec![
            model("o/A-4bit", "A chat model."),
            model("o/A-6bit", "A chat model."),
            model("o/A-8bit", "A chat model."),
        ];
        drop_shared_blurbs(&mut one, &HashMap::new(), family);
        assert_eq!(texts(&one), ["A chat model."; 3]);

        let mut three = vec![
            model("o/A-4bit", "Converted with x."),
            model("o/B-4bit", "Converted with x."),
            model("o/C-4bit", "Converted with x."),
        ];
        let notes = HashMap::from([("o/b-4bit".to_string(), "Quantized build of b/B.".to_string())]);
        drop_shared_blurbs(&mut three, &notes, family);
        assert_eq!(texts(&three), ["", "Quantized build of b/B.", ""]);
    }

    #[test]
    fn an_entry_with_no_text_takes_its_family_s_and_never_another_model_s() {
        let mut models = vec![
            model("o/A-4bit", ""),
            model("o/A-8bit", "A chat model."),
            model("o/B-4bit", ""),
            model("o/B-8bit", "Quantized build of b/B."),
        ];
        fill_from_family(&mut models, family);
        assert_eq!(texts(&models), ["A chat model.", "A chat model.", "", "Quantized build of b/B."]);
    }
}
