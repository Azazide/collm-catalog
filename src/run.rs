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

/// A description that [`SHARED_BLURB`] or more models share is replaced by what the model was made from (`notes`, by
/// lowercased name), or by nothing. A note is never counted: many quantizations of one model rightly say the same.
pub fn drop_shared_blurbs<M: Entry>(models: &mut [M], notes: &HashMap<String, String>) {
    let counted = |text: &str| !text.is_empty() && !describe::is_note(text);
    let mut count: HashMap<String, usize> = HashMap::new();
    for model in models.iter_mut() {
        let text = model.description_mut();
        if counted(text) {
            *count.entry(text.clone()).or_default() += 1;
        }
    }
    for model in models.iter_mut() {
        let key = model.name().to_lowercase();
        let text = model.description_mut();
        if counted(text) && count[text.as_str()] >= SHARED_BLURB {
            *text = notes.get(&key).cloned().unwrap_or_default();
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
