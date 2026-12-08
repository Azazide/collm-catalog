// SPDX-License-Identifier: AGPL-3.0-only
//! The run: walk Hugging Face's list by downloads, keep what is a chat model with a whole weights
//! file, and carry over what has not changed since the last catalog.
//!
//! A repository whose commit is the one the last catalog was built from costs no request at all
//! beyond the list; only new and changed ones are read in full. A failure on one repository keeps
//! its old entry (or leaves it out); a failure on the list itself ends the run, so a half-read list
//! never becomes a catalog.
//!
//! A repository that fails to read keeps its entry of the last catalog for a week at most (`kept.rs`). A pinned
//! repository is asked for on its own only when the list's pages did not show it, so a pinned model that is among the
//! most downloaded costs nothing extra. A full read also takes the safety block and the sizes (`safety.rs`), and a
//! repository whose scan flags files is left out.

use crate::classify::{self, Signals};
use crate::describe;
use crate::files;
use crate::gguf;
use crate::hf::{Hf, HfError, Repo};
use crate::kept;
use crate::model::{Catalog, FORMAT, Model, RULES};
use crate::safety::{self, Evidence};
use crate::select::{self, Curated, Reason};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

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
    pub rejected: BTreeMap<Reason, usize>,
}

enum Outcome {
    Reused(Model),
    /// `note` is what the tags say the model was made from, kept in case its README's paragraph turns
    /// out to be a blurb the uploader pastes into every repository.
    Fetched {
        model: Model,
        note: Option<String>,
    },
    Rejected(Reason),
}

/// A paragraph that opens the README of this many repositories is a blurb, not a statement about a
/// model.
const SHARED_BLURB: usize = 3;

pub fn build(
    hf: &dyn Hf,
    curated: &Curated,
    previous: &Catalog,
    log: &mut dyn FnMut(String),
) -> Result<(Catalog, Stats), HfError> {
    build_with(hf, curated, previous, previous, &kept::today(), log)
}

/// The entry of a repository that failed to read, as it stands one more night: with the day its failures began, or not at
/// all when they began [`kept::KEPT_DAYS`] days ago.
fn keep_old(old: &Model, today: &str, stats: &mut Stats, log: &mut dyn FnMut(String)) -> Option<Model> {
    match kept::keep_after_error(old.failing_since.as_deref(), today) {
        Some(since) => {
            stats.kept_after_error += 1;
            let mut model = old.clone();
            model.failing_since = Some(since);
            Some(model)
        }
        None => {
            stats.expired += 1;
            log(format!(
                "{}: unreadable since {}, left out after {} days",
                old.model_name,
                old.failing_since.as_deref().unwrap_or("?"),
                kept::KEPT_DAYS
            ));
            None
        }
    }
}

/// [`build`] with what it takes from outside: `previous` is what may be reused as it is (the entries the last catalog made
/// under these rules, unless everything is read again), `fallback` every entry of the last catalog (what a failed read keeps),
/// and `today` the UTC day (`YYYY-MM-DD`).
pub fn build_with(
    hf: &dyn Hf,
    curated: &Curated,
    previous: &Catalog,
    fallback: &Catalog,
    today: &str,
    log: &mut dyn FnMut(String),
) -> Result<(Catalog, Stats), HfError> {
    let before: HashMap<String, &Model> = previous
        .models
        .iter()
        .map(|m| (m.repo_id().to_lowercase(), m))
        .collect();
    let last: HashMap<String, &Model> = fallback
        .models
        .iter()
        .map(|m| (m.repo_id().to_lowercase(), m))
        .collect();
    let mut stats = Stats::default();
    let mut seen: HashSet<String> = HashSet::new();
    let mut models: Vec<Model> = Vec::new();
    let mut queue: VecDeque<Repo> = VecDeque::new();
    let mut notes: HashMap<String, String> = HashMap::new();
    let claims = classify::MakerClaims::default();
    // Pinned repositories are on top of the limits: `max_models` and `max_candidates` are about what
    // the list gives, so pinning a model never costs the catalog one that is not pinned.
    let always = curated.always_listed();
    let pinned: HashSet<String> = always.iter().map(|id| id.to_lowercase()).collect();
    // A pinned repository the list's pages showed is read from them; the rest are asked for one by one when the list is done.
    let mut late: VecDeque<&String> = always.iter().collect();
    let mut taken = 0usize;
    let mut looked_into = 0usize;

    let mut cursor: Option<String> = None;
    let mut pages = 0;
    let mut list_done = false;
    loop {
        if taken >= curated.max_models || looked_into >= curated.max_candidates {
            queue.clear();
            list_done = true;
        }
        let repo = match queue.pop_front() {
            Some(repo) => repo,
            None => {
                if !list_done && pages < curated.max_list_pages {
                    let page = hf.list_page(cursor.as_deref())?;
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
                match hf.repo(id) {
                    Ok(repo) => repo,
                    Err(e) => {
                        log(format!("pinned {id}: {e}"));
                        let key = id.to_lowercase();
                        match before.get(&key).or_else(|| last.get(&key)) {
                            Some(old) => {
                                seen.insert(key);
                                models.extend(keep_old(old, today, &mut stats, log));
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
        if let Err(reason) = select::prefilter(curated, &repo) {
            note_rejected(&mut stats, log, &repo.id, reason);
            continue;
        }
        let is_pinned = pinned.contains(&key);
        if !is_pinned && let Some(reason) = curated.exclusions().popularity(&repo, today) {
            note_rejected(&mut stats, log, &repo.id, reason);
            continue;
        }
        seen.insert(key.clone());
        stats.examined += 1;
        if !is_pinned {
            looked_into += 1;
        }
        match process(hf, curated, &claims, &repo, before.get(&key).copied()) {
            Ok(Outcome::Reused(model)) => {
                stats.reused += 1;
                taken += usize::from(!is_pinned);
                models.push(model);
            }
            Ok(Outcome::Fetched { model, note }) => {
                stats.fetched += 1;
                if let Some(note) = note {
                    notes.insert(key.clone(), note);
                }
                taken += usize::from(!is_pinned);
                let place = if is_pinned {
                    "pinned".to_string()
                } else {
                    format!("{taken}/{}", curated.max_models)
                };
                log(format!(
                    "[{place}] read {}: {} files, {} projectors",
                    repo.id,
                    model.quants.len(),
                    model.mmproj_models.len()
                ));
                models.push(model);
            }
            Ok(Outcome::Rejected(reason)) => note_rejected(&mut stats, log, &repo.id, reason),
            Err(e) => {
                log(format!("{}: {e}", repo.id));
                match before.get(&key).or_else(|| last.get(&key)) {
                    Some(old) => {
                        taken += usize::from(!is_pinned);
                        models.extend(keep_old(old, today, &mut stats, log));
                    }
                    None => stats.failed += 1,
                }
            }
        }
    }

    // An entry kept after an error was not judged by `process`.
    models.retain(|m| {
        let rules = curated.exclusions();
        let id = m.repo_id();
        let reason = if rules.names(&id) {
            Some(Reason::ExcludedRepo)
        } else {
            m.safety.as_ref().and_then(|s| rules.safety(s, false))
        };
        if let Some(reason) = reason {
            note_rejected(&mut stats, log, &id, reason);
        }
        reason.is_none()
    });
    drop_shared_blurbs(&mut models, &notes);
    models.sort_by_key(|m| m.model_name.to_lowercase());
    Ok((
        Catalog {
            format: FORMAT,
            rules: RULES,
            models,
        },
        stats,
    ))
}

fn note_rejected(stats: &mut Stats, log: &mut dyn FnMut(String), id: &str, reason: Reason) {
    *stats.rejected.entry(reason).or_default() += 1;
    if reason.is_owners_choice() {
        log(format!("{id}: left out: {}", reason.text()));
    }
}

fn process(
    hf: &dyn Hf,
    curated: &Curated,
    claims: &classify::MakerClaims,
    repo: &Repo,
    old: Option<&Model>,
) -> Result<Outcome, HfError> {
    let Some(listed_sha) = repo.sha.as_deref() else {
        return Ok(Outcome::Rejected(Reason::NoCommit));
    };
    if let Some(old) = old.filter(|o| o.sha == listed_sha) {
        if select::architecture_excluded(curated, &old.architecture) {
            return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
        }
        if let Some(reason) = old.safety.as_ref().and_then(|s| curated.exclusions().safety(s, false)) {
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
        return Ok(Outcome::Reused(model));
    }

    // The list usually carries the GGUF metadata; a repository fetched on its own (a pinned one)
    // always does. Where the list lacks the chat template the repository is asked for it.
    let listed = repo.gguf.clone().unwrap_or_default();
    let listed_projector = listed
        .architecture
        .as_deref()
        .is_some_and(select::is_projector_architecture);
    let detail = if listed.chat_template.is_some() || listed_projector {
        repo.clone()
    } else {
        hf.repo(&repo.id)?
    };
    let gguf = detail.gguf.clone().unwrap_or_default();
    // Hugging Face read a vision projector, not the weights: the metadata is not the model's, so
    // nothing is taken from it, and only the pipeline label can say that this is a chat model.
    let projector = gguf
        .architecture
        .as_deref()
        .is_some_and(select::is_projector_architecture);
    let (template, architecture, context_length) = if projector {
        if detail.pipeline_tag.is_none() {
            return Ok(Outcome::Rejected(Reason::NoChatTemplate));
        }
        (String::new(), String::new(), None)
    } else {
        let template = gguf.chat_template.clone().unwrap_or_default();
        if template.trim().is_empty() {
            return Ok(Outcome::Rejected(Reason::NoChatTemplate));
        }
        let architecture = gguf.architecture.clone().unwrap_or_default();
        if select::architecture_excluded(curated, &architecture) {
            return Ok(Outcome::Rejected(Reason::ExcludedArchitecture));
        }
        (template, architecture, gguf.context_length)
    };
    // Unknown, not false, when the metadata was a projector's.
    let tools = (!projector).then(|| classify::template_takes_tools(&template));
    let rev = detail.sha.clone().unwrap_or_else(|| listed_sha.to_string());
    let Some((developer, _)) = select::split_id(&detail.id) else {
        return Ok(Outcome::Rejected(Reason::ExcludedName));
    };

    let tree = hf.tree(&detail.id, &rev)?;
    let mut found = files::classify(&detail.id, &rev, &tree);
    // Files of one repository can differ in a way the summary does not show: an Inkling 2 Mini file of the layout
    // before the model was reworked is no file the current llama.cpp loads. Their headers are read, nothing more.
    if architecture.to_ascii_lowercase().starts_with("inkling2") {
        let mut kept = Vec::new();
        for quant in found.quants {
            let old = match hf.file_head(&quant.path, gguf::HEAD_BYTES)? {
                Some(bytes) => gguf::read_head(&bytes).is_some_and(|head| gguf::is_old_inkling_layout(&head)),
                None => false,
            };
            if !old {
                kept.push(quant);
            }
        }
        found.quants = kept;
    }
    if found.quants.is_empty() {
        let reason = if found.drafts.is_empty() {
            Reason::NoWholeFile
        } else {
            Reason::OnlyDrafts
        };
        return Ok(Outcome::Rejected(reason));
    }
    let readme = hf.readme(&detail.id, &rev)?;
    if describe::is_big_endian_build(&detail.id, readme.as_deref().unwrap_or_default()) {
        return Ok(Outcome::Rejected(Reason::BigEndian));
    }
    // The scan comes with the answer for a repository asked for on its own, else it is one request more; one it cannot
    // give leaves the scan `unknown`.
    let scan = detail.security_repo_status.clone().or_else(|| hf.security(&detail.id).ok().flatten());
    let license_id = detail
        .card_data
        .as_ref()
        .and_then(|c| c.license())
        .or_else(|| safety::license_from_tags(&detail.tags).map(str::to_string));
    let Ok(safety) = safety::assess(&Evidence {
        tree: &tree,
        tags: &detail.tags,
        configs: &[],
        license: license_id.as_deref(),
        scan: scan.as_ref(),
    }) else {
        return Ok(Outcome::Rejected(Reason::Flagged));
    };
    if let Some(reason) = curated.exclusions().safety(&safety, false) {
        return Ok(Outcome::Rejected(reason));
    }
    // A projector's summary counts the projector's parameters, not the model's.
    let params = if projector { None } else { safety::params(gguf.total) };
    let note = describe::base_model_note(&detail.tags);
    let description = Some(
        readme
            .as_deref()
            .map(describe::description)
            .unwrap_or_default(),
    )
    .filter(|text| !text.is_empty())
    .or_else(|| note.clone())
    .unwrap_or_default();
    // The architecture GGUF metadata named, when it was the model's (a projector's says nothing of it): a mixture of experts by
    // it, else by the name (`classify::capabilities`).
    let experts = (!architecture.is_empty() && classify::architecture_is_moe(&architecture)).then_some(true);
    let capabilities = classify::capabilities(&Signals {
        id: &detail.id,
        tags: &detail.tags,
        pipeline_tag: detail.pipeline_tag.as_deref(),
        tools,
        has_projector: !found.mmproj.is_empty(),
        readme: readme.as_deref(),
        maker_says_agent: tools != Some(false) && claims.says_agent(hf, &detail.tags),
        experts,
    });
    let active_params = capabilities
        .iter()
        .any(|c| c == classify::MOE)
        .then(|| safety::active_params(&detail.id, params))
        .flatten();
    Ok(Outcome::Fetched {
        model: Model {
            model_name: detail.id.clone(),
            base_model: describe::base_model(&detail.tags),
            developer: developer.to_string(),
            sha: rev.clone(),
            description,
            downloads: detail.downloads,
            downloads_all_time: detail.downloads_all_time,
            likes: detail.likes,
            created_at: detail.created_at.clone(),
            updated_at: detail.last_modified.clone(),
            license: detail
                .card_data
                .as_ref()
                .and_then(|c| c.license())
                .and_then(|l| describe::label(&l)),
            pipeline_tag: detail.pipeline_tag.as_deref().and_then(describe::label),
            architecture,
            context_length,
            capabilities,
            readme: readme
                .map(|_| {
                    format!(
                        "https://huggingface.co/{}/resolve/{rev}/README.md",
                        detail.id
                    )
                })
                .unwrap_or_default(),
            quants: found.quants,
            drafts: found.drafts,
            mmproj_models: found.mmproj,
            params,
            active_params,
            safety: Some(safety),
            failing_since: None,
        },
        note,
    })
}

/// A description that three or more models share is replaced by what the model was made from, or by
/// nothing. A note is never counted: many quantizations of one model rightly say the same.
fn drop_shared_blurbs(models: &mut [Model], notes: &HashMap<String, String>) {
    let counted = |m: &Model| !m.description.is_empty() && !describe::is_note(&m.description);
    let mut count: HashMap<String, usize> = HashMap::new();
    for model in models.iter().filter(|m| counted(m)) {
        *count.entry(model.description.clone()).or_default() += 1;
    }
    for model in models.iter_mut().filter(|m| counted(m)) {
        if count[&model.description] >= SHARED_BLURB {
            model.description = notes
                .get(&model.repo_id().to_lowercase())
                .cloned()
                .unwrap_or_default();
        }
    }
}
