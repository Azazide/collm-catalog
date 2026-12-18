// SPDX-License-Identifier: AGPL-3.0-only
//! Which repositories the catalog considers, from what the list already says about them.
//!
//! The choices a person makes live in `curated.toml`; what makes a repository a chat model at all
//! is here.

use crate::exclusions::{Exclusions, InflatedLikes, check_repos};
use crate::hf::Repo;
use serde::Deserialize;

/// What `curated.toml` holds. An unknown key is an error: a misspelt filter must not pass silently.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curated {
    #[serde(default)]
    pub external: Vec<crate::model::ExternalCard>,
    /// The catalog holds at most this many models.
    #[serde(default = "default_max_models")]
    pub max_models: usize,
    /// Repositories that are looked into in one run, at most; each costs requests.
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    #[serde(default = "default_max_list_pages")]
    pub max_list_pages: usize,
    /// Listed first, whatever their downloads (`owner/name`), and on top of `max_models`: a pinned
    /// model never takes the place of one that is not.
    #[serde(default)]
    pub pinned: Vec<String>,
    /// Owners whose repositories are never listed.
    #[serde(default)]
    pub exclude_developers: Vec<String>,
    /// Repositories whose name has one of these as words (any case) are never listed; see `exclusions::name_has_words`.
    #[serde(default)]
    pub exclude_name_words: Vec<String>,
    /// GGUF architectures that are not language models.
    #[serde(default)]
    pub exclude_architectures: Vec<String>,
    /// Repositories never listed, as "owner/name" in any case: stronger than `pinned`.
    #[serde(default)]
    pub exclude_repos: Vec<String>,
    /// Leave out an entry whose `safety.code` is true.
    #[serde(default)]
    pub exclude_code: bool,
    /// Leave out an entry whose `safety.pickle` is true.
    #[serde(default)]
    pub exclude_pickle: bool,
    /// Leave out an entry whose `safety.scan` and `safety.license` are both `unknown`.
    #[serde(default)]
    pub exclude_unverified: bool,
    /// Leave out a listed repository downloaded less than this over the last 30 days; 0 is off. Not a pinned one.
    #[serde(default)]
    pub min_downloads_30d: u64,
    /// Leave out a young repository with many likes and few downloads (see [`InflatedLikes`]); off when absent. Not a pinned one.
    #[serde(default)]
    pub likes_over_downloads: Option<InflatedLikes>,
    /// Leave out a listed repository with no README and no likes. Not a pinned one.
    #[serde(default)]
    pub exclude_bare: bool,
}

fn default_max_models() -> usize {
    300
}
fn default_max_candidates() -> usize {
    900
}
fn default_max_list_pages() -> usize {
    5
}

impl Default for Curated {
    fn default() -> Self {
        Curated {
            max_models: default_max_models(),
            max_candidates: default_max_candidates(),
            max_list_pages: default_max_list_pages(),
            pinned: Vec::new(),
            exclude_developers: Vec::new(),
            exclude_name_words: Vec::new(),
            exclude_architectures: Vec::new(),
            exclude_repos: Vec::new(),
            external: Vec::new(),
            exclude_code: false,
            exclude_pickle: false,
            exclude_unverified: false,
            min_downloads_30d: 0,
            likes_over_downloads: None,
            exclude_bare: false,
        }
    }
}

impl Curated {
    pub fn parse(text: &str) -> Result<Curated, String> {
        let mut curated: Curated = toml::from_str(text).map_err(|e| format!("curated.toml: {e}"))?;
        check_repos("curated.toml", &curated.exclude_repos)?;
        crate::model::exclude_external(
            &curated.external,
            &curated.pinned,
            &mut curated.exclude_repos,
            Default::default(),
            &["llama.cpp"],
        )?;
        Ok(curated)
    }

    /// The exclusions of this file, judged by the code both catalogs share.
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

    /// The repositories to be asked for one by one: the pinned ones, less any on `exclude_repos`.
    pub fn always_listed(&self) -> Vec<String> {
        self.pinned.iter().filter(|id| !self.exclusions().names(id)).cloned().collect()
    }
}

/// Hugging Face's own label for what a model does. A repository with no label is let through and
/// judged by its chat template; one with any of these is a language model.
const CHAT_PIPELINES: &[&str] =
    &["text-generation", "image-text-to-text", "any-to-any", "text2text-generation", "visual-question-answering"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reason {
    Gated,
    Disabled,
    Private,
    NotAChatPipeline,
    ExcludedName,
    ExcludedDeveloper,
    ExcludedArchitecture,
    NoCommit,
    NoChatTemplate,
    NoWholeFile,
    OnlyDrafts,
    BigEndian,
    /// MLX: a file the folder needs is not there (the configuration, a tokenizer, a part of the weights).
    MissingFiles,
    /// MLX: the weights are quantized in a way the engine does not read.
    UnsupportedQuantization,
    /// MLX: the whole folder is larger than the catalog offers.
    TooLarge,
    /// MLX: the weights are laid out under names the engine's port of the architecture does not read.
    UnreadableLayout,
    /// Hugging Face's security scan flags files of the repository.
    Flagged,
    /// The repository is on `exclude_repos` (stronger than a pin or a mark).
    ExcludedRepo,
    /// `exclude_code` is on and the repository holds code that would run (`safety.code`).
    ExcludedCode,
    /// `exclude_pickle` is on and the repository holds a file that unpickles (`safety.pickle`).
    ExcludedPickle,
    /// `exclude_unverified` is on and neither the scan nor the licence is known (`safety.scan` and `safety.license` both `unknown`).
    ExcludedUnverified,
    /// `min_downloads_30d` is set and the repository is downloaded less.
    TooFewDownloads,
    /// `likes_over_downloads` is set and the repository has many likes for its downloads and its age.
    InflatedLikes,
    /// `exclude_bare` is on and the repository has no README and no likes.
    Bare,
}

impl Reason {
    pub fn text(self) -> &'static str {
        match self {
            Reason::Gated => "the files are behind an access form",
            Reason::Disabled => "the repository is disabled",
            Reason::Private => "the repository is private",
            Reason::NotAChatPipeline => "Hugging Face labels it as something other than a chat model",
            Reason::ExcludedName => "its name is on the exclusion list",
            Reason::ExcludedDeveloper => "its owner is on the exclusion list",
            Reason::ExcludedArchitecture => "its architecture is on the exclusion list",
            Reason::NoCommit => "no commit is named",
            Reason::NoChatTemplate => "nothing shows it is a chat model (no chat template, no chat label)",
            Reason::NoWholeFile => "no weights file is whole, and no cut one has all its parts",
            Reason::OnlyDrafts => "the only whole files are drafts for speculative decoding",
            Reason::BigEndian => "its files are byte-swapped for a big-endian machine (IBM Z)",
            Reason::MissingFiles => {
                "a file the model folder needs is missing (configuration, tokenizer or a part of the weights)"
            }
            Reason::UnsupportedQuantization => "its weights are quantized in a way the engine does not read",
            Reason::TooLarge => "the model is larger than the catalog offers",
            Reason::UnreadableLayout => "its weights are named in a layout the engine cannot load",
            Reason::Flagged => "Hugging Face's security scan flags files of the repository",
            Reason::ExcludedRepo => "the repository is on the exclusion list (exclude_repos)",
            Reason::ExcludedCode => "it needs code of the repository to run (exclude_code)",
            Reason::ExcludedPickle => "it holds a file that unpickles (exclude_pickle)",
            Reason::ExcludedUnverified => "neither Hugging Face's scan nor the licence is known (exclude_unverified)",
            Reason::TooFewDownloads => "downloaded less than min_downloads_30d over the last 30 days",
            Reason::InflatedLikes => "many likes for few downloads and a young repository (likes_over_downloads)",
            Reason::Bare => "no README and no likes (exclude_bare)",
        }
    }

    /// Whether the owner's own lists decided it (not the repository's shape): the run's log says which repository and why.
    pub fn is_owners_choice(self) -> bool {
        matches!(
            self,
            Reason::ExcludedRepo
                | Reason::ExcludedCode
                | Reason::ExcludedPickle
                | Reason::ExcludedUnverified
                | Reason::TooFewDownloads
                | Reason::InflatedLikes
                | Reason::Bare
        )
    }
}

fn developer_of(id: &str) -> Option<&str> {
    let (owner, name) = id.split_once('/')?;
    (!owner.is_empty() && !name.is_empty() && !name.contains('/')).then_some(owner)
}

/// What the list entry alone rules out.
pub fn prefilter(curated: &Curated, repo: &Repo) -> Result<(), Reason> {
    let Some(owner) = developer_of(&repo.id) else {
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
    if let Some(tag) = repo.pipeline_tag.as_deref()
        && !CHAT_PIPELINES.contains(&tag)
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
    if let Some(arch) = repo.gguf.as_ref().and_then(|g| g.architecture.as_deref())
        && architecture_excluded(curated, arch)
    {
        return Err(Reason::ExcludedArchitecture);
    }
    Ok(())
}

/// Hugging Face summarizes a repository by its first GGUF file in alphabetical order. When that file
/// is a vision projector (`mmproj-…`, architecture `clip`) the summary describes the projector, not
/// the model, and says nothing of its architecture, template or context.
pub fn is_projector_architecture(architecture: &str) -> bool {
    architecture.eq_ignore_ascii_case("clip")
}

/// Never true for a projector's architecture: that is not what the model is, whatever the list says.
pub fn architecture_excluded(curated: &Curated, architecture: &str) -> bool {
    !is_projector_architecture(architecture)
        && curated.exclude_architectures.iter().any(|a| a.eq_ignore_ascii_case(architecture))
}

pub fn split_id(id: &str) -> Option<(&str, &str)> {
    developer_of(id)?;
    id.split_once('/')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::{Gated, GgufInfo};

    fn repo(id: &str) -> Repo {
        Repo { id: id.into(), pipeline_tag: Some("text-generation".into()), ..Repo::default() }
    }

    #[test]
    fn a_plain_text_generation_repository_passes() {
        assert_eq!(prefilter(&Curated::default(), &repo("owner/model-GGUF")), Ok(()));
    }

    #[test]
    fn what_cannot_be_downloaded_is_out() {
        let c = Curated::default();
        let mut gated = repo("o/m");
        gated.gated = Gated::Mode("auto".into());
        assert_eq!(prefilter(&c, &gated), Err(Reason::Gated));
        let mut disabled = repo("o/m");
        disabled.disabled = true;
        assert_eq!(prefilter(&c, &disabled), Err(Reason::Disabled));
        let mut private = repo("o/m");
        private.private = true;
        assert_eq!(prefilter(&c, &private), Err(Reason::Private));
    }

    #[test]
    fn speech_image_and_other_labels_are_out_and_no_label_or_vision_is_in() {
        let c = Curated::default();
        for tag in
            ["text-to-speech", "automatic-speech-recognition", "text-to-image", "image-to-video", "feature-extraction"]
        {
            let mut r = repo("o/m");
            r.pipeline_tag = Some(tag.into());
            assert_eq!(prefilter(&c, &r), Err(Reason::NotAChatPipeline), "{tag}");
        }
        for tag in ["image-text-to-text", "any-to-any"] {
            let mut r = repo("o/m");
            r.pipeline_tag = Some(tag.into());
            assert_eq!(prefilter(&c, &r), Ok(()), "{tag}");
        }
        let mut unlabelled = repo("o/m");
        unlabelled.pipeline_tag = None;
        assert_eq!(prefilter(&c, &unlabelled), Ok(()));
    }

    #[test]
    fn the_exclusion_lists_ignore_case() {
        let c = Curated::parse(
            "exclude_developers = [\"BadOwner\"]\nexclude_name_words = [\"Embed\"]\nexclude_architectures = [\"DFlash\"]",
        )
        .unwrap();
        assert_eq!(prefilter(&c, &repo("badowner/m")), Err(Reason::ExcludedDeveloper));
        assert_eq!(prefilter(&c, &repo("o/my-EMBED-model")), Err(Reason::ExcludedName));
        let mut draft = repo("o/m");
        draft.gguf = Some(GgufInfo { architecture: Some("dflash".into()), ..GgufInfo::default() });
        assert_eq!(prefilter(&c, &draft), Err(Reason::ExcludedArchitecture));
        assert_eq!(prefilter(&c, &repo("o/m")), Ok(()));
    }

    #[test]
    fn a_projectors_architecture_is_never_a_reason_to_leave_a_model_out() {
        let c = Curated::parse("exclude_architectures = [\"clip\", \"dflash\"]").unwrap();
        assert!(!architecture_excluded(&c, "clip"), "even when the file lists it");
        assert!(!architecture_excluded(&c, "CLIP"));
        assert!(architecture_excluded(&c, "dflash"));
        let mut clip = repo("o/m");
        clip.gguf = Some(GgufInfo { architecture: Some("clip".into()), ..GgufInfo::default() });
        assert_eq!(prefilter(&c, &clip), Ok(()));
    }

    #[test]
    fn the_curated_file_of_this_repository_reads_and_pins_each_model_once() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/curated.toml")).unwrap();
        let curated = Curated::parse(&text).expect("the file the nightly run reads must parse");
        assert_eq!(curated.max_models, 330);
        let mut seen = std::collections::HashSet::new();
        for id in &curated.pinned {
            assert!(split_id(id).is_some(), "{id} is not owner/name");
            assert!(seen.insert(id.to_lowercase()), "{id} is pinned twice");
        }
        assert!(curated.pinned.len() >= 100, "the pinned models are read: {}", curated.pinned.len());
    }

    #[test]
    fn an_id_that_is_not_owner_slash_name_is_refused() {
        let c = Curated::default();
        for id in ["gpt2", "/x", "x/", "a/b/c"] {
            assert!(prefilter(&c, &repo(id)).is_err(), "{id}");
        }
        assert_eq!(split_id("a/b"), Some(("a", "b")));
        assert_eq!(split_id("a/b/c"), None);
    }

    #[test]
    fn a_misspelt_key_in_curated_toml_is_an_error_and_an_empty_file_is_the_defaults() {
        assert!(Curated::parse("max_model = 5").is_err());
        let c = Curated::parse("").unwrap();
        assert_eq!((c.max_models, c.max_candidates, c.max_list_pages), (300, 900, 5));
        assert!(Curated::parse("max_models = 'many'").is_err());
    }
}
