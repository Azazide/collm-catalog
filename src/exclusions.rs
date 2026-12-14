// SPDX-License-Identifier: AGPL-3.0-only
//! What the owner leaves out by hand, for both catalogs: named repositories, the rules on an entry's `safety` block
//! and the two rules on downloads. `curated.toml` and `mlx.toml` take the same keys and lend them to [`Exclusions`].

use crate::hf::Repo;
use crate::kept;
use crate::model::is_repo_id;
use crate::safety::{LicenseClass, Safety, Scan};
use crate::select::Reason;
use serde::Deserialize;

/// `likes_over_downloads` of the toml files: a young repository with many likes and few downloads is likely to have bought its
/// likes. It applies when all three hold: at least `min_likes` likes, fewer than `max_downloads` downloads over the last 30
/// days, and a repository made less than `max_age_days` days ago.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InflatedLikes {
    pub min_likes: u64,
    pub max_downloads: u64,
    pub max_age_days: i64,
}

/// The exclusion keys of one curated file, borrowed.
#[derive(Debug, Clone, Copy)]
pub struct Exclusions<'a> {
    pub repos: &'a [String],
    pub code: bool,
    pub pickle: bool,
    pub unverified: bool,
    /// A repository downloaded less than this over the last 30 days is left out; 0 is off.
    pub min_downloads_30d: u64,
    pub inflated_likes: Option<InflatedLikes>,
    /// Leave out a repository with no README and no likes.
    pub bare: bool,
}

fn words(text: &str) -> Vec<String> {
    text.split(['-', '_', '.', '/', ' ']).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// Whether one of `patterns` (`exclude_name_words`) is in the repository's `owner/name` as words: the pattern's words in
/// a row, each the start of a word of the name. "embed" finds "Qwen3-Embedding-8B"; "lora" does not find "Flora-7B",
/// which a plain substring would.
pub fn name_has_words(patterns: &[String], id: &str) -> bool {
    let name = words(id);
    patterns.iter().any(|pattern| {
        let want = words(pattern);
        !want.is_empty()
            && name
                .windows(want.len())
                .any(|run| run.iter().zip(&want).all(|(word, part)| word.starts_with(part.as_str())))
    })
}

/// The keys of `exclude_repos` that are not `owner/name`, as a message for `file`.
pub fn check_repos(file: &str, repos: &[String]) -> Result<(), String> {
    match repos.iter().find(|id| !is_repo_id(id)) {
        Some(id) => Err(format!("{file}: exclude_repos: `{id}` is not owner/name")),
        None => Ok(()),
    }
}

impl Exclusions<'_> {
    /// Whether a repository says nothing of itself: no README and not one like. Only for a repository the list brought
    /// in, as [`Exclusions::popularity`].
    pub fn bare(&self, has_readme: bool, likes: u64) -> bool {
        self.bare && !has_readme && likes == 0
    }

    /// Whether `id` is on `exclude_repos` (any case). It beats a pin and a mark.
    pub fn names(&self, id: &str) -> bool {
        self.repos.iter().any(|r| r.eq_ignore_ascii_case(id))
    }

    /// Why an entry's own safety block (the one written into it) keeps it out, if it does. `spared` is a repository the owner
    /// ran and marked, which these three rules never touch.
    pub fn safety(&self, safety: &Safety, spared: bool) -> Option<Reason> {
        if spared {
            None
        } else if self.code && safety.code {
            Some(Reason::ExcludedCode)
        } else if self.pickle && safety.pickle {
            Some(Reason::ExcludedPickle)
        } else if self.unverified && safety.scan == Scan::Unknown && safety.license == LicenseClass::Unknown {
            Some(Reason::ExcludedUnverified)
        } else {
            None
        }
    }

    /// Why how little a listed repository is downloaded keeps it out, if it does. Only for a repository the list brought in
    /// by its downloads, never for a pinned or marked one (the other quantizations of a taken MLX model are held to
    /// `min_downloads_30d` on their own, in `mlx::build_with`).
    pub fn popularity(&self, repo: &Repo, today: &str) -> Option<Reason> {
        if repo.downloads < self.min_downloads_30d {
            return Some(Reason::TooFewDownloads);
        }
        let rule = self.inflated_likes?;
        let (made, now) =
            (repo.created_at.as_deref().and_then(|c| kept::day_number(c.get(..10)?)), kept::day_number(today));
        let young = matches!((made, now), (Some(made), Some(now)) if now - made < rule.max_age_days);
        (young && repo.likes >= rule.min_likes && repo.downloads < rule.max_downloads).then_some(Reason::InflatedLikes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(downloads: u64, likes: u64, created: &str) -> Repo {
        serde_json::from_value(
            serde_json::json!({"id": "o/n", "downloads": downloads, "likes": likes, "createdAt": created}),
        )
        .unwrap()
    }

    fn rules(min: u64, inflated: Option<InflatedLikes>) -> Exclusions<'static> {
        Exclusions {
            repos: &[],
            code: false,
            pickle: false,
            unverified: false,
            min_downloads_30d: min,
            inflated_likes: inflated,
            bare: false,
        }
    }

    const RULE: InflatedLikes = InflatedLikes { min_likes: 15, max_downloads: 2000, max_age_days: 90 };

    #[test]
    fn name_words_match_whole_words_by_their_start() {
        let list = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let pats = list(&["embed", "lora", "-vae", "mtp-draft"]);
        assert!(name_has_words(&pats, "Qwen/Qwen3-Embedding-8B"));
        assert!(name_has_words(&pats, "o/Model-LoRA"));
        assert!(name_has_words(&pats, "o/flux_vae"));
        assert!(name_has_words(&pats, "o/Qwen3.8-MTP-Draft-GGUF"));
        assert!(!name_has_words(&pats, "o/Flora-7B"), "a word that only contains it");
        assert!(!name_has_words(&pats, "o/MTP-Big-Draft"), "the words of a pattern are in a row");
        assert!(!name_has_words(&list(&["", "-"]), "o/anything"), "an empty pattern finds nothing");
    }

    #[test]
    fn a_threshold_of_zero_is_off_and_one_leaves_out_what_is_below_it() {
        let r = repo(999, 0, "2020-01-01T00:00:00.000Z");
        assert_eq!(rules(0, None).popularity(&r, "2026-12-08"), None);
        assert_eq!(rules(1000, None).popularity(&r, "2026-12-08"), Some(Reason::TooFewDownloads));
        assert_eq!(rules(1000, None).popularity(&repo(1000, 0, "2020-01-01T00:00:00.000Z"), "2026-12-08"), None);
    }

    #[test]
    fn likes_over_downloads_needs_all_three_signs() {
        let on = rules(0, Some(RULE));
        let today = "2026-12-08";
        assert_eq!(on.popularity(&repo(1999, 15, "2026-10-01T00:00:00.000Z"), today), Some(Reason::InflatedLikes));
        assert_eq!(on.popularity(&repo(2000, 15, "2026-10-01T00:00:00.000Z"), today), None, "enough downloads");
        assert_eq!(on.popularity(&repo(1999, 14, "2026-10-01T00:00:00.000Z"), today), None, "few likes");
        assert_eq!(on.popularity(&repo(1999, 15, "2026-09-09T00:00:00.000Z"), today), None, "90 days old");
        assert_eq!(
            on.popularity(&repo(1999, 15, "2026-09-10T00:00:00.000Z"), today),
            Some(Reason::InflatedLikes),
            "89 days old"
        );
        assert_eq!(on.popularity(&repo(1999, 15, "nonsense"), today), None, "no known age, no verdict");
        assert_eq!(rules(0, None).popularity(&repo(1, 999, "2026-12-01T00:00:00.000Z"), today), None, "off by default");
    }

    #[test]
    fn the_safety_rules_spare_a_marked_repository_and_a_name_is_matched_in_any_case() {
        let risky = Safety { code: true, pickle: true, scan: Scan::Unknown, license: LicenseClass::Unknown };
        let all = Exclusions { code: true, pickle: true, unverified: true, ..rules(0, None) };
        assert_eq!(all.safety(&risky, false), Some(Reason::ExcludedCode));
        assert_eq!(all.safety(&risky, true), None);
        let names = ["Owner/Name".to_string()];
        assert!(Exclusions { repos: &names, ..rules(0, None) }.names("owner/NAME"));
        assert!(check_repos("x.toml", &["nope".to_string()]).is_err());
    }
}
