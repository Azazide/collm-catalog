// SPDX-License-Identifier: AGPL-3.0-only
//! The whole run against answers recorded from Hugging Face (`tests/fixtures`), with the requests
//! it makes counted.

use collm_catalog::assemble::{Stats, build, build_with};
use collm_catalog::hf::{FileIssue, Hf, HfError, ListPage, Repo, RepoSecurity, TreeEntry};
use collm_catalog::model::{
    Catalog, FORMAT, File, Health, Model, RULES, Touched, carry, check_floor, check_health, check_shrink, render,
    reread_checked,
};
use collm_catalog::safety::{LicenseClass, Scan};
use collm_catalog::select::{Curated, Reason};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

const GEMMA: &str = "unsloth/gemma-4-12b-it-GGUF";
const GLM: &str = "unsloth/GLM-5.3-Flash-GGUF";
const GATED: &str = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF";
const QWEN: &str = "unsloth/Qwen3.8-27B-GGUF";

fn fixtures() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> String {
    std::fs::read_to_string(format!("{}/{path}", fixtures())).unwrap()
}

#[derive(Default)]
struct Fake {
    pages: Vec<Vec<Repo>>,
    details: HashMap<String, Repo>,
    trees: HashMap<String, Vec<TreeEntry>>,
    readmes: HashMap<String, String>,
    calls: RefCell<Vec<String>>,
    list_fails_at: Option<usize>,
    tree_fails: HashSet<String>,
    /// The start of a file, by the end of its address.
    heads: HashMap<String, Vec<u8>>,
    /// The security scan of a repository, for the ones whose answer does not carry it.
    security: HashMap<String, RepoSecurity>,
}

impl Fake {
    /// The two recorded list pages and the four recorded repositories behind them.
    fn recorded() -> Fake {
        let mut fake = Fake::default();
        for page in ["list_page_1.json", "list_page_2.json"] {
            fake.pages.push(serde_json::from_str(&read(page)).unwrap());
        }
        for (key, id) in [("gemma", GEMMA), ("glm", GLM), ("gated", GATED), ("qwen", QWEN)] {
            fake.details.insert(id.into(), serde_json::from_str(&read(&format!("{key}/detail.json"))).unwrap());
            fake.trees.insert(id.into(), serde_json::from_str(&read(&format!("{key}/tree.json"))).unwrap());
            fake.readmes.insert(id.into(), read(&format!("{key}/readme.md")));
        }
        fake
    }

    fn called(&self, prefix: &str) -> Vec<String> {
        self.calls.borrow().iter().filter(|c| c.starts_with(prefix)).cloned().collect()
    }

    fn set_sha(&mut self, id: &str, sha: &str) {
        for page in &mut self.pages {
            for repo in page.iter_mut().filter(|r| r.id == id) {
                repo.sha = Some(sha.into());
            }
        }
        self.details.get_mut(id).unwrap().sha = Some(sha.into());
    }

    fn set_downloads(&mut self, id: &str, downloads: u64) {
        for page in &mut self.pages {
            for repo in page.iter_mut().filter(|r| r.id == id) {
                repo.downloads = downloads;
            }
        }
    }
}

impl Hf for Fake {
    fn list_page(&self, cursor: Option<&str>) -> Result<ListPage, HfError> {
        let index = cursor.map(|c| c.trim_start_matches("page:").parse::<usize>().unwrap()).unwrap_or(0);
        self.calls.borrow_mut().push(format!("list:{index}"));
        if self.list_fails_at == Some(index) {
            return Err(HfError("the list did not answer".into()));
        }
        let repos = self.pages.get(index).cloned().unwrap_or_default();
        let next = (index + 1 < self.pages.len()).then(|| format!("page:{}", index + 1));
        Ok(ListPage { repos, next, skipped: 0 })
    }

    fn repo(&self, id: &str) -> Result<Repo, HfError> {
        self.calls.borrow_mut().push(format!("repo:{id}"));
        self.details.get(id).cloned().ok_or_else(|| HfError(format!("{id}: HTTP 404")))
    }

    fn tree(&self, id: &str, rev: &str) -> Result<Vec<TreeEntry>, HfError> {
        self.calls.borrow_mut().push(format!("tree:{id}@{rev}"));
        if self.tree_fails.contains(id) {
            return Err(HfError(format!("{id}: HTTP 503")));
        }
        self.trees.get(id).cloned().ok_or_else(|| HfError(format!("{id}: HTTP 404")))
    }

    fn readme(&self, id: &str, _rev: &str) -> Result<Option<String>, HfError> {
        self.calls.borrow_mut().push(format!("readme:{id}"));
        Ok(self.readmes.get(id).cloned())
    }

    fn security(&self, id: &str) -> Result<Option<RepoSecurity>, HfError> {
        self.calls.borrow_mut().push(format!("security:{id}"));
        Ok(self.security.get(id).cloned())
    }

    fn file_head(&self, url: &str, _len: u64) -> Result<Option<Vec<u8>>, HfError> {
        self.calls.borrow_mut().push(format!("head:{url}"));
        Ok(self.heads.iter().find(|(name, _)| url.ends_with(name.as_str())).map(|(_, bytes)| bytes.clone()))
    }
}

fn run(fake: &Fake, curated: &Curated, previous: &Catalog) -> (Catalog, Stats, Vec<String>) {
    let mut log = Vec::new();
    let (catalog, stats) = build(fake, curated, previous, &mut |line| log.push(line)).unwrap();
    (catalog, stats, log)
}

fn names(catalog: &Catalog) -> Vec<String> {
    catalog.models.iter().map(|m| m.repo_id()).collect()
}

fn find<'a>(catalog: &'a Catalog, id: &str) -> &'a Model {
    catalog.models.iter().find(|m| m.repo_id() == id).unwrap_or_else(|| panic!("{id} is not in the catalog"))
}

#[test]
fn a_run_keeps_the_chat_models_with_a_whole_file_and_says_why_it_left_the_rest_out() {
    let fake = Fake::recorded();
    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(catalog.format, FORMAT);
    assert_eq!(names(&catalog), [GEMMA, GLM, QWEN], "sorted by owner and name, not by downloads");
    assert_eq!(stats.fetched, 3);
    assert_eq!(stats.reused, 0);
    assert_eq!(stats.rejected.get(&Reason::Gated), Some(&1), "the one behind a form");
    assert_eq!(stats.rejected.get(&Reason::NoWholeFile), None, "the one cut into parts is kept with its parts");
    let glm = find(&catalog, GLM);
    assert!(glm.quants.is_empty() && !glm.split_quants.is_empty());
    assert!(
        glm.split_quants.iter().all(|s| s.parts.len() >= 2 && s.size == s.parts.iter().map(|p| p.size).sum::<u64>())
    );
    assert!(glm.problems().is_empty(), "{:?}", glm.problems());
    assert!(stats.rejected.get(&Reason::NotAChatPipeline).copied().unwrap_or(0) >= 10, "speech, image, video");
    assert!(fake.called("repo:orcarouter").is_empty(), "a gated repository costs no request");
    assert!(fake.called("tree:orcarouter").is_empty());
    assert!(stats.failed > 0, "repositories the fake does not know are counted as failed");
    assert_eq!(stats.failed, stats.examined - stats.fetched);
}

#[test]
fn a_model_carries_what_the_app_shows_and_checks() {
    let fake = Fake::recorded();
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let gemma = find(&catalog, GEMMA);

    assert_eq!(gemma.developer, "unsloth");
    assert_eq!(gemma.model_name, "unsloth/gemma-4-12b-it-GGUF");
    assert_eq!(gemma.sha, "fc034cfff751157913579611efad8462ac1be606");
    assert_eq!(gemma.architecture, "gemma4");
    assert_eq!(gemma.context_length, Some(262_144));
    assert_eq!(gemma.license.as_deref(), Some("apache-2.0"));
    assert_eq!(gemma.pipeline_tag.as_deref(), Some("image-text-to-text"));
    assert_eq!(
        gemma.capabilities,
        ["agent", "tools", "vision"],
        "its README speaks of agentic workflows three times; the template takes tools; projectors lie beside the weights"
    );
    assert_eq!(gemma.quants.len(), 21);
    assert_eq!(gemma.drafts.len(), 4, "the drafts are kept apart from the models");
    assert_eq!(gemma.mmproj_models.len(), 3);
    assert!(gemma.description.starts_with("Gemma is a family of open models"), "{}", gemma.description);
    assert_eq!(
        gemma.readme,
        "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/README.md"
    );
    assert!(gemma.quants.iter().chain(&gemma.mmproj_models).all(|f| {
        f.path.contains("/resolve/fc034cfff751157913579611efad8462ac1be606/")
            && f.sha256.as_ref().is_some_and(|h| h.len() == 64)
            && f.size > 0
    }));
    let qwen = find(&catalog, QWEN);
    assert!(qwen.quants.iter().all(|q| !q.model_id.contains("-of-")), "no part of a cut file");
}

#[test]
fn a_repository_that_has_not_changed_costs_no_request_but_its_downloads_are_renewed() {
    let mut fake = Fake::recorded();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.calls.borrow_mut().clear();
    fake.set_downloads(GEMMA, 1);

    let (second, stats, _) = run(&fake, &Curated::default(), &first);

    assert_eq!(stats.reused, 3);
    assert_eq!(stats.fetched, 0);
    for id in [GEMMA, QWEN] {
        assert!(!fake.called("tree:").iter().any(|c| c.starts_with(&format!("tree:{id}@"))), "{id} was read again");
        assert!(!fake.called("readme:").iter().any(|c| c == &format!("readme:{id}")));
        assert!(!fake.called("repo:").iter().any(|c| c == &format!("repo:{id}")));
    }
    assert_eq!(find(&second, GEMMA).downloads, 1, "the count is the list's, today's");
    let mut same = find(&second, GEMMA).clone();
    same.downloads = find(&first, GEMMA).downloads;
    assert_eq!(&same, find(&first, GEMMA), "everything else is as it was");
}

#[test]
fn a_new_commit_is_read_again_and_every_address_follows_it() {
    let mut fake = Fake::recorded();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.calls.borrow_mut().clear();
    let new_sha = "0123456789abcdef0123456789abcdef01234567";
    fake.set_sha(GEMMA, new_sha);

    let (second, stats, _) = run(&fake, &Curated::default(), &first);

    assert_eq!((stats.fetched, stats.reused), (1, 2));
    assert_eq!(fake.called(&format!("tree:{GEMMA}@")), [format!("tree:{GEMMA}@{new_sha}")]);
    let gemma = find(&second, GEMMA);
    assert_eq!(gemma.sha, new_sha);
    assert!(gemma.quants.iter().all(|q| q.path.contains(new_sha)));
    assert!(gemma.readme.contains(new_sha));
}

#[test]
fn a_repository_that_fails_keeps_its_old_entry_and_one_never_seen_is_left_out() {
    let mut fake = Fake::recorded();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.set_sha(GEMMA, "0123456789abcdef0123456789abcdef01234567");
    fake.tree_fails.insert(GEMMA.into());

    let (kept, stats, log) = run(&fake, &Curated::default(), &first);
    assert_eq!(names(&kept), [GEMMA, GLM, QWEN], "yesterday's entry stands");
    assert_eq!(find(&kept, GEMMA).sha, find(&first, GEMMA).sha);
    assert_eq!(stats.kept_after_error, 1);
    assert!(log.iter().any(|l| l.contains(GEMMA) && l.contains("503")), "{log:?}");

    let (without, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(names(&without), [GLM, QWEN]);
    assert_eq!(stats.kept_after_error, 0);
}

#[test]
fn a_list_that_does_not_answer_ends_the_run_instead_of_giving_half_a_catalog() {
    let mut fake = Fake::recorded();
    fake.list_fails_at = Some(1);
    let result = build(&fake, &Curated::default(), &Catalog::empty(), &mut |_| {});
    assert!(result.is_err());
    assert_eq!(fake.called("list:"), ["list:0", "list:1"]);
}

#[test]
fn the_catalog_stops_at_max_models_and_pinned_repositories_come_first() {
    let fake = Fake::recorded();
    let one = Curated { max_models: 1, ..Curated::default() };
    let (top, _, _) = run(&fake, &one, &Catalog::empty());
    assert_eq!(names(&top), [QWEN], "the most downloaded chat model of the list");
    assert!(fake.called(&format!("tree:{GEMMA}@")).is_empty(), "the second one is never read");

    let pinned = Curated { max_models: 1, pinned: vec![GEMMA.into()], ..Curated::default() };
    let (first, _, _) = run(&Fake::recorded(), &pinned, &Catalog::empty());
    assert_eq!(
        names(&first),
        [GEMMA, QWEN],
        "the pinned one and, on top of it, the one the limit of 1 allows from the list"
    );
}

#[test]
fn a_pinned_model_never_takes_the_place_of_one_that_is_not_pinned() {
    let fake = Fake::recorded();
    // One from the list and the pinned one: the pinned one is not one of the one.
    let curated = Curated { max_models: 1, pinned: vec![GEMMA.into()], ..Curated::default() };
    let (catalog, stats, _) = run(&fake, &curated, &Catalog::empty());
    assert_eq!(names(&catalog), [GEMMA, QWEN]);
    assert_eq!(stats.fetched, 2);

    // It does not use up the candidates the run may look into either: two others come before the
    // third in the list (a repository of no known kind, and one with no data of its own), so the list
    // needs all three, and a pinned one that took one of them would leave the list short.
    let candidates = Curated { max_candidates: 3, pinned: vec![GEMMA.into()], ..Curated::default() };
    let (catalog, _, _) = run(&Fake::recorded(), &candidates, &Catalog::empty());
    assert!(
        names(&catalog).contains(&QWEN.to_string()),
        "the three candidates the list is given still go to the list: {:?}",
        names(&catalog)
    );
}

#[test]
fn a_pinned_model_that_is_gated_is_left_out_without_costing_the_list_a_place() {
    let fake = Fake::recorded();
    let curated = Curated { max_models: 1, pinned: vec![GATED.into()], ..Curated::default() };
    let (catalog, stats, _) = run(&fake, &curated, &Catalog::empty());
    assert_eq!(names(&catalog), [QWEN]);
    assert!(stats.rejected.get(&Reason::Gated).copied().unwrap_or(0) >= 1);
}

#[test]
fn many_pinned_models_come_in_whole_beside_the_list() {
    let mut fake = Fake::recorded();
    let ids: Vec<String> = (0..5).map(|n| format!("pin/model-{n}")).collect();
    for id in &ids {
        let repo = bare(id, &[], "llama", Some("{{ messages }}"));
        fake.trees.insert(id.clone(), fake.trees[GEMMA].clone());
        fake.details.insert(id.clone(), repo);
    }
    let curated = Curated { max_models: 1, pinned: ids.clone(), ..Curated::default() };
    let (catalog, _, _) = run(&fake, &curated, &Catalog::empty());
    assert_eq!(catalog.models.len(), 6, "five pinned and one from the list: {:?}", names(&catalog));
    for id in &ids {
        assert!(names(&catalog).contains(id));
    }
}

#[test]
fn a_pinned_repository_that_cannot_be_read_stays_if_it_was_listed_before() {
    let mut fake = Fake::recorded();
    let pinned_repo = bare("pinned/only-here", &[], "llama", Some("{{ messages }}"));
    fake.trees.insert(pinned_repo.id.clone(), fake.trees[GEMMA].clone());
    fake.details.insert(pinned_repo.id.clone(), pinned_repo);
    let pinned = Curated { pinned: vec!["pinned/only-here".into()], max_models: 5, ..Curated::default() };

    let (before, _, _) = run(&fake, &pinned, &Catalog::empty());
    assert_eq!(names(&before)[0], "pinned/only-here", "the list does not hold it; pinning does");

    fake.details.remove("pinned/only-here");
    let (after, stats, log) = run(&fake, &pinned, &before);
    assert!(names(&after).contains(&"pinned/only-here".to_string()), "yesterday's entry stands");
    assert!(stats.kept_after_error >= 1);
    assert!(log.iter().any(|l| l.contains("pinned/only-here")), "{log:?}");

    let (fresh, stats, _) = run(&fake, &pinned, &Catalog::empty());
    assert!(!names(&fresh).contains(&"pinned/only-here".to_string()));
    assert!(stats.failed >= 1);
}

fn bare(id: &str, tags: &[&str], architecture: &str, template: Option<&str>) -> Repo {
    let template = template.map(|t| format!("\"chat_template\":{}", serde_json::to_string(t).unwrap()));
    serde_json::from_str(&format!(
        "{{\"id\":\"{id}\",\"sha\":\"abc\",\"downloads\":5,\"likes\":1,\"pipeline_tag\":\"text-generation\",\
          \"tags\":{},\"gguf\":{{\"architecture\":\"{architecture}\"{}}}}}",
        serde_json::to_string(tags).unwrap(),
        template.map(|t| format!(",{t}")).unwrap_or_default()
    ))
    .unwrap()
}

fn synthetic(repos: Vec<Repo>) -> Fake {
    let mut fake = Fake::default();
    let tree: Vec<TreeEntry> = serde_json::from_str(
        r#"[{"type":"file","path":"m-Q4.gguf","size":4000000000,"lfs":{"oid":"00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff","size":4000000000}}]"#,
    )
    .unwrap();
    for repo in &repos {
        fake.details.insert(repo.id.clone(), repo.clone());
        fake.trees.insert(repo.id.clone(), tree.clone());
    }
    fake.pages.push(repos);
    fake
}

#[test]
fn a_file_without_a_chat_template_is_no_chat_model_and_an_excluded_architecture_is_left_out() {
    let fake = synthetic(vec![
        bare("o/plain", &[], "llama", None),
        bare("o/clipper", &[], "dflash", Some("{{ messages }}")),
        bare("o/chatty", &[], "llama", Some("{% for m in messages %}{{ m }}{% endfor %}")),
    ]);
    let curated = Curated { exclude_architectures: vec!["DFlash".into()], ..Curated::default() };
    let (catalog, stats, _) = run(&fake, &curated, &Catalog::empty());
    assert_eq!(names(&catalog), ["o/chatty"]);
    assert_eq!(stats.rejected.get(&Reason::NoChatTemplate), Some(&1));
    assert_eq!(stats.rejected.get(&Reason::ExcludedArchitecture), Some(&1));
    assert!(find(&catalog, "o/chatty").capabilities.is_empty(), "a plain chat model has no flag");
}

#[test]
fn without_a_readme_the_description_names_the_base_model_and_there_is_no_readme_address() {
    let fake = synthetic(vec![bare(
        "o/quant",
        &["gguf", "base_model:org/Base-7B", "base_model:quantized:org/Base-7B"],
        "llama",
        Some("{% if tools %}x{% endif %}"),
    )]);
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let m = find(&catalog, "o/quant");
    assert_eq!(m.description, "Quantized build of org/Base-7B.");
    assert_eq!(m.readme, "");
    assert_eq!(m.capabilities, ["tools"]);
    assert!(!render(&catalog).contains("\"readme\""), "an empty address is not written");
}

#[test]
fn a_quantization_is_an_agent_when_its_maker_s_readme_says_so_read_once_for_all_its_quantizations() {
    let tools = Some("{% if tools %}x{% endif %}");
    let maker = ["base_model:Maker/Helper-30B", "base_model:quantized:Maker/Helper-30B"];
    let tuned = ["base_model:finetune:Maker/Helper-30B"];
    let mut fake = synthetic(vec![
        bare("a/Helper-30B-GGUF", &maker, "llama", tools),
        bare("b/Helper-30B-GGUF", &maker, "llama", tools),
        bare("c/Helper-30B-tune-GGUF", &tuned, "llama", tools),
        bare("d/Helper-30B-GGUF", &maker, "llama", Some("{{ messages }}")),
    ]);
    readme_for(&mut fake, "a/Helper-30B-GGUF", "# Helper\n\nRun it with llama.cpp.\n");
    readme_for(
        &mut fake,
        "Maker/Helper-30B",
        "# Helper-30B\n\nAgentic coding: it does tool calling and function calling for agents.\n",
    );

    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(find(&catalog, "a/Helper-30B-GGUF").capabilities, ["agent", "tools"], "its own README says nothing");
    assert_eq!(find(&catalog, "b/Helper-30B-GGUF").capabilities, ["agent", "tools"]);
    assert_eq!(find(&catalog, "c/Helper-30B-tune-GGUF").capabilities, ["tools"], "a fine-tune is another model");
    assert!(find(&catalog, "d/Helper-30B-GGUF").capabilities.is_empty(), "no tools, no agent");
    assert_eq!(fake.called("readme:Maker/"), ["readme:Maker/Helper-30B"], "one read for every quantization");
}

#[test]
fn the_file_is_one_model_per_line_reads_back_the_same_and_is_the_same_every_time() {
    let (catalog, _, _) = run(&Fake::recorded(), &Curated::default(), &Catalog::empty());
    let text = render(&catalog);
    assert!(text.starts_with(&format!("{{\"format\":1,\"rules\":{RULES},\"models\":[\n")));
    assert!(text.ends_with("]}\n"));
    assert_eq!(text.lines().count(), catalog.models.len() + 2);
    assert_eq!(Catalog::from_text(&text), catalog);
    assert_eq!(render(&Catalog::from_text(&text)), text);
    let (again, _, _) = run(&Fake::recorded(), &Curated::default(), &Catalog::empty());
    assert_eq!(render(&again), text);
}

#[test]
fn a_file_that_is_not_a_catalog_of_this_format_reads_as_empty() {
    assert!(Catalog::from_text("").models.is_empty());
    assert!(Catalog::from_text("[1,2,3]").models.is_empty());
    assert!(Catalog::from_text("{\"format\":99,\"models\":[]}").models.is_empty());
    assert!(Catalog::from_text("{\"format\":1,\"models\":[{\"model_name\":1}]}").models.is_empty());
}

#[test]
fn a_catalog_far_smaller_than_the_last_is_a_failed_run() {
    assert!(check_shrink(0, 0, 0.7).is_err(), "never publish nothing");
    assert!(check_shrink(300, 0, 0.7).is_err());
    assert!(check_shrink(300, 209, 0.7).is_err());
    assert!(check_shrink(300, 210, 0.7).is_ok());
    assert!(check_shrink(10, 3, 0.7).is_ok(), "a small catalog may change a lot");
    assert!(check_shrink(0, 5, 0.7).is_ok());
}

fn readme_for(fake: &mut Fake, id: &str, text: &str) {
    fake.readmes.insert(id.into(), text.into());
}

fn with_projector_tree(fake: &mut Fake, id: &str) {
    let tree: Vec<TreeEntry> = serde_json::from_str(
        r#"[
        {"type":"file","path":"mmproj-F16.gguf","size":9,"lfs":{"oid":"ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100","size":9}},
        {"type":"file","path":"weights-Q4.gguf","size":4000000000,"lfs":{"oid":"00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff","size":4000000000}}]"#,
    )
    .unwrap();
    fake.trees.insert(id.into(), tree);
}

#[test]
fn a_repository_whose_first_file_is_a_projector_is_still_listed_with_nothing_taken_from_the_wrong_metadata() {
    // Hugging Face summarizes the first gguf file alphabetically; here that is `mmproj-F16.gguf`.
    let mut fake =
        synthetic(vec![bare("o/seer", &["function-calling"], "clip", None), bare("o/unlabelled", &[], "clip", None)]);
    fake.details.get_mut("o/unlabelled").unwrap().pipeline_tag = None;
    fake.pages[0][1].pipeline_tag = None;
    with_projector_tree(&mut fake, "o/seer");
    with_projector_tree(&mut fake, "o/unlabelled");

    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(names(&catalog), ["o/seer"], "a chat label is what vouches for it; no label, no entry");
    let seer = find(&catalog, "o/seer");
    assert_eq!(seer.architecture, "", "the projector's `clip` is not the model's architecture");
    assert_eq!(seer.context_length, None);
    assert_eq!(
        seer.capabilities,
        ["agent", "tools", "vision"],
        "tools from the explicit tag, vision from the projector"
    );
    assert_eq!(seer.quants.len(), 1);
    assert_eq!(seer.mmproj_models.len(), 1);
    assert_eq!(stats.rejected.get(&Reason::NoChatTemplate), Some(&1));
    assert!(
        fake.called("repo:").is_empty(),
        "the list's answer is the same projector summary, so asking again would not help"
    );
}

#[test]
fn a_paragraph_that_opens_three_readmes_is_a_blurb_and_the_model_is_described_by_its_base_instead() {
    let blurb = "A highlights program for new and noteworthy models made by the community, curated every week.";
    let mut repos = vec![
        bare("a/one", &["base_model:quantized:org/Base-1"], "llama", Some("{{ messages }}")),
        bare("a/two", &["base_model:quantized:org/Base-2"], "llama", Some("{{ messages }}")),
        bare("a/three", &[], "llama", Some("{{ messages }}")),
        bare("a/own", &["base_model:quantized:org/Base-4"], "llama", Some("{{ messages }}")),
    ];
    for repo in &mut repos {
        repo.downloads = 10;
    }
    let mut fake = synthetic(repos);
    for id in ["a/one", "a/two", "a/three"] {
        readme_for(&mut fake, id, blurb);
    }
    readme_for(&mut fake, "a/own", "A small model that was tuned for careful step by step answers to maths questions.");

    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(find(&catalog, "a/one").description, "Quantized build of org/Base-1.");
    assert_eq!(find(&catalog, "a/two").description, "Quantized build of org/Base-2.");
    assert_eq!(find(&catalog, "a/three").description, "", "no tag to name a base: nothing rather than a blurb");
    assert_eq!(
        find(&catalog, "a/own").description,
        "A small model that was tuned for careful step by step answers to maths questions."
    );
}

#[test]
fn the_same_note_on_many_repositories_is_kept_because_many_quantizations_of_one_model_say_so() {
    let repos = (1..=4)
        .map(|n| bare(&format!("q/quant{n}"), &["base_model:quantized:org/Base"], "llama", Some("{{ messages }}")))
        .collect();
    let fake = synthetic(repos);
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(catalog.models.len(), 4);
    assert!(catalog.models.iter().all(|m| m.description == "Quantized build of org/Base."));

    // Carried over from the last catalog there are no tags to rebuild a note from, so a note that
    // were taken for a blurb would be lost.
    let (again, stats, _) = run(&fake, &Curated::default(), &catalog);
    assert_eq!(stats.reused, 4);
    assert!(again.models.iter().all(|m| m.description == "Quantized build of org/Base."));
}

#[test]
fn a_model_kept_from_the_last_run_is_dropped_when_its_architecture_is_excluded_since() {
    let fake = Fake::recorded();
    let (before, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.calls.borrow_mut().clear();
    let curated = Curated { exclude_architectures: vec!["gemma4".into()], ..Curated::default() };
    let (after, stats, _) = run(&fake, &curated, &before);
    assert!(!names(&after).contains(&GEMMA.to_string()));
    assert!(names(&after).contains(&QWEN.to_string()));
    assert!(stats.rejected.get(&Reason::ExcludedArchitecture).copied().unwrap_or(0) >= 1);
}

#[test]
fn two_owners_with_the_same_repository_name_are_two_models_with_two_names() {
    let fake = synthetic(vec![
        bare("alpha/Same-Name-GGUF", &[], "llama", Some("{{ messages }}")),
        bare("beta/Same-Name-GGUF", &[], "llama", Some("{{ messages }}")),
    ]);
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let listed: Vec<_> = catalog.models.iter().map(|m| m.model_name.as_str()).collect();
    assert_eq!(listed, ["alpha/Same-Name-GGUF", "beta/Same-Name-GGUF"]);
    assert_eq!(catalog.models[0].developer, "alpha");
    assert_eq!(catalog.models[1].developer, "beta");
}

fn tree_json(files: &[(&str, u64)]) -> Vec<TreeEntry> {
    let entries: Vec<String> = files
        .iter()
        .map(|(path, size)| {
            format!(
                r#"{{"type":"file","path":"{path}","size":{size},"lfs":{{"oid":"00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff","size":{size}}}}}"#
            )
        })
        .collect();
    serde_json::from_str(&format!("[{}]", entries.join(","))).unwrap()
}

#[test]
fn a_repository_with_only_drafts_is_left_out_and_one_named_with_the_kind_throughout_is_listed() {
    let mut fake = synthetic(vec![
        bare("a/only-drafts", &[], "llama", Some("{{ messages }}")),
        bare("b/mtp-named-model", &[], "llama", Some("{{ messages }}")),
        bare("c/model-and-draft", &[], "llama", Some("{{ messages }}")),
    ]);
    fake.trees.insert(
        "a/only-drafts".into(),
        tree_json(&[("mtp-Model-Q8_0.gguf", 900_000_000), ("dspark-Model-Q8_0.gguf", 800_000_000)]),
    );
    fake.trees.insert(
        "b/mtp-named-model".into(),
        tree_json(&[("Model-MTP-Q2_K.gguf", 5_000_000_000), ("Model-MTP-Q4_K_M.gguf", 9_000_000_000)]),
    );
    fake.trees.insert(
        "c/model-and-draft".into(),
        tree_json(&[("Model-Q8_0.gguf", 8_000_000_000), ("MTP/mtp-Model-Q8_0.gguf", 600_000_000)]),
    );

    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(names(&catalog), ["b/mtp-named-model", "c/model-and-draft"]);
    assert_eq!(stats.rejected.get(&Reason::OnlyDrafts), Some(&1));
    let named = find(&catalog, "b/mtp-named-model");
    assert_eq!(named.quants.len(), 2, "a model made with the head is a model");
    assert!(named.drafts.is_empty());
    let paired = find(&catalog, "c/model-and-draft");
    assert_eq!(paired.quants.len(), 1);
    assert_eq!(paired.drafts.len(), 1);
    assert_eq!(paired.drafts[0].model_id, "MTP/mtp-Model-Q8_0");
    assert!(!render(&catalog).contains("\"drafts\":[]"), "no list is written for a model with no draft");
}

#[test]
fn the_service_files_of_a_repository_are_left_out_and_a_repository_of_nothing_else_with_them() {
    let mut fake = synthetic(vec![
        bare("a/with-service-files", &[], "llama", Some("{{ messages }}")),
        bare("b/only-a-vocabulary", &[], "llama", Some("{{ messages }}")),
    ]);
    fake.trees.insert(
        "a/with-service-files".into(),
        tree_json(&[
            ("Model-Q4_K_M.gguf", 20_000_000_000),
            ("Model-BF16.gguf", 40_000_000_000),
            ("Model.imatrix.gguf", 192_000_000),
            ("lora/Model-LoRA.gguf", 106_000_000),
            ("tiny.gguf", 9_000_000),
        ]),
    );
    fake.trees.insert("b/only-a-vocabulary".into(), tree_json(&[("vision/Model-vocab.gguf", 9_400_000)]));

    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());

    assert_eq!(names(&catalog), ["a/with-service-files"]);
    let ids: Vec<_> = find(&catalog, "a/with-service-files").quants.iter().map(|q| q.model_id.as_str()).collect();
    assert_eq!(ids, ["Model-Q4_K_M", "Model-BF16"]);
    assert_eq!(stats.rejected.get(&Reason::NoWholeFile), Some(&1));
}

#[test]
fn a_catalog_made_under_other_rules_is_read_again_and_one_made_under_these_is_carried_over() {
    let (catalog, _, _) = run(&Fake::recorded(), &Curated::default(), &Catalog::empty());
    assert_eq!(catalog.rules, RULES);
    assert_eq!(catalog.carried(false), catalog);
    assert!(catalog.carried(true).models.is_empty(), "by request");
    // A file with no `rules` (made before there were any) and one of an older version.
    let old = Catalog::from_text(&render(&catalog).replace(&format!("\"rules\":{RULES}"), "\"rules\":1"));
    assert_eq!(old.rules, 1);
    assert!(old.carried(false).models.is_empty());
    let none = Catalog::from_text(&render(&catalog).replace(&format!("\"rules\":{RULES},"), ""));
    assert_eq!(none.rules, 0);
    assert!(none.carried(false).models.is_empty());
    assert_eq!(none.models.len(), catalog.models.len(), "the models themselves still read");
}

#[test]
fn a_catalog_below_the_floor_is_a_failed_run_whatever_the_last_one_held() {
    assert!(check_floor(199, 200).is_err());
    assert!(check_floor(200, 200).is_ok());
    // The shrink guard alone: 300 -> 213 -> 151 -> 107 -> 75 -> 53, each night under a third, five nights.
    let mut count = 300usize;
    let mut nights_passed = 0;
    while check_shrink(count, count * 71 / 100, 0.7).is_ok() && check_floor(count * 71 / 100, 200).is_ok() {
        count = count * 71 / 100;
        nights_passed += 1;
    }
    assert!(nights_passed <= 1, "{nights_passed} nights of losses passed the guards");
}

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
const HASH: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

fn good_file(name: &str) -> File {
    File {
        model_id: name.into(),
        path: format!("https://huggingface.co/o/m/resolve/{SHA}/{name}.gguf"),
        size: 4_000_000_000,
        sha256: Some(HASH.into()),
    }
}

fn good_model() -> Model {
    Model {
        base_model: None,
        model_name: "o/m".into(),
        developer: "o".into(),
        sha: SHA.into(),
        description: String::new(),
        downloads: 1,
        likes: 0,
        created_at: None,
        updated_at: None,
        license: None,
        pipeline_tag: None,
        architecture: "llama".into(),
        context_length: None,
        capabilities: vec![],
        readme: format!("https://huggingface.co/o/m/resolve/{SHA}/README.md"),
        quants: vec![good_file("m-Q4")],
        drafts: vec![good_file("mtp-m")],
        split_quants: vec![],
        mmproj_models: vec![good_file("mmproj-m")],
        ..Model::default()
    }
}

#[test]
fn a_well_formed_model_has_no_problem_and_each_malformation_is_named_and_dropped() {
    assert_eq!(good_model().problems(), Vec::<String>::new());
    type Damage = Box<dyn Fn(&mut Model)>;
    let cases: Vec<(&str, Damage)> = vec![
        ("not owner/name", Box::new(|m| m.model_name = "justaname".into())),
        ("not owner/name", Box::new(|m| m.model_name = "a/b/c".into())),
        ("not owner/name", Box::new(|m| m.model_name = "o/../x".into())),
        ("not owner/name", Box::new(|m| m.model_name = "o/m x".into())),
        ("owner", Box::new(|m| m.developer = "someone".into())),
        ("40-digit", Box::new(|m| m.sha = "main".into())),
        ("40-digit", Box::new(|m| m.sha = "abc".into())),
        ("no file to download", Box::new(|m| m.quants.clear())),
        ("no size", Box::new(|m| m.quants[0].size = 0)),
        ("no SHA-256", Box::new(|m| m.quants[0].sha256 = None)),
        ("no SHA-256", Box::new(|m| m.quants[0].sha256 = Some("zz".into()))),
        ("not under", Box::new(|m| m.quants[0].path = "https://attacker.example/m.gguf".into())),
        (
            "not under",
            Box::new(|m| m.drafts[0].path = "https://huggingface.co/o/m/resolve/main/mtp-m.gguf".to_string()),
        ),
        (
            "not under",
            Box::new(|m| m.mmproj_models[0].path = format!("https://huggingface.co/x/y/resolve/{SHA}/p.gguf")),
        ),
        (
            "leaves the commit",
            Box::new(|m| {
                m.quants[0].path = format!("https://huggingface.co/o/m/resolve/{SHA}/../../../x/y/resolve/main/e.gguf")
            }),
        ),
        (
            "leaves the commit",
            Box::new(|m| m.quants[0].path = format!("https://huggingface.co/o/m/resolve/{SHA}/a//b.gguf")),
        ),
        (
            "leaves the commit",
            Box::new(|m| m.quants[0].path = format!("https://huggingface.co/o/m/resolve/{SHA}/%2e%2e/b.gguf")),
        ),
        ("README", Box::new(|m| m.readme = "https://huggingface.co/o/m/resolve/main/README.md".into())),
    ];
    for (needle, damage) in &cases {
        let mut model = good_model();
        damage(&mut model);
        let problems = model.problems();
        assert!(problems.iter().any(|p| p.contains(needle)), "{needle}: {problems:?}");
        let mut catalog =
            Catalog { format: FORMAT, rules: RULES, external: Vec::new(), models: vec![good_model(), model] };
        catalog.models[0].model_name = "p/ok".into();
        catalog.models[0].developer = "p".into();
        catalog.models[0].quants =
            vec![File { path: format!("https://huggingface.co/p/ok/resolve/{SHA}/m-Q4.gguf"), ..good_file("m-Q4") }];
        catalog.models[0].drafts.clear();
        catalog.models[0].mmproj_models.clear();
        catalog.models[0].readme.clear();
        let dropped = catalog.drop_malformed();
        assert_eq!(dropped.len(), 1, "{needle}");
        assert_eq!(catalog.models.len(), 1);
        assert_eq!(catalog.models[0].model_name, "p/ok");
    }
}

#[test]
fn a_model_listed_twice_under_names_that_differ_in_case_is_listed_once() {
    let mut twin = good_model();
    twin.model_name = "O/M".into();
    twin.developer = "O".into();
    twin.quants[0].path = format!("https://huggingface.co/O/M/resolve/{SHA}/m-Q4.gguf");
    twin.drafts.clear();
    twin.mmproj_models.clear();
    twin.readme.clear();
    let mut catalog = Catalog { format: FORMAT, rules: RULES, external: Vec::new(), models: vec![good_model(), twin] };
    let dropped = catalog.drop_malformed();
    assert_eq!(dropped.len(), 1);
    assert!(dropped[0].1.iter().any(|p| p.contains("twice")));
    assert_eq!(catalog.models.len(), 1);
}

#[test]
fn a_template_that_only_mentions_tools_in_a_comment_or_in_its_text_is_not_a_tools_model() {
    let fake = synthetic(vec![
        bare("a/real", &[], "llama", Some("{%- if tools %}{{ tools | tojson }}{%- endif %}{{ messages }}")),
        bare("b/says-no", &[], "llama", Some("{# tools #}{{ messages }} This model does not support tools.")),
    ]);
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(find(&catalog, "a/real").capabilities, ["tools"]);
    assert!(find(&catalog, "b/says-no").capabilities.is_empty());
}

// Found in the app: two repositories of one owner are byte-swapped builds for IBM Z, which no Mac loads.
#[test]
fn a_byte_swapped_build_for_a_big_endian_machine_is_left_out_and_its_little_endian_twin_stays() {
    let mut fake = synthetic(vec![
        bare("t/Model-BE-GGUF", &[], "llama", Some("{{ messages }}")),
        bare("t/Model-GGUF", &[], "llama", Some("{{ messages }}")),
    ]);
    fake.readmes.insert(
        "t/Model-BE-GGUF".into(),
        "# Model\n\nThese models are byte-swapped to run on IBM Z & LinuxONE systems.".into(),
    );
    fake.readmes.insert(
        "t/Model-GGUF".into(),
        "# Model\n\nA compact model that follows instructions and writes clean code.".into(),
    );
    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(names(&catalog), ["t/Model-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::BigEndian), Some(&1));
}

/// A GGUF start with `general.architecture` and, when `loops`, an `inkling2.num_loops` key.
fn gguf_start(architecture: &str, loops: bool) -> Vec<u8> {
    let string = |s: &str| {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend(s.as_bytes());
        v
    };
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend((1 + u64::from(loops)).to_le_bytes());
    out.extend(string("general.architecture"));
    out.extend(8u32.to_le_bytes());
    out.extend(string(architecture));
    if loops {
        out.extend(string("inkling2.num_loops"));
        out.extend(4u32.to_le_bytes());
        out.extend(3u32.to_le_bytes());
    }
    out
}

#[test]
fn an_inkling_file_of_the_old_layout_is_left_out_and_a_repository_of_only_those_is_no_model() {
    let oid = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let file = |name: &str| {
        format!(r#"{{"type":"file","path":"{name}","size":4000000000,"lfs":{{"oid":"{oid}","size":4000000000}}}}"#)
    };
    let tree = |names: &[&str]| -> Vec<TreeEntry> {
        serde_json::from_str(&format!("[{}]", names.iter().map(|n| file(n)).collect::<Vec<_>>().join(","))).unwrap()
    };
    let template = Some("{% for m in messages %}{{ m }}{% endfor %}");
    let mut fake = Fake::default();
    let repos = vec![
        bare("o/mixed", &[], "inkling2_loop", template),
        bare("o/old", &[], "inkling2", template),
        bare("o/other", &[], "llama", template),
    ];
    for repo in &repos {
        fake.details.insert(repo.id.clone(), repo.clone());
    }
    fake.trees.insert("o/mixed".into(), tree(&["new-Q6_K.gguf", "old-Q4_K_M.gguf"]));
    fake.trees.insert("o/old".into(), tree(&["only-Q4_K_M.gguf"]));
    fake.trees.insert("o/other".into(), tree(&["plain-Q4_K_M.gguf"]));
    fake.heads.insert("new-Q6_K.gguf".into(), gguf_start("inkling2_loop", false));
    fake.heads.insert("old-Q4_K_M.gguf".into(), gguf_start("inkling2", true));
    fake.heads.insert("only-Q4_K_M.gguf".into(), gguf_start("inkling2", true));
    fake.pages.push(repos);
    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let kept: Vec<&str> = find(&catalog, "o/mixed").quants.iter().map(|q| q.model_id.as_str()).collect();
    assert_eq!(kept, ["new-Q6_K"], "the old-layout file is not offered");
    assert!(!names(&catalog).contains(&"o/old".to_string()));
    assert_eq!(stats.rejected.get(&Reason::NoWholeFile), Some(&1));
    assert!(fake.called("head:").iter().all(|c| !c.contains("plain-Q4_K_M")), "other models are not probed");
    assert!(names(&catalog).contains(&"o/other".to_string()));
}

const TEMPLATE: &str = "{% for m in messages %}{{ m }}{% endfor %}";
const DAY: &str = "2026-12-05";

/// A synthetic repository of one weights file that Hugging Face gave sizes for.
fn sized(id: &str, total: u64, all_time: u64) -> Repo {
    let mut repo = bare(id, &["license:apache-2.0"], "qwen3moe", Some(TEMPLATE));
    repo.downloads_all_time = Some(all_time);
    repo.gguf.as_mut().unwrap().total = Some(total);
    repo
}

fn tree_of(paths: &[&str]) -> Vec<TreeEntry> {
    let oid = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let entries: Vec<String> = paths
        .iter()
        .map(|p| {
            if p.ends_with(".gguf") {
                format!(r#"{{"type":"file","path":"{p}","size":4000000000,"lfs":{{"oid":"{oid}","size":4000000000}}}}"#)
            } else {
                format!(r#"{{"type":"file","path":"{p}","size":10}}"#)
            }
        })
        .collect();
    serde_json::from_str(&format!("[{}]", entries.join(","))).unwrap()
}

#[test]
fn a_full_read_takes_the_all_time_downloads_the_sizes_and_the_safety_block() {
    let mut fake = synthetic(vec![
        sized("o/Moe-30B-A3B-GGUF", 30_532_122_624, 9_000),
        sized("o/Dense-8B-GGUF", 8_000_000_000, 70),
    ]);
    fake.security.insert("o/Moe-30B-A3B-GGUF".into(), RepoSecurity { scans_done: true, files_with_issues: vec![] });
    fake.trees.insert("o/Dense-8B-GGUF".into(), tree_of(&["m-Q4.gguf", "modeling_x.py", "pytorch_model.bin"]));
    let (catalog, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let moe = find(&catalog, "o/Moe-30B-A3B-GGUF");
    assert_eq!(moe.downloads_all_time, Some(9_000));
    assert_eq!(moe.params, Some(30_532_122_624));
    assert_eq!(moe.active_params, Some(3_000_000_000), "the name says A3B and the model is a mixture of experts");
    let safety = moe.safety.expect("a full read states it");
    assert_eq!(
        (safety.code, safety.pickle, safety.scan, safety.license),
        (false, false, Scan::Safe, LicenseClass::Open)
    );
    let dense = find(&catalog, "o/Dense-8B-GGUF");
    assert_eq!(dense.active_params, None, "its name states no active size");
    let safety = dense.safety.unwrap();
    assert!(safety.code && safety.pickle, "a .py file and a .bin lie in the tree");
    assert_eq!(safety.scan, Scan::Unknown, "no scan was available");
    let text = render(&catalog);
    assert!(
        text.contains(r#""downloads_all_time":9000"#)
            && text.contains(r#""safety":{"code":false,"pickle":false,"scan":"safe","license":"open"}"#),
        "{text}"
    );
    assert_eq!(Catalog::from_text(&text), catalog);
    assert_eq!(render(&catalog), text, "the same every time");
}

#[test]
fn a_repository_the_scan_flags_is_left_out_and_a_scan_that_only_cautions_is_unknown() {
    let mut fake = synthetic(vec![sized("o/Bad-GGUF", 7_000_000_000, 1), sized("o/Odd-GGUF", 7_000_000_000, 1)]);
    let issue = |level: &str| FileIssue { path: "m.gguf".into(), level: level.into() };
    fake.security
        .insert("o/Bad-GGUF".into(), RepoSecurity { scans_done: true, files_with_issues: vec![issue("unsafe")] });
    fake.security
        .insert("o/Odd-GGUF".into(), RepoSecurity { scans_done: true, files_with_issues: vec![issue("caution")] });
    let (catalog, stats, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(names(&catalog), ["o/Odd-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::Flagged), Some(&1));
    assert_eq!(find(&catalog, "o/Odd-GGUF").safety.unwrap().scan, Scan::Unknown);
}

#[test]
fn an_unchanged_repository_renews_the_all_time_downloads_and_keeps_what_the_full_read_found() {
    let mut fake = synthetic(vec![sized("o/Moe-30B-A3B-GGUF", 30_532_122_624, 9_000)]);
    fake.security.insert("o/Moe-30B-A3B-GGUF".into(), RepoSecurity { scans_done: true, files_with_issues: vec![] });
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.calls.borrow_mut().clear();
    fake.pages[0][0].downloads_all_time = Some(9_500);
    let (second, stats, _) = run(&fake, &Curated::default(), &first);
    assert_eq!(stats.reused, 1);
    assert!(fake.called("security:").is_empty(), "the scan is not asked again for an unchanged repository");
    let model = find(&second, "o/Moe-30B-A3B-GGUF");
    assert_eq!(model.downloads_all_time, Some(9_500));
    assert_eq!(model.safety, find(&first, "o/Moe-30B-A3B-GGUF").safety);
    // A list that does not say it leaves the last count.
    fake.pages[0][0].downloads_all_time = None;
    let (third, _, _) = run(&fake, &Curated::default(), &second);
    assert_eq!(find(&third, "o/Moe-30B-A3B-GGUF").downloads_all_time, Some(9_500));
}

#[test]
fn an_entry_kept_after_errors_counts_its_days_and_is_dropped_after_a_week() {
    let mut fake = Fake::recorded();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert!(first.models.iter().all(|m| m.failing_since.is_none()));
    fake.set_sha(GEMMA, "0123456789abcdef0123456789abcdef01234567");
    fake.tree_fails.insert(GEMMA.into());
    fn night(fake: &Fake, previous: &Catalog, day: &str) -> (Catalog, Stats, Vec<String>) {
        let mut log = Vec::new();
        let (catalog, stats) =
            build_with(fake, &Curated::default(), previous, previous, day, &mut |l| log.push(l)).unwrap();
        (catalog, stats, log)
    }
    let (one, stats, _) = night(&fake, &first, "2026-11-28");
    assert_eq!(stats.kept_after_error, 1);
    assert_eq!(find(&one, GEMMA).failing_since.as_deref(), Some("2026-11-28"));
    assert!(render(&one).contains(r#""failing_since":"2026-11-28""#));
    let (six, _, _) = night(&fake, &one, "2026-12-04");
    assert_eq!(find(&six, GEMMA).failing_since.as_deref(), Some("2026-11-28"), "the first day stays");
    let (gone, stats, log) = night(&fake, &six, "2026-12-05");
    assert!(!names(&gone).contains(&GEMMA.to_string()), "seven days of failures");
    assert_eq!((stats.expired, stats.kept_after_error), (1, 0));
    assert!(log.iter().any(|l| l.contains(GEMMA) && l.contains("2026-11-28")), "{log:?}");
    // The repository reads again: the count is cleared.
    fake.tree_fails.clear();
    let (healed, stats, _) = night(&fake, &six, "2026-12-05");
    assert_eq!(stats.fetched, 1);
    assert_eq!(find(&healed, GEMMA).failing_since, None);
}

#[test]
fn an_entry_chosen_for_a_new_read_that_fails_is_kept_from_the_last_catalog_not_lost() {
    let mut fake = Fake::recorded();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    fake.tree_fails.insert(GEMMA.into());
    // Everything is read again (`--refresh` carries nothing), but the last catalog still stands behind a failed read.
    let mut log = Vec::new();
    let (catalog, stats) =
        build_with(&fake, &Curated::default(), &Catalog::empty(), &first, DAY, &mut |l| log.push(l)).unwrap();
    assert!(names(&catalog).contains(&GEMMA.to_string()), "{log:?}");
    assert_eq!(stats.kept_after_error, 1);
}

#[test]
fn a_pinned_repository_the_list_shows_is_not_asked_for_on_its_own_and_one_it_does_not_is() {
    let mut fake = Fake::recorded();
    fake.details.insert("pinned/only-here".into(), bare("pinned/only-here", &[], "llama", Some(TEMPLATE)));
    fake.trees.insert("pinned/only-here".into(), fake.trees[GEMMA].clone());
    let curated = Curated { pinned: vec![GEMMA.into(), "pinned/only-here".into()], ..Curated::default() };
    let (catalog, _, _) = run(&fake, &curated, &Catalog::empty());
    assert!(names(&catalog).contains(&"pinned/only-here".to_string()));
    assert!(names(&catalog).contains(&GEMMA.to_string()));
    assert!(fake.called("repo:").contains(&"repo:pinned/only-here".to_string()), "the list does not show it");
    // A night later, with the catalog as the last one: the pinned repository the list shows costs nothing of its own.
    fake.calls.borrow_mut().clear();
    let (again, _) = build(&fake, &curated, &catalog, &mut |_| {}).unwrap();
    assert_eq!(names(&again), names(&catalog));
    assert!(!fake.called("repo:").contains(&format!("repo:{GEMMA}")), "{:?}", fake.called("repo:"));
    assert!(fake.called("repo:").contains(&"repo:pinned/only-here".to_string()));
    assert!(!fake.called("tree:").iter().any(|c| c.starts_with(&format!("tree:{GEMMA}@"))), "nothing read again");
}

#[test]
fn a_rules_change_that_names_an_architecture_nothing_has_reads_everything_and_says_so() {
    let known = vec!["qwen3".to_string(), "Inkling2".to_string()];
    let touched = [(9, Touched::Architectures(&["inkling2"]))];
    let (again, warnings) = reread_checked(8, 9, &touched, &known);
    assert!(again.covers("inkling2"));
    assert!(!again.covers("qwen3"), "a spelling that matches reads only its entries");
    assert!(warnings.is_empty());
    let typo = [(9, Touched::Architectures(&["inkling2", "inkling_2"]))];
    let (again, warnings) = reread_checked(8, 9, &typo, &known);
    assert!(again.covers("qwen3") && again.covers("anything"), "a name nothing has is a mistake: everything is read");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("inkling_2"), "{warnings:?}");
}

#[test]
fn an_entry_with_no_architecture_is_read_again_whenever_a_change_names_architectures() {
    let touched = [(9, Touched::Architectures(&["inkling2"]))];
    let models = vec![("a", "qwen3"), ("b", ""), ("c", "inkling2")];
    let (kept, warnings) = carry(&models, |m| m.1, false, 8, 9, &touched, &[]);
    assert!(warnings.is_empty());
    assert_eq!(kept, vec![("a", "qwen3")], "the unnamed one and the touched one are read again");
    assert_eq!(carry(&models, |m| m.1, true, 8, 9, &touched, &[]).0.len(), 0, "by request");
    assert_eq!(carry(&models, |m| m.1, false, 9, 9, &touched, &[]).0.len(), 3, "the same rules carry everything");
}

#[test]
fn the_exclusion_keys_of_versions_9_and_10_read_no_entry_again_and_versions_7_and_11_read_all() {
    assert_eq!(RULES, 12);
    let (catalog, _, _) = run(&Fake::recorded(), &Curated::default(), &Catalog::empty());
    let from = |version: u32| {
        Catalog::from_text(&render(&catalog).replace(&format!("\"rules\":{RULES}"), &format!("\"rules\":{version}")))
    };
    assert_eq!(
        from(8).carried_under(false, 10, collm_catalog::model::RULE_CHANGES).0.models,
        catalog.models,
        "9 and 10 only add exclusions, applied to entries as they stand"
    );
    assert!(from(10).carried(false).models.is_empty(), "11 named no change: everything is read");
    assert!(from(7).carried(false).models.is_empty(), "8 named no change: everything is read");
}

#[test]
fn a_damaged_or_foreign_last_file_is_an_error_to_read_and_an_empty_catalog_to_the_old_reader() {
    assert!(Catalog::try_from_text("").is_err());
    assert!(Catalog::try_from_text("[1,2,3]").is_err());
    assert!(Catalog::try_from_text("{\"format\":99,\"models\":[]}").unwrap_err().contains("99"));
    assert!(Catalog::try_from_text("{\"format\":1,\"models\":[]}").is_ok());
    assert!(Catalog::from_text("garbage").models.is_empty());
}

#[test]
fn a_fall_of_more_than_twenty_points_in_hashes_or_licences_is_a_failed_run() {
    let share = |hashed: f64, licensed: f64| Some(Health { hashed, licensed });
    assert!(check_health(share(1.0, 0.9), share(1.0, 0.9), 0.2).is_ok());
    assert!(check_health(share(1.0, 0.9), share(0.85, 0.75), 0.2).is_ok(), "15 points is noise");
    assert!(check_health(share(1.0, 0.9), share(0.7, 0.9), 0.2).unwrap_err().contains("SHA-256"));
    assert!(check_health(share(1.0, 0.9), share(1.0, 0.6), 0.2).unwrap_err().contains("licence"));
    assert!(check_health(None, share(0.0, 0.0), 0.2).is_ok(), "nothing to compare with");
    assert!(check_health(share(1.0, 1.0), None, 0.2).is_ok());
    // The catalog's own figures.
    let (catalog, _, _) = run(&Fake::recorded(), &Curated::default(), &Catalog::empty());
    let health = catalog.health().unwrap();
    assert_eq!(health.hashed, 1.0);
    let mut stripped = catalog.clone();
    for model in &mut stripped.models {
        if let Some(first) = model.quants.first_mut() {
            first.sha256 = None;
        }
        for split in &mut model.split_quants {
            split.parts[0].sha256 = None;
        }
        model.license = None;
    }
    let bad = stripped.health().unwrap();
    assert_eq!((bad.hashed, bad.licensed), (0.0, 0.0));
    assert!(check_health(Some(health), Some(bad), 0.2).is_err());
    assert_eq!(Catalog::empty().health(), None);
}

/// Code, pickle, unknown scan and licence, and a clean one; each has the scan finished except the unverified one.
fn risky_fake() -> Fake {
    let mut fake = synthetic(vec![
        sized("o/Code-GGUF", 7_000_000_000, 1),
        sized("o/Pick-GGUF", 7_000_000_000, 1),
        bare("o/Unk-GGUF", &[], "qwen3", Some(TEMPLATE)),
        sized("o/Clean-GGUF", 7_000_000_000, 1),
    ]);
    fake.trees.insert("o/Code-GGUF".into(), tree_of(&["m-Q4.gguf", "modeling_x.py"]));
    fake.trees.insert("o/Pick-GGUF".into(), tree_of(&["m-Q4.gguf", "pytorch_model.bin"]));
    fake.trees.insert("o/Unk-GGUF".into(), tree_of(&["m-Q4.gguf"]));
    fake.trees.insert("o/Clean-GGUF".into(), tree_of(&["m-Q4.gguf"]));
    for id in ["o/Code-GGUF", "o/Pick-GGUF", "o/Clean-GGUF"] {
        fake.security.insert(id.into(), RepoSecurity { scans_done: true, files_with_issues: vec![] });
    }
    fake
}

fn with_toml(extra: &str) -> Curated {
    Curated::parse(extra).unwrap()
}

#[test]
fn the_three_safety_rules_each_leave_out_their_own_entries_only() {
    let fake = risky_fake();
    let (all, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(names(&all), ["o/Clean-GGUF", "o/Code-GGUF", "o/Pick-GGUF", "o/Unk-GGUF"]);

    let (c, stats, _) = run(&fake, &with_toml("exclude_code = true"), &Catalog::empty());
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Pick-GGUF", "o/Unk-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::ExcludedCode), Some(&1));

    let (c, stats, _) = run(&fake, &with_toml("exclude_pickle = true"), &Catalog::empty());
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Code-GGUF", "o/Unk-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::ExcludedPickle), Some(&1));

    let (c, stats, log) = run(&fake, &with_toml("exclude_unverified = true"), &Catalog::empty());
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Code-GGUF", "o/Pick-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::ExcludedUnverified), Some(&1));
    assert!(log.iter().any(|l| l.contains("o/Unk-GGUF") && l.contains("exclude_unverified")), "{log:?}");
}

#[test]
fn the_safety_rules_also_reach_an_entry_that_is_reused_or_kept_after_an_error() {
    let fake = risky_fake();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    let rules = with_toml("exclude_code = true\nexclude_pickle = true\nexclude_unverified = true");
    let (again, stats, _) = run(&fake, &rules, &first.carried(false));
    assert_eq!(names(&again), ["o/Clean-GGUF"]);
    assert_eq!(stats.reused, 1);

    // The repository no longer answers: its old entry is kept, and still judged.
    let mut broken = risky_fake();
    broken.tree_fails.insert("o/Code-GGUF".into());
    for page in &mut broken.pages {
        for repo in page.iter_mut() {
            repo.sha = Some("fedcba9876543210fedcba9876543210fedcba98".into());
        }
    }
    let (kept, _, _) = run(&broken, &with_toml("exclude_code = true"), &first.carried(false));
    assert!(!names(&kept).contains(&"o/Code-GGUF".to_string()), "{:?}", names(&kept));
}

#[test]
fn exclude_repos_beats_a_pin_in_any_case_and_a_bad_name_is_an_error() {
    let fake = risky_fake();
    let toml = "pinned = [\"o/clean-gguf\"]\nexclude_repos = [\"O/CLEAN-GGUF\"]";
    let (c, stats, log) = run(&fake, &with_toml(toml), &Catalog::empty());
    assert_eq!(names(&c), ["o/Code-GGUF", "o/Pick-GGUF", "o/Unk-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::ExcludedRepo), Some(&1));
    assert!(log.iter().any(|l| l.contains("o/Clean-GGUF") && l.contains("exclude_repos")), "{log:?}");
    assert!(fake.called("repo:o/Clean-GGUF").is_empty(), "a pinned repository on the list is not asked for");
    assert!(Curated::parse("exclude_repos = [\"nope\"]").unwrap_err().contains("owner/name"));
    assert!(Curated::parse("exclude_repo = []").is_err(), "an unknown key is an error");
}

#[test]
fn a_low_download_count_leaves_out_a_listed_repository_but_not_a_pinned_one() {
    let mut fake = risky_fake();
    fake.set_downloads("o/Code-GGUF", 999);
    fake.set_downloads("o/Pick-GGUF", 1000);
    fake.set_downloads("o/Clean-GGUF", 10);
    fake.set_downloads("o/Unk-GGUF", 5000);
    let toml = "min_downloads_30d = 1000\npinned = [\"o/Clean-GGUF\"]";
    let (c, stats, _) = run(&fake, &with_toml(toml), &Catalog::empty());
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Pick-GGUF", "o/Unk-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::TooFewDownloads), Some(&1));
    let (all, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(all.models.len(), 4, "off by default");
}

#[test]
fn many_likes_for_few_downloads_on_a_young_repository_leave_it_out() {
    let mut fake = risky_fake();
    for page in &mut fake.pages {
        for repo in page.iter_mut() {
            repo.downloads = 500;
            repo.created_at = Some("2026-11-01T00:00:00.000Z".into());
            repo.likes = if repo.id == "o/Code-GGUF" { 40 } else { 1 };
        }
    }
    let curated = with_toml("likes_over_downloads = { min_likes = 15, max_downloads = 2000, max_age_days = 90 }");
    let mut log = Vec::new();
    let (c, stats) =
        build_with(&fake, &curated, &Catalog::empty(), &Catalog::empty(), "2026-12-08", &mut |l| log.push(l)).unwrap();
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Pick-GGUF", "o/Unk-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::InflatedLikes), Some(&1));
    // The same repository a year later is not young.
    let (late, _) =
        build_with(&fake, &curated, &Catalog::empty(), &Catalog::empty(), "2027-12-08", &mut |_| {}).unwrap();
    assert_eq!(late.models.len(), 4);
    assert!(Curated::parse("likes_over_downloads = { min_likes = 1 }").is_err(), "all three values are needed");
}

#[test]
fn a_pinned_repository_that_is_not_in_the_catalog_is_reported_with_why() {
    let fake = risky_fake();
    let toml = "exclude_code = true\npinned = [\"o/Code-GGUF\", \"o/Nowhere-GGUF\", \"o/Clean-GGUF\"]";
    let (_, stats, _) = run(&fake, &with_toml(toml), &Catalog::empty());
    let missing: Vec<&str> = stats.missing_pins.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(missing, ["o/Code-GGUF", "o/Nowhere-GGUF"]);
    assert!(stats.missing_pins[0].1.contains("exclude_code"), "{:?}", stats.missing_pins);
    assert!(stats.missing_pins[1].1.contains("404"), "{:?}", stats.missing_pins);
}

#[test]
fn a_listed_repository_with_no_readme_and_no_likes_is_left_out_unless_pinned() {
    let mut fake = risky_fake();
    for page in &mut fake.pages {
        for repo in page.iter_mut() {
            repo.likes = 0;
        }
    }
    fake.readmes.insert("o/Clean-GGUF".into(), "# Clean\n\nA small chat model.\n".into());
    fake.readmes.insert("o/Code-GGUF".into(), "# Code\n\nA coder.\n".into());
    let (c, stats, _) = run(&fake, &with_toml("exclude_bare = true\npinned = [\"o/Pick-GGUF\"]"), &Catalog::empty());
    assert_eq!(names(&c), ["o/Clean-GGUF", "o/Code-GGUF", "o/Pick-GGUF"]);
    assert_eq!(stats.rejected.get(&Reason::Bare), Some(&1), "o/Unk-GGUF: no README, no likes, not pinned");
    // One like is enough to stay.
    for page in &mut fake.pages {
        for repo in page.iter_mut() {
            repo.likes = 1;
        }
    }
    let (c, _, _) = run(&fake, &with_toml("exclude_bare = true"), &Catalog::empty());
    assert_eq!(c.models.len(), 4);
}

#[test]
fn an_unchanged_entry_with_no_description_takes_what_it_was_made_from_from_the_list_s_tags() {
    let mut fake = risky_fake();
    let (first, _, _) = run(&fake, &Curated::default(), &Catalog::empty());
    assert_eq!(find(&first, "o/Unk-GGUF").description, "");
    for page in &mut fake.pages {
        for repo in page.iter_mut().filter(|r| r.id == "o/Unk-GGUF") {
            repo.tags.push("base_model:quantized:b/Base".into());
        }
    }
    let (second, stats, _) = run(&fake, &Curated::default(), &first.carried(false));
    assert_eq!(stats.reused, 4);
    assert_eq!(find(&second, "o/Unk-GGUF").description, "Quantized build of b/Base.");
}

#[test]
fn a_pinned_repository_that_was_renamed_is_read_under_its_new_name_and_the_pin_is_reported() {
    let mut fake = risky_fake();
    let mut moved = fake.details["o/Clean-GGUF"].clone();
    moved.id = "new/Clean-GGUF".into();
    fake.details.insert("old/Clean-GGUF".into(), moved);
    fake.trees.insert("new/Clean-GGUF".into(), tree_of(&["m-Q4.gguf"]));
    let (c, stats, _) = run(&fake, &with_toml("pinned = [\"old/Clean-GGUF\"]"), &Catalog::empty());
    assert!(names(&c).contains(&"new/Clean-GGUF".to_string()));
    assert_eq!(stats.missing_pins.len(), 1);
    assert!(stats.missing_pins[0].1.contains("renamed to new/Clean-GGUF"), "{:?}", stats.missing_pins);
}

#[test]
fn external_gguf_links_are_not_downloads() {
    let curated = Curated::parse(include_str!("../curated.toml")).unwrap();
    let catalog = Catalog::from_text(include_str!("../catalog.json"));
    assert_eq!(catalog.external, curated.external);
    for card in &catalog.external {
        assert!(curated.exclusions().names(&card.model_name));
        assert!(!catalog.models.iter().any(|m| m.model_name.eq_ignore_ascii_case(&card.model_name)));
    }
    assert_eq!(Catalog::from_text(&render(&catalog)).external, curated.external);
}
