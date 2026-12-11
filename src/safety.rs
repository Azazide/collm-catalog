// SPDX-License-Identifier: AGPL-3.0-only
//! What an entry says about the safety of its repository, and the sizes read from it.
//!
//! `safety` is one object, whole or absent: what the repository holds that can run code (`code`: a `.py` file,
//! `auto_map` or `trust_remote_code` in a configuration, the `custom_code` tag), what could be a pickle (`pickle`: a file
//! of a format that unpickles; the catalog never offers one, but a repository that holds one is told apart), what
//! Hugging Face's own security scan says (`scan`: `safe` only for a finished scan with nothing found, else `unknown`),
//! and the licence by class (`license`). A repository the scan flags as unsafe is never listed at all ([`Flagged`]).
//!
//! Evidence comes from what a full read already has (the tree, the tags, the configurations of an MLX folder) plus one
//! request for the scan, so an entry carried over keeps what it had. The app decides nothing from the licence class
//! beyond showing it.
//!
//! `active_params` of a mixture of experts is read from the name's `A<n>B` (`Qwen3-30B-A3B`), the one statement of it a
//! maker makes that is not a guess; a configuration's expert counts do not give it (the attention and the embeddings
//! are not experts), so a name without it leaves the field out.

use crate::hf::{RepoSecurity, TreeEntry};
use serde::{Deserialize, Serialize};

/// What Hugging Face's scan says of the repository as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scan {
    Safe,
    Unknown,
}

/// A licence by what a person may do with the model, not by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LicenseClass {
    Open,
    Restricted,
    Noncommercial,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Safety {
    pub code: bool,
    pub pickle: bool,
    pub scan: Scan,
    pub license: LicenseClass,
}

/// The scan flagged files of the repository: it is left out of the catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flagged(pub String);

/// What a full read of a repository has to judge by.
pub struct Evidence<'a> {
    pub tree: &'a [TreeEntry],
    pub tags: &'a [String],
    /// The parsed configurations the repository holds (`config.json` and the like); empty for a GGUF repository.
    pub configs: &'a [serde_json::Value],
    /// The licence as the card or the tags write it.
    pub license: Option<&'a str>,
    pub scan: Option<&'a RepoSecurity>,
}

/// File extensions of formats that unpickle.
const PICKLE: &[&str] = &["bin", "pt", "pth", "pkl", "pickle", "ckpt", "joblib", "npy", "npz"];

/// What the scan calls a file that is dangerous or very likely so. `caution` (an import a model may rightly make) and
/// `error` (the scan could not read the file) do not leave a repository out; they leave its scan `unknown`.
const FLAGGED_LEVELS: &[&str] = &["unsafe", "suspicious", "malicious"];

fn extension(path: &str) -> Option<String> {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.rsplit_once('.').map(|(_, ext)| ext.to_ascii_lowercase())
}

/// Whether a configuration asks for code of the repository to run: `auto_map`, or `trust_remote_code` true, at the top
/// or in a nested `text_config`.
pub fn config_wants_code(config: &serde_json::Value) -> bool {
    let read = |v: &serde_json::Value| {
        v.get("auto_map").is_some_and(|m| !m.is_null() && m.as_object().is_none_or(|o| !o.is_empty()))
            || v.get("trust_remote_code").and_then(|t| t.as_bool()) == Some(true)
    };
    read(config) || config.get("text_config").is_some_and(read)
}

/// The licence the tags state (`license:apache-2.0`), for a repository whose card says none.
pub fn license_from_tags(tags: &[String]) -> Option<&str> {
    tags.iter().find_map(|t| t.strip_prefix("license:")).filter(|l| !l.is_empty())
}

/// The class of a licence by its identifier.
pub fn license_class(id: Option<&str>) -> LicenseClass {
    let Some(id) = id else { return LicenseClass::Unknown };
    let id = id.trim().to_ascii_lowercase();
    if id.is_empty() || id == "unknown" || id == "none" {
        return LicenseClass::Unknown;
    }
    let words: Vec<&str> = id.split(['-', '_', '.', ' ']).collect();
    // Not for commerce: Creative Commons `nc` (any of them), research-only licences, and the ones that say so.
    if words.iter().any(|w| matches!(*w, "nc" | "research" | "noncommercial" | "mrl" | "amlr"))
        || id.contains("non-commercial")
        || id.contains("noncommercial")
    {
        return LicenseClass::Noncommercial;
    }
    // Open licences by the start of their identifier; the short ones must be the whole first word (`mit`, not `mitsubishi`).
    const OPEN: &[&str] = &[
        "apache",
        "bsd",
        "cc0",
        "unlicense",
        "artistic",
        "zlib",
        "wtfpl",
        "bsl",
        "afl",
        "ofl",
        "pddl",
        "odc",
        "cdla",
        "gpl",
        "lgpl",
        "agpl",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-2.0",
        "cc-by-sa",
    ];
    const OPEN_WORDS: &[&str] = &["mit", "isc", "mpl", "ecl", "osl"];
    let open = id.contains("openrail")
        || OPEN.iter().any(|name| id.starts_with(name))
        || words.first().is_some_and(|w| OPEN_WORDS.contains(w));
    if open { LicenseClass::Open } else { LicenseClass::Restricted }
}

/// What the scan says: `Err` for flagged files, `Safe` for a finished scan that found nothing, else `Unknown`.
pub fn scan_verdict(status: Option<&RepoSecurity>) -> Result<Scan, Flagged> {
    let Some(status) = status else { return Ok(Scan::Unknown) };
    if let Some(issue) =
        status.files_with_issues.iter().find(|i| FLAGGED_LEVELS.contains(&i.level.to_ascii_lowercase().as_str()))
    {
        return Err(Flagged(format!("{} is flagged {}", issue.path, issue.level)));
    }
    Ok(if status.scans_done && status.files_with_issues.is_empty() { Scan::Safe } else { Scan::Unknown })
}

/// The safety block of a repository, or why it is left out.
pub fn assess(evidence: &Evidence) -> Result<Safety, Flagged> {
    let scan = scan_verdict(evidence.scan)?;
    let files = || evidence.tree.iter().filter(|e| e.kind == "file");
    let code = files().any(|e| extension(&e.path).as_deref() == Some("py"))
        || evidence.tags.iter().any(|t| t == "custom_code")
        || evidence.configs.iter().any(config_wants_code);
    let pickle = files().any(|e| extension(&e.path).is_some_and(|ext| PICKLE.contains(&ext.as_str())));
    Ok(Safety { code, pickle, scan, license: license_class(evidence.license) })
}

/// A size that is a real number of parameters.
pub fn params(total: Option<u64>) -> Option<u64> {
    total.filter(|n| *n > 0)
}

/// A parameter count that can be the model's beside the largest weights file offered (`largest`, bytes): no format stores
/// a parameter in more than four bytes, so a count that would need more is the size of some other file Hugging Face
/// read (a patch, a draft), not the model's.
pub fn params_for(total: Option<u64>, largest: u64) -> Option<u64> {
    params(total).filter(|n| largest <= n.saturating_mul(MAX_BYTES_PER_PARAM))
}

/// F32, the widest weights a GGUF holds, with a margin for the metadata and the vocabulary.
const MAX_BYTES_PER_PARAM: u64 = 5;

/// The active parameters a mixture of experts' name states (`A3B` is three billion), when they are fewer than the total (or
/// the total is not known: a quantized MLX folder's count is of packed values, not parameters).
pub fn active_params(name: &str, total: Option<u64>) -> Option<u64> {
    let total = params(total).unwrap_or(u64::MAX);
    let name = name.rsplit('/').next().unwrap_or(name);
    let bytes = name.as_bytes();
    for at in 0..bytes.len() {
        if !matches!(bytes[at], b'a' | b'A') || (at > 0 && bytes[at - 1].is_ascii_alphanumeric()) {
            continue;
        }
        let mut end = at + 1;
        while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.' && end > at + 1) {
            end += 1;
        }
        let number = &name[at + 1..end];
        if number.is_empty() || number.ends_with('.') || !matches!(bytes.get(end), Some(b'b' | b'B')) {
            continue;
        }
        if bytes.get(end + 1).is_some_and(|b| b.is_ascii_alphanumeric()) {
            continue;
        }
        let Ok(billions) = number.parse::<f64>() else { continue };
        let active = (billions * 1e9).round();
        if active >= 1.0 && active < total as f64 {
            return Some(active as u64);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::FileIssue;

    fn file(path: &str) -> TreeEntry {
        TreeEntry { kind: "file".into(), path: path.into(), size: Some(1), lfs: None }
    }

    fn evidence<'a>(tree: &'a [TreeEntry], scan: Option<&'a RepoSecurity>) -> Evidence<'a> {
        Evidence { tree, tags: &[], configs: &[], license: Some("apache-2.0"), scan }
    }

    #[test]
    fn licences_are_told_by_what_they_allow() {
        for id in [
            "apache-2.0",
            "mit",
            "bsd-3-clause",
            "cc-by-4.0",
            "cc0-1.0",
            "openrail++",
            "creativeml-openrail-m",
            "unlicense",
            "mpl-2.0",
            "isc",
            "artistic-2.0",
            "gpl-3.0",
        ] {
            assert_eq!(license_class(Some(id)), LicenseClass::Open, "{id}");
        }
        for id in [
            "cc-by-nc-4.0",
            "cc-by-nc-sa-4.0",
            "cc-by-nc-nd-4.0",
            "qwen-research",
            "mrl",
            "apple-amlr",
            "other-non-commercial",
        ] {
            assert_eq!(license_class(Some(id)), LicenseClass::Noncommercial, "{id}");
        }
        for id in ["gemma", "llama3.1", "llama4", "other", "deepseek", "tongyi-qianwen", "nvidia-open-model-license"] {
            assert_eq!(license_class(Some(id)), LicenseClass::Restricted, "{id}");
        }
        assert_eq!(license_class(None), LicenseClass::Unknown);
        assert_eq!(license_class(Some("")), LicenseClass::Unknown);
        assert_eq!(license_class(Some("unknown")), LicenseClass::Unknown);
        assert_eq!(license_class(Some("MIT")), LicenseClass::Open, "case does not matter");
        assert_eq!(
            license_class(Some("mitsubishi-custom")),
            LicenseClass::Restricted,
            "a name that only starts like an open one"
        );
        assert_eq!(license_from_tags(&["gguf".into(), "license:mit".into()]), Some("mit"));
        assert_eq!(license_from_tags(&["gguf".into()]), None);
    }

    #[test]
    fn code_and_pickles_are_found_in_the_tree_the_tags_and_the_configurations() {
        let plain = [file("model.safetensors"), file("config.json"), file("sub/README.md")];
        assert_eq!(
            assess(&evidence(&plain, None)).unwrap(),
            Safety { code: false, pickle: false, scan: Scan::Unknown, license: LicenseClass::Open }
        );
        let py = [file("modeling_x.py")];
        assert!(assess(&evidence(&py, None)).unwrap().code);
        let nested = [file("code/Util.PY")];
        assert!(assess(&evidence(&nested, None)).unwrap().code, "any folder, any case");
        for name in
            ["pytorch_model.bin", "a/b.PT", "x.pth", "x.pkl", "x.pickle", "x.ckpt", "x.joblib", "x.npy", "x.npz"]
        {
            assert!(assess(&evidence(&[file(name)], None)).unwrap().pickle, "{name}");
        }
        assert!(!assess(&evidence(&[file("model.gguf"), file("tokenizer.model")], None)).unwrap().pickle);
        let folder = [TreeEntry { kind: "directory".into(), path: "x.py".into(), size: None, lfs: None }];
        assert!(!assess(&evidence(&folder, None)).unwrap().code, "a folder named like a file is no file");

        let tags = ["custom_code".to_string()];
        let by_tag = Evidence { tags: &tags, ..evidence(&[], None) };
        assert!(assess(&by_tag).unwrap().code);
        let configs = [serde_json::json!({"model_type":"x","auto_map":{"AutoConfig":"c.C"}})];
        assert!(assess(&Evidence { configs: &configs, ..evidence(&[], None) }).unwrap().code);
        for (config, wants) in [
            (serde_json::json!({"auto_map":{}}), false),
            (serde_json::json!({"auto_map":null}), false),
            (serde_json::json!({"trust_remote_code":true}), true),
            (serde_json::json!({"trust_remote_code":false}), false),
            (serde_json::json!({"text_config":{"auto_map":{"A":"b"}}}), true),
            (serde_json::json!({"model_type":"qwen3"}), false),
        ] {
            assert_eq!(config_wants_code(&config), wants, "{config}");
        }
    }

    #[test]
    fn the_scan_is_safe_only_when_it_finished_and_found_nothing_and_flagged_files_leave_the_repository_out() {
        let issue = |level: &str| FileIssue { path: "m.bin".into(), level: level.into() };
        let done = |issues: Vec<FileIssue>| RepoSecurity { scans_done: true, files_with_issues: issues };
        assert_eq!(scan_verdict(None), Ok(Scan::Unknown));
        assert_eq!(scan_verdict(Some(&done(vec![]))), Ok(Scan::Safe));
        assert_eq!(
            scan_verdict(Some(&RepoSecurity { scans_done: false, files_with_issues: vec![] })),
            Ok(Scan::Unknown)
        );
        assert_eq!(
            scan_verdict(Some(&done(vec![issue("error")]))),
            Ok(Scan::Unknown),
            "the scan could not read a file"
        );
        assert_eq!(scan_verdict(Some(&done(vec![issue("caution")]))), Ok(Scan::Unknown));
        for level in ["unsafe", "Unsafe", "suspicious", "malicious"] {
            assert!(scan_verdict(Some(&done(vec![issue(level)]))).is_err(), "{level}");
        }
        // Flagged even while the scan has not finished.
        assert!(
            scan_verdict(Some(&RepoSecurity { scans_done: false, files_with_issues: vec![issue("unsafe")] })).is_err()
        );
        let flagged = done(vec![issue("unsafe")]);
        assert!(assess(&evidence(&[], Some(&flagged))).is_err());
    }

    #[test]
    fn active_parameters_are_the_names_own_statement_and_nothing_is_guessed() {
        let total = Some(30_532_122_624);
        assert_eq!(active_params("mlx-community/Qwen3-30B-A3B-4bit", total), Some(3_000_000_000));
        assert_eq!(active_params("o/gemma-4-26B-A4B-it-GGUF", total), Some(4_000_000_000));
        assert_eq!(active_params("o/Model-A0.6B", total), Some(600_000_000));
        assert_eq!(active_params("o/Model_a22b_x", total), Some(22_000_000_000));
        assert_eq!(active_params("o/Qwen3-8B", total), None, "no active size in the name");
        assert_eq!(active_params("o/Llama-A3Bit", total), None, "a word, not a size");
        assert_eq!(active_params("o/DataA3B", total), None, "inside a word");
        assert_eq!(active_params("o/M-A40B", total), None, "more than the model holds");
        // With no total (a quantized MLX folder's count is not one) the name's own statement stands.
        assert_eq!(active_params("o/M-A3B", None), Some(3_000_000_000), "the name says it");
        assert_eq!(active_params("o/M-A3B", Some(0)), Some(3_000_000_000), "a zero total is no total");
        assert_eq!(params(Some(0)), None);
        assert_eq!(params(Some(7)), Some(7));
        // huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF: the 1.7 billion of a patch beside a 233 GB model.
        assert_eq!(params_for(Some(1_677_721_600), 233_000_000_000), None);
        assert_eq!(params_for(Some(8_000_000_000), 16_100_000_000), Some(8_000_000_000), "bf16 of an 8B");
        assert_eq!(params_for(Some(8_000_000_000), 0), Some(8_000_000_000), "nothing to judge by");
    }
}
