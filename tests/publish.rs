// SPDX-License-Identifier: AGPL-3.0-only
//! Exercise the real publisher with a local main and a shallow runner checkout. No network or credentials.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

fn command(dir: &Path, program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.current_dir(dir)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_ALLOW_PROTOCOL", "file")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GITHUB_TOKEN");
    cmd
}

fn checked(result: Output) -> String {
    assert!(result.status.success(), "{result:?}");
    String::from_utf8(result.stdout).unwrap().trim().to_owned()
}

fn git(dir: &Path, args: &[&str]) -> String {
    checked(command(dir, "git").args(args).output().unwrap())
}

struct Repo {
    root: PathBuf,
    main: PathBuf,
    runner: PathBuf,
}

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Repo {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "publish-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let repo = Self { main: root.join("main"), runner: root.join("runner"), root };
        git(&repo.root, &["init", "-b", "main", "main"]);
        git(&repo.main, &["config", "receive.denyCurrentBranch", "updateInstead"]);
        git(&repo.main, &["config", "user.name", "Author"]);
        git(&repo.main, &["config", "user.email", "author@example.org"]);
        fs::write(repo.main.join("mlx.json"), "original").unwrap();
        repo.change("catalog.json", "old");
        let url = format!("file://{}", repo.main.display());
        git(&repo.root, &["clone", "--depth=1", &url, "runner"]);
        git(&repo.runner, &["config", &format!("url.{url}.insteadOf"), "https://github.com/test/catalog.git"]);
        repo
    }

    fn change(&self, file: &str, content: &str) {
        fs::write(self.main.join(file), content).unwrap();
        git(&self.main, &["add", "."]);
        git(&self.main, &["commit", "-m", "Concurrent update"]);
    }

    fn publish(&self, files: &[&str]) -> Output {
        command(&self.runner, env!("CARGO_BIN_EXE_publish-catalog"))
            .env("GITHUB_TOKEN", "fake")
            .env("GITHUB_REPOSITORY", "test/catalog")
            .arg("Publish test")
            .args(files)
            .output()
            .unwrap()
    }
}

#[test]
fn two_publications_keep_concurrent_work_and_leave_the_runner_untouched() {
    let r = Repo::new();
    let head = git(&r.runner, &["rev-parse", "HEAD"]);
    r.change("README.md", "new docs");
    fs::write(r.runner.join("unrelated"), "private").unwrap();
    git(&r.runner, &["add", "unrelated"]);
    fs::write(r.runner.join("catalog.json"), "gguf").unwrap();
    fs::write(r.runner.join("mlx.json"), "mlx").unwrap();
    checked(r.publish(&["catalog.json"]));
    assert_eq!(git(&r.main, &["show", "HEAD:mlx.json"]), "original");
    checked(r.publish(&["mlx.json"]));
    assert_eq!(git(&r.main, &["show", "HEAD:catalog.json"]), "gguf");
    assert_eq!(git(&r.main, &["show", "HEAD:mlx.json"]), "mlx");
    assert_eq!(git(&r.main, &["show", "HEAD:README.md"]), "new docs");
    assert_eq!(git(&r.main, &["ls-files", "unrelated"]), "");
    assert_eq!(git(&r.runner, &["rev-parse", "HEAD"]), head);
    assert_eq!(git(&r.runner, &["diff", "--cached", "--name-only"]), "unrelated");
    assert!(checked(r.publish(&["mlx.json"])).contains("already on main"));
}

#[test]
fn generator_changes_block_stale_output() {
    let r = Repo::new();
    r.change("mlx.toml", "new choices");
    fs::write(r.runner.join("catalog.json"), "stale").unwrap();
    assert!(checked(r.publish(&["catalog.json"])).contains("::warning::"));
    assert_eq!(git(&r.main, &["show", "HEAD:catalog.json"]), "old");
}

#[test]
fn no_changes_no_commit_and_only_catalogs_are_allowed() {
    let r = Repo::new();
    assert!(checked(r.publish(&["catalog.json", "mlx.json"])).contains("not changed"));
    assert!(!r.publish(&["README.md"]).status.success());
    fs::remove_file(r.runner.join("mlx.json")).unwrap();
    assert!(!r.publish(&["mlx.json"]).status.success());
}

#[test]
fn refused_push_fails_after_three_attempts() {
    let r = Repo::new();
    git(&r.main, &["config", "receive.denyCurrentBranch", "refuse"]);
    fs::write(r.runner.join("catalog.json"), "new").unwrap();
    let result = r.publish(&["catalog.json"]);
    assert!(!result.status.success());
    assert_eq!(String::from_utf8_lossy(&result.stderr).matches("Push attempt").count(), 3);
    assert_eq!(git(&r.main, &["show", "HEAD:catalog.json"]), "old");
}
