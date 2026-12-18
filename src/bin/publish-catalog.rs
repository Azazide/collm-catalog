// SPDX-License-Identifier: AGPL-3.0-only
//! Publish generated files on top of main without changing the checkout used by the next build.

use base64::prelude::{BASE64_STANDARD, Engine as _};
use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

const RULES: &[&str] = &["src", "tests", "scripts", ".github", "Cargo.toml", "Cargo.lock", "curated.toml", "mlx.toml"];

struct Index(PathBuf);

impl Drop for Index {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn git() -> Command {
    let mut cmd = Command::new("git");
    cmd.env_remove("GITHUB_TOKEN").env("GIT_TERMINAL_PROMPT", "0");
    cmd
}

fn run(cmd: &mut Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("cannot start git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn publish(message: &str, files: &[String]) -> Result<(), String> {
    if message.trim().is_empty()
        || files.is_empty()
        || files.iter().any(|f| !matches!(f.as_str(), "catalog.json" | "mlx.json"))
    {
        return Err("usage: publish-catalog MESSAGE catalog.json|mlx.json [...]".into());
    }
    let names = files.join(" ");
    if run(git().args(["status", "--porcelain", "--"]).args(files))?.is_empty() {
        println!("{names}: not changed.");
        return Ok(());
    }
    if files.iter().any(|file| !std::fs::symlink_metadata(file).is_ok_and(|meta| meta.is_file())) {
        return Err(format!("missing or invalid catalog: {names}"));
    }

    let repo = env::var("GITHUB_REPOSITORY").map_err(|_| "missing GITHUB_REPOSITORY")?;
    let token = env::var("GITHUB_TOKEN").map_err(|_| "missing GITHUB_TOKEN")?;
    if token.is_empty() || repo.is_empty() {
        return Err("empty GitHub credentials or repository".into());
    }
    let remote = format!("https://github.com/{repo}.git");
    let header = format!("Authorization: Basic {}", BASE64_STANDARD.encode(format!("x-access-token:{token}")));
    let network = || {
        let mut cmd = git();
        cmd.arg("--config-env=http.https://github.com/.extraheader=COLLM_AUTH").env("COLLM_AUTH", &header);
        cmd
    };
    let base = run(git().args(["rev-parse", "HEAD"]))?;
    let dir = run(git().args(["rev-parse", "--absolute-git-dir"]))?;
    let index = Index(PathBuf::from(dir).join(format!("publish-index-{}", std::process::id())));
    let staged = || {
        let mut cmd = git();
        cmd.env("GIT_INDEX_FILE", &index.0);
        cmd
    };

    for attempt in 1..=3 {
        run(network().args(["fetch", "--quiet", "--no-tags", "--depth=1", &remote, "main"]))?;
        let tip = run(git().args(["rev-parse", "FETCH_HEAD"]))?;
        if tip != base {
            let changes = run(git().args(["diff", "--name-only", &base, &tip, "--"]).args(RULES))?;
            if !changes.is_empty() {
                println!("::warning::Generator changed on main. Skipping {names} until the next run.");
                for path in changes.lines() {
                    println!("  changed: {path}");
                }
                return Ok(());
            }
        }

        // Start from the remote tree on every retry. Only the requested paths come from this run.
        run(staged().args(["read-tree", &tip]))?;
        run(staged().args(["add", "--"]).args(files))?;
        let tree = run(staged().arg("write-tree"))?;
        if tree == run(git().args(["rev-parse", "FETCH_HEAD^{tree}"]))? {
            println!("{names}: already on main.");
            return Ok(());
        }
        let commit = run(git().args([
            "-c",
            "user.name=collm-catalog",
            "-c",
            "user.email=catalog@users.noreply.github.com",
            "commit-tree",
            &tree,
            "-p",
            &tip,
            "-m",
            message,
        ]))?;
        let status = network()
            .args(["push", "--quiet", &remote, &format!("{commit}:refs/heads/main")])
            .status()
            .map_err(|e| format!("cannot start git push: {e}"))?;
        if status.success() {
            println!("Pushed {names}.");
            return Ok(());
        }
        eprintln!("Push attempt {attempt} of 3 failed.");
    }
    Err(format!("{names} could not be pushed after 3 attempts."))
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match publish(&args.next().unwrap_or_default(), &args.collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("::error::{error}");
            ExitCode::FAILURE
        }
    }
}
