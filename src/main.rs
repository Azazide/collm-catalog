// SPDX-License-Identifier: AGPL-3.0-only
//! `collm-catalog [--engine gguf|mlx] [--out FILE] [--curated FILE] [--force] [--refresh]`
//!
//! `--engine gguf` (the default) builds `catalog.json` from `curated.toml`; `--engine mlx` builds `mlx.json`, the
//! catalog of Collm's MLX build, from `mlx.toml`. Each build of the app reads only its own file.
//!
//! Exit 0: the file is written. Exit 1: the run failed and the file is untouched (a missing choices file, a damaged last
//! catalog and a failed list are failures). Exit 2: the run produced a catalog much smaller than the last one, or with
//! far fewer entries whole in their hashes or licences, and the file is untouched (`--force` writes it).
//!
//! The last file is read as it is; only `--refresh`, which reads everything again anyway, goes on from one that is damaged.

use collm_catalog::assemble::build_with;
use collm_catalog::hf::HttpHf;
use collm_catalog::kept;
use collm_catalog::mlx::{self, MlxCatalog, MlxCurated};
use collm_catalog::model::{Catalog, RULES, check_churn, check_floor, check_health, check_shrink, render};
use collm_catalog::select::Curated;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const KEEP_RATIO: f64 = 0.7;
/// A share of entries with every hash, or with a licence, that falls by more than this (20 points) is a failed run.
const HEALTH_DROP: f64 = 0.2;
/// The shrink and health guards compare with a last catalog of at least this many entries.
const GUARD_FROM: usize = 20;

/// A run that gives fewer models than this has failed, whatever the last catalog held (a good run gives
/// about 390).
const MIN_MODELS: usize = 200;
/// The same for the MLX catalog, whose list is shorter (a good run gives about 600).
const MIN_MLX_MODELS: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Engine {
    Gguf,
    Mlx,
}

#[derive(Debug)]
struct Args {
    engine: Engine,
    out: PathBuf,
    curated: Option<PathBuf>,
    force: bool,
    refresh: bool,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut parsed = Args { engine: Engine::Gguf, out: PathBuf::new(), curated: None, force: false, refresh: false };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--engine" => {
                parsed.engine = match it.next().map(String::as_str) {
                    Some("gguf") => Engine::Gguf,
                    Some("mlx") => Engine::Mlx,
                    _ => return Err("--engine is gguf or mlx".to_string()),
                }
            }
            "--out" => parsed.out = PathBuf::from(it.next().ok_or("--out needs a path")?),
            "--curated" => parsed.curated = Some(PathBuf::from(it.next().ok_or("--curated needs a path")?)),
            "--force" => parsed.force = true,
            "--refresh" => parsed.refresh = true,
            "--help" | "-h" => return Err(String::new()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if parsed.out.as_os_str().is_empty() {
        parsed.out = PathBuf::from(match parsed.engine {
            Engine::Gguf => "catalog.json",
            Engine::Mlx => "mlx.json",
        });
    }
    Ok(parsed)
}

fn read_curated(path: Option<&Path>) -> Result<Curated, String> {
    match path {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Curated::parse(&text)
        }
        // A missing choices file is a mistake (a checkout that lost it), never a run with no pins and no exclusions.
        None => match std::fs::read_to_string("curated.toml") {
            Ok(text) => Curated::parse(&text),
            Err(e) => Err(format!("curated.toml: {e}")),
        },
    }
}

/// The last catalog: empty when there is no file yet, an error when the file is damaged (the run would measure itself
/// against nothing and its guards would not hold), unless `refresh`: everything is read again then, and the file is the
/// run's to replace.
fn read_previous<T>(
    path: &Path,
    refresh: bool,
    parse: impl Fn(&str) -> Result<T, String>,
    empty: impl Fn() -> T,
) -> Result<T, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => match parse(&text) {
            Ok(catalog) => Ok(catalog),
            Err(why) if refresh => {
                eprintln!("warning: {} is damaged ({why}); everything is read again", path.display());
                Ok(empty())
            }
            Err(why) => Err(format!("{} is damaged ({why}); repair it or run with --refresh", path.display())),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("{} does not exist yet", path.display());
            Ok(empty())
        }
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn write_atomically(path: &Path, text: &str) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&args) {
        Ok(args) => args,
        Err(message) => {
            if !message.is_empty() {
                eprintln!("error: {message}");
            }
            eprintln!("usage: collm-catalog [--engine gguf|mlx] [--out FILE] [--curated FILE] [--force] [--refresh]");
            eprintln!("HF_TOKEN in the environment raises Hugging Face's rate limit; it is optional.");
            return if message.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) };
        }
    };
    if args.engine == Engine::Mlx {
        return run_mlx(&args);
    }
    let curated = match read_curated(args.curated.as_deref()) {
        Ok(curated) => curated,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(1);
        }
    };
    let previous = match read_previous(&args.out, args.refresh, Catalog::try_from_text, Catalog::empty) {
        Ok(previous) => previous,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(1);
        }
    };
    eprintln!("last catalog: {} models", previous.models.len());

    let hf = HttpHf::new(std::env::var("HF_TOKEN").ok());
    // `--refresh` reads every repository again, and a catalog made under other rules the entries the newer
    // rules touched (an entry carried over is not redone); the guards below still measure against the file, and an
    // entry whose repository fails to read is kept from it for a week (`kept.rs`).
    let (carried, warnings) = previous.carried_checked(args.refresh);
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
    if !args.refresh && previous.rules != RULES {
        eprintln!(
            "the last catalog was made under rules {}, these are {RULES}: {} of {} entries carried over",
            previous.rules,
            carried.models.len(),
            previous.models.len()
        );
    }
    let (mut catalog, stats) =
        match build_with(&hf, &curated, &carried, &previous, &kept::today(), &mut |line| eprintln!("{line}")) {
            Ok(done) => done,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };

    eprintln!(
        "listed {} (unreadable {}), looked into {}: read {}, reused {}, kept after an error {}, expired {}, failed {}",
        stats.listed,
        stats.unreadable,
        stats.examined,
        stats.fetched,
        stats.reused,
        stats.kept_after_error,
        stats.expired,
        stats.failed
    );
    for (reason, count) in &stats.rejected {
        eprintln!("  left out {count}: {}", reason.text());
    }
    warn_missing_pins(&stats.missing_pins);

    // Measured before the malformed are left out: a missing hash is what drops an entry, and the drop is the signal.
    let health = catalog.health();
    for (name, problems) in catalog.drop_malformed() {
        eprintln!("left out {name}: {}", problems.join("; "));
    }
    if !args.force
        && let Err(why) = check_floor(catalog.models.len(), MIN_MODELS)
    {
        eprintln!("refused: {why}");
        return ExitCode::from(2);
    }
    if !args.force
        && let Err(why) = check_shrink(previous.models.len(), catalog.models.len(), KEEP_RATIO)
    {
        eprintln!("refused: {why}");
        return ExitCode::from(2);
    }
    if !args.force
        && let Err(why) = check_churn(
            previous.models.iter().map(|m| m.model_name.as_str()),
            catalog.models.iter().map(|m| m.model_name.as_str()),
            KEEP_RATIO,
        )
    {
        eprintln!("refused: {why}");
        return ExitCode::from(2);
    }
    if !args.force
        && previous.models.len() >= GUARD_FROM
        && let Err(why) = check_health(previous.health(), health, HEALTH_DROP)
    {
        eprintln!("refused: {why}");
        return ExitCode::from(2);
    }
    if let Err(e) = write_atomically(&args.out, &render(&catalog)) {
        eprintln!("error: {}: {e}", args.out.display());
        return ExitCode::from(1);
    }
    eprintln!("wrote {} models to {}", catalog.models.len(), args.out.display());
    ExitCode::SUCCESS
}

/// A pinned repository that did not make it into the catalog is a mistake in the toml or a repository that went away;
/// on GitHub Actions it shows on the run's page.
fn warn_missing_pins(missing: &[(String, String)]) {
    let prefix = if std::env::var_os("GITHUB_ACTIONS").is_some() { "::warning::" } else { "warning: " };
    for (id, why) in missing {
        eprintln!("{prefix}pinned {id} is not in the catalog: {why}");
    }
}

/// The MLX catalog's run: as the GGUF one, from `mlx.toml` into `mlx.json`.
fn run_mlx(args: &Args) -> ExitCode {
    let path = args.curated.clone().unwrap_or_else(|| PathBuf::from("mlx.toml"));
    let curated = match std::fs::read_to_string(&path)
        .map_err(|e| format!("{}: {e}", path.display()))
        .and_then(|text| MlxCurated::parse(&text))
    {
        Ok(curated) => curated,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(1);
        }
    };
    let previous = match read_previous(&args.out, args.refresh, MlxCatalog::try_from_text, MlxCatalog::empty) {
        Ok(previous) => previous,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(1);
        }
    };
    eprintln!("last MLX catalog: {} models", previous.models.len());
    let hf = HttpHf::new(std::env::var("HF_TOKEN").ok());
    // The architectures the choices file lists count as known to a change of rules that names them (`model::reread_checked`).
    let known: Vec<String> = curated.model_types.iter().chain(&curated.vision_model_types).cloned().collect();
    let (carried, warnings) = previous.carried_checked(args.refresh, &known);
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
    if !args.refresh && previous.rules != mlx::RULES {
        eprintln!(
            "the last MLX catalog was made under rules {}, these are {}: {} of {} entries carried over",
            previous.rules,
            mlx::RULES,
            carried.models.len(),
            previous.models.len()
        );
    }
    let (mut catalog, stats) =
        match mlx::build_with(&hf, &curated, &carried, &previous, args.refresh, &kept::today(), &mut |line| {
            eprintln!("{line}")
        }) {
            Ok(done) => done,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
    eprintln!(
        "listed {} (unreadable {}), looked into {}: read {}, reused {}, kept after an error {}, expired {}, failed {}; \
         other quantizations carried over for {} families",
        stats.listed,
        stats.unreadable,
        stats.examined,
        stats.fetched,
        stats.reused,
        stats.kept_after_error,
        stats.expired,
        stats.failed,
        stats.families_carried
    );
    for (reason, count) in &stats.rejected {
        eprintln!("  left out {count}: {}", reason.text());
    }
    warn_missing_pins(&stats.missing_pins);
    catalog.forget_packed_params();
    for repo in catalog.apply_marks(&curated.marks) {
        eprintln!("marked but not in the catalog: {repo}");
    }
    let health = catalog.health();
    for (name, problems) in catalog.drop_malformed() {
        eprintln!("left out {name}: {}", problems.join("; "));
    }
    if !args.force
        && let Err(why) = check_floor(catalog.models.len(), MIN_MLX_MODELS)
            .and_then(|()| check_shrink(previous.models.len(), catalog.models.len(), KEEP_RATIO))
            .and_then(|()| {
                check_churn(
                    previous.models.iter().map(|m| m.model_name.as_str()),
                    catalog.models.iter().map(|m| m.model_name.as_str()),
                    KEEP_RATIO,
                )
            })
            .and_then(|()| {
                if previous.models.len() >= GUARD_FROM {
                    check_health(previous.health(), health, HEALTH_DROP)
                } else {
                    Ok(())
                }
            })
    {
        eprintln!("refused: {why}");
        return ExitCode::from(2);
    }
    if let Err(e) = write_atomically(&args.out, &mlx::render(&catalog)) {
        eprintln!("error: {}: {e}", args.out.display());
        return ExitCode::from(1);
    }
    eprintln!("wrote {} models to {}", catalog.models.len(), args.out.display());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|a| a.to_string()).collect()
    }

    #[test]
    fn the_defaults_and_each_flag() {
        let d = parse_args(&args(&[])).unwrap();
        assert_eq!(d.out, PathBuf::from("catalog.json"));
        assert_eq!(d.engine, Engine::Gguf);
        let m = parse_args(&args(&["--engine", "mlx"])).unwrap();
        assert_eq!((m.engine, m.out), (Engine::Mlx, PathBuf::from("mlx.json")));
        assert!(parse_args(&args(&["--engine", "onnx"])).is_err());
        assert!(d.curated.is_none() && !d.force && !d.refresh);
        let all = parse_args(&args(&["--out", "x.json", "--curated", "c.toml", "--force", "--refresh"])).unwrap();
        assert_eq!(all.out, PathBuf::from("x.json"));
        assert_eq!(all.curated, Some(PathBuf::from("c.toml")));
        assert!(all.force && all.refresh);
    }

    #[test]
    fn a_missing_value_an_unknown_flag_and_help_are_errors_that_say_so() {
        assert!(parse_args(&args(&["--out"])).unwrap_err().contains("--out"));
        assert!(parse_args(&args(&["--bogus"])).unwrap_err().contains("--bogus"));
        assert_eq!(parse_args(&args(&["--help"])).unwrap_err(), "", "help is not a failure");
    }
}
