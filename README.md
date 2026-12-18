# collm-catalog

Local LLMs worth downloading, built nightly from [Hugging Face](https://huggingface.co) for the owner's desktop app.

> **Internal use.** No support and no stability promise: `format` and `rules` can change at any time. The code is AGPL-3.0; pin a commit if you depend on it.

| File | Models | Engine |
|---|---|---|
| [`catalog.json`](catalog.json) | GGUF, ~540 | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| [`mlx.json`](mlx.json) | MLX, ~650 | MLX on Apple Silicon |

Raw: `https://raw.githubusercontent.com/Azazide/collm-catalog/main/<file>`

## Format

`{"format":1,"rules":N,"models":[…]}`, one model per line, sorted by owner and name, so a night's change is a clean diff. Refuse a `format` you don't know; ignore `rules`. Every address is pinned to a commit, and every file has `size` and `sha256` (a file without one is not offered).

| | Fields |
|---|---|
| Both | `model_name`, `developer`, `sha` (repository commit), `description`, `downloads` (30 days), `downloads_all_time`, `likes`, `license`, `pipeline_tag`, `architecture`, `context_length`, `params`, `active_params`, `capabilities`, `safety`, `readme`, `base_model`, `created_at`, `updated_at`, `failing_since` |
| GGUF | `quants` (whole files, smallest first), `split_quants` (`parts`, the first one handed to llama.cpp), `mmproj_models`, `drafts`; each file `model_id`, `path`, `size`, `sha256` |
| MLX | a folder: `files`, `size` of the whole, `bits` |

- **`capabilities`:** `vision`, `audio` and `video` (GGUF only), `tools`, `code`, `agent`, `uncensored`, `moe`, each from something checkable in the repository.
- **`safety`:** `{"code","pickle","scan","license"}`. `code`: Python files or `trust_remote_code` (never downloaded). `pickle`: an unpickling format (never offered). `scan`: `safe` or `unknown` (flagged repositories are left out). `license`: `open`, `noncommercial`, `restricted` or `unknown`.

## What gets in

Open to everyone, a chat template, weights the engine loads. GGUF: not embedding, reranker, LoRA, Whisper, VAE or big-endian; the top 330 by 30-day downloads. MLX: tagged `mlx`, an architecture and quantization the engine loads; the top 600, plus the other quantizations of each.

The owner's choices are in [`curated.toml`](curated.toml) and [`mlx.toml`](mlx.toml) (an unknown key is an error):

| Key | Leaves out |
|---|---|
| `min_downloads_30d` | fewer downloads over 30 days; each other MLX quantization by its own |
| `exclude_repos`, `exclude_name_words` | named repositories, words in `owner/name` |
| `exclude_code`, `exclude_pickle`, `exclude_unverified` | what `safety` says, or `scan` and `license` both unknown |
| `exclude_bare` | no README and no likes |
| `max_bytes` (MLX) | folders larger than this |
| `likes_over_downloads` | young repositories with many likes and few downloads (off when absent) |

`pinned` and `[[mark]]` repositories are listed whatever the limits say, except `exclude_repos`; one that still does not make it is printed as a warning.

## Run

```bash
cargo run --release -- --out catalog.json             # GGUF
cargo run --release -- --engine mlx --out mlx.json    # MLX
cargo test                                            # offline, recorded fixtures
```

Flags: `--curated FILE`, `--refresh` (read everything again), `--force` (write even if it shrank). `HF_TOKEN` only raises the rate limit. A run rereads only repositories whose commit changed. It exits `0` when written, `1` when failed, `2` when the result looks like a failed run (under 70% of the last file or its models, or coverage down 20 points); on `1` and `2` the file is untouched.

[`update.yml`](.github/workflows/update.yml) rebuilds both files nightly and everything on Sundays; [`check.yml`](.github/workflows/check.yml) runs `fmt`, `clippy` and the tests.

## Verify a download

`shasum -a 256 <file>` and `wc -c < <file>` against the entry's `sha256` and `size` (each of `files` for MLX). A match confirms the bytes, not the publisher.

## License

[AGPL-3.0](LICENSE). Listed models keep their authors' licenses (`license`).

### Publishing from GitHub Actions

The release build includes `publish-catalog`. Run it from the repository root with
`GITHUB_REPOSITORY` and `GITHUB_TOKEN` set, for example
`./target/release/publish-catalog "Update catalog" catalog.json`.
It accepts only `catalog.json` and `mlx.json`. Each push uses the latest main tree and a temporary
Git index, preserving the original checkout for the second build. If generator files changed since
checkout, the update waits for the next run. A refused push is retried up to twice.
