# collm-catalog

Two JSON files listing local LLMs worth downloading, built from [Hugging Face](https://huggingface.co) and refreshed nightly.

> **Internal use.** These files feed the owner's own desktop app. No support, no stability promise: `format` and `rules` can change at any time. The data is public and the code is AGPL-3.0; pin a commit if you depend on either.

| File | Models | Engine |
|---|---|---|
| [`catalog.json`](catalog.json) | GGUF, ~530 | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| [`mlx.json`](mlx.json) | MLX, ~1080 | MLX on Apple Silicon |

```
https://raw.githubusercontent.com/Azazide/collm-catalog/main/catalog.json
https://raw.githubusercontent.com/Azazide/collm-catalog/main/mlx.json
```

## Format

A header line, then one model per line, sorted by owner and name, so a night's change is a clean diff.

```json
{"format":1,"rules":10,"models":[
{"model_name":"owner/name", …},
…
]}
```

- `format` changes when a field is renamed or changes meaning. Refuse a file with a `format` you don't know.
- `rules` is the version of the selection rules. Ignore it.
- Every address is pinned to a commit (`…/resolve/<sha>/<file>`). Every file has `size` and `sha256`; a file with no known SHA-256 isn't offered.

**GGUF entry:** `model_name`, `developer`, `sha` (repository commit, not a checksum), `description`, `downloads`, `likes`, `license`, `pipeline_tag`, `architecture`, `context_length`, `params`, `capabilities`, `safety`, `readme`, and file lists `quants` (whole weights files, smallest first), `split_quants` (weights files cut into parts: `model_id`, `size` of all, and `parts`, each a file; the first part is the one to hand to llama.cpp, the rest go beside it; only when every part is listed; absent when there is none), `mmproj_models` (vision projectors), `drafts` (draft files for speculative decoding). Each file: `model_id`, `path`, `size`, `sha256`. Fields Hugging Face doesn't give are omitted.

**MLX entry:** the same fields, but a model is a folder: `files` lists every file in it, `size` is the whole folder, and `bits` is the default quantization width. No `quants`, `mmproj_models`, or `drafts`.

Other fields: `base_model`, `downloads_all_time`, `active_params` (mixture of experts, only if the name states it), `created_at`, `updated_at`, `failing_since` (the entry is kept up to 7 days after read errors).

### `safety`

`{"code":false,"pickle":false,"scan":"safe","license":"open"}`, whole or absent.

- `code`: the repository has Python files or `auto_map`/`trust_remote_code`. The generator never downloads them.
- `pickle`: it has a file in an unpickling format (`.bin`, `.pt`, `.pkl`, …). Never offered.
- `scan`: `safe` or `unknown`. A repository flagged unsafe, suspicious, or malicious is left out.
- `license`: `open`, `noncommercial`, `restricted`, or `unknown`.

### `capabilities`

A sorted list, each from something checkable in the repository: `vision`, `audio` and `video` (GGUF only), `tools`, `code`, `agent`, `uncensored`, `moe`. Every model is a chat model, so that has no entry.

## What gets in

- **GGUF:** open to everyone, a chat template, at least one weights file that runs alone, whole or cut into parts that are all there. Not embedding, reranker, LoRA, Whisper, VAE, or big-endian. Top 330 by 30-day downloads plus a hand-picked list.
- **MLX:** open to everyone, tagged `mlx`, a chat template, a whole folder, and an architecture and quantization the engine loads.

Manual choices live in [`curated.toml`](curated.toml) and [`mlx.toml`](mlx.toml): size limits, pinned repositories, and exclusions. An unknown key is an error.

- `exclude_repos`: named repositories, in any case; beats `pinned` (and `[[mark]]`).
- `exclude_name_words`: words in `owner/name`, any case: `embed` catches `Qwen3-Embedding`, `lora` does not catch `Flora`.
- `exclude_code`, `exclude_pickle`, `exclude_unverified`: leave out an entry whose `safety` says `code`, says `pickle`, or has both `scan` and `license` unknown. A `[[mark]]`ed MLX repository is spared.
- `max_bytes` (MLX): the largest model folder offered. Pinned and marked repositories are not judged by it.
- `min_downloads_30d`: leave out a listed repository with fewer downloads over 30 days (0 is off). Pinned and marked ones, and other quantizations of a taken MLX model, are not judged.
- `likes_over_downloads = { min_likes, max_downloads, max_age_days }`: leave out a young repository with many likes and few downloads. Off when absent.
- `exclude_bare`: leave out a listed repository with no README and no likes.

A pinned or marked repository that does not make it into the file is printed as a warning, with the reason.

## Run the generator

Needs Git and Rust.

```bash
cargo run --release -- --out catalog.json                  # GGUF
cargo run --release -- --engine mlx --out mlx.json         # MLX
cargo test                                                 # offline, recorded fixtures
```

Flags: `--engine gguf|mlx`, `--out FILE`, `--curated FILE`, `--refresh` (reread everything), `--force` (write even if it shrank). `HF_TOKEN` only raises the rate limit.

Each run starts from the last file and rereads only repositories whose commit changed. Exit codes: `0` written, `1` failed, `2` the result looks like a failed run (under 70% of the last file, under 70% of its models kept, too small, or hash/license coverage dropped over 20 points). On `1` and `2` the file is untouched.

[`update.yml`](.github/workflows/update.yml) builds and pushes each file nightly, rereads everything on Sundays, and deletes runs older than a week. [`check.yml`](.github/workflows/check.yml) runs `cargo fmt`, `clippy` and the tests on every change to the code.

## Verify a download

Compare the file's byte count and SHA-256 with the entry's `size` and `sha256`:

```bash
shasum -a 256 model.gguf     # Linux: sha256sum
wc -c < model.gguf
```

For MLX, check each entry in `files`. A match confirms the bytes, not the publisher.

## License

[AGPL-3.0](LICENSE). Listed models keep their authors' licenses; each entry carries it as `license`.
