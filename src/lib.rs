// SPDX-License-Identifier: AGPL-3.0-only
//! Builds `catalog.json` from Hugging Face. See the README for the file's format and the run.

pub mod assemble;
pub mod classify;
pub mod describe;
pub mod exclusions;
pub mod files;
pub mod gguf;
pub mod hf;
pub mod kept;
pub mod mlx;
pub mod model;
pub mod run;
pub mod safety;
pub mod select;
