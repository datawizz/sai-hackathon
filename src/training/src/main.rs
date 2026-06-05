mod data;
mod model;
mod train;

use anyhow::Result;
use burn::backend::Autodiff;
use burn_mlx::{Mlx, MlxDevice};
use clap::Parser;
use std::path::PathBuf;

use crate::data::ByteCorpus;
use crate::model::GPTConfig;
use crate::train::TrainConfig;

/// nanochat-on-MLX: tiny byte-level GPT training in Burn + burn-mlx.
#[derive(Parser, Debug)]
#[command(name = "training")]
struct Cli {
    /// Path to a UTF-8 text corpus. If omitted, a synthetic 0..255 cycle is used.
    #[arg(long)]
    data: Option<PathBuf>,

    /// Transformer depth (number of blocks).
    #[arg(long, default_value_t = 6)]
    depth: usize,

    /// Embedding dim. Must be divisible by --heads and by 2x --heads (for RoPE).
    #[arg(long, default_value_t = 384)]
    embd: usize,

    /// Number of attention heads (n_head == n_kv_head in milestone 1).
    #[arg(long, default_value_t = 6)]
    heads: usize,

    /// Sequence length.
    #[arg(long, default_value_t = 256)]
    seq_len: usize,

    /// Per-step batch size.
    #[arg(long, default_value_t = 16)]
    batch_size: usize,

    /// Total training steps.
    #[arg(long, default_value_t = 200)]
    steps: usize,

    /// Peak learning rate (AdamW).
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,

    /// Warmup steps before cosine decay.
    #[arg(long, default_value_t = 20)]
    warmup: usize,

    /// Random seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Print loss every N steps.
    #[arg(long, default_value_t = 10)]
    log_every: usize,

    /// Force CPU instead of GPU (MLX). Useful for debugging.
    #[arg(long, default_value_t = false)]
    cpu: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let corpus = match cli.data.as_ref() {
        Some(p) => {
            let c = ByteCorpus::from_file(p)?;
            println!("Loaded corpus: {} bytes from {}", c.len(), p.display());
            c
        }
        None => {
            let c = ByteCorpus::synthetic(1 << 16);
            println!("No --data given, using synthetic 64KB cycling-byte corpus.");
            c
        }
    };

    let gpt_cfg = GPTConfig {
        vocab_size: 256,
        sequence_len: cli.seq_len,
        n_layer: cli.depth,
        n_head: cli.heads,
        n_embd: cli.embd,
        rope_base: 100_000.0,
        logit_softcap: 15.0,
    };

    let train_cfg = TrainConfig {
        steps: cli.steps,
        batch_size: cli.batch_size,
        seq_len: cli.seq_len,
        lr: cli.lr,
        warmup: cli.warmup,
        seed: cli.seed,
        log_every: cli.log_every,
    };

    type B = Autodiff<Mlx>;
    let device = if cli.cpu { MlxDevice::Cpu } else { MlxDevice::Gpu };
    train::run::<B>(device, corpus, gpt_cfg, train_cfg);
    Ok(())
}
