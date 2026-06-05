use anyhow::{Context, Result};
use burn::{
    prelude::Backend,
    tensor::{Int, Tensor, TensorData},
};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use std::path::Path;

/// Byte-level corpus: vocab = 256. Loads raw bytes from a UTF-8/ASCII file.
/// For milestone 1 there is no BPE — we just train next-byte prediction.
pub struct ByteCorpus {
    pub bytes: Vec<u8>,
}

impl ByteCorpus {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read corpus file: {}", path.display()))?;
        anyhow::ensure!(!bytes.is_empty(), "corpus file is empty");
        Ok(Self { bytes })
    }

    /// Deterministic synthetic corpus: cycle 0..=255 repeated. Mostly useful
    /// as a smoke test — loss should plummet within a few hundred steps
    /// because the next byte is fully determined by the previous one.
    pub fn synthetic(len_bytes: usize) -> Self {
        let bytes: Vec<u8> = (0..len_bytes).map(|i| (i % 256) as u8).collect();
        Self { bytes }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }
}

pub struct Batcher {
    seq_len: usize,
    rng: StdRng,
}

impl Batcher {
    pub fn new(seq_len: usize, seed: u64) -> Self {
        Self {
            seq_len,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Sample a (input, target) batch from the corpus. Both tensors are
    /// shape (batch_size, seq_len). target[t] = input[t+1].
    pub fn next_batch<B: Backend>(
        &mut self,
        corpus: &ByteCorpus,
        batch_size: usize,
        device: &B::Device,
    ) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
        let needed = self.seq_len + 1;
        assert!(
            corpus.len() >= needed,
            "corpus too small ({} bytes) for seq_len {}",
            corpus.len(),
            self.seq_len
        );
        let max_start = corpus.len() - needed;

        let mut inputs = Vec::with_capacity(batch_size * self.seq_len);
        let mut targets = Vec::with_capacity(batch_size * self.seq_len);
        for _ in 0..batch_size {
            let start = self.rng.random_range(0..=max_start);
            let window = &corpus.bytes[start..start + needed];
            for &b in &window[..self.seq_len] {
                inputs.push(b as i32);
            }
            for &b in &window[1..] {
                targets.push(b as i32);
            }
        }

        let input_data = TensorData::new(inputs, [batch_size, self.seq_len]);
        let target_data = TensorData::new(targets, [batch_size, self.seq_len]);
        (
            Tensor::<B, 2, Int>::from_data(input_data, device),
            Tensor::<B, 2, Int>::from_data(target_data, device),
        )
    }
}
