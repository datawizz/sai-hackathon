// nanochat GPT ported to Burn.
// Milestone 1 simplifications vs upstream nanochat/gpt.py:
//   - MHA (n_kv_head == n_head); no GQA stride yet.
//   - No value embeddings / no ResFormer gate.
//   - No sliding window: every layer is full causal.
//   - No FP8 / FA3 / distributed.
// Kept: RoPE (split halves), QK norm, RMSNorm, ReLU^2 MLP, no biases,
//        untied lm_head, per-layer resid_lambdas + x0_lambdas, logit softcap.

use burn::{
    config::Config,
    module::{Module, Param},
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::Backend,
    tensor::{activation, Int, Tensor},
};

#[derive(Config, Debug)]
pub struct GPTConfig {
    pub vocab_size: usize,
    #[config(default = 512)]
    pub sequence_len: usize,
    #[config(default = 6)]
    pub n_layer: usize,
    #[config(default = 6)]
    pub n_head: usize,
    #[config(default = 384)]
    pub n_embd: usize,
    #[config(default = 100_000.0)]
    pub rope_base: f32,
    #[config(default = 15.0)]
    pub logit_softcap: f32,
}

impl GPTConfig {
    pub fn head_dim(&self) -> usize {
        assert!(self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head");
        self.n_embd / self.n_head
    }
}

#[derive(Module, Debug)]
pub struct CausalSelfAttention<B: Backend> {
    c_q: Linear<B>,
    c_k: Linear<B>,
    c_v: Linear<B>,
    c_proj: Linear<B>,
    n_head: usize,
    head_dim: usize,
}

impl<B: Backend> CausalSelfAttention<B> {
    pub fn new(cfg: &GPTConfig, device: &B::Device) -> Self {
        let n_embd = cfg.n_embd;
        let head_dim = cfg.head_dim();
        Self {
            c_q: LinearConfig::new(n_embd, n_embd).with_bias(false).init(device),
            c_k: LinearConfig::new(n_embd, n_embd).with_bias(false).init(device),
            c_v: LinearConfig::new(n_embd, n_embd).with_bias(false).init(device),
            c_proj: LinearConfig::new(n_embd, n_embd).with_bias(false).init(device),
            n_head: cfg.n_head,
            head_dim,
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        cos: Tensor<B, 4>,
        sin: Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let [b, t, _c] = x.dims();
        let h = self.n_head;
        let d = self.head_dim;

        // (B, T, C) -> (B, T, H, D)
        let q = self.c_q.forward(x.clone()).reshape([b, t, h, d]);
        let k = self.c_k.forward(x.clone()).reshape([b, t, h, d]);
        let v = self.c_v.forward(x).reshape([b, t, h, d]);

        // RoPE then QK norm, then sharper-attention scale.
        let q = rms_norm(apply_rotary_emb(q, cos.clone(), sin.clone())).mul_scalar(1.15_f32);
        let k = rms_norm(apply_rotary_emb(k, cos, sin)).mul_scalar(1.15_f32);

        // To (B, H, T, D) for matmul over T.
        let q = q.swap_dims(1, 2);
        let k = k.swap_dims(1, 2);
        let v = v.swap_dims(1, 2);

        // attn = q @ k^T / sqrt(D)  -> (B, H, T, T)
        let scale = 1.0_f32 / (d as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);

        // Additive causal mask: 0 on/below diag, -inf above.
        let mask = causal_mask::<B>(t, &scores.device());
        // (T, T) -> (1, 1, T, T) for broadcast.
        let scores = scores + mask.reshape([1, 1, t, t]);

        let attn = activation::softmax(scores, 3);
        let y = attn.matmul(v); // (B, H, T, D)

        // (B, H, T, D) -> (B, T, H, D) -> (B, T, C)
        let y = y.swap_dims(1, 2).reshape([b, t, h * d]);
        self.c_proj.forward(y)
    }
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    c_fc: Linear<B>,
    c_proj: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    pub fn new(cfg: &GPTConfig, device: &B::Device) -> Self {
        let n = cfg.n_embd;
        Self {
            c_fc: LinearConfig::new(n, 4 * n).with_bias(false).init(device),
            c_proj: LinearConfig::new(4 * n, n).with_bias(false).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let h = self.c_fc.forward(x);
        // ReLU^2
        let h = activation::relu(h);
        let h = h.clone() * h;
        self.c_proj.forward(h)
    }
}

#[derive(Module, Debug)]
pub struct Block<B: Backend> {
    attn: CausalSelfAttention<B>,
    mlp: Mlp<B>,
}

impl<B: Backend> Block<B> {
    pub fn new(cfg: &GPTConfig, device: &B::Device) -> Self {
        Self {
            attn: CausalSelfAttention::new(cfg, device),
            mlp: Mlp::new(cfg, device),
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        cos: Tensor<B, 4>,
        sin: Tensor<B, 4>,
    ) -> Tensor<B, 3> {
        let a = self.attn.forward(rms_norm(x.clone()), cos, sin);
        let x = x + a;
        let m = self.mlp.forward(rms_norm(x.clone()));
        x + m
    }
}

#[derive(Module, Debug)]
pub struct Gpt<B: Backend> {
    wte: Embedding<B>,
    blocks: Vec<Block<B>>,
    lm_head: Linear<B>,
    resid_lambdas: Param<Tensor<B, 1>>,
    x0_lambdas: Param<Tensor<B, 1>>,
    vocab_size: usize,
    n_embd: usize,
    n_head: usize,
    sequence_len: usize,
    rope_base: f32,
    logit_softcap: f32,
}

impl<B: Backend> Gpt<B> {
    pub fn new(cfg: &GPTConfig, device: &B::Device) -> Self {
        let head_dim = cfg.head_dim();
        assert!(head_dim % 2 == 0, "head_dim must be even for RoPE split");
        // For now we do not pad vocab.
        let wte = EmbeddingConfig::new(cfg.vocab_size, cfg.n_embd).init(device);
        let lm_head = LinearConfig::new(cfg.n_embd, cfg.vocab_size).with_bias(false).init(device);
        let blocks = (0..cfg.n_layer).map(|_| Block::new(cfg, device)).collect();
        let resid_lambdas = Param::from_tensor(Tensor::<B, 1>::ones([cfg.n_layer], device));
        // x0 init: 0.1 per nanochat
        let x0_lambdas = Param::from_tensor(
            Tensor::<B, 1>::ones([cfg.n_layer], device).mul_scalar(0.1_f32),
        );
        Self {
            wte,
            blocks,
            lm_head,
            resid_lambdas,
            x0_lambdas,
            vocab_size: cfg.vocab_size,
            n_embd: cfg.n_embd,
            n_head: cfg.n_head,
            sequence_len: cfg.sequence_len,
            rope_base: cfg.rope_base,
            logit_softcap: cfg.logit_softcap,
        }
    }

    /// Forward pass. Returns logits of shape (B, T, vocab_size).
    pub fn forward(&self, idx: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [_b, t] = idx.dims();
        assert!(
            t <= self.sequence_len,
            "input length {} > configured sequence_len {}",
            t,
            self.sequence_len
        );

        let device = idx.device();
        let head_dim = self.n_embd / self.n_head;
        let (cos, sin) = precompute_rope::<B>(t, head_dim, self.rope_base, &device);

        let x = self.wte.forward(idx); // (B, T, C)
        let x = rms_norm(x);
        let x0 = x.clone();

        let resid = self.resid_lambdas.val();
        let x0lam = self.x0_lambdas.val();

        let mut x = x;
        for (i, block) in self.blocks.iter().enumerate() {
            let r = resid.clone().slice([i..i + 1]).reshape([1, 1, 1]);
            let l = x0lam.clone().slice([i..i + 1]).reshape([1, 1, 1]);
            x = x * r + x0.clone() * l;
            x = block.forward(x, cos.clone(), sin.clone());
        }
        let x = rms_norm(x);

        // Logits + soft cap
        let logits = self.lm_head.forward(x);
        let cap = self.logit_softcap;
        logits.div_scalar(cap).tanh().mul_scalar(cap)
    }
}

// ---------- helpers ----------

/// RMSNorm over the last dim, no learnable scale (per nanochat).
fn rms_norm<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let eps = 1e-6_f32;
    // mean of squares over last dim, keep dim for broadcast
    let ms = x.clone().powf_scalar(2.0).mean_dim(D - 1);
    let inv = ms.add_scalar(eps).sqrt().recip();
    x * inv
}

/// nanochat's RoPE: split last dim into two halves and rotate.
/// x: (B, T, H, D)  cos/sin: (1, T, 1, D/2)
fn apply_rotary_emb<B: Backend>(
    x: Tensor<B, 4>,
    cos: Tensor<B, 4>,
    sin: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [b, t, h, d] = x.dims();
    let half = d / 2;
    let x1 = x.clone().slice([0..b, 0..t, 0..h, 0..half]);
    let x2 = x.slice([0..b, 0..t, 0..h, half..d]);
    let y1 = x1.clone() * cos.clone() + x2.clone() * sin.clone();
    let y2 = x1 * sin.neg() + x2 * cos;
    Tensor::cat(vec![y1, y2], 3)
}

/// Precompute cos/sin for RoPE. Returns shape (1, T, 1, head_dim/2) each.
fn precompute_rope<B: Backend>(
    seq_len: usize,
    head_dim: usize,
    base: f32,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = head_dim / 2;
    // inv_freq[i] = 1 / base^(2i/head_dim), i in [0, half)
    let mut data = Vec::with_capacity(seq_len * half);
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f32 / head_dim as f32;
        inv_freq.push(1.0_f32 / base.powf(exp));
    }
    for t in 0..seq_len {
        for &f in &inv_freq {
            data.push(t as f32 * f);
        }
    }
    let freqs = Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([1, seq_len, 1, half]);
    let cos = freqs.clone().cos();
    let sin = freqs.sin();
    (cos, sin)
}

/// Additive causal mask: shape (T, T), 0 on/below diag, -inf above.
fn causal_mask<B: Backend>(t: usize, device: &B::Device) -> Tensor<B, 2> {
    let mut data = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            data.push(if j > i { f32::NEG_INFINITY } else { 0.0 });
        }
    }
    Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([t, t])
}
