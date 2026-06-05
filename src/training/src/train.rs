use crate::data::{Batcher, ByteCorpus};
use crate::model::{GPTConfig, Gpt};
use burn::{
    module::AutodiffModule,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    tensor::backend::AutodiffBackend,
    tensor::cast::ToElement,
    tensor::Tensor,
};

pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr: f64,
    pub warmup: usize,
    pub seed: u64,
    pub log_every: usize,
}

pub fn run<B: AutodiffBackend>(
    device: B::Device,
    corpus: ByteCorpus,
    gpt_cfg: GPTConfig,
    train_cfg: TrainConfig,
) {
    B::seed(train_cfg.seed);

    let mut model: Gpt<B> = Gpt::new(&gpt_cfg, &device);
    let mut optim = AdamWConfig::new().init::<B, Gpt<B>>();
    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let mut batcher = Batcher::new(train_cfg.seq_len, train_cfg.seed);

    let vocab = gpt_cfg.vocab_size;
    let started = std::time::Instant::now();
    let mut last_loss = f32::NAN;

    println!(
        "Training {} steps, batch={}, seq_len={}, model: depth={} embd={} heads={}",
        train_cfg.steps,
        train_cfg.batch_size,
        train_cfg.seq_len,
        gpt_cfg.n_layer,
        gpt_cfg.n_embd,
        gpt_cfg.n_head,
    );

    for step in 0..train_cfg.steps {
        let lr = lr_schedule(step, train_cfg.steps, train_cfg.warmup, train_cfg.lr);

        let (input, target) =
            batcher.next_batch::<B>(&corpus, train_cfg.batch_size, &device);

        let logits = model.forward(input); // (B, T, V)
        let [b, t, v] = logits.dims();
        debug_assert_eq!(v, vocab);

        let logits_flat = logits.reshape([b * t, v]);
        let target_flat = target.reshape([b * t]);
        let loss = loss_fn.forward(logits_flat, target_flat);

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(lr, model, grads);

        if step % train_cfg.log_every == 0 || step + 1 == train_cfg.steps {
            // Cheap-ish scalar pull; this syncs device.
            last_loss = scalar_loss::<B>(&model, &corpus, &mut batcher, &loss_fn, &device,
                                         train_cfg.batch_size, train_cfg.seq_len, vocab);
            let secs = started.elapsed().as_secs_f32();
            println!("step {step:5}  lr {lr:.5}  loss {last_loss:.4}  elapsed {secs:.1}s");
        }
    }

    let secs = started.elapsed().as_secs_f32();
    println!("Done. final loss ~{last_loss:.4} in {secs:.1}s");
}

/// Warmup-then-cosine LR. Returns lr at the given step.
fn lr_schedule(step: usize, total: usize, warmup: usize, peak: f64) -> f64 {
    if step < warmup {
        return peak * (step as f64 + 1.0) / (warmup.max(1) as f64);
    }
    let progress = (step - warmup) as f64 / (total.saturating_sub(warmup).max(1) as f64);
    let progress = progress.clamp(0.0, 1.0);
    // Cosine down to 10% of peak.
    let min_frac = 0.1;
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    peak * (min_frac + (1.0 - min_frac) * cos)
}

fn scalar_loss<B: AutodiffBackend>(
    model: &Gpt<B>,
    corpus: &ByteCorpus,
    batcher: &mut Batcher,
    loss_fn: &burn::nn::loss::CrossEntropyLoss<B>,
    device: &B::Device,
    batch_size: usize,
    _seq_len: usize,
    vocab: usize,
) -> f32 {
    // Use the model in eval mode (no autodiff) for a cleaner readout.
    let model_inf = model.valid();
    let (input, target) = batcher.next_batch::<B>(corpus, batch_size, device);
    let logits = model_inf.forward(input.inner());
    let [b, t, v] = logits.dims();
    debug_assert_eq!(v, vocab);
    let logits_flat = logits.reshape([b * t, v]);
    let target_flat = target.inner().reshape([b * t]);

    // Need a loss-fn on the inner backend for the eval pass.
    let inner_loss = CrossEntropyLossConfig::new().init::<B::InnerBackend>(device);
    let loss: Tensor<B::InnerBackend, 1> = inner_loss.forward(logits_flat, target_flat);
    let _ = loss_fn; // silence unused: kept for future hooks
    loss.into_scalar().to_f32()
}
