use burn::{
    backend::Autodiff,
    data::{
        dataloader::{DataLoaderBuilder, batcher::Batcher},
        dataset::{
            Dataset,
            vision::{MnistDataset, MnistItem},
        },
    },
    nn::{Linear, LinearConfig, Relu, loss::CrossEntropyLossConfig},
    module::AutodiffModule,
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::backend::AutodiffBackend,
};
use burn_mlx::{Mlx, MlxDevice};

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
    activation: Relu,
}

impl<B: Backend> Model<B> {
    pub fn new(device: &B::Device) -> Self {
        let fc1 = LinearConfig::new(28 * 28, 128).init(device);
        let fc2 = LinearConfig::new(128, 10).init(device);

        Self {
            fc1,
            fc2,
            activation: Relu::new(),
        }
    }

    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch, h, w] = input.dims();
        let x = input.reshape([batch, h * w]);
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        self.fc2.forward(x)
    }
}

#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 3>,
    pub targets: Tensor<B, 1, Int>,
}

#[derive(Clone, Debug)]
pub struct MnistBatcher<B: Backend> {
    device: B::Device,
}

impl<B: Backend> Batcher<MnistItem, MnistBatch<B>> for MnistBatcher<B> {
    fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<B> {
        let images = items
            .iter()
            .map(|item| TensorData::from(item.image))
            .map(|data| Tensor::<B, 2>::from_data(data.convert::<B::FloatElem>(), &self.device))
            .map(|tensor| tensor.reshape([1, 28, 28]))
            .map(|tensor| ((tensor / 255) - 0.1307) / 0.3081)
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data(
                    TensorData::from([(item.label as i64).elem::<B::IntElem>()]),
                    &self.device,
                )
            })
            .collect();

        MnistBatch {
            images: Tensor::cat(images, 0),
            targets: Tensor::cat(targets, 0),
        }
    }
}

fn run<B: AutodiffBackend>(device: B::Device) {
    const BATCH_SIZE: usize = 64;
    const LR: f64 = 1.0e-3;
    const SEED: u64 = 42;

    B::seed(SEED);

    let batcher_train = MnistBatcher::<B> {
        device: device.clone(),
    };
    let batcher_valid = MnistBatcher::<B::InnerBackend> {
        device: device.clone(),
    };

    let train_set = MnistDataset::train();
    let test_set = MnistDataset::test();
    let train_len = train_set.len();
    let test_len = test_set.len();
    println!("MNIST loaded: {train_len} train, {test_len} test");

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(BATCH_SIZE)
        .shuffle(SEED)
        .num_workers(2)
        .build(train_set);

    let dataloader_test = DataLoaderBuilder::new(batcher_valid)
        .batch_size(BATCH_SIZE)
        .num_workers(2)
        .build(test_set);

    let mut model: Model<B> = Model::new(&device);
    let mut optim = AdamConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(&device);

    println!("Training 1 epoch on {} (batch {BATCH_SIZE}, lr {LR})...", "MlxDevice::Gpu");
    let started = std::time::Instant::now();

    for (i, batch) in dataloader_train.iter().enumerate() {
        let logits = model.forward(batch.images);
        let loss = loss_fn.forward(logits, batch.targets);

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optim.step(LR, model, grads);

        if i % 100 == 0 {
            let loss_val: f32 = loss.into_scalar().elem();
            println!("  step {i:4}  loss {loss_val:.4}");
        }
    }
    let train_elapsed = started.elapsed();

    let model_inf = model.valid();
    let mut correct = 0i64;
    let mut total = 0i64;
    let eval_started = std::time::Instant::now();
    for batch in dataloader_test.iter() {
        let logits = model_inf.forward(batch.images);
        let preds = logits.argmax(1).squeeze::<1>(1);
        let n = preds.dims()[0] as i64;
        let matches: i64 = preds.equal(batch.targets).int().sum().into_scalar().elem();
        correct += matches;
        total += n;
    }
    let eval_elapsed = eval_started.elapsed();
    debug_assert_eq!(total, test_len as i64);

    println!(
        "Train epoch: {:.2}s | Eval: {:.2}s | Test accuracy: {:.2}% ({correct}/{total})",
        train_elapsed.as_secs_f32(),
        eval_elapsed.as_secs_f32(),
        100.0 * correct as f32 / total as f32,
    );
}

fn main() {
    type B = Autodiff<Mlx>;
    let device = MlxDevice::Gpu;
    run::<B>(device);
}
