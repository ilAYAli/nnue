mod enyo_threats;

use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    path::Path,
    time::Duration,
};

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{ChessBucketsMirrored, SparseInputType},
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        Affine, InitSettings, ModelBuilder, Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{
        loader::{
            sfbinpack::{MoveType, PieceType, TrainingDataEntry},
            DataLoader, DirectSequentialDataLoader, SfBinpackLoader,
        },
        ValueTrainerBuilder,
    },
};

// Learning-rate schedule chosen at run time: cosine (default) or step decay.
// ENYO_BULLET_LR_SCHEDULE=step drops the rate by ENYO_BULLET_LR_GAMMA (default
// 0.3) every lr_superbatches/3 superbatches (ENYO_BULLET_LR_STEP overrides).
// ENYO_BULLET_LR_SCHEDULE=onecycle follows torch's OneCycleLR (cosine
// annealing, per batch): lr/start_div rising to lr over the first warmup
// fraction of the schedule, then falling to final_lr at its end.
#[derive(Clone, Debug)]
enum EnyoLr {
    Cosine(lr::CosineDecayLR),
    Step(lr::StepLR),
    OneCycle(OneCycleLr),
}

#[derive(Clone, Debug)]
struct OneCycleLr {
    max_lr: f32,
    start_lr: f32,
    final_lr: f32,
    warmup_steps: f32,
    total_steps: f32,
    batches_per_superbatch: usize,
}

impl OneCycleLr {
    fn anneal(start: f32, end: f32, pct: f32) -> f32 {
        end + (start - end) / 2.0 * (1.0 + (std::f32::consts::PI * pct.clamp(0.0, 1.0)).cos())
    }
}

impl lr::LrScheduler for OneCycleLr {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let step = ((superbatch - 1) * self.batches_per_superbatch + batch) as f32;
        if step < self.warmup_steps {
            Self::anneal(self.start_lr, self.max_lr, step / self.warmup_steps)
        } else {
            let span = (self.total_steps - self.warmup_steps).max(1.0);
            Self::anneal(self.max_lr, self.final_lr, (step - self.warmup_steps) / span)
        }
    }

    fn colourful(&self) -> String {
        format!(
            "one-cycle {} -> {} -> {} (warmup {} of {} steps)",
            self.start_lr, self.max_lr, self.final_lr, self.warmup_steps, self.total_steps
        )
    }
}

impl lr::LrScheduler for EnyoLr {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        match self {
            Self::Cosine(s) => s.lr(batch, superbatch),
            Self::Step(s) => s.lr(batch, superbatch),
            Self::OneCycle(s) => s.lr(batch, superbatch),
        }
    }

    fn colourful(&self) -> String {
        match self {
            Self::Cosine(s) => s.colourful(),
            Self::Step(s) => s.colourful(),
            Self::OneCycle(s) => s.colourful(),
        }
    }
}

fn enyo_lr(initial_lr: f32, final_lr: f32, lr_superbatches: usize) -> EnyoLr {
    match std::env::var("ENYO_BULLET_LR_SCHEDULE").as_deref() {
        Ok("step") => {
            let step = std::env::var("ENYO_BULLET_LR_STEP")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or((lr_superbatches / 3).max(1));
            let gamma = std::env::var("ENYO_BULLET_LR_GAMMA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.3);
            EnyoLr::Step(lr::StepLR { start: initial_lr, gamma, step })
        }
        Ok("onecycle") => {
            let batches_per_superbatch = env_parse("ENYO_BULLET_BATCHES", 64usize);
            let total_steps = (lr_superbatches * batches_per_superbatch) as f32;
            let warmup_pct = env_parse("ENYO_BULLET_LR_WARMUP_PCT", 0.0f32);
            EnyoLr::OneCycle(OneCycleLr {
                max_lr: initial_lr,
                start_lr: initial_lr / env_parse("ENYO_BULLET_LR_START_DIV", 25.0f32),
                final_lr,
                warmup_steps: warmup_pct.clamp(0.0, 1.0) * total_steps,
                total_steps,
                batches_per_superbatch,
            })
        }
        _ => EnyoLr::Cosine(lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: lr_superbatches,
        }),
    }
}
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use sha2::{Digest, Sha256};

fn tensor_rng(seed: u64, id: &str) -> ChaCha8Rng {
    let mut hash = Sha256::new();
    hash.update(seed.to_le_bytes());
    hash.update(id.as_bytes());
    let digest: [u8; 32] = hash.finalize().into();
    ChaCha8Rng::from_seed(digest)
}

fn bucketed_input_major(
    weights: &[f32],
    input_size: usize,
    outputs_per_bucket: usize,
    buckets: usize,
) -> Vec<f32> {
    let total_outputs = outputs_per_bucket * buckets;
    assert_eq!(weights.len(), input_size * total_outputs);
    let mut reordered = Vec::with_capacity(weights.len());
    for bucket in 0..buckets {
        for input in 0..input_size {
            let base = input * total_outputs + bucket * outputs_per_bucket;
            reordered.extend_from_slice(&weights[base..base + outputs_per_bucket]);
        }
    }
    reordered
}

fn write_tensor<W: Write>(
    output: &mut W,
    seed: u64,
    id: &str,
    len: usize,
    stdev: Option<f32>,
) -> io::Result<()> {
    output.write_all(id.as_bytes())?;
    output.write_all(b"\n")?;
    output.write_all(&len.to_le_bytes())?;
    if let Some(stdev) = stdev {
        let normal = Normal::new(0.0_f32, stdev).expect("positive init stdev");
        let mut rng = tensor_rng(seed, id);
        for _ in 0..len {
            output.write_all(&normal.sample(&mut rng).to_le_bytes())?;
        }
    } else {
        let zero = 0.0_f32.to_le_bytes();
        for _ in 0..len {
            output.write_all(&zero)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_seeded_enyo_weights(
    path: &Path,
    seed: u64,
    input_size: usize,
    feature_channels: usize,
    hidden: usize,
    l2_size: usize,
    output_buckets: usize,
    input_factoriser: bool,
    full_heads: bool,
    mixed_activation: bool,
    psqt_residual: bool,
    l2_output_skip: bool,
    l0_stdev: f32,
    l1_stdev: f32,
) -> io::Result<()> {
    let mut output = File::create(path)?;
    let head_count = if full_heads { output_buckets } else { 1 };
    write_tensor(&mut output, seed, "l0w", hidden * input_size, Some(l0_stdev))?;
    write_tensor(&mut output, seed, "l0b", hidden, None)?;
    if input_factoriser {
        write_tensor(
            &mut output,
            seed,
            "l0f",
            hidden * feature_channels * 64,
            None,
        )?;
    }
    write_tensor(
        &mut output,
        seed,
        "l1w",
        head_count * l2_size * 2 * hidden,
        Some(l1_stdev),
    )?;
    write_tensor(&mut output, seed, "l1b", head_count * l2_size, None)?;
    write_tensor(
        &mut output,
        seed,
        "l2w",
        head_count * 32 * l2_size,
        Some((2.0 / l2_size as f32).sqrt()),
    )?;
    write_tensor(&mut output, seed, "l2b", head_count * 32, None)?;
    if mixed_activation {
        write_tensor(&mut output, seed, "l2sw", 32 * l2_size, None)?;
        write_tensor(&mut output, seed, "l2sb", 32, None)?;
    }
    write_tensor(
        &mut output,
        seed,
        "l3w",
        output_buckets * 32,
        Some((2.0 / 32.0_f32).sqrt()),
    )?;
    write_tensor(&mut output, seed, "l3b", output_buckets, None)?;
    if l2_output_skip {
        write_tensor(&mut output, seed, "l2skipw", output_buckets * l2_size, None)?;
    }
    if psqt_residual {
        write_tensor(
            &mut output,
            seed,
            "psqtw",
            output_buckets * input_size,
            None,
        )?;
        write_tensor(&mut output, seed, "psqtb", output_buckets, None)?;
    }
    Ok(())
}

fn write_seeded_legacy_direct_weights(
    path: &Path,
    seed: u64,
    input_size: usize,
    hidden: usize,
    l0_stdev: f32,
    l1_stdev: f32,
) -> io::Result<()> {
    let mut output = File::create(path)?;
    write_tensor(&mut output, seed, "l0w", hidden * input_size, Some(l0_stdev))?;
    write_tensor(&mut output, seed, "l0b", hidden, None)?;
    write_tensor(&mut output, seed, "l1w", 2 * hidden, Some(l1_stdev))?;
    write_tensor(&mut output, seed, "l1b", 1, None)?;
    Ok(())
}

fn write_seeded_reckless_weights(
    path: &Path,
    seed: u64,
    hidden: usize,
    l2_size: usize,
    output_buckets: usize,
) -> io::Result<()> {
    let mut output = File::create(path)?;
    let input_size = 10 * 12 * 64 + enyo_threats::RECKLESS_DIMENSIONS + 768;
    output.write_all(b"l0w\n")?;
    output.write_all(&(hidden * input_size).to_le_bytes())?;
    let normal = Normal::new(0.0_f32, (2.0 / 32.0_f32).sqrt()).expect("positive stdev");
    let mut rng = tensor_rng(seed, "l0w");
    for _ in 0..hidden * (10 * 12 * 64 + enyo_threats::RECKLESS_DIMENSIONS) {
        output.write_all(&normal.sample(&mut rng).to_le_bytes())?;
    }
    for _ in 0..hidden * 768 {
        output.write_all(&0.0_f32.to_le_bytes())?;
    }
    write_tensor(&mut output, seed, "l0b", hidden, None)?;
    write_tensor(
        &mut output,
        seed,
        "l1w",
        output_buckets * l2_size * hidden,
        Some((2.0 / hidden as f32).sqrt()),
    )?;
    write_tensor(&mut output, seed, "l1b", output_buckets * l2_size, None)?;
    write_tensor(
        &mut output,
        seed,
        "l2w",
        output_buckets * 32 * l2_size,
        Some((2.0 / l2_size as f32).sqrt()),
    )?;
    write_tensor(&mut output, seed, "l2b", output_buckets * 32, None)?;
    write_tensor(
        &mut output,
        seed,
        "l3w",
        output_buckets * 32,
        Some((2.0 / 32.0_f32).sqrt()),
    )?;
    write_tensor(&mut output, seed, "l3b", output_buckets, None)
}

fn env_string(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn required_env(name: &str) -> Result<String, String> {
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => Ok(value),
        _ => Err(format!("missing {name}")),
    }
}

fn positive_env(name: &str, default: usize) -> Result<usize, String> {
    let value = match env::var(name) {
        Ok(value) => value,
        Err(_) => return Ok(default),
    };
    let value = value.parse::<usize>().map_err(|_| format!("{name} must be a positive integer"))?;
    if value == 0 {
        return Err(format!("{name} must be a positive integer"));
    }
    Ok(value)
}

fn distributed_config_from_env() -> Result<Option<enyo_bullet_spike::distributed::DistributedConfig>, String> {
    use enyo_bullet_spike::distributed::{DistributedConfig, Role};

    let role = match env::var("ENYO_BULLET_DISTRIBUTED_ROLE") {
        Ok(role) => role,
        Err(_) => return Ok(None),
    };

    let role = match role.as_str() {
        "coordinator" => Role::Coordinator {
            listen_addr: env_string("ENYO_BULLET_DISTRIBUTED_LISTEN_ADDR", "0.0.0.0:9219"),
            num_peers: positive_env("ENYO_BULLET_DISTRIBUTED_NUM_PEERS", 0)?,
        },
        "worker" => Role::Worker {
            coordinator_addr: required_env("ENYO_BULLET_DISTRIBUTED_COORDINATOR_ADDR")?,
        },
        other => return Err(format!("unsupported ENYO_BULLET_DISTRIBUTED_ROLE={other} (expected coordinator|worker)")),
    };

    let run_id = env::var("ENYO_BULLET_DISTRIBUTED_RUN_ID")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| env_string("ENYO_BULLET_NET_ID", ""));
    let node_id = env::var("ENYO_BULLET_DISTRIBUTED_NODE_ID")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| env::var("HOSTNAME").ok().filter(|value| !value.trim().is_empty()))
        .ok_or_else(|| "missing ENYO_BULLET_DISTRIBUTED_NODE_ID (and HOSTNAME is unavailable)".to_owned())?;
    let sync_every_superbatches = positive_env("ENYO_BULLET_DISTRIBUTED_SYNC_EVERY", 1)?;
    let timeout_secs = positive_env("ENYO_BULLET_DISTRIBUTED_TIMEOUT_SECS", 120)?;

    Ok(Some(DistributedConfig {
        role,
        run_id,
        node_id,
        sync_every_superbatches,
        round_timeout: Duration::from_secs(timeout_secs as u64),
    }))
}

fn run_trainer<Opt, Inp, Out>(
    trainer: &mut bullet_lib::value::ValueTrainer<Opt, Inp, Out>,
    schedule: &TrainingSchedule<impl lr::LrScheduler, impl wdl::WdlScheduler>,
    settings: &LocalSettings,
    dataloader: &impl DataLoader<Inp::RequiredDataType>,
) where
    Opt: bullet_trainer::optimiser::OptimiserState<bullet_lib::nn::ExecutionContext>,
    Inp: SparseInputType,
    Inp::RequiredDataType: bullet_lib::value::loader::LoadableDataType,
    Out: OutputBuckets<Inp::RequiredDataType>,
{
    match distributed_config_from_env().unwrap_or_else(|error| panic!("invalid distributed training configuration: {error}")) {
        Some(config) => {
            let hook = enyo_bullet_spike::distributed::make_sync_hook(config, schedule.steps.end_superbatch)
                .unwrap_or_else(|err| panic!("failed to bind distributed listener: {err}"));
            trainer.run_distributed(schedule, settings, dataloader, hook);
        }
        None => trainer.run(schedule, settings, dataloader),
    }
}

fn dataset_paths(dataset: &str) -> Vec<String> {
    let entries = if let Some(manifest) = dataset.trim().strip_prefix('@') {
        fs::read_to_string(manifest)
            .unwrap_or_else(|err| panic!("cannot read Bullet dataset manifest {manifest}: {err}"))
    } else {
        dataset.to_owned()
    };
    entries
        .split(';')
        .flat_map(str::lines)
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(str::to_owned)
        .collect()
}

fn make_sfbinpack_filter() -> impl Fn(&TrainingDataEntry) -> bool + Clone {
    let min_ply = env_parse("ENYO_BULLET_SFBINPACK_MIN_PLY", 16u16);
    let max_abs_cp = env_parse("ENYO_BULLET_SFBINPACK_MAX_ABS_CP", 10000u32);
    let quiet_only = env_parse("ENYO_BULLET_SFBINPACK_QUIET_ONLY", 1usize) != 0;
    // Keep a position with probability 1 / (random_skip + 1), so consecutive
    // positions of one game rarely land in the same shuffle buffer.
    let random_skip = env_parse("ENYO_BULLET_SFBINPACK_RANDOM_SKIP", 0u64);
    move |entry: &TrainingDataEntry| {
        if entry.ply < min_ply {
            return false;
        }
        if random_skip > 0 {
            thread_local!(static STATE: std::cell::Cell<u64> = std::cell::Cell::new(0));
            let r = STATE.with(|state| {
                let mut x = state.get();
                if x == 0 {
                    use std::hash::{Hash, Hasher};
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    std::thread::current().id().hash(&mut hasher);
                    std::time::SystemTime::now().hash(&mut hasher);
                    x = hasher.finish() | 1;
                }
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                state.set(x);
                x
            });
            if r % (random_skip + 1) != 0 {
                return false;
            }
        }
        if i32::from(entry.score).unsigned_abs() > max_abs_cp {
            return false;
        }
        // Check move quietness before is_checked: the quiet test is a cheap
        // bitboard index while is_checked runs full attack generation.  Non-quiet
        // positions are rejected regardless of check status, so we skip the
        // expensive call for them.
        if quiet_only
            && (entry.mv.mtype() != MoveType::Normal
                || entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None)
        {
            return false;
        }
        if entry.pos.is_checked(entry.pos.side_to_move()) {
            return false;
        }
        true
    }
}

const RUNTIME_EVAL_CLAMP: i16 = 2045;

fn phase_normalize_score(score: i16, board: &ChessBoard) -> i16 {
    let mut phase = 0_u32;
    let mut occupied = board.occ();
    let mut index = 0_usize;
    while occupied != 0 {
        let code = (board.pcs[index / 2] >> (4 * (index & 1))) & 0x0f;
        match code & 0x07 {
            1 | 2 => phase += 3,
            3 => phase += 5,
            4 => phase += 10,
            _ => {}
        }
        occupied &= occupied - 1;
        index += 1;
    }
    let scale = (128.0 + phase as f32) / 128.0;
    (f32::from(score.clamp(-RUNTIME_EVAL_CLAMP, RUNTIME_EVAL_CLAMP)) / scale).round() as i16
}

#[derive(Clone)]
struct PhaseNormalizedSfBinpackLoader<T: Fn(&TrainingDataEntry) -> bool> {
    inner: SfBinpackLoader<T>,
}

impl<T> DataLoader<ChessBoard> for PhaseNormalizedSfBinpackLoader<T>
where
    T: Fn(&TrainingDataEntry) -> bool + Clone + Send + Sync + 'static,
{
    fn data_file_paths(&self) -> &[String] {
        self.inner.data_file_paths()
    }

    fn count_positions(&self) -> Option<u64> {
        self.inner.count_positions()
    }

    fn map_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, start_position: usize, mut f: F) {
        self.inner.map_chunks(start_position, |chunk| {
            let mut normalized = Vec::with_capacity(chunk.len());
            normalized.extend(chunk.iter().map(|board| {
                let mut board = *board;
                board.score = phase_normalize_score(board.score, &board);
                board
            }));
            f(&normalized)
        });
    }
}

fn enyo_affine<'a>(
    builder: &'a ModelBuilder,
    id: &str,
    input_size: usize,
    output_size: usize,
    stdev: f32,
) -> Affine<'a> {
    let weights = builder.new_weights(
        &format!("{id}w"),
        Shape::new(output_size, input_size),
        InitSettings::Normal { mean: 0.0, stdev },
    );
    let bias = builder.new_weights(
        &format!("{id}b"),
        Shape::new(output_size, 1),
        InitSettings::Zeroed,
    );
    Affine { weights, bias }
}

fn zero_affine<'a>(
    builder: &'a ModelBuilder,
    id: &str,
    input_size: usize,
    output_size: usize,
) -> Affine<'a> {
    let weights = builder.new_weights(
        &format!("{id}w"),
        Shape::new(output_size, input_size),
        InitSettings::Zeroed,
    );
    let bias = builder.new_weights(
        &format!("{id}b"),
        Shape::new(output_size, 1),
        InitSettings::Zeroed,
    );
    Affine { weights, bias }
}

fn maybe_frozen<'a, T>(builder: &'a ModelBuilder, frozen: bool, mut f: impl FnMut() -> T) -> T {
    if frozen {
        builder.no_grad(|| f())
    } else {
        f()
    }
}

fn freeze_base_input_rows<'a>(
    builder: &'a ModelBuilder,
    mut affine: Affine<'a>,
    base_features: usize,
    total_features: usize,
    hidden: usize,
) -> Affine<'a> {
    let split = hidden * base_features;
    let frozen_base = builder.no_grad(|| {
        affine
            .weights
            .reshape(Shape::new(hidden * total_features, 1))
            .slice_rows(0, split)
    });
    let trainable_xray = affine
        .weights
        .reshape(Shape::new(hidden * total_features, 1))
        .slice_rows(split, hidden * total_features);
    affine.weights = frozen_base
        .concat(trainable_xray)
        .reshape(Shape::new(hidden, total_features));
    let frozen_bias = builder.no_grad(|| affine.bias.slice_rows(0, hidden));
    affine.bias = frozen_bias + affine.bias * 0.0;
    affine
}

#[derive(Clone, Copy, Debug, Default)]
struct EnyoInputs<
    const INPUT_BUCKETS: usize,
    const FEATURE_CHANNELS: usize,
    const FULL_THREATS: bool,
    const SLIDER_XRAY_THREATS: bool,
    const PAWN_PAIRS: bool,
>;

/// Raw legacy 16x12x512 nets predate the configurable Enyo layout.  Their
/// king buckets and friendly-piece channel order are different.
#[derive(Clone, Copy, Default)]
struct LegacyDirectInputs;

#[derive(Clone, Copy, Default)]
struct RecklessInputs;

const RECKLESS_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7,
    8, 8, 8, 8, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
];

impl SparseInputType for RecklessInputs {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        10 * 768 + enyo_threats::RECKLESS_DIMENSIONS + 768
    }

    fn max_active(&self) -> usize {
        64 + enyo_threats::MAX_ACTIVE
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        let factor_base = 10 * 768 + enyo_threats::RECKLESS_DIMENSIONS;
        ChessBucketsMirrored::new(RECKLESS_BUCKET_LAYOUT).map_features(pos, |stm, ntm| {
            f(stm, ntm);
            f(factor_base + stm % 768, factor_base + ntm % 768);
        });
        let threats = enyo_threats::reckless_active_features(pos);
        assert_eq!(threats[0].len(), threats[1].len());
        for i in 0..threats[0].len() {
            f(10 * 768 + threats[0].get(i), 10 * 768 + threats[1].get(i));
        }
    }

    fn shorthand(&self) -> String {
        "reckless-current".to_string()
    }

    fn description(&self) -> String {
        "Reckless current 10-bucket piece plus 66864 threat inputs".to_string()
    }
}

#[derive(Clone, Copy, Default)]
struct RecklessOutputBuckets;

impl OutputBuckets<ChessBoard> for RecklessOutputBuckets {
    const BUCKETS: usize = 8;

    fn bucket(&self, pos: &ChessBoard) -> u8 {
        const LAYOUT: [u8; 33] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4,
            5, 5, 5, 6, 6, 6, 7, 7, 7, 7,
        ];
        LAYOUT[pos.occ().count_ones() as usize]
    }
}

#[rustfmt::skip]
const ENYO_KING_BUCKETS_16: [usize; 64] = [
    15, 15, 14, 14, 14, 14, 15, 15,
    15, 15, 14, 14, 14, 14, 15, 15,
    13, 13, 12, 12, 12, 12, 13, 13,
    13, 13, 12, 12, 12, 12, 13, 13,
    11, 10,  9,  8,  8,  9, 10, 11,
    11, 10,  9,  8,  8,  9, 10, 11,
     7,  6,  5,  4,  4,  5,  6,  7,
     3,  2,  1,  0,  0,  1,  2,  3,
];

#[rustfmt::skip]
const LEGACY_DIRECT_KING_BUCKETS: [usize; 64] = [
    0,  1,  2,  3,  3,  2,  1,  0,
    4,  5,  6,  7,  7,  6,  5,  4,
    8,  9, 10, 11, 11, 10,  9,  8,
    8,  9, 10, 11, 11, 10,  9,  8,
   12, 12, 13, 13, 13, 13, 12, 12,
   12, 12, 13, 13, 13, 13, 12, 12,
   14, 14, 15, 15, 15, 15, 14, 14,
   14, 14, 15, 15, 15, 15, 14, 14,
];

#[rustfmt::skip]
const ENYO_KING_BUCKETS_10: [usize; 64] = [
     9,  9,  8,  8,  8,  8,  9,  9,
     9,  9,  8,  8,  8,  8,  9,  9,
     8,  8,  7,  7,  7,  7,  8,  8,
     8,  8,  7,  7,  7,  7,  8,  8,
     6,  6,  5,  5,  5,  5,  6,  6,
     6,  6,  5,  5,  5,  5,  6,  6,
     4,  3,  3,  2,  2,  3,  3,  4,
     1,  1,  0,  0,  0,  0,  1,  1,
];

#[rustfmt::skip]
const ENYO_KING_BUCKETS_32: [usize; 64] = [
    31, 30, 29, 28, 28, 29, 30, 31,
    27, 26, 25, 24, 24, 25, 26, 27,
    23, 22, 21, 20, 20, 21, 22, 23,
    19, 18, 17, 16, 16, 17, 18, 19,
    15, 14, 13, 12, 12, 13, 14, 15,
    11, 10,  9,  8,  8,  9, 10, 11,
     7,  6,  5,  4,  4,  5,  6,  7,
     3,  2,  1,  0,  0,  1,  2,  3,
];

fn enyo_bucket<const INPUT_BUCKETS: usize>(oriented_king_square: usize) -> usize {
    match INPUT_BUCKETS {
        1 | 2 | 4 | 8 | 16 => ENYO_KING_BUCKETS_16[oriented_king_square] * INPUT_BUCKETS / 16,
        10 => ENYO_KING_BUCKETS_10[oriented_king_square],
        32 => ENYO_KING_BUCKETS_32[oriented_king_square],
        _ => panic!("unsupported Enyo input bucket count: {INPUT_BUCKETS}"),
    }
}

fn enyo_feature<const INPUT_BUCKETS: usize, const FEATURE_CHANNELS: usize>(
    piece: u8,
    sq_berserk: u8,
    king_berserk: u8,
    view: usize,
) -> usize {
    let colour = usize::from(piece & 8 != 0);
    let piece_type = usize::from(piece & 7);
    let piece_code = (piece_type << 1) | colour;
    let king = usize::from(king_berserk);
    let sq = usize::from(sq_berserk);
    let flip = 7 * usize::from((king & 4) == 0);
    let orient = flip ^ (56 * view);
    let op = match FEATURE_CHANNELS {
        11 => {
            if piece_type == 5 {
                10
            } else {
                5 * ((piece_code ^ view) & 1) + piece_type
            }
        }
        12 => 6 * ((piece_code ^ view) & 1) + (piece_code >> 1),
        _ => panic!("unsupported Enyo feature channel count: {FEATURE_CHANNELS}"),
    };
    let ok = orient ^ king;
    let osq = orient ^ sq;
    enyo_bucket::<INPUT_BUCKETS>(ok) * FEATURE_CHANNELS * 64 + op * 64 + osq
}

fn bullet_square_to_enyo_net(square: u8) -> u8 {
    square ^ 56
}

fn legacy_direct_feature(piece: u8, enyo_square: u8, king_square: u8, view: usize) -> usize {
    let colour = usize::from(piece & 8 != 0);
    let piece_type = usize::from(piece & 7);
    let king = usize::from(king_square);
    let bucket = LEGACY_DIRECT_KING_BUCKETS[king ^ (56 * view)];
    let square = usize::from(enyo_square) ^ (56 * view) ^ (7 * usize::from(king & 4 != 0));
    // Legacy stores friendly pieces in channels 6..11.
    let channel = piece_type + 6 * usize::from(colour == view);
    bucket * 12 * 64 + channel * 64 + square
}

impl SparseInputType for LegacyDirectInputs {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize { 16 * 12 * 64 }
    fn max_active(&self) -> usize { 32 }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        let stm_king = pos.our_ksq() ^ 56;
        let ntm_king = pos.opp_ksq();
        for (piece, square) in pos.into_iter() {
            let sq = bullet_square_to_enyo_net(square);
            f(
                legacy_direct_feature(piece, sq, stm_king, 0),
                legacy_direct_feature(piece, sq, ntm_king, 1),
            );
        }
    }

    fn shorthand(&self) -> String { "enyo-legacy-direct".to_string() }
    fn description(&self) -> String {
        "Legacy Enyo 16-bucket, 12-channel direct input layout".to_string()
    }
}

impl<
        const INPUT_BUCKETS: usize,
        const FEATURE_CHANNELS: usize,
        const FULL_THREATS: bool,
        const SLIDER_XRAY_THREATS: bool,
        const PAWN_PAIRS: bool,
    > SparseInputType
    for EnyoInputs<INPUT_BUCKETS, FEATURE_CHANNELS, FULL_THREATS, SLIDER_XRAY_THREATS, PAWN_PAIRS>
{
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        INPUT_BUCKETS * FEATURE_CHANNELS * 64
            + if FULL_THREATS || SLIDER_XRAY_THREATS {
                enyo_threats::DIMENSIONS
            } else {
                0
            }
            + if PAWN_PAIRS { enyo_threats::PAWN_PAIR_DIMENSIONS } else { 0 }
    }

    fn max_active(&self) -> usize {
            32 + if FULL_THREATS || SLIDER_XRAY_THREATS {
                enyo_threats::MAX_ACTIVE
            } else {
                0
            }
            + if PAWN_PAIRS { enyo_threats::MAX_PAWN_PAIR_ACTIVE } else { 0 }
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let stm_king = pos.our_ksq() ^ 56;
        let ntm_king = pos.opp_ksq();
        for (piece, square) in pos.into_iter() {
            let sq = bullet_square_to_enyo_net(square);
            f(
                enyo_feature::<INPUT_BUCKETS, FEATURE_CHANNELS>(piece, sq, stm_king, 0),
                enyo_feature::<INPUT_BUCKETS, FEATURE_CHANNELS>(piece, sq, ntm_king, 1),
            );
        }
        if FULL_THREATS || SLIDER_XRAY_THREATS {
            let base = INPUT_BUCKETS * FEATURE_CHANNELS * 64;
            let threats = if SLIDER_XRAY_THREATS {
                enyo_threats::slider_xray_active_features(pos)
            } else {
                enyo_threats::active_features(pos)
            };
            assert_eq!(
                threats[0].len(),
                threats[1].len(),
                "FullThreats perspective feature counts differ",
            );
            for i in 0..threats[0].len() {
                f(base + threats[0].get(i), base + threats[1].get(i));
            }
        }
        if PAWN_PAIRS {
            let base = INPUT_BUCKETS * FEATURE_CHANNELS * 64;
            let pairs = enyo_threats::pawn_pair_active_features(pos);
            for i in 0..pairs[0].len() {
                f(base + pairs[0].get(i), base + pairs[1].get(i));
            }
        }
    }

    fn shorthand(&self) -> String {
        format!("enyo-{INPUT_BUCKETS}kb-{FEATURE_CHANNELS}ch")
    }

    fn description(&self) -> String {
        format!("Enyo {INPUT_BUCKETS}-king-bucket {FEATURE_CHANNELS}-channel exported NNUE inputs")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn stm_feature(piece: u8, square: u8, own_king: u8) -> usize {
        enyo_feature::<16, 12>(piece, bullet_square_to_enyo_net(square), own_king ^ 56, 0)
    }

    fn ntm_feature(piece: u8, square: u8, opp_king: u8) -> usize {
        enyo_feature::<16, 12>(piece, bullet_square_to_enyo_net(square), opp_king ^ 56, 1)
    }

    #[test]
    fn enyo_inputs_match_runtime_feature_indices() {
        assert_eq!(bullet_square_to_enyo_net(12), 52); // e2, a1=0 -> a8=0
        assert_eq!(stm_feature(0, 12, 4), 52); // white pawn e2, white view
        assert_eq!(ntm_feature(0, 12, 60), 396); // white pawn e2, black view
        assert_eq!(stm_feature(8, 52, 4), 396); // black pawn e7, white view
        assert_eq!(ntm_feature(8, 52, 60), 52); // black pawn e7, black view
    }

    #[test]
    fn ten_bucket_layout_uses_every_enyo_bucket() {
        let mut used = [false; 10];
        for square in 0..64 {
            let bucket = enyo_bucket::<10>(square);
            assert_eq!(bucket, ENYO_KING_BUCKETS_10[square]);
            used[bucket] = true;
        }
        assert!(used.into_iter().all(|value| value));
    }

    #[test]
    fn bucketed_affine_export_is_bucket_then_input_then_output() {
        // Bullet stores affine weights input-major across every output:
        // [input][bucket][output]. Enyo's full Reckless heads require
        // [bucket][input][output].
        let weights = (0..24).map(|value| value as f32).collect::<Vec<_>>();
        assert_eq!(
            bucketed_input_major(&weights, 3, 4, 2),
            vec![
                0.0, 1.0, 2.0, 3.0,
                8.0, 9.0, 10.0, 11.0,
                16.0, 17.0, 18.0, 19.0,
                4.0, 5.0, 6.0, 7.0,
                12.0, 13.0, 14.0, 15.0,
                20.0, 21.0, 22.0, 23.0,
            ]
        );
    }

    #[test]
    fn seeded_initial_weights_are_reproducible_and_seed_sensitive() {
        let dir = env::temp_dir().join(format!("enyo-seeded-init-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create seeded-init test directory");
        let first = dir.join("first.bin");
        let same = dir.join("same.bin");
        let different = dir.join("different.bin");
        for (path, seed) in [(&first, 17), (&same, 17), (&different, 18)] {
            write_seeded_enyo_weights(
                path, seed, 24, 12, 8, 4, 2, true, false, false, false, false, 8.0, 1.0,
            )
            .expect("write seeded weights");
        }
        let first_bytes = fs::read(&first).expect("read first seeded weights");
        assert_eq!(first_bytes, fs::read(&same).expect("read repeated seeded weights"));
        assert_ne!(
            first_bytes,
            fs::read(&different).expect("read different seeded weights")
        );
        fs::remove_dir_all(&dir).expect("remove seeded-init test directory");
    }
}

#[allow(clippy::too_many_arguments)]
fn train_enyo<
    const INPUT_BUCKETS: usize,
    const FEATURE_CHANNELS: usize,
    const OUTPUT_BUCKETS: usize,
    const FULL_THREATS: bool,
    const SLIDER_XRAY_THREATS: bool,
    const PAWN_PAIRS: bool,
    const FULL_HEADS: bool,
    const MIXED_ACTIVATION: bool,
    const L2_OUTPUT_SKIP: bool,
>(
    dataset: String,
    output: String,
    net_id: String,
    hidden: usize,
    l2_size: usize,
    batch_size: usize,
    batches_per_superbatch: usize,
    start_superbatch: usize,
    end_superbatch: usize,
    lr_superbatches: usize,
    threads: usize,
    wdl_proportion: f32,
    initial_lr: f32,
    final_lr: f32,
    l0_stdev: f32,
    l1_stdev: f32,
    l1_export_scale: f32,
    input_factoriser: bool,
    eval_scale: f32,
    save_rate: usize,
    trainable: String,
    weight_decay: f32,
    activation_l1: f32,
    psqt_residual: bool,
) {
    if !matches!(hidden, 512 | 768 | 1024) || l2_size != 16 {
        panic!("Enyo mode supports hidden=512, 768, or 1024 with l2=16");
    }
    if !matches!(INPUT_BUCKETS, 1 | 2 | 4 | 8 | 10 | 16 | 32) {
        panic!("Enyo mode supports only 1, 2, 4, 8, 10, 16, or 32 input king buckets");
    }
    if !matches!(FEATURE_CHANNELS, 11 | 12) {
        panic!("Enyo mode supports only 11 or 12 feature channels");
    }
    if FEATURE_CHANNELS == 11 && !matches!(INPUT_BUCKETS, 10 | 16 | 32) {
        panic!("11-channel Enyo mode requires 10, 16, or 32 input king buckets");
    }
    if !matches!(OUTPUT_BUCKETS, 1 | 2 | 4 | 8) {
        panic!("Enyo mode supports only 1, 2, 4, or 8 output buckets");
    }
    if FULL_HEADS && OUTPUT_BUCKETS == 1 {
        panic!("full-head Enyo mode requires more than one output bucket");
    }
    if FULL_THREATS && SLIDER_XRAY_THREATS {
        panic!("FullThreats and slider x-ray threats are mutually exclusive");
    }
    let threat_features = FULL_THREATS || SLIDER_XRAY_THREATS;
    if threat_features && PAWN_PAIRS {
        panic!("FullThreats and pawn-pair inputs are separate architectures");
    }
    let extension_features = if threat_features {
        enyo_threats::DIMENSIONS
    } else if PAWN_PAIRS {
        enyo_threats::PAWN_PAIR_DIMENSIONS
    } else {
        0
    };
    if L2_OUTPUT_SKIP && (!MIXED_ACTIVATION || OUTPUT_BUCKETS != 8) {
        panic!("L2-output skip requires the mixed-activation 8-bucket architecture");
    }
    if psqt_residual && (MIXED_ACTIVATION || FULL_HEADS || threat_features || OUTPUT_BUCKETS != 8) {
        panic!("PSQT residual requires the shared-head 8-bucket base architecture");
    }
    if start_superbatch == 0 || start_superbatch > end_superbatch {
        panic!("invalid superbatch range {start_superbatch}..={end_superbatch}");
    }
    if lr_superbatches < end_superbatch {
        panic!(
            "LR schedule ends at superbatch {lr_superbatches}, before training ends at {end_superbatch}"
        );
    }
    if !activation_l1.is_finite() || activation_l1 < 0.0 {
        panic!("activation_l1 must be finite and non-negative");
    }

    println!("mode=enyo");
    println!("dataset={dataset}");
    println!("output={output}");
    println!("net_id={net_id}");
    println!("hidden={hidden} l2={l2_size}");
    println!("enyo_input_buckets={INPUT_BUCKETS}");
    println!("enyo_feature_channels={FEATURE_CHANNELS}");
    println!("enyo_output_buckets={OUTPUT_BUCKETS}");
    println!("enyo_full_threats={FULL_THREATS}");
    println!("enyo_slider_xray_threats={SLIDER_XRAY_THREATS}");
    println!("enyo_full_heads={FULL_HEADS}");
    println!("enyo_mixed_activation={MIXED_ACTIVATION}");
    println!("enyo_l2_output_skip={L2_OUTPUT_SKIP}");
    println!("enyo_psqt_residual={psqt_residual}");
    println!("enyo_l0_stdev={l0_stdev} enyo_l1_stdev={l1_stdev}");
    println!("enyo_l1_export_scale={l1_export_scale}");
    println!("enyo_input_factoriser={input_factoriser}");
    println!("enyo_l0_export_scale=1");
    println!("eval_scale={eval_scale}");
    println!("save_rate={save_rate}");
    println!("trainable={trainable}");
    println!("weight_decay={weight_decay}");
    println!("activation_l1={activation_l1}");
    println!(
        "batch_size={batch_size} batches_per_superbatch={batches_per_superbatch} \
         start_superbatch={start_superbatch} end_superbatch={end_superbatch} \
         lr_superbatches={lr_superbatches}"
    );

    if !matches!(
        trainable.as_str(),
        "all"
            | "input"
            | "xray-only"
            | "threat-only"
            | "dense-head"
            | "float-head"
            | "output"
            | "frozen-output"
            | "squared-branch"
            | "psqt"
    ) {
        panic!("unsupported trainable mode: {trainable}");
    }
    let train_input = trainable == "all"
        || trainable == "input"
        || trainable == "xray-only"
        || trainable == "threat-only"
        || trainable == "frozen-output";
    if trainable == "xray-only" && !SLIDER_XRAY_THREATS {
        panic!("xray-only requires slider x-ray threat features");
    }
    if trainable == "threat-only" && !FULL_THREATS {
        panic!("threat-only requires FullThreats features");
    }
    let extension_only = trainable == "xray-only" || trainable == "threat-only";
    let train_l1 = trainable == "all" || trainable == "dense-head" || trainable == "frozen-output";
    let train_l2 = trainable == "all"
        || trainable == "dense-head"
        || trainable == "float-head"
        || trainable == "frozen-output";
    let train_l3 = trainable == "all"
        || trainable == "dense-head"
        || trainable == "float-head"
        || trainable == "output";
    let train_squared = MIXED_ACTIVATION
        && (trainable == "all" || trainable == "squared-branch");
    if trainable == "squared-branch" && !MIXED_ACTIVATION {
        panic!("squared-branch requires mixed activation");
    }
    let train_psqt = psqt_residual && (trainable == "all" || trainable == "psqt");
    if trainable == "psqt" && !psqt_residual {
        panic!("psqt trainable mode requires PSQT residual architecture");
    }
    if activation_l1 > 0.0 && !train_input {
        panic!("activation_l1 requires a trainable input layer");
    }
    let init_weights = env_string("ENYO_BULLET_INIT_WEIGHTS", "");
    let resume_checkpoint = env_string("ENYO_BULLET_RESUME_CHECKPOINT", "");
    let init_seed = env::var("ENYO_BULLET_INIT_SEED")
        .ok()
        .map(|value| value.parse::<u64>().expect("invalid ENYO_BULLET_INIT_SEED"));
    let export_init_only = env_parse("ENYO_BULLET_EXPORT_INIT_ONLY", 0usize) != 0;
    // Integer dense layers: the L1 output becomes a1 = clamp(acc >> shift, 0, 127)
    // and the L2 output a2 = clamp(sum >> 6, 0, 127), with L2 weights and
    // biases on a 1/64 grid. Everything the engine computes after the int8 L1
    // product is then integer, so every SIMD path gives the same eval.
    let integer_dense = env_parse("ENYO_BULLET_ENYO_INTEGER_DENSE", 0usize) != 0;
    let int_l1_shift = env_parse("ENYO_BULLET_ENYO_INT_L1_SHIFT", 6usize);
    // L2-output shift: a2 = clamp(L2 sum >> int_l2_shift, 0, 127) on the engine
    // side, i.e. 2^(6 - int_l2_shift) integer steps per trained unit.
    let int_l2_shift = env_parse("ENYO_BULLET_ENYO_INT_L2_SHIFT", 6usize);
    if integer_dense && int_l2_shift > 6 {
        panic!("int_l2_shift must be 0..=6");
    }
    let int_l2_steps = (1u32 << (6 - int_l2_shift.min(6))) as f32;
    if integer_dense {
        if !(MIXED_ACTIVATION && L2_OUTPUT_SKIP && !FULL_HEADS) {
            panic!("integer_dense requires the shared-head mixed-activation L2-skip layout");
        }
        if l1_export_scale != 1.0 {
            panic!("integer_dense requires l1_export_scale=1");
        }
        if int_l1_shift > 12 {
            panic!("int_l1_shift must be 0..=12");
        }
    }
    println!("enyo_integer_dense={integer_dense} enyo_int_l1_shift={int_l1_shift} enyo_int_l2_shift={int_l2_shift}");
    let int_l1_divisor = (1u32 << int_l1_shift) as f32;

    macro_rules! l0w_format {
        () => {
            if input_factoriser {
                SavedFormat::id("l0w")
                    .transform(|store, weights| {
                        let factoriser: Vec<_> = store
                            .get("l0f")
                            .values
                            .f32()
                            .repeat(INPUT_BUCKETS);
                        weights
                            .into_iter()
                            .enumerate()
                            .map(|(index, value)| value + factoriser.get(index).copied().unwrap_or(0.0))
                            .collect()
                    })
                    .round()
                    .quantise::<i16>(1)
            } else {
                SavedFormat::id("l0w").round().quantise::<i16>(1)
            }
        };
    }

    macro_rules! base_trainer {
        () => {
            if MIXED_ACTIVATION && L2_OUTPUT_SKIP {
                ValueTrainerBuilder::default()
                    .dual_perspective()
                    .optimiser(AdamW)
                    .inputs(EnyoInputs::<INPUT_BUCKETS, FEATURE_CHANNELS, FULL_THREATS, SLIDER_XRAY_THREATS, PAWN_PAIRS>)
                    .save_format(&[
                        l0w_format!(),
                        SavedFormat::id("l0b").round().quantise::<i16>(1),
                        SavedFormat::id("l1w").transpose().round().quantise::<i8>(l1_export_scale as i16),
                        SavedFormat::id("l1b").round().quantise::<i32>(l1_export_scale as i32),
                        // integer_dense stores integer-valued floats: L2 on the 1/64
                        // grid, output and skip in 1/16 of the eval*32 units.
                        SavedFormat::id("l2w").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * 64.0).round() } else { w / l1_export_scale }).collect()
                        }),
                        SavedFormat::id("l2b").transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * 64.0).round() } else { w }).collect()
                        }),
                        SavedFormat::id("l2sw").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * 64.0).round() } else { w / l1_export_scale }).collect()
                        }),
                        SavedFormat::id("l2sb").transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * 64.0).round() } else { w }).collect()
                        }),
                        SavedFormat::id("l3w").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * eval_scale * 32.0 * 16.0).round() } else { w * eval_scale * 32.0 }).collect()
                        }),
                        SavedFormat::id("l3b").transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * eval_scale * 32.0 * 16.0 * int_l2_steps).round() } else { w * eval_scale * 32.0 }).collect()
                        }),
                        SavedFormat::id("l2skipw").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| if integer_dense { (w * eval_scale * 32.0 * 16.0 * int_l2_steps / 127.0).round() } else { w * eval_scale * 32.0 }).collect()
                        }),
                    ])
            } else if MIXED_ACTIVATION {
                ValueTrainerBuilder::default()
                    .dual_perspective()
                    .optimiser(AdamW)
                    .inputs(EnyoInputs::<INPUT_BUCKETS, FEATURE_CHANNELS, FULL_THREATS, SLIDER_XRAY_THREATS, PAWN_PAIRS>)
                    .save_format(&[
                        l0w_format!(),
                        SavedFormat::id("l0b").round().quantise::<i16>(1),
                        SavedFormat::id("l1w").transpose().round().quantise::<i8>(l1_export_scale as i16),
                        SavedFormat::id("l1b").round().quantise::<i32>(l1_export_scale as i32),
                        SavedFormat::id("l2w").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| w / l1_export_scale).collect()
                        }),
                        SavedFormat::id("l2b"),
                        SavedFormat::id("l2sw").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| w / l1_export_scale).collect()
                        }),
                        SavedFormat::id("l2sb"),
                        SavedFormat::id("l3w").transpose().transform(move |_store, weights| {
                            weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                        }),
                        SavedFormat::id("l3b").transform(move |_store, weights| {
                            weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                        }),
                    ])
            } else if psqt_residual {
                ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(EnyoInputs::<INPUT_BUCKETS, FEATURE_CHANNELS, FULL_THREATS, SLIDER_XRAY_THREATS, PAWN_PAIRS>)
                .save_format(&[
                    l0w_format!(),
                    SavedFormat::id("l0b").round().quantise::<i16>(1),
                    SavedFormat::id("l1w").transpose().round().quantise::<i8>(l1_export_scale as i16),
                    SavedFormat::id("l1b").round().quantise::<i32>(l1_export_scale as i32),
                    SavedFormat::id("l2w").transpose().transform(move |_store, weights| {
                        weights.into_iter().map(|w| w / l1_export_scale).collect()
                    }),
                    SavedFormat::id("l2b"),
                    SavedFormat::id("l3w").transpose().transform(move |_store, weights| {
                        weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                    }),
                    SavedFormat::id("l3b").transform(move |_store, weights| {
                        weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                    }),
                    SavedFormat::id("psqtw").transpose().transform(move |_store, weights| {
                        weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                    }),
                    SavedFormat::id("psqtb").transform(move |_store, weights| {
                        weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                    }),
                ])
            } else {
                ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(EnyoInputs::<INPUT_BUCKETS, FEATURE_CHANNELS, FULL_THREATS, SLIDER_XRAY_THREATS, PAWN_PAIRS>)
                .save_format(&[
                    l0w_format!(),
                    SavedFormat::id("l0b").round().quantise::<i16>(1),
                    SavedFormat::id("l1w")
                        .transpose()
                        .round()
                        .quantise::<i8>(l1_export_scale as i16),
                    SavedFormat::id("l1b")
                        .round()
                        .quantise::<i32>(l1_export_scale as i32),
                    SavedFormat::id("l2w")
                        .transpose()
                        .transform(move |_store, weights| {
                            weights.into_iter().map(|w| w / l1_export_scale).collect()
                        }),
                    SavedFormat::id("l2b"),
                    SavedFormat::id("l3w")
                        .transpose()
                        .transform(move |_store, weights| {
                            weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                        }),
                    SavedFormat::id("l3b").transform(move |_store, weights| {
                        weights.into_iter().map(|w| w * eval_scale * 32.0).collect()
                    }),
                ])
            }
        };
    }

    macro_rules! enyo_forward {
        ($builder:expr, $stm_inputs:expr, $ntm_inputs:expr) => {{
            let mut l0 = maybe_frozen($builder, !train_input, || {
                enyo_affine(
                    $builder,
                    "l0",
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + extension_features,
                    hidden,
                    l0_stdev,
                )
            });
            if extension_only {
                l0 = freeze_base_input_rows(
                    $builder,
                    l0,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + enyo_threats::DIMENSIONS,
                    hidden,
                );
            }
            if input_factoriser {
                let l0f = maybe_frozen($builder, !train_input || extension_only, || {
                    $builder.new_weights(
                        "l0f",
                        Shape::new(hidden, FEATURE_CHANNELS * 64),
                        InitSettings::Zeroed,
                    )
                });
                let mut factoriser = l0f.repeat(INPUT_BUCKETS).reshape(Shape::new(
                    hidden * INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                    1,
                ));
                if extension_features != 0 {
                    let threat_padding = maybe_frozen($builder, true, || {
                        $builder.new_weights(
                            "l0tf",
                            Shape::new(hidden * extension_features, 1),
                            InitSettings::Zeroed,
                        )
                    });
                    factoriser = factoriser.concat(threat_padding);
                }
                l0.weights = l0.weights + factoriser.reshape(Shape::new(
                    hidden,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + extension_features,
                ));
            }
            l0.weights = l0.weights.faux_quantise(1.0, true);
            l0.bias = l0.bias.faux_quantise(1.0, true);

            let mut l1 = maybe_frozen($builder, !train_l1, || {
                enyo_affine($builder, "l1", 2 * hidden, l2_size, l1_stdev)
            });
            l1.weights = l1.weights.faux_quantise(l1_export_scale, true);
            l1.bias = l1.bias.faux_quantise(l1_export_scale, true);
            let l2 = maybe_frozen($builder, !train_l2, || {
                $builder.new_affine("l2", l2_size, 32)
            });
            let l2s = if MIXED_ACTIVATION {
                let weights = maybe_frozen($builder, !train_squared, || {
                    $builder.new_weights("l2sw", Shape::new(32, l2_size), InitSettings::Zeroed)
                });
                let bias = maybe_frozen($builder, !train_squared, || {
                    $builder.new_weights("l2sb", Shape::new(32, 1), InitSettings::Zeroed)
                });
                Some(Affine { weights, bias })
            } else {
                None
            };
            let l3 = maybe_frozen($builder, !train_l3, || {
                $builder.new_affine("l3", 32, OUTPUT_BUCKETS)
            });
            let l2skip = if L2_OUTPUT_SKIP {
                Some(maybe_frozen($builder, !train_l3, || {
                    $builder.new_weights("l2skipw", Shape::new(OUTPUT_BUCKETS, l2_size), InitSettings::Zeroed)
                }))
            } else {
                None
            };
            let psqt = if psqt_residual {
                Some(maybe_frozen($builder, !train_psqt, || {
                    zero_affine(
                        $builder,
                        "psqt",
                        INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                        OUTPUT_BUCKETS,
                    )
                }))
            } else {
                None
            };

            let stm_hidden = (l0.forward($stm_inputs).max(0.0).min(127.0 * 32.0) / 32.0)
                .faux_quantise(1.0, false);
            let ntm_hidden = (l0.forward($ntm_inputs).max(0.0).min(127.0 * 32.0) / 32.0)
                .faux_quantise(1.0, false);
            let activation_penalty = if activation_l1 > 0.0 {
                Some(
                    (stm_hidden.reduce_sum_rows() + ntm_hidden.reduce_sum_rows())
                        * (activation_l1 / (2.0 * hidden as f32)),
                )
            } else {
                None
            };
            let x0 = stm_hidden.concat(ntm_hidden);
            let x1_pre = l1.forward(x0);
            let x1 = x1_pre.relu();
            let x2_pre = if let Some(l2s) = l2s {
                let clipped = x1_pre.max(0.0).min(127.0);
                let squared = clipped.abs_pow(2.0) / 127.0;
                l2.forward(x1) + l2s.forward(squared)
            } else {
                l2.forward(x1)
            };
            let x2 = x2_pre.relu();
            let output = if let Some(l2skip) = l2skip {
                let skip_input = x1.max(0.0).min(127.0) / 127.0;
                l3.forward(x2) + l2skip.matmul(skip_input)
            } else {
                l3.forward(x2)
            };
            let output = if let Some(psqt) = psqt {
                output + psqt.forward($stm_inputs) - psqt.forward($ntm_inputs)
            } else {
                output
            };
            (output, activation_penalty)
        }};
        ($builder:expr, $stm_inputs:expr, $ntm_inputs:expr, $output_buckets:expr) => {{
            let mut l0 = maybe_frozen($builder, !train_input, || {
                enyo_affine(
                    $builder,
                    "l0",
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + extension_features,
                    hidden,
                    l0_stdev,
                )
            });
            if extension_only {
                l0 = freeze_base_input_rows(
                    $builder,
                    l0,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + enyo_threats::DIMENSIONS,
                    hidden,
                );
            }
            if input_factoriser {
                let l0f = maybe_frozen($builder, !train_input || extension_only, || {
                    $builder.new_weights(
                        "l0f",
                        Shape::new(hidden, FEATURE_CHANNELS * 64),
                        InitSettings::Zeroed,
                    )
                });
                let mut factoriser = l0f.repeat(INPUT_BUCKETS).reshape(Shape::new(
                    hidden * INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                    1,
                ));
                if extension_features != 0 {
                    let threat_padding = maybe_frozen($builder, true, || {
                        $builder.new_weights(
                            "l0tf",
                            Shape::new(hidden * extension_features, 1),
                            InitSettings::Zeroed,
                        )
                    });
                    factoriser = factoriser.concat(threat_padding);
                }
                l0.weights = l0.weights + factoriser.reshape(Shape::new(
                    hidden,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + extension_features,
                ));
            }
            l0.weights = l0.weights.faux_quantise(1.0, true);
            l0.bias = l0.bias.faux_quantise(1.0, true);

            let head_count = if FULL_HEADS { OUTPUT_BUCKETS } else { 1 };
            let mut l1 = maybe_frozen($builder, !train_l1, || {
                enyo_affine($builder, "l1", 2 * hidden, head_count * l2_size, l1_stdev)
            });
            l1.weights = l1.weights.faux_quantise(l1_export_scale, true);
            l1.bias = l1.bias.faux_quantise(l1_export_scale, true);
            let mut l2 = maybe_frozen($builder, !train_l2, || {
                $builder.new_affine("l2", l2_size, head_count * 32)
            });
            if integer_dense {
                l2.weights = l2.weights.faux_quantise(64.0, true);
                l2.bias = l2.bias.faux_quantise(64.0, true);
            }
            let l2s = if MIXED_ACTIVATION {
                let weights = maybe_frozen($builder, !train_squared, || {
                    $builder.new_weights("l2sw", Shape::new(head_count * 32, l2_size), InitSettings::Zeroed)
                });
                let bias = maybe_frozen($builder, !train_squared, || {
                    $builder.new_weights("l2sb", Shape::new(head_count * 32, 1), InitSettings::Zeroed)
                });
                let (weights, bias) = if integer_dense {
                    (weights.faux_quantise(64.0, true), bias.faux_quantise(64.0, true))
                } else {
                    (weights, bias)
                };
                Some(Affine { weights, bias })
            } else {
                None
            };
            let l3 = maybe_frozen($builder, !train_l3, || {
                $builder.new_affine("l3", 32, OUTPUT_BUCKETS)
            });
            let l2skip = if L2_OUTPUT_SKIP {
                Some(maybe_frozen($builder, !train_l3, || {
                    $builder.new_weights("l2skipw", Shape::new(OUTPUT_BUCKETS, l2_size), InitSettings::Zeroed)
                }))
            } else {
                None
            };
            let psqt = if psqt_residual {
                Some(maybe_frozen($builder, !train_psqt, || {
                    zero_affine(
                        $builder,
                        "psqt",
                        INPUT_BUCKETS * FEATURE_CHANNELS * 64,
                        OUTPUT_BUCKETS,
                    )
                }))
            } else {
                None
            };

            let stm_hidden = (l0.forward($stm_inputs).max(0.0).min(127.0 * 32.0) / 32.0)
                .faux_quantise(1.0, false);
            let ntm_hidden = (l0.forward($ntm_inputs).max(0.0).min(127.0 * 32.0) / 32.0)
                .faux_quantise(1.0, false);
            let activation_penalty = if activation_l1 > 0.0 {
                Some(
                    (stm_hidden.reduce_sum_rows() + ntm_hidden.reduce_sum_rows())
                        * (activation_l1 / (2.0 * hidden as f32)),
                )
            } else {
                None
            };
            let x0 = stm_hidden.concat(ntm_hidden);
            let x1_pre = if FULL_HEADS {
                l1.forward(x0).select($output_buckets)
            } else {
                l1.forward(x0)
            };
            let x1 = if integer_dense {
                (x1_pre / int_l1_divisor).max(0.0).min(127.0).faux_quantise(1.0, false)
            } else {
                x1_pre.relu()
            };
            let x2_linear = if FULL_HEADS {
                l2.forward(x1).select($output_buckets)
            } else {
                l2.forward(x1)
            };
            let x2_pre = if let Some(l2s) = l2s {
                let squared = if integer_dense {
                    (x1.abs_pow(2.0) / 128.0).faux_quantise(1.0, false)
                } else {
                    x1_pre.max(0.0).min(127.0).abs_pow(2.0) / 127.0
                };
                let x2_squared = if FULL_HEADS {
                    l2s.forward(squared).select($output_buckets)
                } else {
                    l2s.forward(squared)
                };
                x2_linear + x2_squared
            } else {
                x2_linear
            };
            let x2 = if integer_dense {
                (x2_pre * int_l2_steps).max(0.0).min(127.0).faux_quantise(1.0, false) / int_l2_steps
            } else {
                x2_pre.relu()
            };
            let output = if let Some(l2skip) = l2skip {
                let skip_input = if integer_dense {
                    x1 / 127.0
                } else {
                    x1.max(0.0).min(127.0) / 127.0
                };
                (l3.forward(x2) + l2skip.matmul(skip_input)).select($output_buckets)
            } else {
                l3.forward(x2).select($output_buckets)
            };
            let output = if let Some(psqt) = psqt {
                output + (psqt.forward($stm_inputs) - psqt.forward($ntm_inputs))
                    .select($output_buckets)
            } else {
                output
            };
            (output, activation_penalty)
        }};
    }

    macro_rules! run_trainer {
        ($trainer:expr) => {{
            let mut trainer = $trainer;

            let open_params = AdamWParams {
                decay: weight_decay,
                beta1: 0.95,
                max_weight: 1.0e9,
                min_weight: -1.0e9,
                ..Default::default()
            };
            trainer.optimiser.set_params(open_params);
            if train_input {
                trainer.optimiser.set_params_for_weight(
                    "l0w",
                    AdamWParams {
                        decay: weight_decay,
                        beta1: 0.95,
                        // Enyo stores accumulator weights as int16. Existing Enyo nets
                        // legitimately contain values outside the older +/-4095 guard;
                        // clamping there corrupts the first exported Bullet checkpoint.
                        max_weight: f32::from(i16::MAX),
                        min_weight: f32::from(i16::MIN),
                        ..Default::default()
                    },
                );
                trainer.optimiser.set_params_for_weight(
                    "l0b",
                    AdamWParams {
                        decay: weight_decay,
                        beta1: 0.95,
                        max_weight: f32::from(i16::MAX),
                        min_weight: f32::from(i16::MIN),
                        ..Default::default()
                    },
                );
                if input_factoriser {
                    trainer.optimiser.set_params_for_weight(
                        "l0f",
                        AdamWParams {
                            decay: weight_decay,
                            beta1: 0.95,
                            max_weight: f32::from(i16::MAX),
                            min_weight: f32::from(i16::MIN),
                            ..Default::default()
                        },
                    );
                }
            }
            if integer_dense {
                for (id, trainable) in [("l2w", train_l2), ("l2sw", train_squared)] {
                    if trainable {
                        trainer.optimiser.set_params_for_weight(
                            id,
                            AdamWParams {
                                decay: weight_decay,
                                beta1: 0.95,
                                max_weight: 127.0 / 64.0,
                                min_weight: -128.0 / 64.0,
                                ..Default::default()
                            },
                        );
                    }
                }
            }
            if train_l1 {
                trainer.optimiser.set_params_for_weight(
                    "l1w",
                    AdamWParams {
                        decay: weight_decay,
                        beta1: 0.95,
                        max_weight: 127.0 / l1_export_scale,
                        min_weight: -128.0 / l1_export_scale,
                        ..Default::default()
                    },
                );
            }

            if !resume_checkpoint.is_empty() {
                if !init_weights.is_empty() {
                    panic!("checkpoint resume and initial weights are mutually exclusive");
                }
                trainer.load_from_checkpoint(&resume_checkpoint);
                println!("loaded_checkpoint={resume_checkpoint}");
            } else if !init_weights.is_empty() {
                trainer
                    .optimiser
                    .load_weights_from_file(&init_weights)
                    .expect("failed to load initial Bullet weights");
                println!("loaded_init_weights={init_weights}");
                trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
                if export_init_only {
                    println!("export_init_only=1");
                    return;
                }
            } else if let Some(seed) = init_seed {
                let seeded_path = Path::new(&output).join(format!("{net_id}-seeded-init.bin"));
                write_seeded_enyo_weights(
                    &seeded_path,
                    seed,
                    INPUT_BUCKETS * FEATURE_CHANNELS * 64 + extension_features,
                    FEATURE_CHANNELS,
                    hidden,
                    l2_size,
                    OUTPUT_BUCKETS,
                    input_factoriser,
                    FULL_HEADS,
                    MIXED_ACTIVATION,
                    psqt_residual,
                    L2_OUTPUT_SKIP,
                    l0_stdev,
                    l1_stdev,
                )
                .expect("failed to write deterministic initial weights");
                trainer
                    .optimiser
                    .load_weights_from_file(seeded_path.to_str().expect("UTF-8 init path"))
                    .expect("failed to load deterministic initial weights");
                println!("loaded_init_seed={seed}");
                trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
                if export_init_only {
                    println!("export_init_only=1");
                    return;
                }
            } else if export_init_only {
                panic!(
                    "ENYO_BULLET_EXPORT_INIT_ONLY requires ENYO_BULLET_INIT_WEIGHTS or ENYO_BULLET_INIT_SEED"
                );
            }

            let schedule = TrainingSchedule {
                net_id,
                eval_scale,
                steps: TrainingSteps {
                    batch_size,
                    batches_per_superbatch,
                    start_superbatch,
                    end_superbatch,
                },
                wdl_scheduler: wdl::ConstantWDL {
                    value: wdl_proportion,
                },
                lr_scheduler: enyo_lr(initial_lr, final_lr, lr_superbatches),
                save_rate,
            };

            let settings = LocalSettings {
                threads,
                test_set: None,
                output_directory: &output,
                batch_queue_size: 16,
            };

            let loader = env_string("ENYO_BULLET_LOADER", "direct");
            let paths = dataset_paths(&dataset);
            let path_refs = paths.iter().map(String::as_str).collect::<Vec<_>>();
            match loader.as_str() {
                "direct" => {
                    let dataloader = DirectSequentialDataLoader::new(&path_refs);
                    run_trainer(&mut trainer, &schedule, &settings, &dataloader);
                }
                "sfbinpack" => {
                    let buffer_mb = env_parse("ENYO_BULLET_SFBINPACK_BUFFER_MB", 1024usize);
                    let dataloader = PhaseNormalizedSfBinpackLoader {
                        inner: if env_parse("ENYO_BULLET_SFBINPACK_INTERLEAVE", 0usize) != 0 {
                            SfBinpackLoader::new_interleaved(
                                &path_refs,
                                buffer_mb,
                                threads,
                                make_sfbinpack_filter(),
                            )
                        } else {
                            SfBinpackLoader::new_concat_multiple(
                                &path_refs,
                                buffer_mb,
                                threads,
                                make_sfbinpack_filter(),
                            )
                        },
                    };
                    run_trainer(&mut trainer, &schedule, &settings, &dataloader);
                }
                _ => panic!("unsupported ENYO_BULLET_LOADER={loader}"),
            }
        }};
    }

    if OUTPUT_BUCKETS == 1 {
        run_trainer!(
            base_trainer!().build_custom(|builder, (stm_inputs, ntm_inputs), target| {
                let (output, activation_penalty) = enyo_forward!(builder, stm_inputs, ntm_inputs);
                let base_loss = output.sigmoid().power_error(target, 3.0);
                let loss = match activation_penalty {
                    Some(ap) => base_loss + ap,
                    None => base_loss,
                };
                (output, loss)
            })
        );
    } else {
        run_trainer!(base_trainer!()
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .build_custom(
                |builder, (stm_inputs, ntm_inputs, output_buckets), target| {
                    let (output, activation_penalty) =
                        enyo_forward!(builder, stm_inputs, ntm_inputs, output_buckets);
                    let base_loss = output.sigmoid().power_error(target, 3.0);
                    let loss = match activation_penalty {
                        Some(ap) => base_loss + ap,
                        None => base_loss,
                    };
                    (output, loss)
                }
            ));
    }
}

// The original Enyo/Rice topology is deliberately kept separate from the
// native Enyo dense tail: two 512-wide clipped-ReLU accumulators feed one
// direct output.  The exported layout is the established raw legacy format
// consumed by NNUE::Net, so it must not be padded to the 1024-wide native
// runtime layout.
#[allow(clippy::too_many_arguments)]
fn train_legacy_direct(
    dataset: String,
    output: String,
    net_id: String,
    hidden: usize,
    batch_size: usize,
    batches_per_superbatch: usize,
    start_superbatch: usize,
    end_superbatch: usize,
    lr_superbatches: usize,
    threads: usize,
    wdl_proportion: f32,
    initial_lr: f32,
    final_lr: f32,
    l0_stdev: f32,
    l1_stdev: f32,
    eval_scale: f32,
    save_rate: usize,
    trainable: String,
    weight_decay: f32,
) {
    const INPUT_BUCKETS: usize = 16;
    const FEATURE_CHANNELS: usize = 12;
    const INPUTS: usize = INPUT_BUCKETS * FEATURE_CHANNELS * 64;
    const OUTPUT_QUANTIZATION: f32 = 128.0;

    if hidden != 512 {
        panic!("legacy-direct mode requires hidden=512");
    }
    if start_superbatch == 0 || start_superbatch > end_superbatch {
        panic!("invalid superbatch range {start_superbatch}..={end_superbatch}");
    }
    if lr_superbatches < end_superbatch {
        panic!(
            "LR schedule ends at superbatch {lr_superbatches}, before training ends at {end_superbatch}"
        );
    }
    if trainable != "all" {
        panic!("legacy-direct mode currently requires trainable=all");
    }

    println!("mode=legacy-direct");
    println!("dataset={dataset}");
    println!("output={output}");
    println!("net_id={net_id}");
    println!("hidden={hidden} direct_head=1024x1");

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(LegacyDirectInputs)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(1),
            SavedFormat::id("l0b").round().quantise::<i16>(1),
            SavedFormat::id("l1w")
                .transpose()
                .transform(move |_store, weights| {
                    weights
                        .into_iter()
                        .map(|w| w * eval_scale * OUTPUT_QUANTIZATION)
                        .collect()
                })
                .round()
                .quantise::<i16>(1),
            SavedFormat::id("l1b")
                .transform(move |_store, weights| {
                    weights
                        .into_iter()
                        .map(|b| b * eval_scale * 32.0 * OUTPUT_QUANTIZATION)
                        .collect()
                })
                .round()
                .quantise::<i32>(1),
        ])
        .build_custom(|builder, (stm_inputs, ntm_inputs), target| {
            let mut l0 = enyo_affine(builder, "l0", INPUTS, hidden, l0_stdev);
            l0.weights = l0.weights.faux_quantise(1.0, true);
            l0.bias = l0.bias.faux_quantise(1.0, true);

            let mut l1 = enyo_affine(builder, "l1", 2 * hidden, 1, l1_stdev);
            // Match the int16 direct head used by the legacy evaluator.
            l1.weights = l1
                .weights
                .faux_quantise(eval_scale * OUTPUT_QUANTIZATION, true);
            l1.bias = l1
                .bias
                .faux_quantise(eval_scale * 32.0 * OUTPUT_QUANTIZATION, true);

            // The legacy Enyo/Rice direct evaluator applies an unclipped ReLU
            // to its int16 accumulator.  Its format has no CReLU saturation.
            let stm_hidden = (l0.forward(stm_inputs).max(0.0) / 32.0)
                .faux_quantise(1.0, false);
            let ntm_hidden = (l0.forward(ntm_inputs).max(0.0) / 32.0)
                .faux_quantise(1.0, false);
            let output = l1.forward(stm_hidden.concat(ntm_hidden));
            let loss = output.sigmoid().power_error(target, 3.0);
            (output, loss)
        });

    let open_params = AdamWParams {
        decay: weight_decay,
        beta1: 0.95,
        max_weight: 1.0e9,
        min_weight: -1.0e9,
        ..Default::default()
    };
    trainer.optimiser.set_params(open_params);
    trainer.optimiser.set_params_for_weight(
        "l0w",
        AdamWParams {
            decay: weight_decay,
            beta1: 0.95,
            max_weight: f32::from(i16::MAX),
            min_weight: f32::from(i16::MIN),
            ..Default::default()
        },
    );
    trainer.optimiser.set_params_for_weight(
        "l0b",
        AdamWParams {
            decay: weight_decay,
            beta1: 0.95,
            max_weight: f32::from(i16::MAX),
            min_weight: f32::from(i16::MIN),
            ..Default::default()
        },
    );
    trainer.optimiser.set_params_for_weight(
        "l1w",
        AdamWParams {
            decay: weight_decay,
            beta1: 0.95,
            max_weight: f32::from(i16::MAX) / (eval_scale * OUTPUT_QUANTIZATION),
            min_weight: f32::from(i16::MIN) / (eval_scale * OUTPUT_QUANTIZATION),
            ..Default::default()
        },
    );

    let init_weights = env_string("ENYO_BULLET_INIT_WEIGHTS", "");
    let resume_checkpoint = env_string("ENYO_BULLET_RESUME_CHECKPOINT", "");
    let init_seed = env::var("ENYO_BULLET_INIT_SEED")
        .ok()
        .map(|value| value.parse::<u64>().expect("invalid ENYO_BULLET_INIT_SEED"));
    let export_init_only = env_parse("ENYO_BULLET_EXPORT_INIT_ONLY", 0usize) != 0;
    if !resume_checkpoint.is_empty() {
        if !init_weights.is_empty() {
            panic!("checkpoint resume and initial weights are mutually exclusive");
        }
        trainer.load_from_checkpoint(&resume_checkpoint);
        println!("loaded_checkpoint={resume_checkpoint}");
    } else if !init_weights.is_empty() {
        trainer
            .optimiser
            .load_weights_from_file(&init_weights)
            .expect("failed to load initial Bullet weights");
        println!("loaded_init_weights={init_weights}");
        trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
        if export_init_only {
            println!("export_init_only=1");
            return;
        }
    } else if let Some(seed) = init_seed {
        let seeded_path = Path::new(&output).join(format!("{net_id}-seeded-init.bin"));
        write_seeded_legacy_direct_weights(
            &seeded_path,
            seed,
            INPUTS,
            hidden,
            l0_stdev,
            l1_stdev,
        )
        .expect("failed to write deterministic legacy-direct initial weights");
        trainer
            .optimiser
            .load_weights_from_file(seeded_path.to_str().expect("UTF-8 init path"))
            .expect("failed to load deterministic legacy-direct initial weights");
        println!("loaded_init_seed={seed}");
        trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
        if export_init_only {
            println!("export_init_only=1");
            return;
        }
    } else if export_init_only {
        panic!("legacy-direct mode requires explicit deterministic initialization");
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_proportion },
        lr_scheduler: enyo_lr(initial_lr, final_lr, lr_superbatches),
        save_rate,
    };
    let settings = LocalSettings {
        threads,
        test_set: None,
        output_directory: &output,
        batch_queue_size: 16,
    };
    let loader = env_string("ENYO_BULLET_LOADER", "direct");
    let paths = dataset_paths(&dataset);
    let path_refs = paths.iter().map(String::as_str).collect::<Vec<_>>();
    match loader.as_str() {
        "direct" => {
            let dataloader = DirectSequentialDataLoader::new(&path_refs);
            run_trainer(&mut trainer, &schedule, &settings, &dataloader);
        }
        "sfbinpack" => {
            let buffer_mb = env_parse("ENYO_BULLET_SFBINPACK_BUFFER_MB", 1024usize);
            let dataloader = PhaseNormalizedSfBinpackLoader {
                inner: SfBinpackLoader::new_concat_multiple(
                    &path_refs,
                    buffer_mb,
                    threads,
                    make_sfbinpack_filter(),
                ),
            };
            run_trainer(&mut trainer, &schedule, &settings, &dataloader);
        }
        _ => panic!("unsupported ENYO_BULLET_LOADER={loader}"),
    }
}

/// nnue-pytorch's loss (model/nnue.py calculate_sf_loss with w1 = 0): both
/// the net and the search score go through the win-rate model
/// 0.5 * (1 + sigmoid((x - offset) / scaling) - sigmoid((-x - offset) / scaling)),
/// the score side is blended with the game result by lambda, and the error is
/// |target - prediction|^pow_exp averaged over the batch.
#[derive(Clone, Copy, Debug)]
struct LayerStackLoss {
    in_offset: f32,
    in_scaling: f32,
    out_offset: f32,
    out_scaling: f32,
    pow_exp: f32,
    asymmetry: f32,
    lambda: f32,
}

/// STACK_COUNT is `spec.stacks()`: Bullet's output buckets are a
/// compile-time count.
#[allow(clippy::too_many_arguments)]
fn train_layer_stacks<const STACK_COUNT: usize>(
    dataset: String,
    output: String,
    net_id: String,
    spec: enyo_bullet_spike::sf_layer_stacks::Spec,
    batch_size: usize,
    batches_per_superbatch: usize,
    start_superbatch: usize,
    end_superbatch: usize,
    lr_superbatches: usize,
    threads: usize,
    wdl_proportion: f32,
    initial_lr: f32,
    final_lr: f32,
    save_rate: usize,
    weight_decay: f32,
) {
    use bullet_lib::nn::ModelNode;
    use enyo_bullet_spike::sf_layer_stacks as sfls;

    spec.validate().unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(spec.stacks(), STACK_COUNT, "layer-stacks stack count");
    if start_superbatch == 0 || start_superbatch > end_superbatch {
        panic!("invalid superbatch range {start_superbatch}..={end_superbatch}");
    }
    if lr_superbatches < end_superbatch {
        panic!("LR schedule ends at superbatch {lr_superbatches}, before training ends at {end_superbatch}");
    }
    if !(0.0..=1.0).contains(&wdl_proportion) {
        panic!("wdl must be in [0, 1]");
    }
    let sfls::Spec { l1, l2, l3, input_set, bucket_scheme } = spec;
    let fake_quant = env_parse("ENYO_BULLET_LS_FAKE_QUANT", 1usize) != 0;
    let loss = LayerStackLoss {
        in_offset: env_parse("ENYO_BULLET_LOSS_IN_OFFSET", 270.0f32),
        in_scaling: env_parse("ENYO_BULLET_LOSS_IN_SCALING", 340.0f32),
        out_offset: env_parse("ENYO_BULLET_LOSS_OUT_OFFSET", 270.0f32),
        out_scaling: env_parse("ENYO_BULLET_LOSS_OUT_SCALING", 380.0f32),
        pow_exp: env_parse("ENYO_BULLET_LOSS_POW_EXP", 2.5f32),
        asymmetry: env_parse("ENYO_BULLET_LOSS_ASYMMETRY", 0.0f32),
        // nnue-pytorch lambda weighs the score; Enyo's wdl weighs the result.
        lambda: 1.0 - wdl_proportion,
    };
    let tb_remap = (env_parse("ENYO_BULLET_LOSS_TB_REMAP", 1usize) != 0).then(|| sfls::TablebaseRemap {
        base: env_parse("ENYO_BULLET_LOSS_TB_BASE", 4000.0f32),
        scale: env_parse("ENYO_BULLET_LOSS_TB_SCALE", 4000.0f32),
        decay: env_parse("ENYO_BULLET_LOSS_TB_DECAY", 0.85f32),
    });

    println!("mode=layer-stacks");
    println!("dataset={dataset}");
    println!("output={output}");
    println!("net_id={net_id}");
    println!(
        "layer_stacks l1={l1} l2={l2} l3={l3} stacks={} input_set={} bucket_scheme={} fake_quant={fake_quant}",
        STACK_COUNT,
        input_set.name(),
        bucket_scheme.name()
    );
    println!("loss={loss:?} tb_remap={tb_remap:?}");
    println!(
        "batch_size={batch_size} batches_per_superbatch={batches_per_superbatch} \
         start_superbatch={start_superbatch} end_superbatch={end_superbatch} \
         lr_superbatches={lr_superbatches} weight_decay={weight_decay}"
    );

    // Fake quantisation as nnue-pytorch: weights round to their export grid,
    // activations floor to 1/128 steps, both with straight-through gradients.
    fn fq(node: ModelNode<'_>, enabled: bool, scale: f32, round: bool) -> ModelNode<'_> {
        if enabled { node.faux_quantise(scale, round) } else { node }
    }
    // Two (rows, n) weights side by side as one (rows, n + m) matrix.
    fn concat_cols<'a>(a: ModelNode<'a>, b: ModelNode<'a>) -> ModelNode<'a> {
        let (a_shape, b_shape) = (a.shape(), b.shape());
        assert_eq!(a_shape.rows(), b_shape.rows());
        a.reshape(Shape::new(a_shape.size(), 1))
            .concat(b.reshape(Shape::new(b_shape.size(), 1)))
            .reshape(Shape::new(a_shape.rows(), a_shape.cols() + b_shape.cols()))
    }
    // [floor(x^2), floor(x)] on the 1/128 grid, clipped to [0, 127/128].
    fn squared_crelu(x: ModelNode<'_>, fake_quant: bool) -> ModelNode<'_> {
        let squared = fq(x.abs_pow(2.0), fake_quant, sfls::HIDDEN_ONE, false);
        let linear = fq(x, fake_quant, sfls::HIDDEN_ONE, false);
        squared.concat(linear).max(0.0).min(sfls::HIDDEN_MAX)
    }
    fn ft_half(acc: ModelNode<'_>) -> ModelNode<'_> {
        acc.max(0.0).min(sfls::FT_MAX).pairwise_mul()
    }
    fn win_rate(x: ModelNode<'_>, offset: f32, scaling: f32) -> ModelNode<'_> {
        0.5 * (1.0 + ((x - offset) / scaling).sigmoid() - ((-1.0 * x - offset) / scaling).sigmoid())
    }

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(sfls::LayerStackInputs { input_set })
        .output_buckets(sfls::LayerStackBuckets::<STACK_COUNT> { scheme: bucket_scheme })
        // Export reads optimiser_state/weights.bin (tools/bullet/train).
        .save_format(&[SavedFormat::custom(b"layer-stacks: export from optimiser_state/weights.bin".to_vec())])
        .build_custom(move |builder, (stm, nstm, buckets), _targets| {
            let w = |id: &str, rows: usize, cols: usize| {
                builder.new_weights(id, Shape::new(rows, cols), InitSettings::Zeroed)
            };
            let threats = sfls::THREAT_FEATURES;
            let halfka = sfls::HALFKA_FEATURES;
            let inputs = sfls::INPUTS;
            let psqt_buckets = sfls::PSQT_BUCKETS;
            let stacks = STACK_COUNT;

            // Feature transformer: [threat rows | HalfKA rows + shared factor].
            // Both input sets lay a king bucket out as 768 rows (12 planes x
            // 64 oriented squares), so the factor is the same for either.
            let l0h = w("l0h", l1, halfka)
                + w("l0v", l1, sfls::PLANES).repeat(sfls::KING_BUCKETS).reshape(Shape::new(l1, halfka));
            let ft = concat_cols(w("l0t", l1, threats), l0h);
            let ft = fq(ft, fake_quant, sfls::FT_ONE, true);
            let ft_bias = fq(w("l0b", l1, 1), fake_quant, sfls::FT_ONE, true);
            let p0h = w("p0h", psqt_buckets, halfka)
                + w("p0v", psqt_buckets, sfls::PLANES)
                    .repeat(sfls::KING_BUCKETS)
                    .reshape(Shape::new(psqt_buckets, halfka));
            let psqt = concat_cols(w("p0t", psqt_buckets, threats), p0h);
            let psqt = fq(psqt, fake_quant, sfls::PSQT_SCALE, true);
            assert_eq!(ft.shape(), Shape::new(l1, inputs));

            let x0 = fq(ft_half(ft.matmul(stm) + ft_bias), fake_quant, sfls::HIDDEN_ONE, false)
                .concat(fq(ft_half(ft.matmul(nstm) + ft_bias), fake_quant, sfls::HIDDEN_ONE, false));

            // fc0, factorised across stacks; the merged weight stays on the
            // int8 grid range as nnue-pytorch's virtual-aware clipping keeps it.
            let l1w = w("l1w", stacks * l2, l1);
            let l1f = w("l1f", l2, l1);
            let mut fc0_w = l1w.slice_rows(0, l2) + l1f;
            for s in 1..stacks {
                fc0_w = fc0_w.concat(l1w.slice_rows(s * l2, (s + 1) * l2) + l1f);
            }
            let fc0_w = fq(fc0_w.max(-127.0 / sfls::FC0_SCALE).min(127.0 / sfls::FC0_SCALE), fake_quant, sfls::FC0_SCALE, true);
            let fc0_b = w("l1b", stacks * l2, 1) + w("l1fb", l2, 1).repeat(stacks).reshape(Shape::new(stacks * l2, 1));
            let fc0_b = fq(fc0_b, fake_quant, sfls::FC0_SCALE * sfls::HIDDEN_ONE, true);
            let fc0 = (fc0_w.matmul(x0) + fc0_b).select(buckets);

            let passthrough = fc0.slice_rows(l2 - 2, l2 - 1) - fc0.slice_rows(l2 - 1, l2);
            let a1 = squared_crelu(fc0, fake_quant);

            let fc1_w = fq(w("l2w", stacks * l3, 2 * l2), fake_quant, sfls::FC1_SCALE, true);
            let fc1_b = fq(w("l2b", stacks * l3, 1), fake_quant, sfls::FC1_SCALE * sfls::HIDDEN_ONE, true);
            let a2 = squared_crelu((fc1_w.matmul(a1) + fc1_b).select(buckets), fake_quant);

            let fc2_w = fq(w("l3w", stacks, 2 * l2 + 2 * l3), fake_quant, sfls::FC2_SCALE, true);
            let fc2_b = fq(w("l3b", stacks, 1), fake_quant, sfls::FC2_SCALE * sfls::HIDDEN_ONE, true);
            let fc2 = (fc2_w.matmul(a1.concat(a2)) + fc2_b).select(buckets);

            let psqt_diff = psqt.matmul(stm) - psqt.matmul(nstm);
            // More stacks than PSQT buckets (phase_fine): each stack adds
            // the PSQT bucket its phases lie in.
            let psqt_diff = if stacks == psqt_buckets {
                psqt_diff
            } else {
                let row = |s: usize| {
                    let b = bucket_scheme.stack_psqt_bucket(s);
                    psqt_diff.slice_rows(b, b + 1)
                };
                (1..stacks).fold(row(0), |rows, s| rows.concat(row(s)))
            };
            let psqt_term = psqt_diff.select(buckets) * 0.5;
            let out = fc2 + passthrough + psqt_term;

            let prediction = win_rate(out * sfls::NNUE2SCORE, loss.in_offset, loss.in_scaling);
            let target = if loss.lambda <= 0.0 {
                builder.new_dense_input("results", Shape::new(1, 1))
            } else {
                let scores = builder.new_dense_input("scores", Shape::new(1, 1));
                let from_score = win_rate(scores, loss.out_offset, loss.out_scaling);
                if loss.lambda >= 1.0 {
                    from_score
                } else {
                    let results = builder.new_dense_input("results", Shape::new(1, 1));
                    loss.lambda * from_score + (1.0 - loss.lambda) * results
                }
            };
            let error = prediction.power_error(target, loss.pow_exp);
            // nnue-pytorch qp_asymmetry: an overestimate costs (1 + asymmetry) times
            // as much. relu(prediction - target)^pow_exp is exactly the overestimates
            // part of the error, so no mask is needed.
            let error = if loss.asymmetry == 0.0 {
                error
            } else {
                error + loss.asymmetry * (prediction - target).relu().abs_pow(loss.pow_exp)
            };
            (out, error)
        });

    // AdamW as nnue-pytorch's (beta 0.9/0.999), clipping as its WeightClipper:
    // threat rows (and their PSQT columns) to the int8 range, fc1 and fc2 to
    // their int8 grids; the fc0 merge is clamped in the graph.
    let params = |limit: f32| AdamWParams {
        decay: weight_decay,
        beta1: 0.9,
        beta2: 0.999,
        min_weight: -limit,
        max_weight: limit,
    };
    trainer.optimiser.set_params(params(1.0e9));
    trainer.optimiser.set_params_for_weight("l0t", params(sfls::THREAT_MAX));
    trainer.optimiser.set_params_for_weight("p0t", params(sfls::THREAT_MAX));
    trainer.optimiser.set_params_for_weight("l1w", params(2.0 * 127.0 / sfls::FC0_SCALE));
    trainer.optimiser.set_params_for_weight("l1f", params(2.0 * 127.0 / sfls::FC0_SCALE));
    trainer.optimiser.set_params_for_weight("l2w", params(127.0 / sfls::FC1_SCALE));
    trainer.optimiser.set_params_for_weight("l3w", params(127.0 / sfls::FC2_SCALE));

    let init_weights = env_string("ENYO_BULLET_INIT_WEIGHTS", "");
    let resume_checkpoint = env_string("ENYO_BULLET_RESUME_CHECKPOINT", "");
    let eval_fens = env_string("ENYO_BULLET_LS_EVAL_FENS", "");
    if !resume_checkpoint.is_empty() {
        if !init_weights.is_empty() {
            panic!("checkpoint resume and initial weights are mutually exclusive");
        }
        trainer.load_from_checkpoint(&resume_checkpoint);
        println!("loaded_checkpoint={resume_checkpoint}");
    } else if !init_weights.is_empty() {
        trainer.optimiser.load_weights_from_file(&init_weights).expect("failed to load initial Bullet weights");
        println!("loaded_init_weights={init_weights}");
    } else {
        let seed = env_parse("ENYO_BULLET_INIT_SEED", 1u64);
        let seeded_path = Path::new(&output).join(format!("{net_id}-seeded-init.bin"));
        sfls::write_weights(&seeded_path, &sfls::initial_weights(spec, seed))
            .expect("failed to write layer-stacks initial weights");
        trainer
            .optimiser
            .load_weights_from_file(seeded_path.to_str().expect("UTF-8 init path"))
            .expect("failed to load layer-stacks initial weights");
        let _ = fs::remove_file(&seeded_path);
        println!("loaded_init_seed={seed}");
    }

    // Evaluate positions with the graph (fake quantisation as configured)
    // and save the loaded weights as checkpoint 0, then stop.
    if !eval_fens.is_empty() {
        let text = fs::read_to_string(&eval_fens).unwrap_or_else(|err| panic!("cannot read {eval_fens}: {err}"));
        let out_path = env_string("ENYO_BULLET_LS_EVAL_OUT", &format!("{output}/eval.tsv"));
        let mut out = io::BufWriter::new(File::create(&out_path).expect("eval output"));
        for fen in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let value = trainer.eval_raw_output(fen)[0];
            writeln!(out, "{fen}\t{value}").expect("write eval output");
        }
        out.flush().expect("flush eval output");
        println!("eval_output={out_path}");
        trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
        return;
    }

    let schedule = TrainingSchedule {
        net_id,
        // Unused by this graph's loss; the targets input is not read.
        eval_scale: 400.0,
        steps: TrainingSteps { batch_size, batches_per_superbatch, start_superbatch, end_superbatch },
        // Bullet's own target is not used; blend 1 keeps it the plain result.
        wdl_scheduler: wdl::ConstantWDL { value: 1.0 },
        lr_scheduler: enyo_lr(initial_lr, final_lr, lr_superbatches),
        save_rate,
    };
    let settings = LocalSettings { threads, test_set: None, output_directory: &output, batch_queue_size: 16 };

    let loader = env_string("ENYO_BULLET_LOADER", "sfbinpack");
    if loader != "sfbinpack" {
        panic!("layer-stacks trains from Stockfish binpacks (loader=sfbinpack), got {loader}");
    }
    let paths = dataset_paths(&dataset);
    let path_refs = paths.iter().map(String::as_str).collect::<Vec<_>>();
    let buffer_mb = env_parse("ENYO_BULLET_SFBINPACK_BUFFER_MB", 1024usize);
    let interleave = env_parse("ENYO_BULLET_SFBINPACK_INTERLEAVE", 0usize) != 0;
    let reader_threads = env_parse("ENYO_BULLET_SFBINPACK_READER_THREADS", 1usize);
    if reader_threads > 1 && !interleave {
        panic!("sfbinpack reader_threads > 1 requires interleave=true");
    }
    println!("sfbinpack interleave={interleave} reader_threads={reader_threads}");
    macro_rules! run_with_filter {
        ($filter:expr) => {{
            let inner = if interleave {
                SfBinpackLoader::new_interleaved(&path_refs, buffer_mb, threads, $filter)
                    .with_reader_threads(reader_threads)
            } else {
                SfBinpackLoader::new_concat_multiple(&path_refs, buffer_mb, threads, $filter)
            };
            let dataloader = sfls::RemappedLoader { inner, remap: tb_remap };
            run_trainer(&mut trainer, &schedule, &settings, &dataloader);
        }};
    }
    match env_string("ENYO_BULLET_SFBINPACK_SKIP_PREDICATE", "enyo").as_str() {
        "enyo" => run_with_filter!(make_sfbinpack_filter()),
        "nnue-pytorch" => {
            let config = sfls::NptSkipConfig {
                // Enyo's min_ply keeps ply >= min_ply; nnue-pytorch's
                // early_fen_skipping drops ply <= early_fen_skipping.
                early_fen_skipping: env_parse("ENYO_BULLET_SFBINPACK_MIN_PLY", 0i32) - 1,
                random_fen_skipping: env_parse("ENYO_BULLET_SFBINPACK_RANDOM_SKIP", 0u32),
                filtered: true,
                wld_filtered: true,
                soft_early_fen_skipping: 20,
                piece_count_filter: true,
                piece_count_target: piece_count_target(),
            };
            println!("skip_predicate=nnue-pytorch {config:?}");
            run_with_filter!(sfls::npt_skip_predicate(config))
        }
        other => panic!("unsupported sfbinpack skip_predicate={other}"),
    }
}

fn piece_count_target() -> [f64; 5] {
    let text = env_string("ENYO_BULLET_SFBINPACK_PIECE_COUNT_TARGET", "");
    if text.is_empty() {
        return enyo_bullet_spike::sf_layer_stacks::PC_TARGET;
    }
    let values: Vec<f64> = text.split(',').map(|v| v.trim().parse().expect("piece_count_target value")).collect();
    values.try_into().expect("piece_count_target needs 5 values (0, 8, 16, 24, 32 pieces)")
}

fn main() {
    let mode = env_string("ENYO_BULLET_MODE", "reckless");
    let dataset = env_string("ENYO_BULLET_DATA", "data/baseline.bullet");
    let output = env_string("ENYO_BULLET_OUT", "checkpoints");
    let net_id = env_string("ENYO_BULLET_NET_ID", "enyo_bullet_spike");
    let hidden = env_parse("ENYO_BULLET_HIDDEN", 1024usize);
    let l2_size = env_parse("ENYO_BULLET_L2", 16usize);
    let batch_size = env_parse("ENYO_BULLET_BATCH_SIZE", 2048usize);
    let batches_per_superbatch = env_parse("ENYO_BULLET_BATCHES", 64usize);
    let start_superbatch = env_parse("ENYO_BULLET_START_SUPERBATCH", 1usize);
    let end_superbatch = env_parse("ENYO_BULLET_SUPERBATCHES", 2048usize);
    let lr_superbatches = env_parse("ENYO_BULLET_LR_SUPERBATCHES", end_superbatch);
    let threads = env_parse("ENYO_BULLET_THREADS", 4usize);
    let wdl_proportion = env_parse("ENYO_BULLET_WDL", 0.75f32);
    let initial_lr = env_parse("ENYO_BULLET_LR", 0.001f32);
    let final_lr = env_parse("ENYO_BULLET_FINAL_LR", initial_lr * 0.3f32);
    let enyo_l0_std = env_parse("ENYO_BULLET_ENYO_L0_STD", 8.0f32);
    let enyo_l1_std = env_parse("ENYO_BULLET_ENYO_L1_STD", 1.0f32);
    let enyo_l1_export_scale = env_parse("ENYO_BULLET_ENYO_L1_EXPORT_SCALE", 1.0f32);
    let enyo_input_factoriser = env_parse("ENYO_BULLET_ENYO_INPUT_FACTORISER", 0usize) != 0;
    let enyo_input_buckets = env_parse("ENYO_BULLET_ENYO_INPUT_BUCKETS", 32usize);
    let enyo_feature_channels = env_parse("ENYO_BULLET_ENYO_FEATURE_CHANNELS", 12usize);
    let enyo_output_buckets = env_parse("ENYO_BULLET_ENYO_OUTPUT_BUCKETS", 1usize);
    let enyo_full_threats = env_parse("ENYO_BULLET_ENYO_FULL_THREATS", 0usize) != 0;
    let enyo_slider_xray_threats =
        env_parse("ENYO_BULLET_ENYO_SLIDER_XRAY_THREATS", 0usize) != 0;
    let enyo_pawn_pairs = env_parse("ENYO_BULLET_ENYO_PAWN_PAIRS", 0usize) != 0;
    let enyo_full_heads = env_parse("ENYO_BULLET_ENYO_FULL_HEADS", 0usize) != 0;
    let enyo_mixed_activation =
        env_parse("ENYO_BULLET_ENYO_MIXED_ACTIVATION", 0usize) != 0;
    let enyo_psqt_residual =
        env_parse("ENYO_BULLET_ENYO_PSQT_RESIDUAL", 0usize) != 0;
    let enyo_l2_output_skip =
        env_parse("ENYO_BULLET_ENYO_L2_OUTPUT_SKIP", 0usize) != 0;
    let eval_scale = env_parse("ENYO_BULLET_EVAL_SCALE", 400.0f32);
    let save_rate = env_parse("ENYO_BULLET_SAVE_RATE", 64usize);
    let trainable = env_string("ENYO_BULLET_TRAINABLE", "all");
    let weight_decay = env_parse("ENYO_BULLET_WEIGHT_DECAY", 0.0f32);
    let activation_l1 = env_parse("ENYO_BULLET_ACTIVATION_L1", 0.0f32);

    if mode == "legacy-direct" {
        if enyo_input_buckets != 16
            || enyo_feature_channels != 12
            || enyo_output_buckets != 1
            || enyo_input_factoriser
            || enyo_full_threats
            || enyo_slider_xray_threats
            || enyo_pawn_pairs
            || enyo_full_heads
            || enyo_mixed_activation
            || enyo_psqt_residual
            || enyo_l2_output_skip
        {
            panic!("legacy-direct mode requires the unextended 16x12, 512-hidden, single-output layout");
        }
        train_legacy_direct(
            dataset,
            output,
            net_id,
            hidden,
            batch_size,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch,
            lr_superbatches,
            threads,
            wdl_proportion,
            initial_lr,
            final_lr,
            enyo_l0_std,
            enyo_l1_std,
            eval_scale,
            save_rate,
            trainable,
            weight_decay,
        );
        return;
    }

    if mode == "layer-stacks" {
        let spec = enyo_bullet_spike::sf_layer_stacks::Spec {
            l1: hidden,
            l2: l2_size,
            l3: env_parse("ENYO_BULLET_L3", 32usize),
            input_set: enyo_bullet_spike::sf_layer_stacks::InputSet::from_name(&env_string(
                "ENYO_BULLET_LS_INPUT_SET",
                "halfkav2_hm",
            ))
            .unwrap_or_else(|err| panic!("{err}")),
            bucket_scheme: enyo_bullet_spike::sf_layer_stacks::BucketScheme::from_name(&env_string(
                "ENYO_BULLET_LS_BUCKET_SCHEME",
                "piece_count",
            ))
            .unwrap_or_else(|err| panic!("{err}")),
        };
        macro_rules! train {
            ($stacks:expr) => {
                train_layer_stacks::<{ $stacks }>(
                    dataset,
                    output,
                    net_id,
                    spec,
                    batch_size,
                    batches_per_superbatch,
                    start_superbatch,
                    end_superbatch,
                    lr_superbatches,
                    threads,
                    wdl_proportion,
                    initial_lr,
                    final_lr,
                    save_rate,
                    weight_decay,
                )
            };
        }
        match spec.stacks() {
            enyo_bullet_spike::sf_layer_stacks::FINE_STACKS => train!(enyo_bullet_spike::sf_layer_stacks::FINE_STACKS),
            _ => train!(enyo_bullet_spike::sf_layer_stacks::STACKS),
        }
        return;
    }

    if mode == "enyo" {
        macro_rules! run_enyo {
            ($input_buckets:literal, $feature_channels:literal, $output_buckets:literal, $full_threats:literal, $slider_xray_threats:literal, $pawn_pairs:literal, $full_heads:literal, $mixed_activation:literal, $l2_output_skip:literal) => {
                train_enyo::<
                    $input_buckets,
                    $feature_channels,
                    $output_buckets,
                    $full_threats,
                    $slider_xray_threats,
                    $pawn_pairs,
                    $full_heads,
                    $mixed_activation,
                    $l2_output_skip,
                >(
                    dataset,
                    output,
                    net_id,
                    hidden,
                    l2_size,
                    batch_size,
                    batches_per_superbatch,
                    start_superbatch,
                    end_superbatch,
                    lr_superbatches,
                    threads,
                    wdl_proportion,
                    initial_lr,
                    final_lr,
                    enyo_l0_std,
                    enyo_l1_std,
                    enyo_l1_export_scale,
                    enyo_input_factoriser,
                    eval_scale,
                    save_rate,
                    trainable,
                    weight_decay,
                    activation_l1,
                    enyo_psqt_residual,
                )
            };
        }

        macro_rules! run_enyo_layout {
            ($input_buckets:literal, $feature_channels:literal) => {
                match (enyo_output_buckets, enyo_full_threats, enyo_slider_xray_threats, enyo_pawn_pairs, enyo_full_heads, enyo_mixed_activation, enyo_psqt_residual, enyo_l2_output_skip) {
                    (8, false, false, false, false, true, false, true) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, false, true, true),
                    (8, false, false, false, true, true, false, true) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, true, true, true),
                    (8, true, false, false, false, true, false, true) => run_enyo!($input_buckets, $feature_channels, 8, true, false, false, false, true, true),
                    (8, false, false, true, false, true, false, true) => run_enyo!($input_buckets, $feature_channels, 8, false, false, true, false, true, true),
                    (1, false, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 1, false, false, false, false, false, false),
                    (2, false, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 2, false, false, false, false, false, false),
                    (4, false, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 4, false, false, false, false, false, false),
                    (8, false, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, false, false, false),
                    (8, false, false, false, false, false, true, false) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, false, false, false),
                    (8, false, false, false, false, true, false, false) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, false, true, false),
                    (1, true, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 1, true, false, false, false, false, false),
                    (2, true, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 2, true, false, false, false, false, false),
                    (4, true, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 4, true, false, false, false, false, false),
                    (8, true, false, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 8, true, false, false, false, false, false),
                    (1, false, true, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 1, false, true, false, false, false, false),
                    (2, false, true, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 2, false, true, false, false, false, false),
                    (4, false, true, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 4, false, true, false, false, false, false),
                    (8, false, true, false, false, false, false, false) => run_enyo!($input_buckets, $feature_channels, 8, false, true, false, false, false, false),
                    (2, false, false, false, true, false, false, false) => run_enyo!($input_buckets, $feature_channels, 2, false, false, false, true, false, false),
                    (4, false, false, false, true, false, false, false) => run_enyo!($input_buckets, $feature_channels, 4, false, false, false, true, false, false),
                    (8, false, false, false, true, false, false, false) => run_enyo!($input_buckets, $feature_channels, 8, false, false, false, true, false, false),
                    (8, true, false, false, true, false, false, false) => run_enyo!($input_buckets, $feature_channels, 8, true, false, false, true, false, false),
                    _ => {
                        panic!(
                            "unsupported Enyo output/full-threat/full-head combination: \
                             {enyo_output_buckets}/{enyo_full_threats}/{enyo_slider_xray_threats}/{enyo_pawn_pairs}/{enyo_full_heads}/{enyo_mixed_activation}"
                        )
                    }
                }
            };
        }

        match (enyo_input_buckets, enyo_feature_channels) {
            (1, 12) => run_enyo_layout!(1, 12),
            (2, 12) => run_enyo_layout!(2, 12),
            (4, 12) => run_enyo_layout!(4, 12),
            (8, 12) => run_enyo_layout!(8, 12),
            (10, 12) => run_enyo_layout!(10, 12),
            (16, 12) => run_enyo_layout!(16, 12),
            (32, 12) => run_enyo_layout!(32, 12),
            (10, 11) => run_enyo_layout!(10, 11),
            (16, 11) => run_enyo_layout!(16, 11),
            (32, 11) => run_enyo_layout!(32, 11),
            _ => panic!(
                "unsupported Enyo input layout: buckets={enyo_input_buckets} \
                 channels={enyo_feature_channels}"
            ),
        }
        return;
    }

    const NUM_OUTPUT_BUCKETS: usize = 8;
    const NUM_INPUT_BUCKETS: usize = 10;
    const PIECE_INPUTS: usize = NUM_INPUT_BUCKETS * 768;
    const THREAT_INPUTS: usize = enyo_threats::RECKLESS_DIMENSIONS;
    const FACTOR_INPUTS: usize = 768;
    const TOTAL_INPUTS: usize = PIECE_INPUTS + THREAT_INPUTS + FACTOR_INPUTS;

    println!("mode=reckless");
    println!("dataset={dataset}");
    println!("output={output}");
    println!("net_id={net_id}");
    println!("hidden={hidden} l2={l2_size}");
    println!(
        "batch_size={batch_size} batches_per_superbatch={batches_per_superbatch} superbatches={end_superbatch}"
    );

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(RecklessInputs)
        .output_buckets(RecklessOutputBuckets)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(move |_store, weights| {
                    let factoriser = weights[(PIECE_INPUTS + THREAT_INPUTS) * hidden..].to_vec();
                    weights[..PIECE_INPUTS * hidden]
                        .iter()
                        .copied()
                        .zip(factoriser.repeat(NUM_INPUT_BUCKETS))
                        .map(|(a, b)| a + b)
                        .collect()
                })
                .round()
                .quantise::<i16>(255),
            SavedFormat::id("l0w")
                .transform(move |_store, weights| {
                    weights[PIECE_INPUTS * hidden..(PIECE_INPUTS + THREAT_INPUTS) * hidden]
                        .iter()
                        .map(|weight| weight.clamp(-127.0 / 255.0, 127.0 / 255.0))
                        .collect()
                })
                .round()
                .quantise::<i8>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w")
                .transform(move |_store, weights| {
                    bucketed_input_major(&weights, hidden, l2_size, NUM_OUTPUT_BUCKETS)
                })
                .round()
                .quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transform(move |_store, weights| {
                bucketed_input_major(&weights, l2_size, 32, NUM_OUTPUT_BUCKETS)
            }),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", TOTAL_INPUTS, hidden);
            l0.init_with_effective_input_size(32);

            let l1 = builder.new_affine("l1", hidden, NUM_OUTPUT_BUCKETS * l2_size);
            let l2 = builder.new_affine("l2", l2_size, NUM_OUTPUT_BUCKETS * 32);
            let l3 = builder.new_affine("l3", 32, NUM_OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).crelu().pairwise_mul();
            let ntm_hidden = l0.forward(ntm_inputs).crelu().pairwise_mul();
            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = l1.forward(hl1).select(output_buckets).screlu();
            let hl3 = l2.forward(hl2).select(output_buckets).screlu();
            l3.forward(hl3).select(output_buckets)
        });

    let stricter_clipping = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    trainer
        .optimiser
        .set_params_for_weight("l0w", stricter_clipping);

    let resume_checkpoint = env_string("ENYO_BULLET_RESUME_CHECKPOINT", "");
    let init_weights = env_string("ENYO_BULLET_INIT_WEIGHTS", "");
    let init_seed = env::var("ENYO_BULLET_INIT_SEED")
        .ok()
        .and_then(|value| value.parse::<u64>().ok());
    if !resume_checkpoint.is_empty() {
        if !init_weights.is_empty() {
            panic!("checkpoint resume and initial weights are mutually exclusive");
        }
        trainer.load_from_checkpoint(&resume_checkpoint);
        println!("loaded_checkpoint={resume_checkpoint}");
    } else if !init_weights.is_empty() {
        trainer
            .optimiser
            .load_weights_from_file(&init_weights)
            .expect("failed to load initial Reckless weights");
        println!("loaded_init_weights={init_weights}");
    } else if let Some(seed) = init_seed {
        let seeded_path = Path::new(&output).join(format!("{net_id}-seeded-init.bin"));
        write_seeded_reckless_weights(
            &seeded_path,
            seed,
            hidden,
            l2_size,
            NUM_OUTPUT_BUCKETS,
        )
        .expect("failed to write deterministic Reckless initial weights");
        trainer
            .optimiser
            .load_weights_from_file(seeded_path.to_str().expect("UTF-8 init path"))
            .expect("failed to load deterministic Reckless initial weights");
        println!("loaded_init_seed={seed}");
        trainer.save_to_checkpoint(&format!("{output}/{net_id}-0"));
    }

    if env_parse("ENYO_BULLET_EXPORT_ONLY", 0usize) != 0 {
        let path = format!("{output}/{net_id}-{end_superbatch}");
        trainer.save_to_checkpoint(&path);
        println!("exported_checkpoint={path}");
        return;
    }

    let schedule = TrainingSchedule {
        net_id,
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch,
        },
        wdl_scheduler: wdl::ConstantWDL {
            value: wdl_proportion,
        },
        lr_scheduler: enyo_lr(initial_lr, final_lr, end_superbatch),
        save_rate,
    };

    let settings = LocalSettings {
        threads,
        test_set: None,
        output_directory: &output,
        batch_queue_size: 16,
    };

    let loader = env_string("ENYO_BULLET_LOADER", "direct");
    let paths = dataset_paths(&dataset);
    let path_refs = paths.iter().map(String::as_str).collect::<Vec<_>>();
    match loader.as_str() {
        "direct" => {
            let dataloader = DirectSequentialDataLoader::new(&path_refs);
            run_trainer(&mut trainer, &schedule, &settings, &dataloader);
        }
        "sfbinpack" => {
            let buffer_mb = env_parse("ENYO_BULLET_SFBINPACK_BUFFER_MB", 1024usize);
            let dataloader = PhaseNormalizedSfBinpackLoader {
                inner: SfBinpackLoader::new_concat_multiple(
                    &path_refs,
                    buffer_mb,
                    threads,
                    make_sfbinpack_filter(),
                ),
            };
            run_trainer(&mut trainer, &schedule, &settings, &dataloader);
        }
        _ => panic!("unsupported ENYO_BULLET_LOADER={loader}"),
    }
}
