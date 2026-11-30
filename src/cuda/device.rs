//! The checkpoint on the device: every weight in the form its matmul wants, the workspace a pass runs in, and
//! the `Model` implementation the server drives.
//!
//! Loading mirrors what the Python server does at startup: NVFP4 layers keep their packed codes with the block
//! scales re-laid into cuBLASLt's tiled layout; the gate and up projections are merged into one matmul; the
//! linear-attention projections (bf16 in the checkpoint) are quantized to FP8 with one scale per output row;
//! everything else stays bf16. `A_log` is stored as exp(A_log), the only form the recurrence uses.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use parking_lot::Mutex;

use super::blas::{ROW_BUCKET, ROW_BUCKET_FROM, ROW_BUCKET_LARGE, bucket_rows, Bf16Weight, Fp4Weight, Fp8Weight, Lt, swizzled_scale_bytes, swizzled_scale_index};
use super::graph::Graphs;
use super::kernels::Kernels;
use super::{CudaError, forward};
use crate::config::Checkpoint;
use crate::images::ImageSettings;
use crate::model::{Budget, Model, PassError, RowAnswers};
use crate::protocol::{Encoded, Encoder, Tokenize};
use crate::weights::Weights;

/// Threads used for the CPU-side weight conversions at load.
const LOAD_THREADS: usize = 8;

/// GPU memory to keep free beyond the weights before loading the embedding table and vision tower on the device.
const LOW_MEMORY_HEADROOM: usize = 4 << 30;

/// The vision tower's largest input: images per request x patches of the largest image.
const MAX_IMAGES: usize = 4;

pub struct FullAttention {
    pub q: Fp4Weight,
    pub k: Fp4Weight,
    pub v: Fp4Weight,
    pub o: Fp4Weight,
    pub q_norm: CudaSlice<u16>,
    pub k_norm: CudaSlice<u16>,
}

pub struct LinearAttention {
    pub qkv: Fp8Weight,
    pub z: Fp8Weight,
    /// in_proj_a and in_proj_b stacked: [96, 5120].
    pub ab: Bf16Weight,
    /// conv1d.weight as [10240, 4].
    pub conv: CudaSlice<u16>,
    pub a_log_exp: CudaSlice<f32>,
    pub dt_bias: CudaSlice<f32>,
    pub norm: CudaSlice<u16>,
    pub out: Fp8Weight,
}

pub enum Mixer {
    Full(FullAttention),
    Linear(LinearAttention),
}

pub struct TextLayer {
    pub input_norm: CudaSlice<u16>,
    pub post_norm: CudaSlice<u16>,
    pub mixer: Mixer,
    /// gate_proj and up_proj stacked: [2 * intermediate, hidden].
    pub gate_up: Fp4Weight,
    pub down: Fp4Weight,
}

pub struct VisionBlock {
    pub norm1: (CudaSlice<u16>, CudaSlice<u16>),
    pub norm2: (CudaSlice<u16>, CudaSlice<u16>),
    pub qkv: Bf16Weight,
    pub proj: Bf16Weight,
    pub fc1: Bf16Weight,
    pub fc2: Bf16Weight,
}

pub struct Vision {
    pub patch_embed: Bf16Weight,
    pub pos_embed: CudaSlice<u16>,
    pub blocks: Vec<VisionBlock>,
    pub merger_norm: (CudaSlice<u16>, CudaSlice<u16>),
    pub merger_fc1: Bf16Weight,
    pub merger_fc2: Bf16Weight,
}

/// Where the embedding table lives.
pub enum Embeddings {
    Device(CudaSlice<u16>),
    /// Low-memory mode: rows are gathered on the CPU from the memory-mapped checkpoint.
    Host { weights: Arc<Weights>, name: String },
}

pub struct DeviceWeights {
    pub embeddings: Embeddings,
    pub layers: Vec<TextLayer>,
    pub final_norm: CudaSlice<u16>,
    pub readout: Bf16Weight,
    pub vision: Option<Vision>,
}

/// Buffers for one pass of up to `max_tokens` tokens, allocated once.
pub struct Workspace {
    pub max_tokens: usize,
    pub h: CudaSlice<u16>,
    pub normed: CudaSlice<u16>,
    pub fp4_packed: CudaSlice<u8>,
    pub fp4_scales: CudaSlice<u8>,
    pub fp8_values: CudaSlice<u8>,
    pub fp8_scales: CudaSlice<f32>,
    /// [N, 10240] f32: the FP8 matmuls' unscaled accumulator (cuBLASLt scales FP8 rowwise on Hopper only).
    pub fp8_acc: CudaSlice<f32>,
    /// [N, 6144] f32: the z projection's accumulator, consumed by the gated norm.
    pub z_acc: CudaSlice<f32>,
    /// [N, 2 * intermediate]: the merged gate/up output; also the q_proj and linear qkv outputs.
    pub wide: CudaSlice<u16>,
    /// [N, 10240]: the conv output; also the k_proj / v_proj outputs and the attention output.
    pub mid: CudaSlice<u16>,
    /// [N, 6144]: z; also the rotated q.
    pub z: CudaSlice<u16>,
    /// [N, 6144]: the gated-norm output / attention output before o_proj.
    pub mixed: CudaSlice<u16>,
    /// [N, 1024] x2: rotated k, and v.
    pub k_rot: CudaSlice<u16>,
    pub v: CudaSlice<u16>,
    /// [N, 96]: a | b.
    pub ab: CudaSlice<u16>,
    /// [N, 5120]: the mixer's projected output / the MLP output.
    pub out: CudaSlice<u16>,
    /// The delta rule's intermediates: u, w [N, 48, 128] bf16; cumulative decays [N, 48] f32; per chunk the
    /// intra-chunk attention [48, 64, 64], the incoming state [48, 128, 128] and v_new^T [48, 128, 64], bf16.
    pub delta_u: CudaSlice<u16>,
    pub delta_w: CudaSlice<u16>,
    pub cum_decay: CudaSlice<f32>,
    pub delta_intra: CudaSlice<u16>,
    pub delta_states: CudaSlice<u16>,
    pub delta_vnew: CudaSlice<u16>,
    pub delta_kt: CudaSlice<u16>,
    pub max_chunks: usize,
    /// The pass's tables, sized for the largest bucket: [max_tokens] ids and sequence starts, [max_tokens, 3]
    /// positions, attention tiles (3 u32 each), delta chunks and sequences (4 u32 each), readout markers.
    pub positions: CudaSlice<i32>,
    pub seq_of: CudaSlice<i32>,
    pub ids: CudaSlice<i32>,
    pub attn_tiles: CudaSlice<u32>,
    pub delta_chunks: CudaSlice<u32>,
    pub delta_seqs: CudaSlice<u32>,
    pub markers: CudaSlice<i32>,
    /// [max_tokens, options] f32: the readout logits.
    pub logits: CudaSlice<f32>,
    /// Sequences (rows) a pass may hold: the batch limit.
    pub max_seqs: usize,
    /// Vision: patches x hidden and the wider intermediates.
    pub max_patches: usize,
    pub vx: CudaSlice<u16>,
    pub vnormed: CudaSlice<u16>,
    pub vqkv: CudaSlice<u16>,
    pub vattn: CudaSlice<u16>,
    pub vmlp: CudaSlice<u16>,
    pub vout: CudaSlice<u16>,
    pub vmerged: CudaSlice<u16>,
    pub vembeds: CudaSlice<u16>,
    pub vpixels: CudaSlice<u16>,
}

pub struct Engine {
    pub stream: Arc<CudaStream>,
    pub lt: Lt,
    pub kernels: Kernels,
    pub weights: DeviceWeights,
    pub workspace: Workspace,
    /// DECISION_PROFILE=1: time every stage of each pass (with a sync after each, so slower).
    pub profile: bool,
    /// The last pass's stage report, for the response's server-timing header.
    pub last_profile: Option<String>,
    /// Captured graphs of the text layers, per row bucket (DECISION_GRAPHS=0 disables them).
    pub graphs: Graphs,
    /// The Locate adapter, when the checkpoint has one (see `super::locate`).
    pub locate: Option<super::locate::LocateWeights>,
}

pub struct GpuModel {
    pub checkpoint: Checkpoint,
    pub low_memory: bool,
    encoder: Encoder,
    budget: Budget,
    max_length: usize,
    engine: Mutex<Engine>,
    last_profile: Mutex<Option<String>>,
    /// The encoder of `"locate"` questions, present when the adapter loaded.
    locate_encoder: Option<crate::locate::LocateEncoder>,
}

// --- CPU-side conversions -------------------------------------------------------------------------------------

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// float8 e4m3fn, round to nearest even, saturating at 448 (the callers clamp first, as the Python side does).
pub fn f32_to_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
    let a = v.abs();
    if a < 2f32.powi(-6) {
        // Subnormal: multiples of 2^-9.
        let q = (a * 2f32.powi(9)).round_ties_even() as u32;
        return if q >= 8 { sign | 0x08 } else { sign | q as u8 };
    }
    let mut e = a.log2().floor() as i32;
    // log2 rounding can misplace the exponent by one at powers of two; fix by checking the mantissa range.
    if a < 2f32.powi(e) {
        e -= 1;
    } else if a >= 2f32.powi(e + 1) {
        e += 1;
    }
    let mut q = ((a / 2f32.powi(e) - 1.0) * 8.0).round_ties_even() as u32;
    if q == 8 {
        e += 1;
        q = 0;
    }
    if e > 8 || (e == 8 && q > 7) {
        return sign | 0x7e; // 448
    }
    sign | (((e + 7) as u8) << 3) | q as u8
}

/// Quantize bf16 rows [n, k] to e4m3 with one f32 scale per row, as fp8_matmul.py's `quantize(rowwise=True)`.
fn quantize_fp8_rows(bits: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut values = vec![0u8; n * k];
    let mut scales = vec![0f32; n];
    let rows_per = n.div_ceil(LOAD_THREADS);
    std::thread::scope(|scope| {
        for ((vchunk, schunk), r0) in values.chunks_mut(rows_per * k).zip(scales.chunks_mut(rows_per)).zip((0..n).step_by(rows_per)) {
            let bits = &bits[r0 * k * 2..];
            scope.spawn(move || {
                for (i, (vrow, scale)) in vchunk.chunks_mut(k).zip(schunk.iter_mut()).enumerate() {
                    let src = &bits[i * k * 2..(i + 1) * k * 2];
                    let row: Vec<f32> = src.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
                    let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let s = (amax / 448.0).max(1e-12);
                    *scale = s;
                    for (dst, v) in vrow.iter_mut().zip(&row) {
                        *dst = f32_to_e4m3((v / s).clamp(-448.0, 448.0));
                    }
                }
            });
        }
    });
    (values, scales)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn f32s_of_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()
}

struct Loader<'a> {
    stream: &'a Arc<CudaStream>,
    weights: &'a Weights,
}

impl Loader<'_> {
    fn vec_bf16(&self, name: &str, len: usize) -> Result<CudaSlice<u16>, CudaError> {
        let (bytes, _) = self.weights.bf16(name, &[Some(len)])?;
        Ok(self.stream.clone_htod(&u16s(bytes))?)
    }

    fn vec_f32_of_bf16(&self, name: &str, len: usize, map: impl Fn(f32) -> f32) -> Result<CudaSlice<f32>, CudaError> {
        let (bytes, _) = self.weights.bf16(name, &[Some(len)])?;
        let values: Vec<f32> = f32s_of_bf16(bytes).into_iter().map(map).collect();
        Ok(self.stream.clone_htod(&values)?)
    }

    fn bf16_matrix(&self, name: &str, n: usize, k: usize, bias: Option<&str>) -> Result<Bf16Weight, CudaError> {
        let (bytes, _) = self.weights.bf16(name, &[Some(n), Some(k)])?;
        let values = self.stream.clone_htod(&u16s(bytes))?;
        let bias = match bias {
            Some(name) => Some(self.vec_bf16(name, n)?),
            None => None,
        };
        Ok(Bf16Weight { values, bias, n, k })
    }

    /// Several bf16 [n_i, k] matrices stacked along the rows.
    fn bf16_stacked(&self, names: &[(&str, usize)], k: usize) -> Result<Bf16Weight, CudaError> {
        let mut all = Vec::new();
        for (name, n) in names {
            let (bytes, _) = self.weights.bf16(name, &[Some(*n), Some(k)])?;
            all.extend(u16s(bytes));
        }
        let n: usize = names.iter().map(|(_, n)| n).sum();
        Ok(Bf16Weight { values: self.stream.clone_htod(&all)?, bias: None, n, k })
    }

    fn fp8(&self, name: &str, n: usize, k: usize) -> Result<Fp8Weight, CudaError> {
        let (bytes, _) = self.weights.bf16(name, &[Some(n), Some(k)])?;
        let (values, scales) = quantize_fp8_rows(bytes, n, k);
        Ok(Fp8Weight { values: self.stream.clone_htod(&values)?, scale: self.stream.clone_htod(&scales)?, n, k })
    }

    /// NVFP4 layers stacked along the rows (one, or gate and up); their input scales must agree.
    fn fp4(&self, prefixes: &[&str], n_each: usize, k: usize) -> Result<Fp4Weight, CudaError> {
        let n = n_each * prefixes.len();
        let mut packed = self.stream.alloc_zeros::<u8>(n * k / 2)?;
        let mut scales = vec![0u8; swizzled_scale_bytes(n, k)];
        let mut decode = None;
        let mut input_encode = None;
        for (i, prefix) in prefixes.iter().enumerate() {
            let layer = self.weights.nvfp4(prefix, n_each, k)?;
            let mut view = packed.slice_mut(i * n_each * k / 2..(i + 1) * n_each * k / 2);
            self.stream.memcpy_htod(layer.packed, &mut view)?;
            let cols = k / 16;
            for row in 0..n_each {
                let src = &layer.scale[row * cols..(row + 1) * cols];
                for (col, &s) in src.iter().enumerate() {
                    scales[swizzled_scale_index(i * n_each + row, col, k)] = s;
                }
            }
            let d = 1.0 / layer.weight_global_scale;
            if let Some(previous) = decode.replace(d)
                && previous != d
            {
                return Err(CudaError::Invalid(format!("{prefix}: weight_global_scale differs from the layer it is merged with")));
            }
            if let Some(previous) = input_encode.replace(layer.input_global_scale)
                && previous != layer.input_global_scale
            {
                return Err(CudaError::Invalid(format!("{prefix}: input_global_scale differs from the layer it is merged with")));
            }
        }
        Ok(Fp4Weight {
            packed,
            scale: self.stream.clone_htod(&scales)?,
            decode: decode.unwrap(),
            input_encode: input_encode.unwrap(),
            n,
            k,
        })
    }

    fn layer_norm(&self, prefix: &str, n: usize) -> Result<(CudaSlice<u16>, CudaSlice<u16>), CudaError> {
        Ok((self.vec_bf16(&format!("{prefix}.weight"), n)?, self.vec_bf16(&format!("{prefix}.bias"), n)?))
    }
}

/// Bytes of every tensor of the text layers, for the memory check.
fn tensor_bytes(weights: &Weights, filter: impl Fn(&str) -> bool) -> usize {
    weights
        .names()
        .filter(|name| filter(name))
        .filter_map(|name| weights.get(name).ok())
        .map(|view| view.data().len())
        .sum()
}

impl GpuModel {
    pub fn load(path: &Path, budget: Budget) -> Result<Self, CudaError> {
        let checkpoint = Checkpoint::load(path)?;
        let text = &checkpoint.model.text_config;
        let vision_cfg = &checkpoint.model.vision_config;
        let weights = Arc::new(Weights::open(path)?);
        let tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json")).map_err(|e| CudaError::Invalid(format!("tokenizer.json: {e}")))?;
        let pad_id = tokenizer.token_to_id("<|endoftext|>").ok_or_else(|| CudaError::Invalid("tokenizer has no <|endoftext|>".into()))?;
        let encoder = Encoder::with_protocol(checkpoint.protocol, Box::new(tokenizer), checkpoint.decision.codes.clone(), pad_id, checkpoint.image_processor.merge_size)
            .map_err(|e| CudaError::Invalid(e.to_string()))?;
        if encoder.image_pad_id != checkpoint.model.image_token_id {
            return Err(CudaError::Invalid("the tokenizer's <|image_pad|> is not config.json's image_token_id".into()));
        }
        let max_length: usize = std::env::var("DECISION_MAX_LENGTH").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);

        let ctx = CudaContext::new(0)?;
        // One stream, so cudarc's per-buffer event tracking (meant for several) is pure overhead, and it would
        // record events inside graph captures. Capture needs a created stream, not the legacy default one.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let (free, total) = ctx.mem_get_info()?;
        tracing::info!("Joint protocol version {}", checkpoint.protocol.version());
        tracing::info!("GPU 0: {:.1} GiB free of {:.1} GiB", free as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64);
        let kernels = Kernels::load(stream.clone())?;
        let lt = Lt::new(stream.clone(), Some(&path.join(".decision-tuning")))?;
        let loader = Loader { stream: &stream, weights: &weights };

        // Memory: the text layers roughly as they will sit on the device (FP4 as stored, FP8 at one byte per bf16
        // pair's half), plus the embedding table and vision tower if they fit with headroom.
        let text_bytes = tensor_bytes(&weights, |n| n.starts_with("language_model.layers."));
        let embed_bytes = tensor_bytes(&weights, |n| n == "language_model.embed_tokens.weight");
        let vision_bytes = tensor_bytes(&weights, |n| n.starts_with("visual."));
        let fp8_saving = tensor_bytes(&weights, |n| n.contains(".linear_attn.in_proj_qkv.") || n.contains(".linear_attn.in_proj_z.") || n.contains(".linear_attn.out_proj.")) / 2;
        let needed = text_bytes - fp8_saving + embed_bytes + vision_bytes;
        let low_memory = match std::env::var("DECISION_LOW_MEMORY").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => free < needed + LOW_MEMORY_HEADROOM,
        };
        if low_memory {
            tracing::warn!("Low memory mode: embeddings on the CPU, no vision tower ({:.1} GiB needed, {:.1} GiB free)", needed as f64 / (1u64 << 30) as f64, free as f64 / (1u64 << 30) as f64);
        }

        let (hidden, inter) = (text.hidden_size, text.intermediate_size);
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for i in 0..text.num_hidden_layers {
            let p = format!("language_model.layers.{i}");
            let mixer = if text.is_full_attention(i) {
                let q_dim = text.num_attention_heads * text.head_dim;
                let kv_dim = text.num_key_value_heads * text.head_dim;
                Mixer::Full(FullAttention {
                    q: loader.fp4(&[&format!("{p}.self_attn.q_proj")], 2 * q_dim, hidden)?,
                    k: loader.fp4(&[&format!("{p}.self_attn.k_proj")], kv_dim, hidden)?,
                    v: loader.fp4(&[&format!("{p}.self_attn.v_proj")], kv_dim, hidden)?,
                    o: loader.fp4(&[&format!("{p}.self_attn.o_proj")], hidden, q_dim)?,
                    q_norm: loader.vec_bf16(&format!("{p}.self_attn.q_norm.weight"), text.head_dim)?,
                    k_norm: loader.vec_bf16(&format!("{p}.self_attn.k_norm.weight"), text.head_dim)?,
                })
            } else {
                let qkv_dim = text.linear_qkv_dim();
                let v_dim = text.linear_value_dim();
                let heads = text.linear_num_value_heads;
                let (conv_bytes, _) = weights.bf16(&format!("{p}.linear_attn.conv1d.weight"), &[Some(qkv_dim), Some(1), Some(text.linear_conv_kernel_dim)])?;
                Mixer::Linear(LinearAttention {
                    qkv: loader.fp8(&format!("{p}.linear_attn.in_proj_qkv.weight"), qkv_dim, hidden)?,
                    z: loader.fp8(&format!("{p}.linear_attn.in_proj_z.weight"), v_dim, hidden)?,
                    ab: loader.bf16_stacked(&[(&format!("{p}.linear_attn.in_proj_a.weight"), heads), (&format!("{p}.linear_attn.in_proj_b.weight"), heads)], hidden)?,
                    conv: stream.clone_htod(&u16s(conv_bytes))?,
                    a_log_exp: loader.vec_f32_of_bf16(&format!("{p}.linear_attn.A_log"), heads, f32::exp)?,
                    dt_bias: loader.vec_f32_of_bf16(&format!("{p}.linear_attn.dt_bias"), heads, |v| v)?,
                    norm: loader.vec_bf16(&format!("{p}.linear_attn.norm.weight"), text.linear_value_head_dim)?,
                    out: loader.fp8(&format!("{p}.linear_attn.out_proj.weight"), hidden, v_dim)?,
                })
            };
            layers.push(TextLayer {
                input_norm: loader.vec_bf16(&format!("{p}.input_layernorm.weight"), hidden)?,
                post_norm: loader.vec_bf16(&format!("{p}.post_attention_layernorm.weight"), hidden)?,
                mixer,
                gate_up: loader.fp4(&[&format!("{p}.mlp.gate_proj"), &format!("{p}.mlp.up_proj")], inter, hidden)?,
                down: loader.fp4(&[&format!("{p}.mlp.down_proj")], hidden, inter)?,
            });
            if i % 8 == 7 {
                tracing::info!("Loaded {} of {} layers", i + 1, text.num_hidden_layers);
            }
        }
        let final_norm = loader.vec_bf16("language_model.norm.weight", hidden)?;
        let readout = loader.bf16_matrix("weight", crate::config::MAX_OPTIONS, hidden, None)?;
        let embeddings = if low_memory {
            Embeddings::Host { weights: Arc::clone(&weights), name: "language_model.embed_tokens.weight".into() }
        } else {
            let (bytes, _) = weights.bf16("language_model.embed_tokens.weight", &[Some(text.vocab_size), Some(hidden)])?;
            Embeddings::Device(stream.clone_htod(&u16s(bytes))?)
        };
        let vision = if low_memory {
            None
        } else {
            let vh = vision_cfg.hidden_size;
            let patch_len = vision_cfg.in_channels * vision_cfg.temporal_patch_size * vision_cfg.patch_size * vision_cfg.patch_size;
            let (pe_bytes, _) = weights.bf16("visual.patch_embed.proj.weight", &[Some(vh), Some(vision_cfg.in_channels), Some(vision_cfg.temporal_patch_size), Some(vision_cfg.patch_size), Some(vision_cfg.patch_size)])?;
            let patch_embed = Bf16Weight { values: stream.clone_htod(&u16s(pe_bytes))?, bias: Some(loader.vec_bf16("visual.patch_embed.proj.bias", vh)?), n: vh, k: patch_len };
            let mut blocks = Vec::with_capacity(vision_cfg.depth);
            for b in 0..vision_cfg.depth {
                let p = format!("visual.blocks.{b}");
                blocks.push(VisionBlock {
                    norm1: loader.layer_norm(&format!("{p}.norm1"), vh)?,
                    norm2: loader.layer_norm(&format!("{p}.norm2"), vh)?,
                    qkv: loader.bf16_matrix(&format!("{p}.attn.qkv.weight"), 3 * vh, vh, Some(&format!("{p}.attn.qkv.bias")))?,
                    proj: loader.bf16_matrix(&format!("{p}.attn.proj.weight"), vh, vh, Some(&format!("{p}.attn.proj.bias")))?,
                    fc1: loader.bf16_matrix(&format!("{p}.mlp.linear_fc1.weight"), vision_cfg.intermediate_size, vh, Some(&format!("{p}.mlp.linear_fc1.bias")))?,
                    fc2: loader.bf16_matrix(&format!("{p}.mlp.linear_fc2.weight"), vh, vision_cfg.intermediate_size, Some(&format!("{p}.mlp.linear_fc2.bias")))?,
                });
            }
            let merged = vh * vision_cfg.spatial_merge_size * vision_cfg.spatial_merge_size;
            Some(Vision {
                patch_embed,
                pos_embed: {
                    let (bytes, _) = weights.bf16("visual.pos_embed.weight", &[Some(vision_cfg.num_position_embeddings), Some(vh)])?;
                    stream.clone_htod(&u16s(bytes))?
                },
                blocks,
                merger_norm: loader.layer_norm("visual.merger.norm", vh)?,
                merger_fc1: loader.bf16_matrix("visual.merger.linear_fc1.weight", merged, merged, Some("visual.merger.linear_fc1.bias"))?,
                merger_fc2: loader.bf16_matrix("visual.merger.linear_fc2.weight", vision_cfg.out_hidden_size, merged, Some("visual.merger.linear_fc2.bias"))?,
            })
        };
        let weights_on_device = DeviceWeights { embeddings, layers, final_norm, readout, vision };

        // A multiple of the row bucket: the activation matmuls round their row count up to one.
        let max_tokens = bucket_rows(budget.max_tokens.max(ROW_BUCKET));
        // Locate: a version 4 checkpoint with locate-span/ beside it (DECISION_LOCATE=0 leaves it out; low memory
        // mode has no room for it).
        let locate_dir = path.join("locate-span");
        let want_locate = !low_memory
            && checkpoint.protocol == crate::config::Protocol::ChunkedV4
            && std::env::var("DECISION_LOCATE").map_or(true, |v| v != "0")
            && locate_dir.join("locate_config.json").is_file();
        let workspace = Workspace::allocate(&stream, &checkpoint, max_tokens, !low_memory, budget.max_rows.max(1), weights_on_device.readout.n, want_locate)?;
        let (free_after, _) = ctx.mem_get_info()?;
        tracing::info!("Weights and workspace on the device; {:.1} GiB free", free_after as f64 / (1u64 << 30) as f64);
        let profile = std::env::var("DECISION_PROFILE").is_ok_and(|v| v == "1");
        if profile {
            tracing::warn!("DECISION_PROFILE=1: every pass stage is timed with a sync; expect slower passes");
        }
        let graphs = Graphs::new(stream.clone());
        let mut engine = Engine { stream, lt, kernels, weights: weights_on_device, workspace, profile, last_profile: None, graphs, locate: None };

        // Warm up: CUDA loads each kernel on its first launch and cuBLASLt its own on the first call of each
        // row bucket (the first request after a start took about 2 s, and the first of each new length 50 to
        // 130 ms). One pass per bucket up to 2048 tokens; longer requests pay once.
        // Every bucket up to 4096 tokens (64 apart to 2048, then 256 apart); the matmul algorithms are tuned
        // only during these passes, so a longer request's first bucket costs a plan but no tuning.
        let warm_started = std::time::Instant::now();
        let mut passes = 0;
        engine.lt.set_tuning(true);
        for length in warm_lengths(max_tokens) {
            passes += 1;
            let row = Encoded {
                keys: vec!["warm".into()],
                counts: vec![2],
                input_ids: vec![pad_id; length],
                markers: vec![length - 1],
                images: Vec::new(),
                pixels: Vec::new(),
                locate: None,
            };
            forward::run(&mut engine, &checkpoint, &[&row])?;
        }
        engine.lt.set_tuning(false);
        engine.lt.save_tuning();
        engine.last_profile = None;
        // A graph of the text layers per warmed bucket: replayed in one call instead of about 700 launches.
        let use_graphs = std::env::var("DECISION_GRAPHS").map_or(true, |v| v != "0") && !low_memory && !profile;
        if use_graphs {
            let capture_started = std::time::Instant::now();
            for length in warm_lengths(max_tokens) {
                forward::capture(&mut engine, &checkpoint, length)?;
            }
            tracing::info!("{} graphs captured in {:.0} ms", engine.graphs.len(), capture_started.elapsed().as_secs_f64() * 1000.0);
        }
        // The tokenizer builds its pre-tokenizer regexes on first use; one encode pays that before serving.
        let _ = encoder.count_tokens(&"The dashboard shows 'No data' after the update; the raw table has rows. ".repeat(40));
        tracing::info!("{passes} warm-up passes in {:.0} ms", warm_started.elapsed().as_secs_f64() * 1000.0);
        // Does a sequence's result depend on what shares its pass? Measured here on this GPU, and enforced when
        // DECISION_BATCH_INVARIANT=1: if the pinned algorithms do not make results identical, passes fall back to
        // one sequence each, which is invariant by construction (a sequence then always runs at its own size).
        let mut budget = budget;
        match Self::batch_dependence(&mut engine, &checkpoint, &encoder, max_tokens, budget.max_rows) {
            Ok(Some((packings, differing, largest))) => {
                let (invariant, unpinned) = (engine.lt.invariant(), engine.lt.unpinned());
                if differing == 0 && invariant && unpinned == 0 {
                    tracing::info!("Batch invariance verified: a sequence alone and in {packings} other packings gave bit-identical results");
                } else if invariant {
                    budget.max_rows = 1;
                    tracing::error!(
                        "Batch invariance NOT achieved by pinning ({differing} of {packings} packings differ, by up to {largest:.4}; {unpinned} plans unpinned): \
                         serving one sequence per pass instead, which is invariant but batches nothing"
                    );
                } else if differing == 0 {
                    tracing::info!("A sequence alone and in {packings} other packings gave bit-identical results");
                } else {
                    tracing::info!(
                        "Results depend on what shares a pass: {differing} of {packings} packings moved a probability, by up to {largest:.4}. \
                         DECISION_BATCH_INVARIANT=1 pins the matmul algorithms so they do not"
                    );
                }
            }
            Ok(None) => {
                if engine.lt.invariant() && budget.max_rows > 1 {
                    budget.max_rows = 1;
                    tracing::warn!("Batch invariance could not be checked with this batch budget: serving one sequence per pass");
                }
            }
            Err(error) => {
                tracing::error!("The batch invariance check failed to run: {error}");
                if engine.lt.invariant() {
                    budget.max_rows = 1;
                }
            }
        }
        engine.last_profile = None;

        // The adapter loads last and never stops the server: without it, locate questions are refused.
        let mut locate_encoder = None;
        if want_locate {
            let started = std::time::Instant::now();
            match Self::load_locate(&mut engine, &checkpoint, &locate_dir, path, pad_id, max_tokens) {
                Ok(encoder) => {
                    let (free, _) = ctx.mem_get_info()?;
                    tracing::info!("Locate adapter loaded and checked in {:.1} s; {:.1} GiB free", started.elapsed().as_secs_f64(), free as f64 / (1u64 << 30) as f64);
                    locate_encoder = Some(encoder);
                }
                Err(error) => {
                    engine.locate = None;
                    tracing::error!("Locate is unavailable: {error}");
                }
            }
        }
        Ok(Self { checkpoint, low_memory, encoder, budget, max_length, engine: Mutex::new(engine), last_profile: Mutex::new(None), locate_encoder })
    }

    /// Run one sequence alone, then inside packs of other sequences (before and after it, in several row
    /// buckets), and compare its probabilities bit for bit: (packings tried, packings that differ, largest
    /// difference). `None` when the budget allows no pack of two sequences.
    fn batch_dependence(engine: &mut Engine, checkpoint: &Checkpoint, encoder: &Encoder, max_tokens: usize, max_rows: usize) -> Result<Option<(usize, usize, f32)>, CudaError> {
        use crate::protocol::{Question, Request};
        use serde_json::{Value, json};
        const TEXT: &str = "Hi team, the March invoice was charged twice on our card and the second charge has not been refunded. \
                            We need this fixed before Friday or we will have to pause the account. Thanks, Dana. ";
        let questions = vec![
            ("urgent".to_string(), Question::Noul { criteria: None, instructions: Some(Value::String("Is this urgent?".into())) }),
            (
                "team".to_string(),
                Question::Choice { criteria: json!({"billing": "payments and refunds", "support": "product problems", "sales": "plans and pricing"}).as_object().cloned().unwrap_or_default(), instructions: None },
            ),
        ];
        let row = |repeats: usize| -> Result<Encoded, CudaError> {
            let request = Request { state: Value::String(TEXT.repeat(repeats)), questions: questions.clone(), images: Vec::new() };
            let mut rows = encoder.plan(&request, &[], None).map_err(|e| CudaError::Invalid(e.to_string()))?;
            Ok(rows.remove(0))
        };
        let probe = row(2)?;
        let fillers = [row(1)?, row(6)?, row(20)?, row(45)?];
        let f = |i: usize| &fillers[i];
        let packs: Vec<(Vec<&Encoded>, usize)> = vec![
            (vec![&probe, f(0)], 0),
            (vec![f(0), &probe], 1),
            (vec![f(1), &probe, f(0)], 1),
            (vec![&probe, f(2)], 0),
            (vec![f(2), f(1), &probe], 2),
            (vec![f(3), &probe], 1),
            (vec![f(3), f(2), &probe, f(1)], 2),
        ];
        let alone = forward::run(engine, checkpoint, &[&probe])?.remove(0);
        let (mut tried, mut differing, mut largest) = (0, 0, 0f32);
        for (pack, at) in &packs {
            if pack.len() > max_rows || pack.iter().map(|r| r.length()).sum::<usize>() > max_tokens {
                continue;
            }
            let packed = forward::run(engine, checkpoint, pack)?.remove(*at);
            tried += 1;
            let difference = alone.iter().flatten().zip(packed.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let identical = alone.iter().flatten().zip(packed.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits());
            if !identical {
                differing += 1;
                largest = largest.max(difference);
            }
        }
        Ok((tried > 0).then_some((tried, differing, largest)))
    }

    /// Load `locate-span/`, build its encoder, and run one small locate pass so a broken adapter or kernel shows
    /// at startup rather than on a request.
    fn load_locate(engine: &mut Engine, checkpoint: &Checkpoint, directory: &Path, checkpoint_path: &Path, pad_id: u32, max_tokens: usize) -> Result<crate::locate::LocateEncoder, CudaError> {
        let invalid = |message: String| CudaError::Invalid(message);
        let text = std::fs::read_to_string(directory.join("locate_config.json")).map_err(|e| invalid(format!("locate_config.json: {e}")))?;
        let config: crate::locate::LocateConfig = serde_json::from_str(&text).map_err(|e| invalid(format!("locate_config.json: {e}")))?;
        let tokenizer = tokenizers::Tokenizer::from_file(checkpoint_path.join("tokenizer.json")).map_err(|e| invalid(format!("tokenizer.json: {e}")))?;
        if let Some(token) = tokenizer.id_to_token(config.marker_id) {
            return Err(invalid(format!("the Locate marker id {} is the tokenizer's {token}", config.marker_id)));
        }
        let encoder = crate::locate::LocateEncoder::new(Box::new(tokenizer), checkpoint.decision.codes.clone(), pad_id, checkpoint.image_processor.merge_size, config.marker_id)
            .map_err(|e| invalid(e.to_string()))?;
        engine.locate = Some(super::locate::LocateWeights::load(&engine.stream, checkpoint, directory, &config, max_tokens)?);
        // The adapter records the full-precision checkpoint it was trained on; this one is its quantization, so
        // the recorded file hashes are not enforced (config.json differs by its quantization section).
        tracing::info!(
            "Locate adapter: rank {} on {} layers, trained on {}@{}",
            config.lora.rank,
            checkpoint.model.text_config.num_hidden_layers,
            config.base.repo.as_deref().unwrap_or("an unnamed base"),
            config.base.revision.as_deref().map_or("?", |r| &r[..r.len().min(7)])
        );
        let keys = vec!["first".to_string(), "second".to_string()];
        let rows = encoder
            .plan("Acme Corp sent invoice 4471 to Jane Doe on March 3.", &keys, &["Company names".to_string(), "Dates".to_string()], Some(max_tokens))
            .map_err(|e| invalid(e.to_string()))?;
        for row in &rows {
            let spans = super::locate::run(engine, checkpoint, row)?;
            tracing::debug!("Locate warm-up: {:?} spans", spans.iter().map(Vec::len).collect::<Vec<_>>());
        }
        Ok(encoder)
    }
}

/// The buckets warmed, tuned and captured at load: 64 apart to 2048 tokens, then 256 apart to 4096.
fn warm_lengths(max_tokens: usize) -> impl Iterator<Item = usize> {
    (ROW_BUCKET..=ROW_BUCKET_FROM)
        .step_by(ROW_BUCKET)
        .chain((ROW_BUCKET_FROM + ROW_BUCKET_LARGE..=4096).step_by(ROW_BUCKET_LARGE))
        .filter(move |&l| l <= max_tokens)
}

impl Workspace {
    fn allocate(stream: &Arc<CudaStream>, checkpoint: &Checkpoint, n: usize, vision: bool, max_seqs: usize, options: usize, locate: bool) -> Result<Self, CudaError> {
        let text = &checkpoint.model.text_config;
        let vc = &checkpoint.model.vision_config;
        let hidden = text.hidden_size;
        let wide = 2 * text.intermediate_size;
        let qkv_dim = text.linear_qkv_dim();
        let v_dim = text.linear_value_dim();
        let heads = text.linear_num_value_heads;
        let counts = forward::Counts::of(n, max_seqs);
        // A locate pass chunks its context and each of up to 128 question blocks separately.
        let max_chunks = if locate { n / super::kernels::DELTA_CHUNK + max_seqs.max(crate::locate::MAX_QUESTIONS + 2) } else { counts.chunks };
        let max_patches = if vision { MAX_IMAGES * (checkpoint.image_processor.size.longest_edge as usize / (vc.patch_size * vc.patch_size)) } else { 64 };
        let max_patches = bucket_rows(max_patches);
        let vh = vc.hidden_size;
        let patch_len = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        let merged = vh * vc.spatial_merge_size * vc.spatial_merge_size;
        Ok(Self {
            max_tokens: n,
            h: stream.alloc_zeros(n * hidden)?,
            normed: stream.alloc_zeros(n * hidden)?,
            fp4_packed: stream.alloc_zeros(n * text.intermediate_size / 2)?,
            fp4_scales: stream.alloc_zeros(swizzled_scale_bytes(n, text.intermediate_size))?,
            fp8_values: stream.alloc_zeros(n * v_dim.max(hidden))?,
            fp8_scales: stream.alloc_zeros(n)?,
            fp8_acc: stream.alloc_zeros(n * qkv_dim)?,
            z_acc: stream.alloc_zeros(n * v_dim)?,
            wide: stream.alloc_zeros(n * wide)?,
            mid: stream.alloc_zeros(n * qkv_dim)?,
            z: stream.alloc_zeros(n * v_dim)?,
            mixed: stream.alloc_zeros(n * v_dim)?,
            k_rot: stream.alloc_zeros(n * text.num_key_value_heads * text.head_dim)?,
            v: stream.alloc_zeros(n * text.num_key_value_heads * text.head_dim)?,
            ab: stream.alloc_zeros(n * 2 * heads)?,
            out: stream.alloc_zeros(n * hidden)?,
            delta_u: stream.alloc_zeros(n * heads * text.linear_value_head_dim)?,
            delta_w: stream.alloc_zeros(n * heads * text.linear_value_head_dim)?,
            cum_decay: stream.alloc_zeros(n * heads)?,
            delta_intra: stream.alloc_zeros(max_chunks * heads * 64 * 64)?,
            delta_states: stream.alloc_zeros(max_chunks * heads * text.linear_key_head_dim * text.linear_value_head_dim)?,
            delta_vnew: stream.alloc_zeros(max_chunks * heads * text.linear_value_head_dim * 64)?,
            delta_kt: stream.alloc_zeros(max_chunks * heads * text.linear_key_head_dim * 64)?,
            max_chunks,
            positions: stream.alloc_zeros(n * 3)?,
            seq_of: stream.alloc_zeros(n)?,
            ids: stream.alloc_zeros(n)?,
            attn_tiles: stream.alloc_zeros(3 * counts.tiles)?,
            delta_chunks: stream.alloc_zeros(4 * counts.chunks)?,
            delta_seqs: stream.alloc_zeros(4 * counts.seqs)?,
            markers: stream.alloc_zeros(n)?,
            logits: stream.alloc_zeros(n * options)?,
            max_seqs,
            max_patches,
            vx: stream.alloc_zeros(max_patches * vh)?,
            vnormed: stream.alloc_zeros(max_patches * vh)?,
            vqkv: stream.alloc_zeros(max_patches * 3 * vh)?,
            vattn: stream.alloc_zeros(max_patches * vh)?,
            vmlp: stream.alloc_zeros(max_patches * vc.intermediate_size)?,
            vout: stream.alloc_zeros(max_patches * vh)?,
            vmerged: stream.alloc_zeros(max_patches / 4 * merged)?,
            vembeds: stream.alloc_zeros(max_patches / 4 * vc.out_hidden_size)?,
            vpixels: stream.alloc_zeros(max_patches * patch_len)?,
        })
    }
}

impl Model for GpuModel {
    fn encoder(&self) -> &Encoder {
        &self.encoder
    }
    fn max_length(&self) -> usize {
        self.max_length
    }
    fn budget(&self) -> Budget {
        self.budget
    }
    fn image_settings(&self) -> ImageSettings {
        let p = &self.checkpoint.image_processor;
        ImageSettings {
            patch_size: p.patch_size,
            merge_size: p.merge_size,
            temporal_patch_size: p.temporal_patch_size,
            min_pixels: p.size.shortest_edge,
            max_pixels: self.checkpoint.decision.max_pixels.unwrap_or(p.size.longest_edge),
            mean: p.image_mean,
            std: p.image_std,
        }
    }
    fn last_profile(&self) -> Option<String> {
        self.last_profile.lock().clone()
    }
    fn locate(&self) -> Option<&crate::locate::LocateEncoder> {
        self.locate_encoder.as_ref()
    }
    fn run_locate(&self, row: &Encoded) -> Result<Vec<Vec<crate::locate::TokenSpan>>, PassError> {
        let mut engine = self.engine.lock();
        super::locate::run(&mut engine, &self.checkpoint, row).map_err(|error| match error {
            CudaError::OutOfMemory => PassError::OutOfMemory,
            CudaError::Invalid(message) => PassError::Request(message),
            other => PassError::Internal(other.to_string()),
        })
    }
    fn run_pass(&self, rows: &[&Encoded]) -> Result<Vec<RowAnswers>, PassError> {
        let mut engine = self.engine.lock();
        let result = forward::run(&mut engine, &self.checkpoint, rows);
        if let Some(report) = engine.last_profile.take() {
            *self.last_profile.lock() = Some(report);
        }
        result.map_err(|error| match error {
            CudaError::OutOfMemory => PassError::OutOfMemory,
            CudaError::Invalid(message) => PassError::Request(message),
            other => PassError::Internal(other.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::e4m3_to_f32;

    #[test]
    fn e4m3_round_trips() {
        for byte in 0..=0xffu8 {
            let value = e4m3_to_f32(byte);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f32_to_e4m3(value), if value == 0.0 && byte == 0x80 { 0x80 } else { byte }, "byte {byte:#x} -> {value}");
        }
        assert_eq!(f32_to_e4m3(448.0), 0x7e);
        assert_eq!(f32_to_e4m3(1000.0), 0x7e);
        assert_eq!(f32_to_e4m3(-1.0), 0xb8);
        // Ties to even: 1.0625 is halfway between 1.0 (m=0) and 1.125 (m=1) -> 1.0; 1.1875 -> 1.25 (m=2).
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_e4m3(1.1875), 0x3a);
        assert_eq!(f32_to_e4m3(2f32.powi(-10)), 0x00); // half of the smallest subnormal: ties to even -> 0
        assert_eq!(f32_to_e4m3(3.0 * 2f32.powi(-10)), 0x02); // 1.5 subnormal steps -> ties to even -> 2
    }
}
