//! Production HTTP server for `mgx serve`:
//! - OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/models` (streaming SSE + non-streaming)
//! - Anthropic `/v1/messages` (streaming SSE + non-streaming, `thinking` + `text` blocks)
//! - Embedded llama.cpp WebUI (`webui/dist` via `rust-embed`) + `/props`, `/slots`, `/health`
//! - Dedicated GPU worker thread with exact KV prefix reuse + DFlash-2 Block-16 + `--burst-edit`

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use base64::Engine as _;
use mgx_core::chat::{
    extract_tool_param_schemas, render_chat_prompt, render_chat_prompt_with_tools, ChatMessage,
    ReasoningEffort, StreamSegmentParser, ToolCall, ToolParamSchemas, IMG_SENTINEL, TOK_EOM,
    TOK_EOS, TOK_EOT, TOK_IMAGE_END, TOK_IMAGE_START, TOK_MESSAGE, TOK_PATCH, TOK_START,
};
use mgx_core::vision::{image_prefix_tag, EncodedImage, ImageInput};
use crate::backend::{MgxEngine, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K};
use rust_embed::RustEmbed;
use serde::Deserialize;
use serde_json::{json, Value};
use tokenizers::Tokenizer;
use tokio::sync::{mpsc, oneshot};

use crate::sampling::{
    build_ze_tree16, exp_race_draw, sample_from_dist, sample_residual, target_dist_with_params,
    verify_linear_ze, verify_ze_tree16, SampleParams, SpecGovernor, SpecMode, XorShift64,
};
use crate::suffix::{linear_draft_tree16, SuffixDrafterV5};

#[derive(RustEmbed)]
#[folder = "webui/dist"]
struct EmbeddedAssets;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub model_name: String,
    pub host: String,
    pub port: u16,
    pub ctx: usize,
    pub default_max_tokens: usize,
    pub default_effort: ReasoningEffort,
    pub default_no_think: bool,
    pub burst_edit: bool,
    pub spec_mode: SpecMode,
    pub has_dflash2: bool,
    pub has_vision: bool,
    pub webui_dir: Option<PathBuf>,
}

/// A fully loaded resident model instance hosted inside `mgx serve`.
pub struct ResidentModel {
    pub id: String,
    pub eng: MgxEngine,
    pub tok: Tokenizer,
    pub ctx: usize,
    pub default_effort: ReasoningEffort,
    pub has_dflash2: bool,
    pub has_vision: bool,
    pub has_engram: bool,
    /// Control-vector projection scale applied when routing to `id` (0.0 = stock).
    pub cvec_scale: f32,
    /// Optional zero-RAM virtual aliases sharing this engine slot with a different `cvec_scale`
    /// (e.g. `("Muse-Glimmer-1.5-30B-Uncensored", 1.0)`).
    pub cvec_aliases: Vec<(String, f32)>,
}

#[derive(Debug, Clone)]
struct ModelMeta {
    id: String,
    slot_idx: usize,
    cvec_scale: f32,
    tok: Arc<Tokenizer>,
    ctx: usize,
    default_effort: ReasoningEffort,
    default_params: SampleParams,
    has_dflash2: bool,
    has_vision: bool,
    has_engram: bool,
}

#[derive(Debug, Clone, Default)]
struct LiveStats {
    state: &'static str,
    active_model: String,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    decoded_tokens: usize,
    prefill_tok_per_sec: f64,
    decode_tok_per_sec: f64,
    avg_tok_per_step: f64,
    total_tokens_served: usize,
    total_requests: usize,
}

enum StreamEvent {
    Delta { reasoning: String, content: String },
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prefill_ms: f64,
        decode_ms: f64,
        avg_tok_per_step: f64,
        finish_reason: &'static str,
    },
    Error(String),
}

struct GenJob {
    slot_idx: usize,
    model_id: String,
    cvec_scale: f32,
    prompt_ids: Vec<u32>,
    images: Vec<ImageInput>,
    max_tokens: usize,
    force_user_recipient: bool,
    tool_schemas: ToolParamSchemas,
    params: SampleParams,
    stop: Vec<String>,
    tx: mpsc::UnboundedSender<StreamEvent>,
}

struct AppState {
    cfg: ServeConfig,
    models: Vec<ModelMeta>,
    job_tx: mpsc::UnboundedSender<GenJob>,
    stats: Arc<Mutex<LiveStats>>,
}

impl AppState {
    /// Route a requested `model` string to one of the resident models.
    /// Exact match -> case-insensitive match -> basename after `/` match -> primary model 0.
    fn resolve_model(&self, requested: Option<&str>) -> (usize, &ModelMeta) {
        let req = match requested.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => s,
            None => return (0, &self.models[0]),
        };
        if let Some((i, m)) = self.models.iter().enumerate().find(|(_, m)| m.id == req) {
            return (i, m);
        }
        if let Some((i, m)) = self
            .models
            .iter()
            .enumerate()
            .find(|(_, m)| m.id.eq_ignore_ascii_case(req))
        {
            return (i, m);
        }
        let req_tail = req.rsplit('/').next().unwrap_or(req);
        if let Some((i, m)) = self.models.iter().enumerate().find(|(_, m)| {
            let m_tail = m.id.rsplit('/').next().unwrap_or(&m.id);
            m_tail.eq_ignore_ascii_case(req_tail)
        }) {
            return (i, m);
        }
        (0, &self.models[0])
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn req_id(prefix: &str) -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_ts())
}

struct WorkerSlot {
    eng: MgxEngine,
    tok: Arc<Tokenizer>,
    active_cvec_scale: f32,
    cached_tokens: Vec<u32>,
    suffix_drafter: SuffixDrafterV5,
}

/// Spawn the dedicated OS thread owning all resident `MgxEngine` instances (CUDA/Metal thread-affine).
/// Each resident model retains its own independent KV prefix cache and SuffixDrafterV5 for 0 ms switching!
fn spawn_engine_worker(
    models: Vec<(MgxEngine, Arc<Tokenizer>, f32)>,
    burst_edit: bool,
    spec_mode: SpecMode,
    stats: Arc<Mutex<LiveStats>>,
) -> mpsc::UnboundedSender<GenJob> {
    let (tx, mut rx) = mpsc::unbounded_channel::<GenJob>();
    std::thread::spawn(move || {
        let mut slots: Vec<WorkerSlot> = models
            .into_iter()
            .map(|(eng, tok, init_cvec_scale)| {
                let suffix_drafter = SuffixDrafterV5::new(tok.clone());
                WorkerSlot {
                    eng,
                    tok,
                    active_cvec_scale: init_cvec_scale,
                    cached_tokens: Vec::new(),
                    suffix_drafter,
                }
            })
            .collect();
        while let Some(job) = rx.blocking_recv() {
            let idx = job.slot_idx.min(slots.len().saturating_sub(1));
            let slot = &mut slots[idx];
            if (slot.active_cvec_scale - job.cvec_scale).abs() > 1e-6 {
                slot.eng.set_cvec_scale(job.cvec_scale);
                slot.eng.reset();
                slot.cached_tokens.clear();
                slot.active_cvec_scale = job.cvec_scale;
            }
            if let Ok(mut st) = stats.lock() {
                st.active_model = job.model_id.clone();
            }
            let res = run_single_job(
                &mut slot.eng,
                &slot.tok,
                burst_edit,
                spec_mode,
                &mut slot.cached_tokens,
                &mut slot.suffix_drafter,
                &stats,
                &job,
            );
            if let Err(e) = res {
                let _ = job.tx.send(StreamEvent::Error(format!("{e:#}")));
            }
            if let Ok(mut st) = stats.lock() {
                st.state = "idle";
            }
        }
    });
    tx
}

#[allow(clippy::too_many_arguments)]
fn run_single_job(
    eng: &mut MgxEngine,
    tok: &Tokenizer,
    burst_edit: bool,
    spec_mode: SpecMode,
    cached_tokens: &mut Vec<u32>,
    suffix_drafter: &mut SuffixDrafterV5,
    stats: &Arc<Mutex<LiveStats>>,
    job: &GenJob,
) -> Result<()> {
    // Expand multimodal `<|patch|>` placeholders into `<|image_start|> + N*<|patch|> + <|image_end|>`
    // with collision-free synthetic high-bit prefix-cache keys (matching q4x!).
    let (expanded_ids, cache_keys, img_spans): (Vec<u32>, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>) =
        if !job.images.is_empty() {
            let mut encoded: Vec<(Arc<EncodedImage>, u32)> = Vec::with_capacity(job.images.len());
            for img in &job.images {
                let enc = eng.encode_image_raw(&img.bytes)?;
                let tag = image_prefix_tag(&img.bytes);
                encoded.push((enc, tag));
            }
            let extra: usize = encoded.iter().map(|(e, _)| e.n_tokens + 2).sum();
            let mut exp = Vec::with_capacity(job.prompt_ids.len() + extra);
            let mut keys = Vec::with_capacity(job.prompt_ids.len() + extra);
            let mut spans = Vec::with_capacity(encoded.len());
            let mut img_idx = 0usize;
            for &tid in &job.prompt_ids {
                if tid == TOK_PATCH && img_idx < encoded.len() {
                    let (ref enc, tag) = encoded[img_idx];
                    exp.push(TOK_IMAGE_START);
                    keys.push(TOK_IMAGE_START);
                    let s = exp.len();
                    exp.resize(s + enc.n_tokens, TOK_PATCH);
                    keys.resize(s + enc.n_tokens, tag);
                    spans.push((s, enc.clone()));
                    exp.push(TOK_IMAGE_END);
                    keys.push(TOK_IMAGE_END);
                    img_idx += 1;
                } else {
                    exp.push(tid);
                    keys.push(tid);
                }
            }
            anyhow::ensure!(
                img_idx == encoded.len(),
                "image placeholder mismatch: matched {img_idx} of {} images",
                encoded.len()
            );
            (exp, keys, spans)
        } else {
            (job.prompt_ids.clone(), job.prompt_ids.clone(), Vec::new())
        };

    let prompt_len = expanded_ids.len();
    anyhow::ensure!(prompt_len > 0, "empty prompt");
    anyhow::ensure!(
        prompt_len + 16 <= eng.max_ctx,
        "prompt ({prompt_len} tok) exceeds context window ({})",
        eng.max_ctx
    );

    // Exact KV prefix reuse: find longest common prefix with cached KV (text + hashed images).
    let mut common = 0usize;
    let max_cmp = cached_tokens.len().min(prompt_len);
    while common < max_cmp && cached_tokens[common] == cache_keys[common] {
        common += 1;
    }
    // Always re-evaluate at least the final prompt token so we get fresh logits & anchor!
    if common == prompt_len {
        common = prompt_len.saturating_sub(1);
    }
    // Never split mid-image span if prefix boundary landed inside an image.
    for (s, enc) in &img_spans {
        if common > *s && common < s + enc.n_tokens {
            common = *s;
        }
    }
    let rollback = cached_tokens.len().saturating_sub(common);
    // SWA-2048 ring buffer cap is 4096 on Metal (2592 on CUDA), so rollback up to 512 is always
    // exact on CUDA and up to 2048 is exact on Metal!
    let max_rollback: usize = if cfg!(feature = "metal") { 2048 } else { 512 };
    let can_reuse = common > 0 && rollback <= max_rollback;
    let prefix_used = if can_reuse { common } else { 0 };
    if prefix_used == 0 {
        eng.reset();
        cached_tokens.clear();
    } else {
        eng.pos = prefix_used;
        eng.sync_prefix_tokens(&expanded_ids[..prefix_used]);
        cached_tokens.truncate(prefix_used);
    }

    if let Ok(mut st) = stats.lock() {
        st.state = "prefill";
        st.prompt_tokens = prompt_len;
        st.cached_prompt_tokens = prefix_used;
        st.decoded_tokens = 0;
        st.total_requests += 1;
    }

    let suffix = &expanded_ids[prefix_used..];
    let has_suffix_img = img_spans
        .iter()
        .any(|(s, enc)| *s + enc.n_tokens > prefix_used);
    let t_pre0 = Instant::now();
    let first = if has_suffix_img {
        eng.prefill_multimodal_with_dflash(suffix, &img_spans)?
    } else if eng.has_dflash2() {
        eng.prefill_with_dflash(suffix)?
    } else {
        eng.forward(suffix)?
    };
    let prefill_ms = t_pre0.elapsed().as_secs_f64() * 1e3;
    cached_tokens.extend_from_slice(&cache_keys[prefix_used..]);
    if burst_edit {
        suffix_drafter.on_prefill(cached_tokens.len());
    }

    let mut rng = XorShift64::new(job.params.seed);
    let p0 = target_dist_with_params(&first[first.len() - 1], &job.params, cached_tokens, &[]);
    let mut anchor = if spec_mode != SpecMode::Linear && job.params.temperature > 1e-5 {
        exp_race_draw(&p0, job.params.seed, eng.pos).0
    } else {
        sample_from_dist(&p0, rng.next_f32())
    };
    let mut parser =
        StreamSegmentParser::with_tool_schemas(job.force_user_recipient, job.tool_schemas.clone());
    let mut dec_stream = tok.decode_stream(false);

    let mut acc_content = String::new();
    let mut completion_tokens = 0usize;
    let mut n_steps = 0usize;
    let mut tool_call_count = 0usize;
    let mut finish_reason: &'static str = "length";

    let mut check_stop_and_emit = |tid: u32| -> bool {
        let is_end = tid == TOK_EOS || tid == TOK_EOT;
        let is_ctrl = is_end || tid == TOK_START || tid == TOK_EOM || tid == TOK_MESSAGE;
        let piece = if is_ctrl {
            dec_stream = tok.decode_stream(false);
            String::new()
        } else {
            match dec_stream.step(tid) {
                Ok(Some(s)) => s,
                Ok(None) => String::new(),
                Err(_) => {
                    dec_stream = tok.decode_stream(false);
                    tok.decode(&[tid], false).unwrap_or_default()
                }
            }
        };
        let d = parser.push(tid, &piece);
        if !d.content.is_empty() {
            acc_content.push_str(&d.content);
        }
        if !d.reasoning.is_empty() || !d.content.is_empty() {
            if job
                .tx
                .send(StreamEvent::Delta {
                    reasoning: d.reasoning,
                    content: d.content,
                })
                .is_err()
            {
                finish_reason = "cancelled";
                return true;
            }
        }
        for tc in d.tool_calls {
            let idx = tool_call_count;
            tool_call_count += 1;
            if job
                .tx
                .send(StreamEvent::ToolCall {
                    index: idx,
                    id: tc.id,
                    name: tc.name,
                    arguments: tc.arguments,
                })
                .is_err()
            {
                finish_reason = "cancelled";
                return true;
            }
        }
        if is_end {
            finish_reason = if tool_call_count > 0 { "tool_calls" } else { "stop" };
            return true;
        }
        for s in &job.stop {
            if !s.is_empty() && acc_content.ends_with(s) {
                finish_reason = if tool_call_count > 0 { "tool_calls" } else { "stop" };
                return true;
            }
        }
        false
    };

    if let Ok(mut st) = stats.lock() {
        st.state = "decode";
        st.prefill_tok_per_sec = (suffix.len() as f64) / (prefill_ms / 1e3).max(1e-6);
    }

    let t_dec0 = Instant::now();
    let max_tok = job.max_tokens.min(eng.max_ctx.saturating_sub(prompt_len + 16));

    if !eng.has_dflash2() {
        while completion_tokens < max_tok {
            if check_stop_and_emit(anchor) {
                break;
            }
            completion_tokens += 1;
            n_steps += 1;
            let step = eng.forward(&[anchor])?;
            cached_tokens.push(anchor);
            let pd = target_dist_with_params(&step[0], &job.params, cached_tokens, &[]);
            anchor = sample_from_dist(&pd, rng.next_f32());
        }
    } else {
        let mut gov = SpecGovernor::default();
        let mut stopped = check_stop_and_emit(anchor);
        if !stopped {
            completion_tokens += 1;
        }
        while !stopped && completion_tokens < max_tok && eng.pos + DFLASH_BLOCK_SIZE < eng.max_ctx {
            // Wave-5D: Confidence-gated wide M=32 CUDA-graphed linear burst-edit verify!
            // Uses BM=32 BN=64 single-weight-read Tensor Core GEMMs + exact ZE / MZE verification!
            if burst_edit
                && (job.params.temperature <= 1e-5 || spec_mode != SpecMode::Linear)
                && eng.pos + 32 < eng.max_ctx
            {
                if let Some(draft31) = suffix_drafter.draft_wide(cached_tokens, anchor) {
                    let block_start = eng.pos;
                    let mut blk32 = [0u32; 32];
                    blk32[0] = anchor;
                    blk32[1..].copy_from_slice(&draft31);
                    let v_out = eng.forward_linear32(&blk32)?;
                    let (acc_toks, bonus_tok) = verify_linear_ze(
                        &draft31,
                        &v_out,
                        block_start,
                        &job.params,
                        cached_tokens,
                        anchor,
                        spec_mode == SpecMode::TreeMze,
                    );
                    eng.commit_verified_dflash(block_start, acc_toks.len() + 1)?;
                    suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
                    cached_tokens.push(anchor);
                    cached_tokens.extend_from_slice(&acc_toks);
                    gov.observe_draft(acc_toks.len() + 1);
                    n_steps += 1;

                    for &tok_id in &acc_toks {
                        if completion_tokens >= max_tok || check_stop_and_emit(tok_id) {
                            stopped = true;
                            break;
                        }
                        completion_tokens += 1;
                    }
                    if !stopped && completion_tokens < max_tok {
                        if check_stop_and_emit(bonus_tok) {
                            stopped = true;
                        } else {
                            completion_tokens += 1;
                            anchor = bonus_tok;
                        }
                    }
                    continue;
                }
            }

            // Wave-4 SuffixDrafterV5 (Raw SAM + JSON/Diff Shadow SAM + Cursor Lock-On):
            // Works at BOTH T=0 AND T=1.0 when verified via exact ZE / MZE tree verification!
            let mut used_suffix = false;
            let mut draft_ids = [0u32; DFLASH_NUM_SLOTS];
            let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
            let mut q_probs = [[0.0f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];

            if burst_edit && (job.params.temperature <= 1e-5 || spec_mode != SpecMode::Linear) {
                if let Some(m) = suffix_drafter.draft_high_conf(cached_tokens, anchor) {
                    draft_ids = m;
                    used_suffix = true;
                }
            }

            if !used_suffix && !gov.should_draft() {
                let block_start = eng.pos;
                let step = eng.forward(&[anchor])?;
                eng.commit_dflash_context(1, block_start)?;
                cached_tokens.push(anchor);
                let pd = target_dist_with_params(&step[0], &job.params, cached_tokens, &[]);
                let next_tok = if spec_mode != SpecMode::Linear && job.params.temperature > 1e-5 {
                    exp_race_draw(&pd, job.params.seed, block_start).0
                } else {
                    sample_from_dist(&pd, rng.next_f32())
                };
                n_steps += 1;
                if check_stop_and_emit(next_tok) {
                    stopped = true;
                } else {
                    completion_tokens += 1;
                    anchor = next_tok;
                }
                continue;
            }

            let mut dr_opt = None;
            if !used_suffix {
                let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
                for u in &mut uniforms {
                    *u = rng.next_f32();
                }
                let dr = eng.draft_block(anchor, job.params.temperature, &uniforms)?;
                draft_ids = dr.draft_ids;
                cand_ids = dr.cand_ids;
                q_probs = dr.q_probs;
                dr_opt = Some(dr);
            }

            let block_start = eng.pos;
            if spec_mode != SpecMode::Linear {
                let tree = if used_suffix {
                    linear_draft_tree16(anchor, &draft_ids)
                } else {
                    let dr = dr_opt.as_ref().unwrap();
                    build_ze_tree16(
                        anchor,
                        dr,
                        block_start,
                        job.params.temperature,
                        job.params.seed,
                        0.25,
                    )
                };
                let v_out = eng.forward_tree16(&tree.tokens, &tree.depths, &tree.masks)?;
                let (acc_path, acc_toks, bonus_tok) = verify_ze_tree16(
                    &tree,
                    &v_out,
                    block_start,
                    &job.params,
                    cached_tokens,
                    spec_mode == SpecMode::TreeMze,
                );
                eng.commit_verified_tree_dflash(block_start, &acc_path)?;
                if used_suffix {
                    suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
                }
                cached_tokens.push(anchor);
                cached_tokens.extend_from_slice(&acc_toks);
                gov.observe_draft(acc_toks.len() + 1);
                n_steps += 1;

                for &tok_id in &acc_toks {
                    if completion_tokens >= max_tok || check_stop_and_emit(tok_id) {
                        stopped = true;
                        break;
                    }
                    completion_tokens += 1;
                }
                if !stopped && completion_tokens < max_tok {
                    if check_stop_and_emit(bonus_tok) {
                        stopped = true;
                    } else {
                        completion_tokens += 1;
                        anchor = bonus_tok;
                    }
                }
                continue;
            }

            let mut blk = Vec::with_capacity(DFLASH_BLOCK_SIZE);
            blk.push(anchor);
            blk.extend_from_slice(&draft_ids);
            let v_out = eng.forward(&blk)?;

            let mut n_acc = 0usize;
            let mut bonus_tok = 0u32;
            let mut rejected = false;
            for j in 0..DFLASH_NUM_SLOTS {
                let p_dist = target_dist_with_params(&v_out[j], &job.params, cached_tokens, &blk[..=j]);
                let dt = draft_ids[j];
                if job.params.temperature <= 1e-5 || used_suffix {
                    if p_dist[0].0 == dt {
                        n_acc += 1;
                    } else {
                        bonus_tok = p_dist[0].0;
                        rejected = true;
                        break;
                    }
                } else {
                    let p_val = p_dist.iter().find(|&&(id, _)| id == dt).map(|x| x.1).unwrap_or(0.0);
                    let mut q_val = 0.0f32;
                    for c in 0..DFLASH_TOP_K {
                        if cand_ids[j][c] == dt {
                            q_val = q_probs[j][c];
                            break;
                        }
                    }
                    let accept_p = if q_val > 0.0 { (p_val / q_val).min(1.0) } else { 0.0 };
                    if rng.next_f32() < accept_p {
                        n_acc += 1;
                    } else {
                        bonus_tok = sample_residual(&p_dist, &cand_ids[j], &q_probs[j], rng.next_f32());
                        rejected = true;
                        break;
                    }
                }
            }
            if !rejected {
                let p_last = target_dist_with_params(
                    &v_out[DFLASH_NUM_SLOTS],
                    &job.params,
                    cached_tokens,
                    &blk,
                );
                bonus_tok = sample_from_dist(&p_last, rng.next_f32());
            }

            eng.commit_verified_dflash(block_start, n_acc + 1)?;
            cached_tokens.push(anchor);
            cached_tokens.extend_from_slice(&draft_ids[..n_acc]);
            gov.observe_draft(n_acc + 1);
            n_steps += 1;

            for j in 0..n_acc {
                if completion_tokens >= max_tok || check_stop_and_emit(draft_ids[j]) {
                    stopped = true;
                    break;
                }
                completion_tokens += 1;
            }
            if !stopped && completion_tokens < max_tok {
                if check_stop_and_emit(bonus_tok) {
                    stopped = true;
                } else {
                    completion_tokens += 1;
                    anchor = bonus_tok;
                }
            }
        }
    }

    let decode_ms = t_dec0.elapsed().as_secs_f64() * 1e3;
    let avg_tok_per_step = if n_steps > 0 {
        completion_tokens as f64 / n_steps as f64
    } else {
        1.0
    };
    if let Ok(mut st) = stats.lock() {
        st.decoded_tokens = completion_tokens;
        st.decode_tok_per_sec = completion_tokens as f64 / (decode_ms / 1e3).max(1e-6);
        st.avg_tok_per_step = avg_tok_per_step;
        st.total_tokens_served += completion_tokens;
    }

    let _ = job.tx.send(StreamEvent::Done {
        prompt_tokens: prompt_len,
        cached_tokens: prefix_used,
        completion_tokens,
        prefill_ms,
        decode_ms,
        avg_tok_per_step,
        finish_reason,
    });
    Ok(())
}

// ========================== HTTP Handlers ==========================

fn extract_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn sniff_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else if bytes.starts_with(b"BM") {
        "image/bmp"
    } else {
        "application/octet-stream"
    }
}

fn decode_b64_image(data: &str, mime_type: &str) -> Result<ImageInput> {
    let cleaned: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .map_err(|e| anyhow::anyhow!("invalid base64 image: {e}"))?;
    let mime = if mime_type.is_empty() {
        sniff_image_mime(&bytes).to_string()
    } else {
        mime_type.to_string()
    };
    Ok(ImageInput {
        bytes,
        mime_type: mime,
    })
}

fn decode_data_url(url: &str) -> Result<ImageInput> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let fetch = || -> Result<Vec<u8>> {
            let out = std::process::Command::new("curl")
                .args([
                    "-fsSL",
                    "--max-time",
                    "20",
                    "--max-filesize",
                    "26214400",
                    "--proto",
                    "=http,https",
                    "--",
                    trimmed,
                ])
                .output()
                .map_err(|e| anyhow::anyhow!("failed to invoke curl for image URL: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                anyhow::bail!("failed to fetch image URL {trimmed}: {}", err.trim());
            }
            if out.stdout.is_empty() {
                anyhow::bail!("fetched empty image body from {trimmed}");
            }
            Ok(out.stdout)
        };
        let bytes = if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(fetch)?
        } else {
            fetch()?
        };
        let mime_type = sniff_image_mime(&bytes).to_string();
        return Ok(ImageInput { bytes, mime_type });
    }

    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| anyhow::anyhow!("image URL must be a base64 data: URL or http(s):// URL"))?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| anyhow::anyhow!("malformed data URL"))?;
    let mime = meta.split(';').next().unwrap_or("image/png");
    decode_b64_image(data, mime)
}

fn extract_content_and_images(
    v: &Value,
    vision_enabled: bool,
    images: &mut Vec<ImageInput>,
) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                    continue;
                }
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    "image_url" | "input_image" | "image" => {
                        if !vision_enabled {
                            anyhow::bail!(
                                "image inputs are not supported when vision encoder is not loaded"
                            );
                        }
                        if let Some(url) = p
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                            .or_else(|| p.get("url").and_then(Value::as_str))
                            .or_else(|| p.get("image").and_then(Value::as_str))
                        {
                            images.push(decode_data_url(url)?);
                            out.push_str(IMG_SENTINEL);
                        } else if let Some(src) = p.get("source") {
                            if let Some(url) = src.get("url").and_then(Value::as_str) {
                                images.push(decode_data_url(url)?);
                                out.push_str(IMG_SENTINEL);
                            } else if let Some(data) = src.get("data").and_then(Value::as_str) {
                                let media = src
                                    .get("media_type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("image/png");
                                images.push(decode_b64_image(data, media)?);
                                out.push_str(IMG_SENTINEL);
                            } else {
                                anyhow::bail!("image source missing url or base64 data");
                            }
                        } else if let Some(data) = p.get("data").and_then(Value::as_str) {
                            let media = p
                                .get("mimeType")
                                .or_else(|| p.get("media_type"))
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            images.push(decode_b64_image(data, media)?);
                            out.push_str(IMG_SENTINEL);
                        } else {
                            anyhow::bail!("image_url missing url or base64 data");
                        }
                    }
                    _ => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Ok(String::new()),
    }
}

fn parse_openai_messages(
    raw: &[Value],
    vision_enabled: bool,
) -> Result<(Vec<ChatMessage>, Vec<ImageInput>)> {
    let mut msgs = Vec::with_capacity(raw.len());
    let mut images = Vec::new();
    for m in raw {
        let tool_calls: Vec<ToolCall> = m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .filter_map(|(i, tc)| {
                        let f = tc.get("function")?;
                        let name = f.get("name").and_then(|v| v.as_str())?.to_string();
                        let id = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("call_hist_{i}"));
                        let arguments = match f.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => {
                                serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
                            }
                            None => "{}".into(),
                        };
                        Some(ToolCall {
                            id,
                            name,
                            arguments,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let content = match m.get("content") {
            Some(c) => extract_content_and_images(c, vision_enabled, &mut images)?,
            None => String::new(),
        };

        let mut role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        if role == "developer" {
            role = "system".into();
        }
        msgs.push(ChatMessage {
            role,
            content,
            reasoning_content: m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            name: m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()),
            tool_call_id: m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            tool_calls,
        });
    }
    Ok((msgs, images))
}

fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug, Deserialize)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    max_completion_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i64>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
}

async fn health() -> Response {
    axum::Json(json!({ "status": "ok" })).into_response()
}

async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    let created = unix_ts();
    let data: Vec<Value> = st
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "model": m.id,
                "object": "model",
                "created": created,
                "owned_by": "mgx",
                "context_window": m.ctx,
                "context_length": m.ctx,
                "capabilities": {
                    "vision": m.has_vision,
                    "dflash2": m.has_dflash2,
                    "engram": m.has_engram,
                    "cvec": m.cvec_scale != 0.0,
                },
                "status": { "value": "loaded" }
            })
        })
        .collect();
    axum::Json(json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

#[derive(Debug, Default, Deserialize)]
struct PropsQuery {
    #[serde(default)]
    model: Option<String>,
}

#[inline]
fn round4(v: f32) -> f64 {
    ((v as f64) * 10000.0).round() / 10000.0
}

async fn props(State(st): State<Arc<AppState>>, Query(q): Query<PropsQuery>) -> Response {
    let busy = st.stats.lock().map(|s| s.state != "idle").unwrap_or(false);
    let is_router_root = st.models.len() > 1 && q.model.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_none();
    let (_, meta) = st.resolve_model(q.model.as_deref());
    let dp = meta.default_params;
    axum::Json(json!({
        "default_generation_settings": {
            "id": 0,
            "id_task": -1,
            "n_ctx": meta.ctx,
            "speculative": meta.has_dflash2,
            "is_processing": busy,
            "params": {
                "n_predict": -1,
                "seed": -1,
                "temperature": round4(dp.temperature),
                "top_k": dp.top_k,
                "top_p": round4(dp.top_p),
                "min_p": round4(dp.min_p),
                "repeat_penalty": round4(dp.repeat_penalty),
                "repeat_last_n": dp.repeat_last_n,
                "presence_penalty": round4(dp.presence_penalty),
                "frequency_penalty": round4(dp.frequency_penalty),
                "max_tokens": st.cfg.default_max_tokens,
                "stream": true,
                "stop": [],
                "samplers": ["penalties", "top_k", "min_p", "top_p", "temperature"],
                "reasoning_in_content": false,
                "timings_per_token": false,
                "lora": []
            },
            "prompt": ""
        },
        "total_slots": 1,
        "model_path": meta.id,
        "model_alias": meta.id,
        "role": if is_router_root { "router" } else { "model" },
        "modalities": { "vision": meta.has_vision, "audio": false, "video": false },
        "chat_template": "{% if enable_thinking %}{% endif %}",
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|eot|>",
        "build_info": concat!("mgx ", env!("CARGO_PKG_VERSION")),
        "ui_settings": {
            "showAdvancedSettings": true
        }
    }))
    .into_response()
}

async fn models_load() -> Response {
    axum::Json(json!({ "success": true })).into_response()
}

async fn models_unload() -> Response {
    (
        StatusCode::BAD_REQUEST,
        axum::Json(json!({ "error": { "message": "multi-resident models remain loaded in mgx" } })),
    )
        .into_response()
}

async fn models_sse() -> Response {
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(8);
    tokio::spawn(async move {
        let _ = tx.send(Ok(Bytes::from_static(b": mgx-router-ready\n\n"))).await;
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                break;
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut res = Body::from_stream(stream).into_response();
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

async fn slots(State(st): State<Arc<AppState>>) -> Response {
    let s = st.stats.lock().map(|g| g.clone()).unwrap_or_default();
    let loaded_models: Vec<&str> = st.models.iter().map(|m| m.id.as_str()).collect();
    axum::Json(json!([{
        "id": 0,
        "n_ctx": st.cfg.ctx,
        "is_processing": s.state != "idle",
        "speculative": st.cfg.has_dflash2,
        "spec_mode": if st.cfg.has_dflash2 { "dflash2" } else { "none" },
        "active_model": if s.active_model.is_empty() { st.cfg.model_name.as_str() } else { s.active_model.as_str() },
        "loaded_models": loaded_models,
        "live": {
            "state": s.state,
            "prompt_tokens": s.prompt_tokens,
            "cached_prompt_tokens": s.cached_prompt_tokens,
            "decoded_tokens": s.decoded_tokens,
            "prefill_tok_per_sec": s.prefill_tok_per_sec,
            "decode_tok_per_sec": s.decode_tok_per_sec,
            "avg_tok_per_step": s.avg_tok_per_step,
            "total_tokens_served": s.total_tokens_served,
            "total_requests": s.total_requests,
        }
    }]))
    .into_response()
}

async fn no_tools() -> Response {
    (
        StatusCode::FORBIDDEN,
        axum::Json(json!({"error": {"message": "server tools are not enabled", "type": "forbidden"}})),
    )
        .into_response()
}

async fn no_streams() -> Response {
    axum::Json(json!([])).into_response()
}

async fn webui_asset(State(st): State<Arc<AppState>>, uri: Uri) -> Response {
    let rel = uri.path().trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if let Some(root) = st.cfg.webui_dir.as_deref() {
        let target = root.join(rel);
        let target = if target.is_file() { target } else { root.join("index.html") };
        if let Ok(bytes) = tokio::fs::read(&target).await {
            return bytes.into_response();
        }
        return StatusCode::NOT_FOUND.into_response();
    }
    let (file, name) = match EmbeddedAssets::get(rel) {
        Some(f) => (f, rel),
        None if !rel.contains('.') => match EmbeddedAssets::get("index.html") {
            Some(f) => (f, "index.html"),
            None => return StatusCode::NOT_FOUND.into_response(),
        },
        None => return StatusCode::NOT_FOUND.into_response(),
    };
    let mut res = file.data.into_owned().into_response();
    let h = res.headers_mut();
    if let Ok(v) = HeaderValue::from_str(file.metadata.mimetype()) {
        h.insert(header::CONTENT_TYPE, v);
    }
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<ChatReq>,
) -> Response {
    let (_, meta) = st.resolve_model(req.model.as_deref());
    let model = meta.id.clone();
    let slot_idx = meta.slot_idx;
    let cvec_scale = meta.cvec_scale;
    let (msgs, images) = match parse_openai_messages(&req.messages, meta.has_vision) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("{e:#}")}})),
            )
                .into_response();
        }
    };

    let kw_no_think = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .map(|b| !b);
    let eff_str = req.reasoning_effort.as_deref();
    let no_think = if matches!(eff_str, Some("none" | "off")) {
        true
    } else if let Some(b) = req.enable_thinking {
        !b
    } else if let Some(nt) = kw_no_think {
        nt
    } else {
        st.cfg.default_no_think
    };
    let effort = eff_str
        .and_then(ReasoningEffort::from_str_opt)
        .unwrap_or(meta.default_effort);

    let tools_slice = req.tools.as_deref();
    let has_tools = tools_slice.map_or(false, |t| !t.is_empty());
    let force_user_recipient = no_think && !has_tools;
    let tool_schemas = extract_tool_param_schemas(tools_slice);

    let rendered =
        render_chat_prompt_with_tools(&msgs, tools_slice, effort, force_user_recipient);
    let prompt_ids: Vec<u32> = match meta.tok.encode(rendered, false) {
        Ok(enc) => enc.get_ids().to_vec(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"error": {"message": format!("encode: {e}")}})),
            )
                .into_response();
        }
    };

    let def = meta.default_params;
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(def.temperature),
        top_p: req.top_p.unwrap_or(def.top_p),
        top_k: req.top_k.unwrap_or(def.top_k),
        min_p: req.min_p.unwrap_or(def.min_p),
        repeat_penalty: req.repeat_penalty.unwrap_or(def.repeat_penalty),
        repeat_last_n: match req.repeat_last_n {
            Some(n) if n < 0 => meta.ctx,
            Some(n) => n as usize,
            None => def.repeat_last_n,
        },
        presence_penalty: req.presence_penalty.unwrap_or(def.presence_penalty),
        frequency_penalty: req.frequency_penalty.unwrap_or(def.frequency_penalty),
        seed: match req.seed {
            Some(s) if s >= 0 => s as u64,
            _ => unix_ts() ^ 0x517c_c1b7,
        },
    };
    let max_tokens = match req.max_completion_tokens.or(req.max_tokens) {
        Some(n) if n > 0 => n as usize,
        Some(_) => meta.ctx, // -1 or 0 from WebUI means unlimited (clamped to ctx in worker)
        None => st.cfg.default_max_tokens,
    };
    let stop = parse_stop(req.stop.as_ref());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if st
        .job_tx
        .send(GenJob {
            slot_idx,
            model_id: model.clone(),
            cvec_scale,
            prompt_ids,
            images,
            max_tokens,
            force_user_recipient,
            tool_schemas,
            params,
            stop,
            tx: ev_tx,
        })
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"error": {"message": "engine worker offline"}})),
        )
            .into_response();
    }

    let id = req_id("chatcmpl");
    let created = unix_ts();

    if req.stream {
        let (byte_tx, byte_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let mut sent_role = false;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    StreamEvent::Delta { reasoning, content } => {
                        let mut delta = serde_json::Map::new();
                        if !sent_role {
                            delta.insert("role".into(), json!("assistant"));
                            sent_role = true;
                        }
                        if !reasoning.is_empty() {
                            delta.insert("reasoning_content".into(), json!(reasoning));
                        }
                        if !content.is_empty() {
                            delta.insert("content".into(), json!(content));
                        }
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": null
                            }]
                        });
                        let s = format!("data: {}\n\n", chunk);
                        if byte_tx.send(Ok(Bytes::from(s))).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::ToolCall {
                        index,
                        id: tc_id,
                        name,
                        arguments,
                    } => {
                        let mut delta = serde_json::Map::new();
                        if !sent_role {
                            delta.insert("role".into(), json!("assistant"));
                            sent_role = true;
                        }
                        delta.insert(
                            "tool_calls".into(),
                            json!([{
                                "index": index,
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments
                                }
                            }]),
                        );
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": null
                            }]
                        });
                        let s = format!("data: {}\n\n", chunk);
                        if byte_tx.send(Ok(Bytes::from(s))).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        prefill_ms,
                        decode_ms,
                        avg_tok_per_step,
                        finish_reason,
                    } => {
                        let prompt_new = prompt_tokens.saturating_sub(cached_tokens);
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens }
                            },
                            "timings": {
                                "cache_n": cached_tokens,
                                "prompt_n": prompt_new,
                                "prompt_ms": prefill_ms,
                                "prompt_per_second": (prompt_new as f64) / (prefill_ms / 1e3).max(1e-6),
                                "predicted_n": completion_tokens,
                                "predicted_ms": decode_ms,
                                "predicted_per_second": (completion_tokens as f64) / (decode_ms / 1e3).max(1e-6),
                                "avg_tok_per_step": avg_tok_per_step,
                            }
                        });
                        let _ = byte_tx.send(Ok(Bytes::from(format!("data: {}\n\n", chunk)))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        return;
                    }
                    StreamEvent::Error(msg) => {
                        let chunk = json!({"error": {"message": msg}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("data: {}\n\n", chunk)))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        return;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(byte_rx);
        let mut res = Response::new(Body::from_stream(stream));
        let h = res.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        res
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls_out: Vec<Value> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                StreamEvent::Delta { reasoning: r, content: c } => {
                    reasoning.push_str(&r);
                    content.push_str(&c);
                }
                StreamEvent::ToolCall {
                    id: tc_id,
                    name,
                    arguments,
                    ..
                } => {
                    tool_calls_out.push(json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                        }
                    }));
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    prefill_ms,
                    decode_ms,
                    avg_tok_per_step,
                    finish_reason,
                } => {
                    let prompt_new = prompt_tokens.saturating_sub(cached_tokens);
                    let mut msg = serde_json::Map::new();
                    msg.insert("role".into(), json!("assistant"));
                    if content.is_empty() && !tool_calls_out.is_empty() {
                        msg.insert("content".into(), Value::Null);
                    } else {
                        msg.insert("content".into(), json!(content));
                    }
                    if !reasoning.is_empty() {
                        msg.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !tool_calls_out.is_empty() {
                        msg.insert("tool_calls".into(), Value::Array(tool_calls_out));
                    }
                    return axum::Json(json!({
                        "id": id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_tokens }
                        },
                        "timings": {
                            "cache_n": cached_tokens,
                            "prompt_n": prompt_new,
                            "prompt_ms": prefill_ms,
                            "prompt_per_second": (prompt_new as f64) / (prefill_ms / 1e3).max(1e-6),
                            "predicted_n": completion_tokens,
                            "predicted_ms": decode_ms,
                            "predicted_per_second": (completion_tokens as f64) / (decode_ms / 1e3).max(1e-6),
                            "avg_tok_per_step": avg_tok_per_step,
                        }
                    }))
                    .into_response();
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({"error": {"message": e}})),
                    )
                        .into_response();
                }
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
}

async fn anthropic_messages(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<AnthropicReq>,
) -> Response {
    let (_, meta) = st.resolve_model(req.model.as_deref());
    let model = meta.id.clone();
    let slot_idx = meta.slot_idx;
    let cvec_scale = meta.cvec_scale;
    let mut msgs = Vec::new();
    if let Some(sys) = &req.system {
        let s = extract_text(sys);
        if !s.is_empty() {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: s,
                ..Default::default()
            });
        }
    }
    let (parsed_msgs, images) = match parse_openai_messages(&req.messages, meta.has_vision) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e:#}")}})),
            )
                .into_response();
        }
    };
    msgs.extend(parsed_msgs);

    let no_think = match req.thinking.as_ref().and_then(|v| v.get("type")).and_then(|v| v.as_str()) {
        Some("disabled") => true,
        Some("enabled") => false,
        _ => st.cfg.default_no_think,
    };
    let rendered = render_chat_prompt(&msgs, meta.default_effort, no_think);
    let prompt_ids: Vec<u32> = match meta.tok.encode(rendered, false) {
        Ok(enc) => enc.get_ids().to_vec(),
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e}")}})),
            )
                .into_response();
        }
    };

    let def = meta.default_params;
    let params = SampleParams {
        temperature: req.temperature.unwrap_or(def.temperature),
        top_p: req.top_p.unwrap_or(def.top_p),
        top_k: req.top_k.unwrap_or(def.top_k),
        seed: unix_ts() ^ 0x2545_f491,
        ..def
    };
    let max_tokens = req.max_tokens.unwrap_or(st.cfg.default_max_tokens);
    let stop = req.stop_sequences.unwrap_or_default();

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    if st
        .job_tx
        .send(GenJob {
            slot_idx,
            model_id: model.clone(),
            cvec_scale,
            prompt_ids,
            images,
            max_tokens,
            force_user_recipient: no_think,
            tool_schemas: ToolParamSchemas::new(),
            params,
            stop,
            tx: ev_tx,
        })
        .is_err()
    {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }

    let id = req_id("msg");
    if req.stream {
        let (byte_tx, byte_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let start = json!({
                "type": "message_start",
                "message": {
                    "id": id, "type": "message", "role": "assistant",
                    "model": model, "content": [], "stop_reason": null,
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            });
            let _ = byte_tx.send(Ok(Bytes::from(format!("event: message_start\ndata: {start}\n\n")))).await;
            let mut block_idx: usize = 0;
            let mut cur_kind: Option<&'static str> = None;

            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    StreamEvent::Delta { reasoning, content } => {
                        for (kind, text) in [("thinking", reasoning), ("text", content)] {
                            if text.is_empty() {
                                continue;
                            }
                            if cur_kind != Some(kind) {
                                if cur_kind.is_some() {
                                    let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                                    let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                                    block_idx += 1;
                                }
                                let cb = if kind == "thinking" {
                                    json!({"type": "thinking", "thinking": ""})
                                } else {
                                    json!({"type": "text", "text": ""})
                                };
                                let st_ev = json!({"type": "content_block_start", "index": block_idx, "content_block": cb});
                                let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_start\ndata: {st_ev}\n\n")))).await;
                                cur_kind = Some(kind);
                            }
                            let delta = if kind == "thinking" {
                                json!({"type": "thinking_delta", "thinking": text})
                            } else {
                                json!({"type": "text_delta", "text": text})
                            };
                            let d_ev = json!({"type": "content_block_delta", "index": block_idx, "delta": delta});
                            if byte_tx.send(Ok(Bytes::from(format!("event: content_block_delta\ndata: {d_ev}\n\n")))).await.is_err() {
                                return;
                            }
                        }
                    }
                    StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                        if cur_kind.is_some() {
                            let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                            let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                            block_idx += 1;
                            cur_kind = None;
                        }
                        let st_ev = json!({"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": tc_id, "name": name, "input": {}}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_start\ndata: {st_ev}\n\n")))).await;
                        let d_ev = json!({"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": arguments}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_delta\ndata: {d_ev}\n\n")))).await;
                        let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                        block_idx += 1;
                    }
                    StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                        if cur_kind.is_some() {
                            let stop_ev = json!({"type": "content_block_stop", "index": block_idx});
                            let _ = byte_tx.send(Ok(Bytes::from(format!("event: content_block_stop\ndata: {stop_ev}\n\n")))).await;
                        }
                        let sr = if finish_reason == "tool_calls" { "tool_use" } else if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                        let md = json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": sr, "stop_sequence": null},
                            "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
                        });
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: message_delta\ndata: {md}\n\n")))).await;
                        let _ = byte_tx.send(Ok(Bytes::from_static(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))).await;
                        return;
                    }
                    StreamEvent::Error(e) => {
                        let err = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                        let _ = byte_tx.send(Ok(Bytes::from(format!("event: error\ndata: {err}\n\n")))).await;
                        return;
                    }
                }
            }
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(byte_rx);
        let mut res = Response::new(Body::from_stream(stream));
        let h = res.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        res
    } else {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_uses: Vec<Value> = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                StreamEvent::Delta { reasoning, content } => {
                    thinking.push_str(&reasoning);
                    text.push_str(&content);
                }
                StreamEvent::ToolCall { id: tc_id, name, arguments, .. } => {
                    let input: Value = serde_json::from_str(&arguments).unwrap_or_else(|_| json!({}));
                    tool_uses.push(json!({"type": "tool_use", "id": tc_id, "name": name, "input": input}));
                }
                StreamEvent::Done { prompt_tokens, completion_tokens, finish_reason, .. } => {
                    let mut blocks = Vec::new();
                    if !thinking.is_empty() {
                        blocks.push(json!({"type": "thinking", "thinking": thinking}));
                    }
                    if !text.is_empty() || tool_uses.is_empty() {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                    blocks.extend(tool_uses);
                    let sr = if finish_reason == "tool_calls" { "tool_use" } else if finish_reason == "length" { "max_tokens" } else { "end_turn" };
                    return axum::Json(json!({
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": blocks,
                        "stop_reason": sr,
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": completion_tokens
                        }
                    }))
                    .into_response();
                }
                StreamEvent::Error(e) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        axum::Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
                    )
                        .into_response();
                }
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}

pub async fn serve(cfg: ServeConfig, resident: Vec<ResidentModel>) -> Result<()> {
    anyhow::ensure!(!resident.is_empty(), "serve requires at least one loaded model");
    let mut metas = Vec::new();
    let mut worker_models = Vec::with_capacity(resident.len());
    for (slot_idx, m) in resident.into_iter().enumerate() {
        let tok = Arc::new(m.tok);
        let default_params = SampleParams::for_model(&m.id, m.cvec_scale);
        metas.push(ModelMeta {
            id: m.id.clone(),
            slot_idx,
            cvec_scale: m.cvec_scale,
            tok: tok.clone(),
            ctx: m.ctx,
            default_effort: m.default_effort,
            default_params,
            has_dflash2: m.has_dflash2,
            has_vision: m.has_vision,
            has_engram: m.has_engram,
        });
        for (alias_id, alias_scale) in m.cvec_aliases {
            let alias_params = SampleParams::for_model(&alias_id, alias_scale);
            metas.push(ModelMeta {
                id: alias_id,
                slot_idx,
                cvec_scale: alias_scale,
                tok: tok.clone(),
                ctx: m.ctx,
                default_effort: m.default_effort,
                default_params: alias_params,
                has_dflash2: m.has_dflash2,
                has_vision: m.has_vision,
                has_engram: m.has_engram,
            });
        }
        worker_models.push((m.eng, tok, m.cvec_scale));
    }

    let stats = Arc::new(Mutex::new(LiveStats {
        state: "idle",
        active_model: metas[0].id.clone(),
        ..Default::default()
    }));
    let job_tx = spawn_engine_worker(worker_models, cfg.burst_edit, cfg.spec_mode, stats.clone());
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let model_list: Vec<String> = metas
        .iter()
        .map(|m| {
            format!(
                "{}(ctx={},df2={},vis={},eng={},cvec={:.2})",
                m.id, m.ctx, m.has_dflash2, m.has_vision, m.has_engram, m.cvec_scale
            )
        })
        .collect();
    let st = Arc::new(AppState {
        cfg,
        models: metas,
        job_tx,
        stats,
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .route("/v1/models", get(list_models))
        .route("/models/load", post(models_load))
        .route("/models/unload", post(models_unload))
        .route("/models/sse", get(models_sse))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/tools", get(no_tools))
        .route("/v1/tools", get(no_tools))
        .route("/v1/streams", get(no_streams))
        .route("/v1/streams/lookup", post(no_streams))
        .fallback(get(webui_asset))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!(
        "[mgx] serving [{}] on http://{} (burst_edit={}, WebUI embedded at /)",
        model_list.join(", "),
        addr,
        st.cfg.burst_edit
    );
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        })
        .await?;
    Ok(())
}
