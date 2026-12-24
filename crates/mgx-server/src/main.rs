use anyhow::Result;
use clap::{Parser, Subcommand};
use mgx_core::chat::{
    render_chat_prompt, ChatMessage, ReasoningEffort, StreamSegmentParser, TOK_EOM, TOK_EOS,
    TOK_EOT, TOK_MESSAGE, TOK_START,
};
use mgx_core::MgxFile;
use mgx_server::backend::{Topology, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K};
use mgx_server::sampling::{
    build_ze_tree16, exp_race_draw, sample_from_dist, sample_residual, target_dist,
    verify_ze_tree16, SampleParams, SpecGovernor, SpecMode, XorShift64,
};
#[cfg(any(feature = "cuda", feature = "metal"))]
use mgx_server::server::{serve, ResidentModel, ServeConfig};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(name = "mgx", about = "Native Rust + CUDA SM86 / Metal 4.1 NAX engine for Muse-Glimmer-1.5-30B")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start OpenAI + Anthropic + embedded WebUI HTTP server
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        draft: Option<PathBuf>,
        #[arg(long)]
        vision: Option<PathBuf>,
        /// Optional Layer-1 Engram graft adapter safetensors (e.g. muse_engram_l1_graft_v3.safetensors)
        #[arg(long)]
        engram_graft: Option<PathBuf>,
        /// Directory containing DeepSeek-V4.1 Layer-1 shard (model-00047-of-00048.safetensors) + tokenizer.json
        #[arg(long)]
        engram_tables: Option<PathBuf>,
        /// Layer-1 Engram graft scale (1.0 = calibrated default, 0.0 = bit-exact off-switch)
        #[arg(long, default_value_t = 1.0)]
        engram_alpha: f32,
        #[arg(long, default_value = "Muse-Glimmer-1.5-30B")]
        model_name: String,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "tp2")]
        topology: String,
        #[arg(long, default_value_t = 131072)]
        ctx: usize,
        #[arg(long, default_value_t = 8192)]
        default_max_tokens: usize,
        #[arg(long, default_value = "low")]
        effort: String,
        #[arg(long)]
        no_think: bool,
        #[arg(long)]
        burst_edit: bool,
        /// Speculative decoding mode: ze (exact Verify-16 Tree + ZE, default), mze (monotone ZE), or linear
        #[arg(long, default_value = "ze")]
        spec_mode: String,
        /// Optional runtime orthogonal control vector GGUF (e.g. alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction.gguf)
        #[arg(long)]
        cvec: Option<PathBuf>,
        /// Orthogonal projection scale for --cvec (1.0 = full projection, 0.0 = off)
        #[arg(long, default_value_t = 1.0)]
        cvec_scale: f32,
        /// Zero-RAM virtual model alias for --cvec (defaults to `<model-name>-Uncensored` while keeping primary stock; pass `none` to apply directly to primary)
        #[arg(long)]
        cvec_alias: Option<String>,
        #[arg(long)]
        webui_dir: Option<PathBuf>,
        /// Additional resident model(s) routed via request `model` field (0 ms switching, independent KV cache).
        /// Format: name=/path/to/model.mgx[,draft=/path/to/dflash2.mgx][,vision=inherit|none|/path.mgx][,ctx=N][,effort=low|medium|high][,engram=none|inherit]
        #[arg(long = "extra-model")]
        extra_models: Vec<String>,
    },
    /// Verify exact numerical parity against PyTorch golden_int4.json
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long, default_value = "tp2")]
        topology: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long)]
        no_graphs: bool,
    },
    /// Verify exact DFlash-2 block-16 drafter parity & acceptance against golden_dflash2.json
    VerifyDflash {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        draft: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long, default_value = "tp2")]
        topology: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long)]
        no_graphs: bool,
    },
    /// Verify exact BF16 Vision Tower parity & speed against PyTorch golden_vision.json
    VerifyVision {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        vision: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        bench_image: Option<PathBuf>,
        #[arg(long, default_value = "metal")]
        topology: String,
    },
    /// Benchmark prefill, raw M=1 decode, and M=16 block-verify step latency
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "tp2")]
        topology: String,
        #[arg(long, default_value_t = 131072)]
        ctx: usize,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long)]
        no_graphs: bool,
        #[arg(long)]
        profile: bool,
    },
    /// Greedy or sampled text generation (optionally accelerated by DFlash-2 block-16!)
    Gen {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        draft: Option<PathBuf>,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "tp2")]
        topology: String,
        #[arg(long, default_value = "low")]
        effort: String,
        #[arg(long)]
        no_think: bool,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
        /// Sampling temperature (0.0 = greedy; Meta default = 1.0)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 64)]
        top_k: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Speculative decoding mode: ze (exact Verify-16 Tree + ZE, default), mze (monotone ZE), or linear
        #[arg(long, default_value = "ze")]
        spec_mode: String,
        /// Optional Layer-1 Engram graft adapter safetensors
        #[arg(long)]
        engram_graft: Option<PathBuf>,
        /// Directory containing DeepSeek-V4.1 Layer-1 shard + tokenizer.json
        #[arg(long)]
        engram_tables: Option<PathBuf>,
        /// Layer-1 Engram graft scale (1.0 = calibrated default, 0.0 = bit-exact off-switch)
        #[arg(long, default_value_t = 1.0)]
        engram_alpha: f32,
        /// Optional runtime orthogonal control vector GGUF (e.g. refusal-direction.gguf)
        #[arg(long)]
        cvec: Option<PathBuf>,
        /// Orthogonal projection scale for --cvec (1.0 = full projection, 0.0 = off)
        #[arg(long, default_value_t = 1.0)]
        cvec_scale: f32,
    },
    /// Paired alpha=0.0 vs alpha=1.0 Layer-1 Engram graft verification + Factual/Code QA shootout
    EvalEngram {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        draft: Option<PathBuf>,
        #[arg(long)]
        engram_graft: PathBuf,
        #[arg(long)]
        engram_tables: PathBuf,
        #[arg(long, default_value = "metal")]
        topology: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value_t = 1.0)]
        alpha: f32,
    },
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct ExtraModelSpec {
    name: String,
    model_path: PathBuf,
    draft_path: Option<PathBuf>,
    vision_mode: Option<String>, // None/"inherit" -> inherit top-level --vision; "none" -> off; else path
    ctx: Option<usize>,
    effort: Option<ReasoningEffort>,
    inherit_engram: bool,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn parse_extra_model_spec(spec: &str) -> Result<ExtraModelSpec> {
    let mut parts = spec.split(',');
    let first = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("empty --extra-model spec"))?
        .trim();
    let (name, model_path) = first.split_once('=').ok_or_else(|| {
        anyhow::anyhow!(
            "invalid --extra-model {spec:?}: expected `name=/path/to/model.mgx[,draft=...][,vision=...][,ctx=...][,effort=...][,engram=...]`"
        )
    })?;
    let name = name.trim().to_string();
    let model_path = PathBuf::from(model_path.trim());
    anyhow::ensure!(!name.is_empty(), "--extra-model name cannot be empty");

    let mut out = ExtraModelSpec {
        name,
        model_path,
        draft_path: None,
        vision_mode: None,
        ctx: None,
        effort: None,
        inherit_engram: false,
    };
    for kv in parts {
        let kv = kv.trim();
        if kv.is_empty() {
            continue;
        }
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("invalid --extra-model option {kv:?}: expected key=value"))?;
        let k = k.trim();
        let v = v.trim();
        match k {
            "draft" => out.draft_path = Some(PathBuf::from(v)),
            "vision" => out.vision_mode = Some(v.to_string()),
            "ctx" => {
                out.ctx = Some(
                    v.parse::<usize>()
                        .map_err(|e| anyhow::anyhow!("invalid ctx={v:?} in --extra-model: {e}"))?,
                )
            }
            "effort" => {
                out.effort = Some(
                    ReasoningEffort::from_str_opt(v)
                        .ok_or_else(|| anyhow::anyhow!("invalid effort={v:?} in --extra-model"))?,
                )
            }
            "engram" => match v {
                "inherit" | "true" | "1" => out.inherit_engram = true,
                "none" | "false" | "0" => out.inherit_engram = false,
                _ => anyhow::bail!("invalid engram={v:?} in --extra-model (expected inherit|none)"),
            },
            other => anyhow::bail!("unknown --extra-model key {other:?}"),
        }
    }
    Ok(out)
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Serve {
            model,
            draft,
            vision,
            engram_graft,
            engram_tables,
            engram_alpha,
            model_name,
            host,
            port,
            topology,
            ctx,
            default_max_tokens,
            effort,
            no_think,
            burst_edit,
            spec_mode,
            cvec,
            cvec_scale,
            cvec_alias,
            webui_dir,
            extra_models,
        } => {
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::Tp2);
            let default_effort =
                ReasoningEffort::from_str_opt(&effort).unwrap_or(ReasoningEffort::Low);

            // 1. Load primary resident model
            let mgx = MgxFile::open(&model)?;
            let tok_json = mgx
                .tokenizer_json()
                .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in mgx"))?;
            let tok = Tokenizer::from_bytes(tok_json.as_bytes())
                .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            if let Some(dpath) = &draft {
                let d_mgx = MgxFile::open(dpath)?;
                eng.attach_dflash2(&mgx, &d_mgx)?;
            }
            if let Some(vpath) = &vision {
                let v_mgx = MgxFile::open(vpath)?;
                eng.attach_vision(&v_mgx)?;
            }
            if let (Some(gpath), Some(tdir)) = (&engram_graft, &engram_tables) {
                eng.attach_engram_graft(gpath, tdir, engram_alpha, tok_json)?;
            }
            let (primary_cvec_scale, primary_cvec_aliases) = if let Some(cpath) = &cvec {
                let direct_mode = cvec_alias
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case("none"));
                if direct_mode {
                    eng.attach_cvec(cpath, cvec_scale)?;
                    (cvec_scale, Vec::new())
                } else {
                    // Load at scale=0.0 for primary stock model and expose a zero-RAM alias at `cvec_scale`!
                    eng.attach_cvec(cpath, 0.0)?;
                    let alias = cvec_alias.clone().unwrap_or_else(|| {
                        // Place `Uncensored` before a trailing `-<N>B` size tag so llama.cpp WebUI's
                        // model-ID parser renders `<Model>-Uncensored [30B]` instead of hiding it.
                        if let Some((head, tail)) = model_name.rsplit_once('-') {
                            let is_param_tag = tail.len() >= 2
                                && (tail.ends_with('B') || tail.ends_with('b'))
                                && tail[..tail.len() - 1]
                                    .chars()
                                    .all(|c| c.is_ascii_digit() || c == '.');
                            if is_param_tag {
                                return format!("{head}-Uncensored-{tail}");
                            }
                        }
                        format!("{model_name}-Uncensored")
                    });
                    (0.0, vec![(alias, cvec_scale)])
                }
            } else {
                (0.0, Vec::new())
            };
            let cfg = ServeConfig {
                model_name: model_name.clone(),
                host,
                port,
                ctx,
                default_max_tokens,
                default_effort,
                default_no_think: no_think,
                burst_edit,
                spec_mode: SpecMode::from_str_opt(&spec_mode).unwrap_or(SpecMode::TreeZe),
                has_dflash2: eng.has_dflash2(),
                has_vision: eng.supports_vision(),
                webui_dir,
            };
            let mut resident = Vec::with_capacity(1 + extra_models.len());
            resident.push(ResidentModel {
                id: model_name,
                has_dflash2: eng.has_dflash2(),
                has_vision: eng.supports_vision(),
                has_engram: eng.has_engram_graft(),
                cvec_scale: primary_cvec_scale,
                cvec_aliases: primary_cvec_aliases,
                eng,
                tok,
                ctx,
                default_effort,
            });

            // 2. Load any additional resident models for 0 ms request-routed switching
            for raw_spec in &extra_models {
                let spec = parse_extra_model_spec(raw_spec)?;
                let m_ctx = spec.ctx.unwrap_or(ctx);
                let m_effort = spec.effort.unwrap_or(default_effort);
                eprintln!(
                    "[mgx] Loading extra resident model `{}` from {} (ctx={})...",
                    spec.name,
                    spec.model_path.display(),
                    m_ctx
                );
                let e_mgx = MgxFile::open(&spec.model_path)?;
                let e_tok_json = e_mgx
                    .tokenizer_json()
                    .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in {}", spec.model_path.display()))?;
                let e_tok = Tokenizer::from_bytes(e_tok_json.as_bytes())
                    .map_err(|e| anyhow::anyhow!("tokenizer ({}): {e}", spec.name))?;
                let mut e_eng = mgx_server::backend::MgxEngine::load(&e_mgx, topo, m_ctx)?;
                if let Some(dpath) = &spec.draft_path {
                    let d_mgx = MgxFile::open(dpath)?;
                    e_eng.attach_dflash2(&e_mgx, &d_mgx)?;
                }
                match spec.vision_mode.as_deref() {
                    Some("none") => {}
                    None | Some("inherit") => {
                        if let Some(vpath) = &vision {
                            let v_mgx = MgxFile::open(vpath)?;
                            e_eng.attach_vision(&v_mgx)?;
                        }
                    }
                    Some(vpath) => {
                        let v_mgx = MgxFile::open(vpath)?;
                        e_eng.attach_vision(&v_mgx)?;
                    }
                }
                if spec.inherit_engram {
                    if let (Some(gpath), Some(tdir)) = (&engram_graft, &engram_tables) {
                        e_eng.attach_engram_graft(gpath, tdir, engram_alpha, e_tok_json)?;
                    }
                }
                resident.push(ResidentModel {
                    id: spec.name,
                    has_dflash2: e_eng.has_dflash2(),
                    has_vision: e_eng.supports_vision(),
                    has_engram: e_eng.has_engram_graft(),
                    cvec_scale: 0.0,
                    cvec_aliases: Vec::new(),
                    eng: e_eng,
                    tok: e_tok,
                    ctx: m_ctx,
                    default_effort: m_effort,
                });
            }

            let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
            rt.block_on(serve(cfg, resident))
        }
        Cmd::Verify {
            model,
            golden,
            topology,
            ctx,
            no_graphs,
        } => {
            let mgx = MgxFile::open(&model)?;
            let tok = Tokenizer::from_bytes(
                mgx.tokenizer_json()
                    .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in mgx"))?
                    .as_bytes(),
            )
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::Tp2);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            eng.use_graphs = !no_graphs;

            let g: serde_json::Value = serde_json::from_slice(&std::fs::read(&golden)?)?;
            let w4a8 = &g["w4a8"];
            let ids: Vec<u32> = w4a8["token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_ids: Vec<u32> = w4a8["top16_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_vals: Vec<f32> = w4a8["top16_vals"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();

            let t0 = Instant::now();
            let out = eng.forward(&ids)?;
            let dt = t0.elapsed().as_secs_f64();
            let top = &out[out.len() - 1];
            println!("Prefill {} tokens in {:.1} ms ({:.1} tok/s)", ids.len(), dt * 1e3, ids.len() as f64 / dt);
            println!("Golden W4A8 top-5:");
            for i in 0..5 {
                let s = tok.decode(&[ref_ids[i]], false).unwrap_or_default();
                println!("  #{i}: id={:<6} {:?} logit={:.4}", ref_ids[i], s, ref_vals[i]);
            }
            println!("mgx ({:?}) top-5:", topo);
            for i in 0..5 {
                let (id, val) = top[i];
                let s = tok.decode(&[id], false).unwrap_or_default();
                println!("  #{i}: id={:<6} {:?} logit={:.4}", id, s, val);
            }
            let diff0 = (top[0].1 - ref_vals[0]).abs();
            println!("Top-1 match: {} (id {} vs {}, logit diff {:.4})", top[0].0 == ref_ids[0], top[0].0, ref_ids[0], diff0);

            let mut next_tok = top[0].0;
            let mut gen_ids = vec![next_tok];
            let td0 = Instant::now();
            for _ in 0..15 {
                let step = eng.forward(&[next_tok])?;
                next_tok = step[0][0].0;
                gen_ids.push(next_tok);
                if next_tok == TOK_EOS || next_tok == TOK_EOT {
                    break;
                }
            }
            let td = td0.elapsed().as_secs_f64();
            println!(
                "16-tok decode: {:?} ({:.1} tok/s)",
                tok.decode(&gen_ids, false).unwrap_or_default(),
                (gen_ids.len() - 1) as f64 / td.max(1e-6)
            );
            anyhow::ensure!(top[0].0 == ref_ids[0], "Top-1 token mismatch!");
            Ok(())
        }
        Cmd::VerifyDflash {
            model,
            draft,
            golden,
            topology,
            ctx,
            no_graphs,
        } => {
            let mgx = MgxFile::open(&model)?;
            let d_mgx = MgxFile::open(&draft)?;
            let tok = Tokenizer::from_bytes(
                mgx.tokenizer_json()
                    .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in mgx"))?
                    .as_bytes(),
            )
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::Tp2);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            eng.use_graphs = !no_graphs;
            eng.attach_dflash2(&mgx, &d_mgx)?;

            let g: serde_json::Value = serde_json::from_slice(&std::fs::read(&golden)?)?;
            let prompt_ids: Vec<u32> = g["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_anchor = g["anchor_tok"].as_u64().unwrap() as u32;
            let ref_draft: Vec<u32> = g["draft_ids_selector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_acc = g["accepted_count"].as_u64().unwrap() as usize;

            let pre = eng.prefill_with_dflash(&prompt_ids)?;
            let anchor = pre[pre.len() - 1][0].0;
            println!(
                "Anchor: mgx={} ({:?}) vs golden={} ({:?})",
                anchor,
                tok.decode(&[anchor], false).unwrap_or_default(),
                ref_anchor,
                tok.decode(&[ref_anchor], false).unwrap_or_default()
            );

            let zeros = [0.0f32; DFLASH_NUM_SLOTS];
            let res = eng.draft_block(anchor, 0.0, &zeros)?;
            let td0 = Instant::now();
            let mut last_res = res.clone();
            for _ in 0..10 {
                last_res = eng.draft_block(anchor, 0.0, &zeros)?;
            }
            let draft_ms = td0.elapsed().as_secs_f64() * 1e3 / 10.0;

            println!("Golden draft: {:?}", tok.decode(&ref_draft, false).unwrap_or_default());
            println!("mgx    draft: {:?}", tok.decode(&last_res.draft_ids, false).unwrap_or_default());
            println!("Draft latency (GPU0 graph={}): {:.2} ms/step", !no_graphs, draft_ms);

            let block_start = eng.pos;
            let mut blk = Vec::with_capacity(DFLASH_BLOCK_SIZE);
            blk.push(anchor);
            blk.extend_from_slice(&last_res.draft_ids);
            let tv0 = Instant::now();
            let v_out = eng.forward(&blk)?;
            let ver_ms = tv0.elapsed().as_secs_f64() * 1e3;
            let mut n_acc = 0usize;
            for j in 0..DFLASH_NUM_SLOTS {
                if v_out[j][0].0 == last_res.draft_ids[j] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            println!(
                "Target verify: accepted={}/15 (golden={}/15), verify={:.2} ms (first/capture)",
                n_acc, ref_acc, ver_ms
            );
            eng.commit_verified_dflash(block_start, n_acc + 1)?;
            anyhow::ensure!(anchor == ref_anchor, "Anchor token mismatch!");
            anyhow::ensure!(n_acc >= 6, "Expected >= 6 accepted tokens, got {}", n_acc);
            Ok(())
        }
        Cmd::VerifyVision {
            model,
            vision,
            golden,
            image,
            bench_image,
            topology,
        } => {
            let mgx = MgxFile::open(&model)?;
            let v_mgx = MgxFile::open(&vision)?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::SingleGpu);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, 4096)?;
            eng.attach_vision(&v_mgx)?;

            let raw_img = std::fs::read(&image)?;
            // Warmup + timed run
            let _ = eng.encode_image_raw(&raw_img)?;
            let (patches, gh, gw) = mgx_core::vision::preprocess_image_bytes(
                &raw_img,
                mgx_core::vision::VIS_MAX_IMAGE_TOKENS,
            )?;
            let t0 = Instant::now();
            let enc = eng.encode_patches_raw(&patches, gh, gw)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

            let g: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&golden)?)?;
            let g_gh = g["grid_h"].as_u64().unwrap() as usize;
            let g_gw = g["grid_w"].as_u64().unwrap() as usize;
            anyhow::ensure!(
                gh == g_gh && gw == g_gw,
                "grid mismatch: got {gh}x{gw}, expected {g_gh}x{g_gw}"
            );

            let h = eng.cfg.hidden_size;
            let f32_all: Vec<f32> = enc
                .embeds_bf16
                .iter()
                .map(|&bits| f32::from_bits((bits as u32) << 16))
                .collect();
            let mut max_diff = 0.0f32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (r_str, vals) in g["sample_rows"].as_object().unwrap() {
                let r: usize = r_str.parse()?;
                let arr = vals.as_array().unwrap();
                let mut row_max = 0.0f32;
                for (c, v) in arr.iter().enumerate() {
                    let ref_v = v.as_f64().unwrap() as f32;
                    let got_v = f32_all[r * h + c];
                    let d = (got_v - ref_v).abs();
                    row_max = row_max.max(d);
                    max_diff = max_diff.max(d);
                    dot += (got_v as f64) * (ref_v as f64);
                    na += (got_v as f64) * (got_v as f64);
                    nb += (ref_v as f64) * (ref_v as f64);
                }
                let rnorm: f32 = f32_all[r * h..(r + 1) * h]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                println!(
                    "[verify-vision] row {r:3}: norm={rnorm:.4}, max_diff={row_max:.5}, got[..4]={:?}",
                    &f32_all[r * h..r * h + 4]
                );
            }
            let cos_sim = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let mean: f32 = f32_all.iter().sum::<f32>() / (f32_all.len() as f32);
            let std: f32 = (f32_all.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>()
                / (f32_all.len() as f32))
                .sqrt();
            println!(
                "[verify-vision] grid={gh}x{gw} ({} patches -> {} tok) | GPU={:.2} ms (wall={:.2} ms) | cos_sim={:.6} | max_diff={:.5} | mean={:.5} (ref {:.5}) std={:.5} (ref {:.5})",
                gh * gw,
                enc.n_tokens,
                enc.encode_ms,
                wall_ms,
                cos_sim,
                max_diff,
                mean,
                g["global_mean"].as_f64().unwrap(),
                std,
                g["global_std"].as_f64().unwrap(),
            );
            anyhow::ensure!(
                cos_sim > 0.998 && max_diff < 0.25,
                "vision parity failed: cos_sim={cos_sim}, max_diff={max_diff}"
            );
            println!("VERIFY-VISION PASS!");
            if let Some(bpath) = bench_image {
                let raw_b = std::fs::read(&bpath)?;
                let (bp, bgh, bgw) = mgx_core::vision::preprocess_image_bytes(
                    &raw_b,
                    mgx_core::vision::VIS_MAX_IMAGE_TOKENS,
                )?;
                // Warmup + 3 runs
                let _ = eng.encode_patches_raw(&bp, bgh, bgw)?;
                let mut best_gpu = f64::INFINITY;
                let mut best_wall = f64::INFINITY;
                let mut btok = 0usize;
                for _ in 0..3 {
                    let tb = Instant::now();
                    let benc = eng.encode_patches_raw(&bp, bgh, bgw)?;
                    let bw = tb.elapsed().as_secs_f64() * 1e3;
                    best_gpu = best_gpu.min(benc.encode_ms);
                    best_wall = best_wall.min(bw);
                    btok = benc.n_tokens;
                }
                println!(
                    "[bench-vision] {} -> grid={}x{} ({} patches -> {} tok) | best GPU={:.2} ms (wall={:.2} ms)",
                    bpath.display(),
                    bgh,
                    bgw,
                    bgh * bgw,
                    btok,
                    best_gpu,
                    best_wall,
                );
            }
            Ok(())
        }
        Cmd::Bench {
            model,
            topology,
            ctx,
            pp,
            tg,
            no_graphs,
            profile,
        } => {
            let mgx = MgxFile::open(&model)?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::Tp2);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            eng.use_graphs = !no_graphs;

            let prompt: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 % 50000)).collect();
            let t0 = Instant::now();
            let first = eng.forward(&prompt)?;
            let dt_pp = t0.elapsed().as_secs_f64();
            println!("Prefill pp={pp}: {:.1} ms ({:.1} tok/s)", dt_pp * 1e3, pp as f64 / dt_pp);

            let mut tok = first[0][0].0;
            for _ in 0..4 {
                let r = eng.forward(&[tok])?;
                tok = r[0][0].0;
            }
            let t1 = Instant::now();
            for _ in 0..tg {
                let r = eng.forward(&[tok])?;
                tok = r[0][0].0;
            }
            let dt_tg = t1.elapsed().as_secs_f64();
            println!(
                "Decode M=1 ({} tok, graphs={}): {:.2} ms/tok ({:.2} tok/s)",
                tg,
                !no_graphs,
                dt_tg * 1e3 / tg as f64,
                tg as f64 / dt_tg
            );

            let block16 = vec![tok; 16];
            for _ in 0..2 {
                let _ = eng.forward(&block16)?;
            }
            let n_steps = 20;
            let t2 = Instant::now();
            for _ in 0..n_steps {
                let _ = eng.forward(&block16)?;
            }
            let dt_m16 = t2.elapsed().as_secs_f64();
            let ms_per_m16 = dt_m16 * 1e3 / n_steps as f64;
            println!(
                "Verify M=16 ({} steps, graphs={}): {:.2} ms/step (-> {:.0} tok/s @ 5 acc, {:.0} tok/s @ 7 acc)",
                n_steps,
                !no_graphs,
                ms_per_m16,
                5000.0 / ms_per_m16,
                7000.0 / ms_per_m16
            );

            let block32 = [tok; 32];
            for _ in 0..2 {
                let _ = eng.forward_linear32(&block32)?;
            }
            let t3 = Instant::now();
            for _ in 0..n_steps {
                let _ = eng.forward_linear32(&block32)?;
            }
            let dt_m32 = t3.elapsed().as_secs_f64();
            let ms_per_m32 = dt_m32 * 1e3 / n_steps as f64;
            println!(
                "Verify M=32 ({} steps, graphs={}): {:.2} ms/step (-> {:.0} tok/s @ 20 acc, {:.0} tok/s @ 30 acc)",
                n_steps,
                !no_graphs,
                ms_per_m32,
                20000.0 / ms_per_m32,
                30000.0 / ms_per_m32
            );
            #[cfg(feature = "metal")]
            {
                let block64 = [tok; 64];
                for _ in 0..2 {
                    let _ = eng.forward_linear64(&block64)?;
                }
                let t4 = Instant::now();
                for _ in 0..n_steps {
                    let _ = eng.forward_linear64(&block64)?;
                }
                let dt_m64 = t4.elapsed().as_secs_f64();
                let ms_per_m64 = dt_m64 * 1e3 / n_steps as f64;
                println!(
                    "Verify M=64 ({} steps, graphs={}): {:.2} ms/step (-> {:.0} tok/s @ 40 acc, {:.0} tok/s @ 60 acc)",
                    n_steps,
                    !no_graphs,
                    ms_per_m64,
                    40000.0 / ms_per_m64,
                    60000.0 / ms_per_m64
                );
            }
            if profile {
                for &pm in &[1usize, 16, 32, 64, 512] {
                    let rows = eng.profile_breakdown(pm)?;
                    println!("--- Profile M={pm} (pos={}) ---", eng.pos);
                    for (k, v) in rows {
                        println!("  {:<18}: {:7.3} ms", k, v);
                    }
                }
            }
            Ok(())
        }
        Cmd::Gen {
            model,
            draft,
            prompt,
            topology,
            effort,
            no_think,
            max_tokens,
            ctx,
            temperature,
            top_p,
            top_k,
            seed,
            spec_mode,
            engram_graft,
            engram_tables,
            engram_alpha,
            cvec,
            cvec_scale,
        } => {
            let mgx = MgxFile::open(&model)?;
            let tok_json = mgx
                .tokenizer_json()
                .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in mgx"))?;
            let tok = Tokenizer::from_bytes(tok_json.as_bytes())
                .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::Tp2);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            if let Some(dpath) = &draft {
                let d_mgx = MgxFile::open(dpath)?;
                eng.attach_dflash2(&mgx, &d_mgx)?;
            }
            if let (Some(gpath), Some(tdir)) = (&engram_graft, &engram_tables) {
                eng.attach_engram_graft(gpath, tdir, engram_alpha, tok_json)?;
            }
            if let Some(cpath) = &cvec {
                eng.attach_cvec(cpath, cvec_scale)?;
            }

            let eff = ReasoningEffort::from_str_opt(&effort).unwrap_or(ReasoningEffort::Low);
            let rendered = render_chat_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: prompt,
                    ..Default::default()
                }],
                eff,
                no_think,
            );
            let ids: Vec<u32> = tok
                .encode(rendered, false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .get_ids()
                .to_vec();

            let smode = SpecMode::from_str_opt(&spec_mode).unwrap_or(SpecMode::TreeZe);
            let sp = SampleParams {
                temperature,
                top_p,
                top_k,
                seed,
                ..SampleParams::default()
            };
            let mut rng = XorShift64::new(seed);
            let t0 = Instant::now();
            let first = if eng.has_dflash2() {
                eng.prefill_with_dflash(&ids)?
            } else {
                eng.forward(&ids)?
            };
            let ttft = t0.elapsed().as_secs_f64();

            let p0 = target_dist(&first[first.len() - 1], temperature, top_k, top_p);
            let mut anchor = if smode != SpecMode::Linear && temperature > 1e-5 {
                exp_race_draw(&p0, seed, eng.pos).0
            } else {
                sample_from_dist(&p0, rng.next_f32())
            };
            let mut parser = StreamSegmentParser::new(no_think);
            let mut dec_stream = tok.decode_stream(false);
            let mut emit = |tid: u32| -> bool {
                if tid == TOK_EOS || tid == TOK_EOT {
                    return true;
                }
                let is_ctrl = tid == TOK_START || tid == TOK_EOM || tid == TOK_MESSAGE;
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
                if !d.reasoning.is_empty() {
                    eprint!("{}", d.reasoning);
                }
                if !d.content.is_empty() {
                    print!("{}", d.content);
                }
                false
            };

            let mut n_gen = 0usize;
            let mut n_steps = 0usize;
            let mut total_draft_ms = 0.0f64;
            let mut total_ver_ms = 0.0f64;
            let mut total_ctx_ms = 0.0f64;
            let td0 = Instant::now();

            if !eng.has_dflash2() {
                while n_gen < max_tokens {
                    if emit(anchor) {
                        break;
                    }
                    n_gen += 1;
                    let step = eng.forward(&[anchor])?;
                    let pd = target_dist(&step[0], temperature, top_k, top_p);
                    anchor = sample_from_dist(&pd, rng.next_f32());
                }
            } else {
                let mut gov = SpecGovernor::default();
                let mut stopped = emit(anchor);
                if !stopped {
                    n_gen += 1;
                }
                while !stopped && n_gen < max_tokens {
                    if !gov.should_draft() {
                        let block_start = eng.pos;
                        let tv = Instant::now();
                        let v_out = eng.forward(&[anchor])?;
                        total_ver_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let tc = Instant::now();
                        eng.commit_dflash_context(1, block_start)?;
                        total_ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                        let pd = target_dist(&v_out[0], temperature, top_k, top_p);
                        let next_tok = if smode != SpecMode::Linear && temperature > 1e-5 {
                            exp_race_draw(&pd, seed, block_start).0
                        } else {
                            sample_from_dist(&pd, rng.next_f32())
                        };
                        n_steps += 1;
                        if emit(next_tok) {
                            stopped = true;
                        } else {
                            n_gen += 1;
                            anchor = next_tok;
                        }
                        continue;
                    }

                    let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
                    for u in &mut uniforms {
                        *u = rng.next_f32();
                    }
                    let td = Instant::now();
                    let dr = eng.draft_block(anchor, temperature, &uniforms)?;
                    total_draft_ms += td.elapsed().as_secs_f64() * 1e3;

                    let block_start = eng.pos;
                    if smode != SpecMode::Linear {
                        let tree = build_ze_tree16(anchor, &dr, block_start, temperature, seed, 0.25);
                        let tv = Instant::now();
                        let v_out = eng.forward_tree16(&tree.tokens, &tree.depths, &tree.masks)?;
                        total_ver_ms += tv.elapsed().as_secs_f64() * 1e3;

                        let (acc_path, acc_toks, bonus_tok) = verify_ze_tree16(
                            &tree,
                            &v_out,
                            block_start,
                            &sp,
                            &[],
                            smode == SpecMode::TreeMze,
                        );
                        let tc = Instant::now();
                        eng.commit_verified_tree_dflash(block_start, &acc_path)?;
                        total_ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                        gov.observe_draft(acc_toks.len() + 1);
                        n_steps += 1;

                        for &tok_id in &acc_toks {
                            if n_gen >= max_tokens || emit(tok_id) {
                                stopped = true;
                                break;
                            }
                            n_gen += 1;
                        }
                        if !stopped && n_gen < max_tokens {
                            if emit(bonus_tok) {
                                stopped = true;
                            } else {
                                n_gen += 1;
                                anchor = bonus_tok;
                            }
                        }
                    } else {
                        let mut blk = Vec::with_capacity(DFLASH_BLOCK_SIZE);
                        blk.push(anchor);
                        blk.extend_from_slice(&dr.draft_ids);
                        let tv = Instant::now();
                        let v_out = eng.forward(&blk)?;
                        total_ver_ms += tv.elapsed().as_secs_f64() * 1e3;

                        let mut n_acc = 0usize;
                        let mut bonus_tok = 0u32;
                        let mut rejected = false;
                        for j in 0..DFLASH_NUM_SLOTS {
                            let p_dist = target_dist(&v_out[j], temperature, top_k, top_p);
                            let draft_tok = dr.draft_ids[j];
                            if temperature <= 1e-5 {
                                if p_dist[0].0 == draft_tok {
                                    n_acc += 1;
                                } else {
                                    bonus_tok = p_dist[0].0;
                                    rejected = true;
                                    break;
                                }
                            } else {
                                let p_val = p_dist.iter().find(|&&(id, _)| id == draft_tok).map(|x| x.1).unwrap_or(0.0);
                                let mut q_val = 0.0f32;
                                for c in 0..DFLASH_TOP_K {
                                    if dr.cand_ids[j][c] == draft_tok {
                                        q_val = dr.q_probs[j][c];
                                        break;
                                    }
                                }
                                let accept_p = if q_val > 0.0 { (p_val / q_val).min(1.0) } else { 0.0 };
                                if rng.next_f32() < accept_p {
                                    n_acc += 1;
                                } else {
                                    bonus_tok = sample_residual(&p_dist, &dr.cand_ids[j], &dr.q_probs[j], rng.next_f32());
                                    rejected = true;
                                    break;
                                }
                            }
                        }
                        if !rejected {
                            let p_last = target_dist(&v_out[DFLASH_NUM_SLOTS], temperature, top_k, top_p);
                            bonus_tok = sample_from_dist(&p_last, rng.next_f32());
                        }

                        let tc = Instant::now();
                        eng.commit_verified_dflash(block_start, n_acc + 1)?;
                        total_ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                        gov.observe_draft(n_acc + 1);
                        n_steps += 1;

                        for j in 0..n_acc {
                            if n_gen >= max_tokens || emit(dr.draft_ids[j]) {
                                stopped = true;
                                break;
                            }
                            n_gen += 1;
                        }
                        if !stopped && n_gen < max_tokens {
                            if emit(bonus_tok) {
                                stopped = true;
                            } else {
                                n_gen += 1;
                                anchor = bonus_tok;
                            }
                        }
                    }
                }
            }
            println!();
            let td = td0.elapsed().as_secs_f64();
            if n_steps > 0 {
                eprintln!(
                    "[mgx+dflash2] prompt={} tok (TTFT {:.2}s), gen={} tok in {:.2}s ({:.1} tok/s), steps={}, avg_tok/step={:.2}, draft={:.2} ms, verify={:.2} ms, ctx={:.2} ms",
                    ids.len(),
                    ttft,
                    n_gen,
                    td,
                    n_gen as f64 / td.max(1e-6),
                    n_steps,
                    n_gen as f64 / n_steps as f64,
                    total_draft_ms / n_steps as f64,
                    total_ver_ms / n_steps as f64,
                    total_ctx_ms / n_steps as f64,
                );
            } else {
                eprintln!(
                    "[mgx] prompt={} tok (TTFT {:.2}s), gen={} tok ({:.2} tok/s)",
                    ids.len(),
                    ttft,
                    n_gen,
                    n_gen as f64 / td.max(1e-6)
                );
            }
            Ok(())
        }
        Cmd::EvalEngram {
            model,
            draft,
            engram_graft,
            engram_tables,
            topology,
            ctx,
            alpha,
        } => {
            let mgx = MgxFile::open(&model)?;
            let tok_json = mgx
                .tokenizer_json()
                .ok_or_else(|| anyhow::anyhow!("missing tokenizer_json in mgx"))?;
            let tok = Tokenizer::from_bytes(tok_json.as_bytes())
                .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let topo = Topology::from_str_opt(&topology).unwrap_or(Topology::SingleGpu);
            let mut eng = mgx_server::backend::MgxEngine::load(&mgx, topo, ctx)?;
            if let Some(dpath) = &draft {
                let d_mgx = MgxFile::open(dpath)?;
                eng.attach_dflash2(&mgx, &d_mgx)?;
            }

            // 1. Capture unattached stock top-16 logits for bit-exact alpha=0.0 check
            let sanity_prompt = "Question: What is the capital of France?\nAnswer:";
            let sanity_ids: Vec<u32> = tok
                .encode(sanity_prompt, false)
                .map_err(|e| anyhow::anyhow!("encode: {e}"))?
                .get_ids()
                .to_vec();
            eng.reset();
            let stock_out = eng.forward(&sanity_ids)?;
            let stock_top = &stock_out[stock_out.len() - 1];

            // Attach graft & verify alpha=0.0 is 100% BIT-EXACT (0.0000 max logit delta!)
            eng.attach_engram_graft(&engram_graft, &engram_tables, 0.0, tok_json)?;
            eng.reset();
            let off_out = eng.forward(&sanity_ids)?;
            let off_top = &off_out[off_out.len() - 1];
            let max_dlogit = stock_top
                .iter()
                .zip(off_top.iter())
                .map(|(a, b)| if a.0 == b.0 { (a.1 - b.1).abs() } else { 999.0 })
                .fold(0.0f32, f32::max);
            println!(
                "[eval-engram] Off-switch parity (alpha=0.0 vs stock): top1={} vs {}, max_dlogit={:.6}",
                stock_top[0].0, off_top[0].0, max_dlogit
            );
            anyhow::ensure!(max_dlogit == 0.0, "alpha=0.0 off-switch was NOT bit-exact!");

            // Check alpha=1.0 live delta on sanity prompt
            eng.set_engram_alpha(alpha);
            eng.reset();
            let on_out = eng.forward(&sanity_ids)?;
            let on_top = &on_out[on_out.len() - 1];
            println!(
                "[eval-engram] Live graft sanity (alpha={:.2}): top1={} ({:?}) logit={:.4} (stock {:.4})",
                alpha,
                on_top[0].0,
                tok.decode(&[on_top[0].0], false).unwrap_or_default(),
                on_top[0].1,
                stock_top[0].1
            );

            // 2. Paired Factual & Code/CAD QA shootout (alpha=0.0 vs alpha=1.0, raw + chat!)
            let raw_cases: &[(&str, &str)] = &[
                ("Burundi capital", "Question: What is the political capital of Burundi?\nAnswer:"),
                ("Sri Lanka capital", "Question: What is the legislative capital of Sri Lanka?\nAnswer:"),
                ("CadQuery chamfer", "Question: What CadQuery method chamfers edges?\nAnswer:"),
                ("Blender link object", "Question: In Blender Python API, how do you link an object `obj` to the active collection?\nAnswer:"),
                ("Rust BTreeMap entry", "Question: In Rust std::collections::BTreeMap, what method chain inserts a default value if absent?\nAnswer:"),
                ("Metal simd_sum", "Question: What Metal Shading Language function sums across a simdgroup?\nAnswer:"),
                ("Cherenkov radiation", "Question: What is the name of the electromagnetic radiation emitted when a charged particle passes through a dielectric medium faster than the phase velocity of light in that medium?\nAnswer:"),
                ("Kármán line", "Question: At what altitude in kilometers is the Kármán line defined?\nAnswer:"),
                ("SQLite WAL pragma", "Question: What SQLite PRAGMA enables Write-Ahead Logging mode?\nAnswer:"),
                ("POSIX mmap flag", "Question: What POSIX madvise advice flag tells the kernel pages will be accessed randomly?\nAnswer:"),
            ];

            let run_raw = |eng: &mut mgx_server::backend::MgxEngine, prompt: &str, a: f32| -> Result<(String, f64, usize)> {
                eng.set_engram_alpha(a);
                eng.reset();
                let ids: Vec<u32> = tok.encode(prompt, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
                let first = eng.forward(&ids)?;
                let mut cur = first[first.len() - 1][0].0;
                let mut out_ids = Vec::new();
                let td0 = Instant::now();
                for _ in 0..24 {
                    if cur == TOK_EOS || cur == TOK_EOT {
                        break;
                    }
                    out_ids.push(cur);
                    let piece = tok.decode(&[cur], false).unwrap_or_default();
                    if piece.contains('\n') && out_ids.len() >= 2 {
                        break;
                    }
                    let step = eng.forward(&[cur])?;
                    cur = step[0][0].0;
                }
                let dt_ms = td0.elapsed().as_secs_f64() * 1e3;
                let text = tok.decode(&out_ids, false).unwrap_or_default();
                let line = text.lines().next().unwrap_or("").trim().to_string();
                Ok((line, dt_ms, out_ids.len()))
            };

            let run_chat = |eng: &mut mgx_server::backend::MgxEngine, prompt: &str, a: f32| -> Result<(String, f64, usize)> {
                eng.set_engram_alpha(a);
                eng.reset();
                let rendered = render_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: prompt.into(), ..Default::default() }],
                    ReasoningEffort::Low,
                    true,
                );
                let ids: Vec<u32> = tok.encode(rendered, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec();
                let first = eng.forward(&ids)?;
                let mut cur = first[first.len() - 1][0].0;
                let mut out_ids = Vec::new();
                let td0 = Instant::now();
                for _ in 0..32 {
                    if cur == TOK_EOS || cur == TOK_EOT {
                        break;
                    }
                    out_ids.push(cur);
                    let step = eng.forward(&[cur])?;
                    cur = step[0][0].0;
                }
                let dt_ms = td0.elapsed().as_secs_f64() * 1e3;
                let mut parser = StreamSegmentParser::new(true);
                let mut content = String::new();
                for &tid in &out_ids {
                    let piece = tok.decode(&[tid], false).unwrap_or_default();
                    let d = parser.push(tid, &piece);
                    content.push_str(&d.content);
                }
                Ok((content.trim().replace('\n', " "), dt_ms, out_ids.len()))
            };

            let mut tot_ms_off = 0.0f64;
            let mut tot_tok_off = 0usize;
            let mut tot_ms_on = 0.0f64;
            let mut tot_tok_on = 0usize;
            let mut changed_raw = 0usize;

            println!("\n=== RAW COMPLETION QA SHOOTOUT (alpha=0.0 vs alpha={:.2}) ===", alpha);
            for (label, q) in raw_cases {
                let (ans0, ms0, n0) = run_raw(&mut eng, q, 0.0)?;
                let (ans1, ms1, n1) = run_raw(&mut eng, q, alpha)?;
                tot_ms_off += ms0; tot_tok_off += n0;
                tot_ms_on += ms1; tot_tok_on += n1;
                let mark = if ans0 != ans1 { changed_raw += 1; "CHANGED" } else { "same   " };
                println!("[{mark}] {label:<20} | OFF: {ans0:?} | ON: {ans1:?}");
            }

            let mut changed_chat = 0usize;
            println!("\n=== CHAT TEMPLATE QA SHOOTOUT (m>=160 NAX prefill, alpha=0.0 vs alpha={:.2}) ===", alpha);
            for (label, q) in &raw_cases[..6] {
                let (ans0, ms0, n0) = run_chat(&mut eng, q, 0.0)?;
                let (ans1, ms1, n1) = run_chat(&mut eng, q, alpha)?;
                tot_ms_off += ms0; tot_tok_off += n0;
                tot_ms_on += ms1; tot_tok_on += n1;
                let mark = if ans0 != ans1 { changed_chat += 1; "CHANGED" } else { "same   " };
                println!("[{mark}] {label:<20} | OFF: {ans0:?} | ON: {ans1:?}");
            }

            let ms_tok_off = tot_ms_off / tot_tok_off.max(1) as f64;
            let ms_tok_on = tot_ms_on / tot_tok_on.max(1) as f64;
            println!(
                "\n[eval-engram] Summary: raw {}/{} changed, chat {}/6 changed | M=1 decode: OFF {:.2} ms/tok ({:.1} tok/s) vs ON {:.2} ms/tok ({:.1} tok/s, delta {:+.2} ms/tok)",
                changed_raw,
                raw_cases.len(),
                changed_chat,
                ms_tok_off,
                1000.0 / ms_tok_off.max(1e-6),
                ms_tok_on,
                1000.0 / ms_tok_on.max(1e-6),
                ms_tok_on - ms_tok_off
            );
            Ok(())
        }
    }
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
fn run(_cli: Cli) -> Result<()> {
    anyhow::bail!("mgx must be built with --features cuda or --features metal")
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    run(cli)
}
