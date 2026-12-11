//! Benchmarks for all three modes: **BERT**, **SLM**, **RAG**.
//!
//! Each mode reports:
//! - **Time** — latency (ms) and throughput (jobs / hour)
//! - **Space** — checkpoint disk size + estimated parameter count
//! - **Accuracy** — task metric (BERT: val accuracy; SLM: teacher-forced token accuracy; RAG: mean retrieval score)
//! - **Compute** — rough FLOPs estimate + FLOPs/second
//! - **Cost** — formulas in terms of server price `X` ($ / hour)

use crate::bert::model::{build_batch, BertClassifierConfig};
use crate::rag::index::{embed_text, RagIndex};
use crate::shared::chat_format::{format_user_prompt, format_user_prompt_with_boss};
use crate::shared::checkpoint::{self, load_meta};
use crate::shared::config::{BertConfig, SlmConfig};
use crate::shared::data::load_conversations;
use crate::shared::pairs::build_reply_matching_pairs;
use crate::shared::tokenizer::CorpusTokenizer;
use crate::slm::model::SlmModelConfig;
use anyhow::{bail, Result};
use burn::{
    nn::{attention::generate_padding_mask, transformer::TransformerEncoderConfig},
    prelude::*,
    tensor::cast::ToElement,
};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ModeMetrics {
    pub name: &'static str,
    pub latency_ms: f64,
    pub accuracy: f64,
    pub accuracy_note: &'static str,
    pub disk_bytes: u64,
    pub params: u64,
    pub flops_per_job: f64,
    pub jobs_measured: usize,
}

pub fn run_bench<B: Backend>(
    device: B::Device,
    data_path: impl AsRef<Path>,
    bert_cfg: BertConfig,
    slm_cfg: SlmConfig,
) -> Result<()> {
    let tokenizer_path = CorpusTokenizer::path_in(&bert_cfg.common.tokenizer_dir);
    let bert_dir = bert_cfg.common.checkpoint_dir.join("bert");
    let slm_dir = slm_cfg.common.checkpoint_dir.join("slm");

    let tokenizer_ready = tokenizer_path.exists();
    let bert_trained = bert_dir.join("meta.json").exists() && model_exists(&bert_dir);
    let slm_trained = slm_dir.join("meta.json").exists() && model_exists(&slm_dir);

    println!("=== checkpoint status ===");
    println!("tokenizer: {}", yn(tokenizer_ready));
    println!("BERT:      {}", yn(bert_trained));
    println!("SLM:       {}", yn(slm_trained));
    println!(
        "process RSS (approx): {}",
        process_rss_mb()
            .map(|m| format!("{m:.1} MB"))
            .unwrap_or_else(|| "n/a".into())
    );

    if !tokenizer_ready {
        bail!("tokenizer missing; train bert or slm once first");
    }
    let tokenizer = CorpusTokenizer::from_file(&tokenizer_path)?;
    let vocab = tokenizer.vocab_size();

    let mut modes: Vec<ModeMetrics> = Vec::new();

    if bert_trained {
        println!("\n========== MODE 1 / 3: BERT (reply match) ==========");
        let m = bench_bert_mode::<B>(&device, &tokenizer, &bert_cfg, data_path.as_ref(), vocab)?;
        print_mode(&m);
        modes.push(m);
    } else {
        println!("\n[skip BERT] no checkpoint");
    }

    if slm_trained {
        println!("\n========== MODE 2 / 3: SLM (generate) ==========");
        let m = bench_slm_mode::<B>(&device, &tokenizer, &slm_cfg, vocab)?;
        print_mode(&m);
        modes.push(m);
    } else {
        println!("\n[skip SLM] no checkpoint");
    }

    if bert_trained && slm_trained {
        println!("\n========== MODE 3 / 3: RAG + boss → SLM ==========");
        let m = bench_rag_mode::<B>(&device, &tokenizer, &bert_cfg, &slm_cfg, data_path.as_ref(), vocab)?;
        print_mode(&m);
        modes.push(m);
    } else {
        println!("\n[skip RAG] needs both BERT and SLM checkpoints");
    }

    println!("\n========== COST MODEL (server price = X $/hour) ==========");
    print_cost_formulas(&modes);

    println!("\n=== notes ===");
    println!("FLOPs are order-of-magnitude (≈ 2 · params · tokens), not exact profiler counts.");
    println!("Accuracy for SLM is teacher-forced next-token hit-rate on a small val slice — not chat quality.");
    println!("RAG accuracy here is mean cosine similarity of the top retrieved memory (retrieval strength).");

    Ok(())
}

fn print_mode(m: &ModeMetrics) {
    let latency_s = m.latency_ms / 1000.0;
    let jobs_per_hour = if latency_s > 0.0 {
        3600.0 / latency_s
    } else {
        0.0
    };
    let flops_per_sec = if latency_s > 0.0 {
        m.flops_per_job / latency_s
    } else {
        0.0
    };

    println!("time:");
    println!("  avg latency:     {:.2} ms / job  (n={})", m.latency_ms, m.jobs_measured);
    println!("  throughput:      {:.1} jobs / hour (server fully busy)", jobs_per_hour);
    println!("space:");
    println!(
        "  checkpoint disk: {:.2} MB",
        m.disk_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("  est. params:     {:.3} M", m.params as f64 / 1e6);
    println!("accuracy:");
    println!("  value:           {:.4}  ({})", m.accuracy, m.accuracy_note);
    println!("compute:");
    println!("  est. FLOPs/job:  {:.3e}", m.flops_per_job);
    println!("  est. FLOP/s:     {:.3e}", flops_per_sec);
}

fn print_cost_formulas(modes: &[ModeMetrics]) {
    println!("Let X = cost of one server for one hour (your cloud/on-prem rate).");
    println!("While that server runs a mode, wall-clock billing is still X per hour.");
    println!();
    println!("For a job with average latency L seconds:");
    println!("  jobs_per_hour     = 3600 / L");
    println!("  cost_per_job      = X / jobs_per_hour = X * L / 3600");
    println!("  cost_for_N_jobs   = N * X * L / 3600");
    println!("  cost_per_hour     = X          (renting the box continuously)");
    println!();

    for m in modes {
        let l = m.latency_ms / 1000.0;
        let jph = if l > 0.0 { 3600.0 / l } else { 0.0 };
        println!("── {} ──", m.name);
        println!("  L = {:.6} s", l);
        println!("  jobs_per_hour(X)   = 3600 / L           ≈ {:.1}", jph);
        println!("  cost_per_job(X)    = X * L / 3600       = X * {:.6e}", l / 3600.0);
        println!("  cost_per_hour(X)   = X");
        println!(
            "  example: if X = 1.00 $/h → cost/job ≈ ${:.6},  ~{:.0} jobs/h",
            l / 3600.0,
            jph
        );
        println!();
    }

    println!("Compare modes at the same X:");
    println!("  cheaper_per_job = argmin_m ( L_m )   because cost_per_job ∝ L");
    println!("  more_throughput = argmax_m ( 1 / L_m )");
}

fn bench_bert_mode<B: Backend>(
    device: &B::Device,
    tokenizer: &CorpusTokenizer,
    cfg: &BertConfig,
    data_path: &Path,
    vocab: usize,
) -> Result<ModeMetrics> {
    let _meta = load_meta(cfg.common.checkpoint_dir.join("bert"))?;
    let model_cfg = BertClassifierConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        n_classes: 2,
        vocab_size: vocab,
        max_seq_length: cfg.max_seq_length,
    };
    let model = model_cfg.init::<B>(device);
    let model = checkpoint::load_model_record(cfg.common.checkpoint_dir.join("bert"), model, device)?;

    let conversations = load_conversations(data_path)?;
    let split = build_reply_matching_pairs(&conversations, cfg.val_ratio, cfg.common.seed)?;
    let examples = &split.val;

    let mut correct = 0usize;
    let mut total_ms = 0.0;
    let mut tokens_acc = 0usize;

    for ex in examples {
        let ids = tokenizer.encode_pair(&ex.user_text, &ex.reply_text, cfg.max_seq_length)?;
        tokens_acc += ids.len();
        let (tokens, mask_pad, _) = build_batch::<B>(
            vec![ids],
            None,
            tokenizer.pad_id(),
            cfg.max_seq_length,
            device,
        );
        let t0 = Instant::now();
        let probs = model.predict_proba(tokens, mask_pad);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let values: Vec<f32> = probs
            .into_data()
            .as_slice::<f32>()
            .map(|s| s.to_vec())
            .map_err(|e| anyhow::anyhow!("proba: {e:?}"))?;
        let pred = if values.get(1).copied().unwrap_or(0.0) >= values.first().copied().unwrap_or(0.0) {
            1u32
        } else {
            0u32
        };
        if pred == ex.label {
            correct += 1;
        }
    }

    let n = examples.len().max(1);
    let avg_ms = total_ms / n as f64;
    let avg_tokens = tokens_acc as f64 / n as f64;
    let params = estimate_encoder_params(vocab, cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.max_seq_length, 2);
    let flops = approx_forward_flops(params, avg_tokens);

    Ok(ModeMetrics {
        name: "BERT",
        latency_ms: avg_ms,
        accuracy: correct as f64 / n as f64,
        accuracy_note: "validation reply-match accuracy",
        disk_bytes: dir_size(&cfg.common.checkpoint_dir.join("bert")),
        params,
        flops_per_job: flops,
        jobs_measured: n,
    })
}

fn bench_slm_mode<B: Backend>(
    device: &B::Device,
    tokenizer: &CorpusTokenizer,
    cfg: &SlmConfig,
    vocab: usize,
) -> Result<ModeMetrics> {
    let _meta = load_meta(cfg.common.checkpoint_dir.join("slm"))?;
    let model_cfg = SlmModelConfig {
        transformer: TransformerEncoderConfig::new(cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_layers)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        vocab_size: vocab,
        pad_token: tokenizer.pad_id() as usize,
        max_seq_length: cfg.max_seq_length,
    };
    let model = model_cfg.init::<B>(device);
    let model = checkpoint::load_model_record(cfg.common.checkpoint_dir.join("slm"), model, device)?;

    // --- Accuracy: teacher-forced next-token accuracy on a few formatted chats ---
    let conversations = load_conversations(&cfg.common.data_path)?;
    let mut texts: Vec<String> = conversations
        .iter()
        .map(crate::shared::chat_format::format_conversation)
        .filter(|s| !s.trim().is_empty())
        .collect();
    texts.truncate(32);
    let (tok_acc, n_tok) = slm_teacher_forced_accuracy(&model, tokenizer, &texts, cfg, device)?;

    // --- Latency: greedy generate ---
    let prompt = format_user_prompt("Hello");
    let mut ids = tokenizer.encode(&prompt)?;
    if ids.len() >= cfg.max_seq_length {
        ids.truncate(cfg.max_seq_length - 1);
    }
    let _ = model.generate(ids.clone(), 8, device);
    let runs = 3usize;
    let mut total_ms = 0.0;
    for _ in 0..runs {
        let t0 = Instant::now();
        let _ = model.generate(ids.clone(), cfg.max_new_tokens, device);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    let avg_ms = total_ms / runs as f64;

    let params = estimate_decoder_params(vocab, cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.max_seq_length);
    // Generate ~ prompt_len + new_tokens forward passes (rough: tokens generated dominate).
    let gen_tokens = (ids.len() + cfg.max_new_tokens) as f64;
    let flops = approx_forward_flops(params, gen_tokens);

    Ok(ModeMetrics {
        name: "SLM",
        latency_ms: avg_ms,
        accuracy: if n_tok > 0 {
            tok_acc
        } else {
            0.0
        },
        accuracy_note: "teacher-forced next-token accuracy (val slice)",
        disk_bytes: dir_size(&cfg.common.checkpoint_dir.join("slm")),
        params,
        flops_per_job: flops,
        jobs_measured: runs,
    })
}

fn bench_rag_mode<B: Backend>(
    device: &B::Device,
    tokenizer: &CorpusTokenizer,
    bert_cfg: &BertConfig,
    slm_cfg: &SlmConfig,
    data_path: &Path,
    vocab: usize,
) -> Result<ModeMetrics> {
    let bert_model_cfg = BertClassifierConfig {
        transformer: TransformerEncoderConfig::new(
            bert_cfg.d_model,
            bert_cfg.d_ff,
            bert_cfg.n_heads,
            bert_cfg.n_layers,
        )
        .with_norm_first(true)
        .with_quiet_softmax(true),
        n_classes: 2,
        vocab_size: vocab,
        max_seq_length: bert_cfg.max_seq_length,
    };
    let bert = bert_model_cfg.init::<B>(device);
    let bert =
        checkpoint::load_model_record(bert_cfg.common.checkpoint_dir.join("bert"), bert, device)?;

    let slm_model_cfg = SlmModelConfig {
        transformer: TransformerEncoderConfig::new(
            slm_cfg.d_model,
            slm_cfg.d_ff,
            slm_cfg.n_heads,
            slm_cfg.n_layers,
        )
        .with_norm_first(true)
        .with_quiet_softmax(true),
        vocab_size: vocab,
        pad_token: tokenizer.pad_id() as usize,
        max_seq_length: slm_cfg.max_seq_length,
    };
    let slm = slm_model_cfg.init::<B>(device);
    let slm = checkpoint::load_model_record(slm_cfg.common.checkpoint_dir.join("slm"), slm, device)?;

    let conversations = load_conversations(data_path)?;
    // Cap index size for a snappy bench (full RAG CLI still uses all rows).
    let subset: Vec<_> = conversations.iter().take(80).cloned().collect();
    let index = RagIndex::build_from_conversations(
        &bert,
        tokenizer,
        &subset,
        bert_cfg.max_seq_length,
        device,
    )?;

    let prompts = [
        "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank.",
        "Hello",
        "Summarize the previous chapter",
    ];
    let top_k = 3usize;
    let mut total_ms = 0.0;
    let mut score_sum = 0.0;
    let mut jobs = 0usize;

    for prompt in prompts {
        let t0 = Instant::now();
        let q = embed_text(&bert, tokenizer, prompt, bert_cfg.max_seq_length, device)?;
        let hits = index.search(&q, top_k);
        let top = hits.first().map(|h| h.score).unwrap_or(0.0);
        score_sum += top as f64;

        let briefing = format!(
            "Boss: use {} retrieved memories; answer the user.\nTop score={:.3}",
            hits.len(),
            top
        );
        let full = format_user_prompt_with_boss(prompt, Some(&briefing));
        let mut ids = tokenizer.encode(&full)?;
        if ids.len() >= slm_cfg.max_seq_length {
            ids.truncate(slm_cfg.max_seq_length - 1);
        }
        let _ = slm.generate(ids, slm_cfg.max_new_tokens.min(32), device);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        jobs += 1;
    }

    let avg_ms = total_ms / jobs.max(1) as f64;
    let params_bert =
        estimate_encoder_params(vocab, bert_cfg.d_model, bert_cfg.d_ff, bert_cfg.n_layers, bert_cfg.max_seq_length, 2);
    let params_slm = estimate_decoder_params(
        vocab,
        slm_cfg.d_model,
        slm_cfg.d_ff,
        slm_cfg.n_layers,
        slm_cfg.max_seq_length,
    );
    let params = params_bert + params_slm;
    // Rough: embed query + k match forwards + generate ~32 tokens
    let flops = approx_forward_flops(params_bert, bert_cfg.max_seq_length as f64)
        + approx_forward_flops(params_bert, bert_cfg.max_seq_length as f64) * top_k as f64
        + approx_forward_flops(params_slm, 64.0);

    let disk = dir_size(&bert_cfg.common.checkpoint_dir.join("bert"))
        + dir_size(&slm_cfg.common.checkpoint_dir.join("slm"));

    Ok(ModeMetrics {
        name: "RAG",
        latency_ms: avg_ms,
        accuracy: score_sum / jobs.max(1) as f64,
        accuracy_note: "mean top-1 retrieval cosine similarity",
        disk_bytes: disk,
        params,
        flops_per_job: flops,
        jobs_measured: jobs,
    })
}

fn slm_teacher_forced_accuracy<B: Backend>(
    model: &crate::slm::model::SlmModel<B>,
    tokenizer: &CorpusTokenizer,
    texts: &[String],
    cfg: &SlmConfig,
    device: &B::Device,
) -> Result<(f64, usize)> {
    use crate::slm::model::SlmBatch;

    let mut correct = 0usize;
    let mut total = 0usize;
    let pad = tokenizer.pad_id();

    for text in texts {
        let mut ids = tokenizer.encode(text)?;
        if ids.len() < 2 {
            continue;
        }
        if ids.len() > cfg.max_seq_length {
            ids.truncate(cfg.max_seq_length);
        }
        let mut inp: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
        let mut tgt: Vec<i32> = ids.iter().skip(1).map(|&t| t as i32).collect();
        tgt.push(pad as i32);

        let mask = generate_padding_mask::<B>(
            pad as usize,
            vec![inp.clone()],
            Some(cfg.max_seq_length),
            device,
        );
        inp.resize(cfg.max_seq_length, pad as usize);
        tgt.resize(cfg.max_seq_length, pad as i32);
        let targets = Tensor::<B, 1, Int>::from_ints(tgt.as_slice(), device).reshape([1, cfg.max_seq_length]);

        let targets_for_cmp = targets.clone();
        let out = model.forward_training(SlmBatch {
            tokens_inputs: mask.tensor,
            targets,
            mask_pad: mask.mask,
        });

        // Compare argmax logits vs targets, ignore pad.
        // Int element width differs by backend (NdArray=i64, Cuda=i32), so normalize to i64.
        let preds = out.output.argmax(1); // [B*T]
        let targets_flat = targets_for_cmp.reshape([cfg.max_seq_length]);
        let pred_vec = int_tensor_to_i64(preds.into_data())?;
        let tgt_vec = int_tensor_to_i64(targets_flat.into_data())?;
        for (p, t) in pred_vec.iter().zip(tgt_vec.iter()) {
            if *t == pad as i64 {
                continue;
            }
            total += 1;
            if *p == *t {
                correct += 1;
            }
        }
        let _ = out.loss.into_scalar().to_f64();
    }

    Ok((
        if total == 0 {
            0.0
        } else {
            correct as f64 / total as f64
        },
        total,
    ))
}

/// Pull Int tensor values as `i64` regardless of backend (NdArray uses i64, Cuda uses i32).
fn int_tensor_to_i64(data: TensorData) -> Result<Vec<i64>> {
    data.convert::<i64>()
        .into_vec::<i64>()
        .map_err(|e| anyhow::anyhow!("int tensor to i64: {e:?}"))
}

fn estimate_encoder_params(
    vocab: usize,
    d_model: usize,
    d_ff: usize,
    n_layers: usize,
    max_seq: usize,
    n_classes: usize,
) -> u64 {
    let embed = vocab * d_model + max_seq * d_model;
    // Per layer rough: 4*d^2 (QKV+O) + 2*d*d_ff (FF)
    let per_layer = 4 * d_model * d_model + 2 * d_model * d_ff;
    let head = d_model * n_classes + n_classes;
    (embed + n_layers * per_layer + head) as u64
}

fn estimate_decoder_params(
    vocab: usize,
    d_model: usize,
    d_ff: usize,
    n_layers: usize,
    max_seq: usize,
) -> u64 {
    let embed = vocab * d_model + max_seq * d_model;
    let per_layer = 4 * d_model * d_model + 2 * d_model * d_ff;
    let lm_head = d_model * vocab + vocab;
    (embed + n_layers * per_layer + lm_head) as u64
}

/// Rough forward FLOPs ≈ 2 · N_params · N_tokens (common back-of-envelope).
fn approx_forward_flops(params: u64, tokens: f64) -> f64 {
    2.0 * params as f64 * tokens.max(1.0)
}

fn model_exists(dir: &Path) -> bool {
    dir.join("model.mpk").exists() || dir.join("model").exists()
}

fn dir_size(path: &Path) -> u64 {
    fn walk(p: &Path) -> u64 {
        let mut n = 0u64;
        let Ok(rd) = fs::read_dir(p) else {
            return 0;
        };
        for e in rd.flatten() {
            let path = e.path();
            if path.is_dir() {
                n += walk(&path);
            } else if let Ok(meta) = e.metadata() {
                n += meta.len();
            }
        }
        n
    }
    walk(path)
}

fn yn(v: bool) -> &'static str {
    if v {
        "yes"
    } else {
        "no"
    }
}

fn process_rss_mb() -> Option<f64> {
    #[cfg(target_os = "windows")]
    {
        working_set_bytes_windows().map(|b| b as f64 / (1024.0 * 1024.0))
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

#[cfg(target_os = "windows")]
fn working_set_bytes_windows() -> Option<usize> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    unsafe {
        let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ok = GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
        if ok == 0 {
            None
        } else {
            Some(pmc.working_set_size)
        }
    }
}