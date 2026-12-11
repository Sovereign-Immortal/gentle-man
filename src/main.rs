//! CLI entry point for the gentleman learning project.
//!
//! ```text
//! cargo run --release -- dump
//! cargo run --release -- bench --device cpu
//! cargo run --release -- bert --device cpu
//! cargo run --release -- slm --device cpu --infer --prompt "Hello"
//! ```

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use gentleman::backend::{cpu, gpu, DeviceKind};
use gentleman::shared::config::{BertConfig, SlmConfig};

#[derive(Parser, Debug)]
#[command(name = "gentleman", about = "From-scratch BERT + SLM trainer (Burn)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Dump data.parquet conversations into a readable .txt file
    Dump {
        #[arg(long, default_value = "data.parquet")]
        data: String,
        #[arg(long, default_value = "data.txt")]
        out: String,
    },
    /// Benchmark trained checkpoints (status, BERT accuracy/latency, SLM generate latency)
    Bench {
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceCli,
        #[arg(long, default_value = "data.parquet")]
        data: String,
    },
    /// RAG + boss Briefing + SLM (loads models once, then interactive REPL)
    Rag {
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceCli,
        /// First prompt before entering the hot REPL (empty skips straight to `rag>`).
        /// Prefer a real user line from `data.txt` / `data.parquet` (in-distribution).
        #[arg(
            long,
            default_value = "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank."
        )]
        prompt: String,
        #[arg(long, default_value = "data.parquet")]
        data: String,
        /// How many similar memories to retrieve (change mid-session with `:k N`)
        #[arg(long, default_value_t = 3)]
        top_k: usize,
    },
    /// Train / infer the tiny BERT-style reply matcher
    Bert {
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceCli,
        #[arg(long)]
        infer: bool,
        #[arg(long, default_value = "Hello there")]
        user: String,
        #[arg(long, default_value = "Hi! How can I help?")]
        reply: String,
        #[arg(long, default_value = "data.parquet")]
        data: String,
    },
    /// Train / infer the tiny GPT-style SLM
    Slm {
        #[arg(long, value_enum, default_value = "cpu")]
        device: DeviceCli,
        #[arg(long)]
        infer: bool,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value = "data.parquet")]
        data: String,
    },
}

#[derive(Clone, Debug, ValueEnum)]
enum DeviceCli {
    Cpu,
    Gpu,
}

impl From<DeviceCli> for DeviceKind {
    fn from(value: DeviceCli) -> Self {
        match value {
            DeviceCli::Cpu => DeviceKind::Cpu,
            DeviceCli::Gpu => DeviceKind::Gpu,
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Dump { data, out } => gentleman::dump::dump_parquet_to_txt(data, out),
        Commands::Bench { device, data } => {
            let mut bert_cfg = BertConfig::default();
            bert_cfg.common.data_path = data.clone().into();
            let mut slm_cfg = SlmConfig::default();
            slm_cfg.common.data_path = data.clone().into();
            dispatch_bench(device.into(), data, bert_cfg, slm_cfg)
        }
        Commands::Rag {
            device,
            prompt,
            data,
            top_k,
        } => {
            let mut bert_cfg = BertConfig::default();
            bert_cfg.common.data_path = data.clone().into();
            let mut slm_cfg = SlmConfig::default();
            slm_cfg.common.data_path = data.into();
            dispatch_rag(device.into(), bert_cfg, slm_cfg, &prompt, top_k)
        }
        Commands::Bert {
            device,
            infer,
            user,
            reply,
            data,
        } => {
            let mut cfg = BertConfig::default();
            cfg.common.data_path = data.into();
            dispatch_bert(device.into(), cfg, infer, &user, &reply)
        }
        Commands::Slm {
            device,
            infer,
            prompt,
            data,
        } => {
            let mut cfg = SlmConfig::default();
            cfg.common.data_path = data.into();
            dispatch_slm(device.into(), cfg, infer, &prompt)
        }
    }
}

fn dispatch_rag(
    device: DeviceKind,
    bert_cfg: BertConfig,
    slm_cfg: SlmConfig,
    prompt: &str,
    top_k: usize,
) -> Result<()> {
    let first = if prompt.trim().is_empty() {
        None
    } else {
        Some(prompt)
    };
    match device {
        DeviceKind::Cpu => {
            let d = cpu::infer_device();
            gentleman::rag::run_rag_repl::<cpu::InferBackend>(
                d, bert_cfg, slm_cfg, first, top_k,
            )
        }
        DeviceKind::Gpu => gpu::run_train(|| {
            #[cfg(feature = "cuda")]
            {
                use gentleman::backend::gpu::cuda_types;
                let d = cuda_types::infer_device();
                gentleman::rag::run_rag_repl::<cuda_types::InferBackend>(
                    d, bert_cfg, slm_cfg, first, top_k,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (bert_cfg, slm_cfg, first, top_k);
                unreachable!("run_train guards the feature flag");
            }
        })?,
    }
}

fn dispatch_bench(
    device: DeviceKind,
    data: String,
    bert_cfg: BertConfig,
    slm_cfg: SlmConfig,
) -> Result<()> {
    match device {
        DeviceKind::Cpu => {
            let d = cpu::infer_device();
            gentleman::bench::run_bench::<cpu::InferBackend>(d, data, bert_cfg, slm_cfg)?;
            Ok(())
        }
        DeviceKind::Gpu => {
            gpu::run_train(|| {
                #[cfg(feature = "cuda")]
                {
                    use gentleman::backend::gpu::cuda_types;
                    let d = cuda_types::infer_device();
                    gentleman::bench::run_bench::<cuda_types::InferBackend>(
                        d, data, bert_cfg, slm_cfg,
                    )?;
                    Ok(())
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (data, bert_cfg, slm_cfg);
                    unreachable!("run_train guards the feature flag");
                }
            })?
        }
    }
}

fn dispatch_bert(
    device: DeviceKind,
    cfg: BertConfig,
    infer: bool,
    user: &str,
    reply: &str,
) -> Result<()> {
    match device {
        DeviceKind::Cpu => {
            if infer {
                let d = cpu::infer_device();
                gentleman::bert::run_infer::<cpu::InferBackend>(d, cfg, user, reply)
            } else {
                let d = cpu::device();
                gentleman::bert::run_train::<cpu::TrainBackend>(d, cfg)
            }
        }
        DeviceKind::Gpu => gpu::run_train(|| {
            #[cfg(feature = "cuda")]
            {
                use gentleman::backend::gpu::cuda_types;
                if infer {
                    let d = cuda_types::infer_device();
                    gentleman::bert::run_infer::<cuda_types::InferBackend>(d, cfg, user, reply)
                } else {
                    let d = cuda_types::device();
                    gentleman::bert::run_train::<cuda_types::TrainBackend>(d, cfg)
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&cfg, infer, user, reply);
                unreachable!("run_train guards the feature flag");
            }
        })?,
    }
}

fn dispatch_slm(device: DeviceKind, cfg: SlmConfig, infer: bool, prompt: &str) -> Result<()> {
    match device {
        DeviceKind::Cpu => {
            if infer {
                let d = cpu::infer_device();
                gentleman::slm::run_infer::<cpu::InferBackend>(d, cfg, prompt)
            } else {
                let d = cpu::device();
                gentleman::slm::run_train::<cpu::TrainBackend>(d, cfg)
            }
        }
        DeviceKind::Gpu => gpu::run_train(|| {
            #[cfg(feature = "cuda")]
            {
                use gentleman::backend::gpu::cuda_types;
                if infer {
                    let d = cuda_types::infer_device();
                    gentleman::slm::run_infer::<cuda_types::InferBackend>(d, cfg, prompt)
                } else {
                    let d = cuda_types::device();
                    gentleman::slm::run_train::<cuda_types::TrainBackend>(d, cfg)
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (&cfg, infer, prompt);
                unreachable!("run_train guards the feature flag");
            }
        })?,
    }
}