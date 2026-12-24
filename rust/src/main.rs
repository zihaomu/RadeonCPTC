// SPDX-License-Identifier: Apache-2.0
mod http;
mod native;
mod scheduler;
mod sessions;
use clap::Parser;
use native::{Config, Native, Result};
use serde_json::json;
use std::io::{self, BufRead};
use tokio::sync::mpsc;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: String,
    #[arg(long)]
    library: Option<String>,
    #[arg(long, default_value_t = 8192)]
    context: u32,
    #[arg(long, default_value_t = 512)]
    chunk: u32,
    #[arg(long, default_value_t = 1)]
    slots: u32,
    #[arg(long, default_value_t = 1)]
    tp: u32,
    #[arg(long, default_value_t = 0)]
    mtp: u32,
    /// Local Qwen4 DFlash2 pack. Single slot, seven candidates.
    #[arg(long)]
    dflash2: Option<String>,
    #[arg(long)]
    graph: bool,
    #[arg(long)]
    bf16_index: bool,
    #[arg(long)]
    packed_prefill: bool,
    #[arg(long, default_value_t = 32)]
    max_new: u32,
    #[arg(long, default_value_t = 32)]
    queue: usize,
    /// Bind the text HTTP API instead of reading ID lines from stdin.
    #[arg(long, requires = "tokenizer")]
    listen: Option<String>,
    #[arg(long)]
    tokenizer: Option<String>,
    /// Enable local immutable checkpoints and the ID session API.
    #[arg(long)]
    state_dir: Option<std::path::PathBuf>,
    #[arg(long, default_value = "local")]
    domain: String,
    #[arg(long,default_value_t=512,value_parser=clap::value_parser!(u64).range(..=1048576))]
    ram_mib: u64,
    #[arg(long,default_value_t=4096,value_parser=clap::value_parser!(u64).range(..=104857600))]
    disk_mib: u64,
}
fn ids(client: scheduler::Client, cfg: Config, limit: u32) -> Result<()> {
    for line in io::stdin().lock().lines() {
        let ids = line
            .map_err(|e| e.to_string())?
            .split_whitespace()
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let n = ids.len();
        let mut rx = scheduler::submit(&client, cfg, ids, limit)?;
        let mut tokens = vec![];
        loop {
            let o = rx
                .blocking_recv()
                .ok_or("engine terminated before completion")?;
            tokens.extend_from_slice(&o.ids[..o.count as usize]);
            if o.done == 1 {
                println!(
                    "{}",
                    json!({"input_tokens":n,"ids":tokens,"stop":if o.eos==1{"eos"}else{"length"},
                   "prefill_us":o.first_us,"decode_us":o.last_us-o.first_us,"capture_us":o.capture_us,
                   "slot":o.handle&15,"replays":o.replays,"rounds":o.rounds,"proposed":o.proposed,"accepted":o.accepted})
                );
                break;
            }
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    let a = Args::parse();
    if !(1..=4096).contains(&a.queue) {
        return Err("invalid queue length".into());
    }
    if a.dflash2.is_some() && (a.mtp != 0 || a.slots != 1 || a.chunk < 8 || a.state_dir.is_some()) {
        return Err("DFlash2 requires one slot, chunk >= 8, no MTP or sessions".into());
    }
    let cfg = Config {
        abi: 1,
        size: std::mem::size_of::<Config>() as u32,
        context: a.context,
        chunk: a.chunk,
        slots: a.slots,
        tp: a.tp,
        mtp: if a.dflash2.is_some() { 7 } else { a.mtp },
        graph: a.graph as u32,
        bf16_index: a.bf16_index as u32,
        packed: a.packed_prefill as u32,
    };
    let sessions = a
        .state_dir
        .as_deref()
        .map(|root| {
            sessions::Sessions::new(
                root,
                &a.model,
                a.tokenizer.as_deref(),
                &a.domain,
                cfg,
                a.ram_mib << 20,
                a.disk_mib << 20,
            )
        })
        .transpose()?;
    let library = match a.library {
        Some(path) => path,
        None => std::env::current_exe()
            .map_err(|e| e.to_string())?
            .parent()
            .ok_or("missing executable directory")?
            .join("../lib/librcptc_direct.so")
            .into_os_string()
            .into_string()
            .map_err(|_| "non-UTF8 install path")?,
    };
    let (tx, rx) = mpsc::channel(a.queue);
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let engine = Native::new(&library, &a.model, &cfg, a.dflash2.as_deref())?;
        ready.send(()).map_err(|_| "startup interrupted")?;
        scheduler::serve(engine, cfg, rx)
    });
    let frontend = if started.recv().is_ok() {
        if let Some(addr) = a.listen {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?
                .block_on(http::run(
                    tx,
                    cfg,
                    a.max_new,
                    addr,
                    a.tokenizer.unwrap(),
                    sessions,
                ))
        } else if let Some(store) = sessions {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?
                .block_on(store.lines(tx, cfg))
        } else {
            ids(tx, cfg, a.max_new)
        }
    } else {
        Err("worker failed to start".into())
    };
    worker.join().map_err(|_| "worker panicked")??;
    frontend
}
