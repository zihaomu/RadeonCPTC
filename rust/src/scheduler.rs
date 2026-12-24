// SPDX-License-Identifier: Apache-2.0
use crate::native::{Backend, Config, Output, Result, Work};
use crate::sessions::Snapshot;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

pub struct Job {
    ids: Vec<u32>,
    limit: u32,
    tx: mpsc::Sender<Output>,
    queued: Instant,
    prefix: Option<Arc<Snapshot>>,
    checkpoint: Option<oneshot::Sender<Vec<u8>>>,
}
pub type Client = mpsc::Sender<Job>;

pub fn submit(
    client: &Client,
    cfg: Config,
    ids: Vec<u32>,
    limit: u32,
) -> Result<mpsc::Receiver<Output>> {
    schedule(client, cfg, ids, limit, None, None)
}
pub fn schedule(
    client: &Client,
    cfg: Config,
    ids: Vec<u32>,
    limit: u32,
    prefix: Option<Arc<Snapshot>>,
    checkpoint: Option<oneshot::Sender<Vec<u8>>>,
) -> Result<mpsc::Receiver<Output>> {
    if cfg.mtp > 0 && (prefix.is_some() || checkpoint.is_some()) {
        return Err("MTP snapshots unsupported".into());
    }
    if ids.is_empty()
        || limit == 0
        || ids.len() as u64 + u64::from(limit) - 1 > u64::from(cfg.context)
        || ids.iter().any(|&id| id >= 248320)
    {
        return Err("invalid IDs, output limit or context".into());
    }
    let (tx, rx) = mpsc::channel(16);
    client
        .try_send(Job {
            ids,
            limit,
            tx,
            queued: Instant::now(),
            prefix,
            checkpoint,
        })
        .map_err(|_| "engine busy or unavailable".to_string())?;
    Ok(rx)
}
struct Active {
    job: Job,
    handle: u64,
    pos: u32,
    generated: u32,
    stalled: Option<Instant>,
    parent: Option<[u8; 32]>,
}

// One worker owns one backend. Closing the reply receiver cancels a request.
// A full reply queue stalls only its own slot. Poll at a bounded rate if all stall.
pub fn serve(mut backend: impl Backend, cfg: Config, mut inbox: mpsc::Receiver<Job>) -> Result<()> {
    // Opt-in because writing a record per round distorts inter-round latency.
    // Use monotonic time for durations. Wall time only ties a local client to a retire.
    let trace = std::env::var_os("RCPTC_TRACE_SCHEDULER").is_some_and(|v| v == "1");
    macro_rules! record {
        ($($field:tt)*) => {
            if trace {
                let wall_us = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_micros();
                eprintln!("scheduler {}", serde_json::json!({"wall_us":wall_us,$($field)*}));
            }
        }
    }
    let capacity = backend.capacity()?;
    let mut batch_id = 0u64;
    eprintln!("Direct ready {cfg:?} {capacity:?}");
    let mut active = VecDeque::<Active>::new();
    let mut pending = VecDeque::<Job>::new();
    let mut completed = 0u64;
    let mut cancelled = 0u64;
    let mut max_batch = 0;
    loop {
        if active.is_empty() && pending.is_empty() {
            match inbox.blocking_recv() {
                Some(job) => pending.push_back(job),
                None => break,
            }
        }
        while pending.len() < inbox.max_capacity() {
            match inbox.try_recv() {
                Ok(job) => pending.push_back(job),
                Err(_) => break,
            }
        }
        pending.retain(|j| !j.tx.is_closed());
        for _ in 0..active.len() {
            let mut a = active.pop_front().unwrap();
            if a.job.tx.is_closed()
                || a.stalled
                    .is_some_and(|s| s.elapsed() > Duration::from_secs(30))
            {
                backend.retire(a.handle)?;
                cancelled += 1;
                record!("event":"cancel","handle":a.handle,"position":a.pos);
            } else {
                if a.job.tx.capacity() == 0 {
                    a.stalled.get_or_insert_with(Instant::now);
                } else {
                    a.stalled = None
                }
                active.push_back(a);
            }
        }
        while active.len() < cfg.slots as usize && !pending.is_empty() {
            // After aging, reserve the next available space for the oldest waiter.
            let cap = backend.capacity()?;
            let candidates = if pending[0].queued.elapsed() > Duration::from_secs(2) {
                1
            } else {
                pending.len()
            };
            let sibling = |job: &Job| {
                job.prefix
                    .as_ref()
                    .and_then(|s| {
                        active
                            .iter()
                            .find(|a| a.parent == Some(s.digest))
                            .map(|a| (a.handle, s.pos() / cap.page_size))
                    })
                    .unwrap_or_default()
            };
            let Some(i) = pending.iter().take(candidates).position(|j| {
                (j.ids.len() as u32 + j.limit - 1).div_ceil(cap.page_size)
                    <= cap.pages + sibling(j).1
            }) else {
                break;
            };
            let mut job = pending.remove(i).unwrap();
            let (share, shared_pages) = sibling(&job);
            let mut pos = 0;
            let mut parent = None;
            let queued_us = trace.then(|| job.queued.elapsed().as_micros());
            let h = if let Some(s) = job.prefix.as_ref() {
                pos = s.pos();
                parent = Some(s.digest);
                let handle = backend.restore(&job.ids, job.limit, pos, &s.bytes, share)?;
                eprintln!("Restore consumed={pos} shared_pages={shared_pages}");
                handle
            } else {
                backend.admit(&job.ids, job.limit)?
            };
            let Some(handle) = h else {
                pending.push_front(job);
                break;
            };
            record!("event":"admit","handle":handle,"input":job.ids.len(),"queued_us":queued_us,
                    "restored":pos,"shared_pages":shared_pages,"free_pages":backend.capacity()?.pages);
            job.prefix = None;
            active.push_back(Active {
                job,
                handle,
                pos,
                parent,
                generated: 0,
                stalled: None,
            });
        }
        // Rotate once per round. Fuse only independent one-row decodes.
        let mut chosen = Vec::new();
        let mut decode = false;
        for _ in 0..active.len() {
            let a = active.pop_front().unwrap();
            let can_decode = a.pos >= a.job.ids.len() as u32;
            if a.stalled.is_none()
                && (chosen.is_empty() || (can_decode && decode))
                && chosen.len() < capacity.batch as usize
            {
                chosen.push(a);
                decode = can_decode;
            } else {
                active.push_back(a)
            }
        }
        if chosen.is_empty() {
            if !active.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            } else if !pending.is_empty() {
                return Err("inconsistent capacity".into());
            }
            continue;
        }
        let work: Vec<_> = chosen
            .iter()
            .map(|a| Work {
                handle: a.handle,
                position: a.pos,
                rows: if decode {
                    1
                } else {
                    cfg.chunk.min(a.job.ids.len() as u32 - a.pos)
                },
            })
            .collect();
        let started = trace.then(Instant::now);
        let results = backend.step(&work)?;
        let step_us = started.map(|t| t.elapsed().as_micros());
        max_batch = max_batch.max(work.len());
        if results.len() != chosen.len() {
            return Err("incomplete batch".into());
        }
        for ((a, w), o) in chosen.iter().zip(&work).zip(&results) {
            if o.handle != w.handle
                || o.count as usize > o.ids.len()
                || o.count > cfg.mtp + 1
                || o.position != w.position + if decode { o.count } else { w.rows }
                || (decode && o.count == 0)
                || a.generated + o.count > a.job.limit
            {
                return Err("stale or inconsistent completion".into());
            }
        }
        batch_id += 1;
        record!("event":"step","batch":batch_id,"decode":decode,"step_us":step_us,
            "rows":work.iter().map(|w|w.rows).sum::<u32>(),
            "items":results.iter().map(|o|serde_json::json!({"handle":o.handle,"position":o.position,
                "count":o.count,"proposed":o.proposed,"accepted":o.accepted,"eos":o.eos})).collect::<Vec<_>>());
        for (mut a, o) in chosen.into_iter().zip(results) {
            a.pos = o.position;
            a.generated += o.count;
            if a.job.tx.is_closed() || (o.count > 0 && a.job.tx.try_send(o).is_err()) {
                cancelled += 1;
                backend.retire(a.handle)?;
                record!("event":"cancel","handle":a.handle,"position":a.pos);
            } else if o.done != 0 {
                if let Some(save) = a.job.checkpoint.take() {
                    if !save.is_closed() {
                        let buffer = backend.export(a.handle, o.position)?;
                        let _ = save.send(buffer);
                    }
                }
                completed += 1;
                backend.retire(a.handle)?;
                record!("event":"finish","handle":a.handle,"position":a.pos);
            } else {
                active.push_back(a)
            }
        }
    }
    backend.drain()?;
    let end = backend.capacity()?;
    eprintln!(
        "Direct drained completed={completed} cancelled={cancelled} max_batch={max_batch} {end:?}"
    );
    if (end.pages, end.slots) != (capacity.pages, capacity.slots) {
        return Err("resource leak".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::Capacity;
    use std::collections::HashMap;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    #[derive(Default)]
    struct Fake {
        next: u64,
        live: HashMap<u64, (u32, u32)>,
        freed: Arc<AtomicUsize>,
        stale: bool,
    }
    impl Backend for Fake {
        fn capacity(&mut self) -> Result<Capacity> {
            let slots = 2 - self.live.len() as u32;
            Ok(Capacity {
                slots,
                pages: slots * 4,
                page_size: 256,
                batch: 2,
                ..Default::default()
            })
        }
        fn admit(&mut self, ids: &[u32], limit: u32) -> Result<Option<u64>> {
            self.next += 1;
            self.live.insert(self.next, (ids.len() as u32, limit));
            Ok(Some(self.next))
        }
        fn step(&mut self, work: &[Work]) -> Result<Vec<Output>> {
            Ok(work
                .iter()
                .map(|w| {
                    let (n, limit) = self.live[&w.handle];
                    let position = w.position + w.rows;
                    Output {
                        handle: w.handle + u64::from(self.stale),
                        position,
                        ids: [13; 8],
                        count: u32::from(position >= n),
                        done: u32::from(position == n + limit - 1),
                        ..Default::default()
                    }
                })
                .collect())
        }
        fn retire(&mut self, handle: u64) -> Result<()> {
            self.live.remove(&handle).unwrap();
            self.freed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn drain(&mut self) -> Result<()> {
            assert!(self.live.is_empty());
            Ok(())
        }
    }
    fn config() -> Config {
        Config {
            abi: 1,
            size: 40,
            slots: 2,
            chunk: 32,
            context: 512,
            mtp: 0,
            tp: 1,
            graph: 0,
            bf16_index: 1,
            packed: 0,
        }
    }
    #[test]
    fn slow_reader_cancel_reuse_and_shutdown() {
        let cfg = config();
        let (client, inbox) = mpsc::channel(2);
        let mut slow = submit(&client, cfg, vec![2], 100).unwrap();
        let mut short = submit(&client, cfg, vec![2; 70], 3).unwrap();
        assert!(submit(&client, cfg, vec![2], 1).is_err());
        let fake = Fake::default();
        let count = fake.freed.clone();
        let worker = std::thread::spawn(move || serve(fake, cfg, inbox));
        assert_eq!(slow.blocking_recv().unwrap().position, 1);
        while let Some(o) = short.blocking_recv() {
            if o.done != 0 {
                assert_eq!(o.position, 72)
            }
        }
        let mut next = submit(&client, cfg, vec![1], 1).unwrap();
        drop(slow);
        drop(client);
        assert_eq!(next.blocking_recv().unwrap().done, 1);
        worker.join().unwrap().unwrap();
        assert_eq!(count.load(Ordering::SeqCst), 3);
    }
    #[test]
    fn stale_completion_cannot_publish() {
        let cfg = config();
        let (client, inbox) = mpsc::channel(2);
        let mut rx = submit(&client, cfg, vec![2], 1).unwrap();
        assert!(serve(
            Fake {
                stale: true,
                ..Default::default()
            },
            cfg,
            inbox
        )
        .is_err());
        assert!(rx.blocking_recv().is_none());
    }
    #[test]
    fn reject_invalid_before_admission() {
        let (client, _) = mpsc::channel(1);
        for ids in [vec![], vec![248320], vec![0; 512]] {
            assert!(submit(&client, config(), ids, 2).is_err())
        }
    }
}
