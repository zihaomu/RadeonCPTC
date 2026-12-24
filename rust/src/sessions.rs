// SPDX-License-Identifier: Apache-2.0
//! Immutable checkpoints. Native page addresses and live slot handles never reach disk.
use crate::{
    native::{Config, Result},
    scheduler::{schedule, Client},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::sync::{oneshot, Semaphore};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    key: String,
    // The last ID is pending. Everything before it has been consumed.
    ids: Vec<u32>,
    eos: bool,
    // Only a prompt ending at a full prefill block can become a prefix
    // of another prompt without changing the forward reduction shapes.
    #[serde(default)]
    prefill_boundary: bool,
}
pub struct Snapshot {
    header: Header,
    pub bytes: Vec<u8>,
    pub digest: [u8; 32],
}
impl Snapshot {
    pub fn pos(&self) -> u32 {
        self.header.ids.len() as u32 - 1
    }
    fn size(&self) -> usize {
        self.bytes.len() + self.header.ids.len() * 4
    }
}
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 96
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}
fn hash_file(path: &str) -> Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    hash.update_reader(File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(hash.finalize())
}
fn digest(meta: &[u8], bytes: &[u8]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(meta).update(bytes);
    *hash.finalize().as_bytes()
}
struct Store {
    root: PathBuf,
    key: String,
    context: u32,
    ram: u64,
    disk: u64,
    cache: VecDeque<(String, Arc<Snapshot>)>,
}
#[derive(Clone)]
pub struct Sessions {
    inner: Arc<Mutex<Store>>,
    // Bound transient buffers independently of the retained RAM cache.
    transfers: Arc<Semaphore>,
}
impl Store {
    fn path(&self, name: &str) -> io::Result<PathBuf> {
        if !valid_name(name) {
            return Err(io::Error::other("invalid snapshot name"));
        }
        Ok(self.root.join(format!("{name}.state")))
    }
    fn retain(&mut self, name: String, s: Arc<Snapshot>) {
        if s.size() as u64 > self.ram {
            return;
        }
        let mut total: usize = self.cache.iter().map(|(_, x)| x.size()).sum();
        while (total + s.size()) as u64 > self.ram {
            total -= self.cache.pop_front().unwrap().1.size();
        }
        self.cache.push_back((name, s));
    }
    fn publish(&mut self, name: String, header: Header, bytes: Vec<u8>) -> io::Result<u64> {
        let path = self.path(&name)?;
        // Serialize quota checks across processes using this namespace.
        let lock = File::open(&self.root)?;
        lock.lock()?;
        if path.try_exists()? {
            return Err(io::Error::other("snapshot name already in use"));
        }
        let meta = serde_json::to_vec(&header)?;
        let checksum = digest(&meta, &bytes);
        let len = (36 + meta.len() + bytes.len()) as u64;
        let mut used = 0u64;
        for entry in fs::read_dir(&self.root)? {
            used = used.saturating_add(entry?.metadata()?.len());
        }
        if used.saturating_add(len) > self.disk {
            return Err(io::Error::other("snapshot disk budget exceeded"));
        }
        let temp = self
            .root
            .join(format!(".{name}.{}.part", std::process::id()));
        let mut f = OpenOptions::new()
            .write(true)
            .mode(0o600)
            .create_new(true)
            .open(&temp)?;
        let result = (|| -> io::Result<()> {
            f.write_all(&(meta.len() as u32).to_le_bytes())?;
            f.write_all(&meta)?;
            f.write_all(&checksum)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            // Atomic create-if-absent. A late save never replaces another generation.
            fs::hard_link(&temp, &path)?;
            File::open(&self.root)?.sync_all()
        })();
        let _ = fs::remove_file(&temp);
        result?;
        self.retain(
            name,
            Arc::new(Snapshot {
                header,
                bytes,
                digest: checksum,
            }),
        );
        Ok(len)
    }
    fn read_header(&self, path: &Path) -> io::Result<(File, Vec<u8>, Header)> {
        let mut f = File::open(path)?;
        let mut prefix = [0; 4];
        f.read_exact(&mut prefix)?;
        let size = u32::from_le_bytes(prefix);
        if size > 3 * 1024 * 1024 {
            return Err(io::Error::other("invalid header size"));
        }
        let mut meta = vec![0; size as usize];
        f.read_exact(&mut meta)?;
        let header: Header = serde_json::from_slice(&meta)?;
        if header.key != self.key
            || header.ids.len() < 2
            || header.ids.len() > self.context as usize + 1
            || header.ids.iter().any(|&id| id >= 248320)
        {
            return Err(io::Error::other("incompatible checkpoint"));
        }
        Ok((f, meta, header))
    }
    fn longest(&self, ids: &[u32]) -> io::Result<Option<String>> {
        let mut best = None;
        let mut n = 0;
        for entry in fs::read_dir(&self.root)? {
            let p = entry?.path();
            if p.extension().and_then(|v| v.to_str()) != Some("state") {
                continue;
            }
            let (_, _, h) = self.read_header(&p)?;
            let pos = h.ids.len() - 1;
            if h.prefill_boundary && pos > n && pos < ids.len() && ids.starts_with(&h.ids[..pos]) {
                n = pos;
                best = p.file_stem().and_then(|s| s.to_str()).map(str::to_string);
            }
        }
        Ok(best)
    }
    fn load(&mut self, name: &str) -> io::Result<(Arc<Snapshot>, u64)> {
        if let Some(i) = self.cache.iter().position(|(k, _)| k == name) {
            let entry = self.cache.remove(i).unwrap();
            let s = entry.1.clone();
            self.cache.push_back(entry);
            return Ok((s, 0));
        }
        let (mut f, meta, header) = self.read_header(&self.path(name)?)?;
        let size = f.metadata()?.len();
        let pos = header.ids.len() - 1;
        let expected = state_bytes(pos);
        if size != (meta.len() + 36 + expected) as u64 {
            return Err(io::Error::other("invalid state length"));
        }
        let mut checksum = [0; 32];
        f.read_exact(&mut checksum)?;
        let mut bytes = vec![0; expected];
        f.read_exact(&mut bytes)?;
        if checksum != digest(&meta, &bytes) {
            return Err(io::Error::other("snapshot checksum mismatch"));
        }
        let s = Arc::new(Snapshot {
            header,
            bytes,
            digest: checksum,
        });
        self.retain(name.to_owned(), s.clone());
        Ok((s, size))
    }
}
// Layout v1 matches rc_direct_state_bytes. Reject unreasonable sizes before allocation.
fn state_bytes(pos: usize) -> usize {
    (30 * 32 * 128 * 128 + 30 * 3 * 8192 + 9 * 8192) * 4
        + 10 * (pos.min(8) * 128 * 2 + pos * 520 + pos / 4 * 256)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    #[serde(default)]
    ids: Vec<u32>,
    #[serde(default)]
    reuse: bool,
    from: Option<String>,
    save: Option<String>,
    max_new: u32,
    // Suffixes replace the unconsumed prediction at a sealed prefix.
    branches: Option<Vec<Vec<u32>>>,
    // One writable child may be checkpointed under a new name.
    fork: Option<Vec<u32>>,
}
impl Sessions {
    pub fn new(
        root: &Path,
        model: &str,
        tokenizer: Option<&str>,
        domain: &str,
        cfg: Config,
        ram: u64,
        disk: u64,
    ) -> Result<Self> {
        if cfg.mtp != 0 || !valid_name(domain) {
            return Err("snapshots require MTP0 and a valid domain".into());
        }
        let key = blake3::hash(
            format!(
                "rcptc-state-v1/qwen4/i4r/{domain}/{cfg:?}/{}/{:?}",
                hash_file(model)?,
                tokenizer.map(hash_file).transpose()?
            )
            .as_bytes(),
        )
        .to_hex()
        .to_string();
        let root = root.join(&key);
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        Ok(Self {
            inner: Arc::new(Mutex::new(Store {
                root,
                key,
                context: cfg.context,
                ram,
                disk,
                cache: VecDeque::new(),
            })),
            transfers: Arc::new(Semaphore::new(2)),
        })
    }
    async fn io<T: Send + 'static>(
        &self,
        action: impl FnOnce(&mut Store) -> io::Result<T> + Send + 'static,
    ) -> Result<T> {
        let store = self.inner.clone();
        tokio::task::spawn_blocking(move || {
            let mut store = store
                .lock()
                .map_err(|_| "storage worker failed".to_string())?;
            action(&mut store).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())?
    }
    pub async fn execute(&self, client: Client, cfg: Config, cmd: Command) -> Result<Value> {
        let _permit = self
            .transfers
            .clone()
            .try_acquire_owned()
            .map_err(|_| "state transfer queue full")?;
        let start = Instant::now();
        if cmd.save.as_deref().is_some_and(|n| !valid_name(n)) || cmd.max_new == 0 {
            return Err("invalid save name or output limit".into());
        }
        if cmd.fork.is_some() && cmd.branches.is_some() {
            return Err("choose fork or branches".into());
        }
        if cmd.reuse && (cmd.from.is_some() || cmd.branches.is_some() || cmd.fork.is_some()) {
            return Err("reuse expects full input IDs".into());
        }
        let from = if cmd.reuse {
            let ids = cmd.ids.clone();
            self.io(move |s| s.longest(&ids)).await?
        } else {
            cmd.from
        };
        let (mut prefix, mut read) = if let Some(name) = from {
            let (s, n) = self.io(move |store| store.load(&name)).await?;
            (Some(s), n)
        } else {
            (None, 0)
        };
        let pos = prefix.as_ref().map_or(0, |s| s.pos());
        let is_group = cmd.branches.is_some();
        let extending = is_group || cmd.fork.is_some();
        let resuming = !extending && !cmd.reuse && prefix.is_some();
        let inputs = if let Some(suffixes) = cmd.branches.or_else(|| cmd.fork.map(|v| vec![v])) {
            let parent = prefix.as_ref().ok_or("branches need a parent")?;
            if suffixes.is_empty()
                || suffixes.len() > cfg.slots as usize
                || !cmd.ids.is_empty()
                || (is_group && cmd.save.is_some())
            {
                return Err("invalid branch count or conflicting options".into());
            }
            let mut inputs = vec![];
            for tail in suffixes {
                if tail.is_empty() {
                    return Err("empty branch".into());
                }
                let mut ids = parent.header.ids[..pos as usize].to_vec();
                ids.extend(tail);
                inputs.push(ids)
            }
            inputs
        } else if let Some(s) = prefix.as_ref().filter(|_| !cmd.reuse) {
            if s.header.eos || !cmd.ids.is_empty() {
                return Err("resume requires a nonterminal cursor and no new IDs".into());
            }
            vec![s.header.ids.clone()]
        } else {
            vec![cmd.ids]
        };
        // Resuming has identical decode history even on a partial page. A
        // fork changes the suffix, so a partial final block must be replayed
        // with the same shape as in a fresh run. Never claim those IDs as hits.
        if extending && prefix.as_ref().is_some_and(|s| !s.header.prefill_boundary) {
            let history = inputs[0][..pos as usize].to_vec();
            let candidate = self.io(move |store| store.longest(&history)).await?;
            prefix = if let Some(name) = candidate {
                let (s, n) = self.io(move |store| store.load(&name)).await?;
                read += n;
                Some(s)
            } else {
                None
            };
        }
        let loaded = start.elapsed().as_micros();
        let restored = prefix.as_ref().map_or(0, |s| s.pos());
        let mut receivers = vec![];
        for ids in inputs {
            let (tx, rx) = oneshot::channel();
            let output = schedule(
                &client,
                cfg,
                ids.clone(),
                cmd.max_new,
                prefix.clone(),
                cmd.save.as_ref().map(|_| tx),
            )?;
            receivers.push((ids, output, rx));
        }
        drop(prefix);
        // Drain all branches concurrently so a long first branch cannot
        // backpressure its siblings. Dropping this task cancels the group.
        let mut answers = vec![Value::Null; receivers.len()];
        let mut pending = tokio::task::JoinSet::new();
        let mut written = 0;
        for (index, (history, mut out, rx)) in receivers.into_iter().enumerate() {
            pending.spawn(async move {
                let mut tokens = vec![];
                let last = loop {
                    let o = out.recv().await.ok_or("engine stopped")?;
                    tokens.extend_from_slice(&o.ids[..o.count as usize]);
                    if o.done != 0 {
                        break o;
                    }
                };
                Ok::<_, String>((index, history, rx, tokens, last))
            });
        }
        while let Some(item) = pending.join_next().await {
            let (index, mut history, rx, tokens, last) = item.map_err(|e| e.to_string())??;
            if let Some(name) = cmd.save.clone() {
                history.extend_from_slice(&tokens);
                if history.len() != last.position as usize + 1 {
                    return Err("cursor mismatch".into());
                }
                let bytes = rx.await.map_err(|_| "state export failed")?;
                let prefill_boundary =
                    !resuming && tokens.len() == 1 && last.position.is_multiple_of(cfg.chunk);
                written = self
                    .io(move |s| {
                        s.publish(
                            name,
                            Header {
                                key: s.key.clone(),
                                ids: history,
                                eos: last.eos != 0,
                                prefill_boundary,
                            },
                            bytes,
                        )
                    })
                    .await?;
            }
            answers[index] = json!({"ids":tokens,"consumed":last.position,"stop":if last.eos==1{"eos"}else{"length"}});
        }
        Ok(
            json!({"outputs":answers,"restored_tokens":restored,"replayed_prefix_tokens":pos-restored,"read_bytes":read,"written_bytes":written,
            "lookup_us":loaded,"elapsed_us":start.elapsed().as_micros()}),
        )
    }
    pub async fn lines(&self, client: Client, cfg: Config) -> Result<()> {
        for line in io::stdin().lock().lines() {
            let cmd = serde_json::from_str(&line.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            println!("{}", self.execute(client.clone(), cfg, cmd).await?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    #[test]
    fn immutable_disk_and_isolation() {
        let root = std::env::temp_dir().join(format!("rcptc-session-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let mut disk = Store {
            root: root.clone(),
            context: 32,
            key: "model".into(),
            ram: 0,
            disk: 100 << 20,
            cache: VecDeque::new(),
        };
        let header = || Header {
            key: "model".into(),
            ids: vec![42, 43],
            eos: false,
            prefill_boundary: true,
        };
        assert!(disk.path("../child").is_err());
        let len = disk
            .publish("a".into(), header(), vec![0; state_bytes(1)])
            .unwrap();
        assert!(disk.cache.is_empty());
        assert!(disk.publish("a".into(), header(), vec![]).is_err());
        assert_eq!(disk.longest(&[42, 7]).unwrap().as_deref(), Some("a"));
        assert_eq!(disk.longest(&[7, 42]).unwrap(), None);
        let (a, read) = disk.load("a").unwrap();
        assert_eq!(read, len);
        disk.ram = a.size() as u64;
        disk.retain("a".into(), a.clone());
        assert_eq!(disk.load("a").unwrap().1, 0);
        disk.retain("b".into(), a);
        assert_eq!(disk.cache.len(), 1);
        assert_eq!(disk.cache[0].0, "b");
        disk.disk = len;
        assert!(disk.publish("other".into(), header(), vec![1]).is_err());
        disk.key = "different".into();
        assert!(disk.load("a").is_err());
        disk.key = "model".into();
        let path = disk.path("a").unwrap();
        let mut f = OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::End(-1)).unwrap();
        f.write_all(&[5]).unwrap();
        assert!(disk.load("a").is_err());
        f.set_len(len - 1).unwrap();
        assert!(disk.load("a").is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
