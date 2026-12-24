// SPDX-License-Identifier: Apache-2.0
//! Thread-confined C ABI. All native borrows end before the calling method returns.
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;

pub type Result<T> = std::result::Result<T, String>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub abi: u32,
    pub size: u32,
    pub context: u32,
    pub chunk: u32,
    pub slots: u32,
    pub tp: u32,
    pub mtp: u32,
    pub graph: u32,
    pub bf16_index: u32,
    pub packed: u32,
}
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Capacity {
    pub weights: u64,
    pub peer_weights: u64,
    pub temporary: u64,
    pub peer_calls: u64,
    pub peer_bytes: u64,
    pub pages: u32,
    pub slots: u32,
    pub page_size: u32,
    pub batch: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Work {
    pub handle: u64,
    pub position: u32,
    pub rows: u32,
}
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Output<const N: usize = 8>
where
    [u32; N]: Default,
{
    pub handle: u64,
    pub first_us: u64,
    pub last_us: u64,
    pub capture_us: u64,
    pub replays: u64,
    pub position: u32,
    pub count: u32,
    pub ids: [u32; N],
    pub done: u32,
    pub eos: u32,
    pub rounds: u32,
    pub proposed: u32,
    pub accepted: u32,
}
pub trait Backend {
    fn export(&mut self, _h: u64, _pos: u32) -> Result<Vec<u8>> {
        Err("snapshots unavailable".into())
    }
    fn restore(
        &mut self,
        _ids: &[u32],
        _limit: u32,
        _position: u32,
        _bytes: &[u8],
        _sibling: u64,
    ) -> Result<Option<u64>> {
        Err("snapshots unavailable".into())
    }
    fn capacity(&mut self) -> Result<Capacity>;
    fn admit(&mut self, ids: &[u32], limit: u32) -> Result<Option<u64>>;
    fn step(&mut self, work: &[Work]) -> Result<Vec<Output>>;
    fn retire(&mut self, handle: u64) -> Result<()>;
    fn drain(&mut self) -> Result<()>;
}

type Engine = *mut c_void;
type StepFn<const N: usize> =
    unsafe extern "C" fn(Engine, *const Work, u32, *mut Output<N>, u32) -> i32;
enum Step {
    V1(StepFn<4>),
    Dflash(StepFn<8>),
}
impl From<Output<4>> for Output<8> {
    fn from(o: Output<4>) -> Self {
        let mut ids = [0; 8];
        ids[..4].copy_from_slice(&o.ids);
        Self {
            handle: o.handle,
            first_us: o.first_us,
            last_us: o.last_us,
            capture_us: o.capture_us,
            replays: o.replays,
            position: o.position,
            count: o.count,
            ids,
            done: o.done,
            eos: o.eos,
            rounds: o.rounds,
            proposed: o.proposed,
            accepted: o.accepted,
        }
    }
}
pub struct Native {
    ptr: Engine,
    error: unsafe extern "C" fn() -> *const c_char,
    capacity: unsafe extern "C" fn(Engine, *mut Capacity) -> i32,
    admit: unsafe extern "C" fn(Engine, *const u32, u32, u32, *mut u64) -> i32,
    step: Step,
    retire: unsafe extern "C" fn(Engine, u64) -> i32,
    drain: unsafe extern "C" fn(Engine) -> i32,
    bytes: unsafe extern "C" fn(u32) -> u64,
    export: unsafe extern "C" fn(Engine, u64, *mut u8, u64) -> i32,
    restore: unsafe extern "C" fn(
        Engine,
        *const u32,
        u32,
        u32,
        u32,
        *const u8,
        u64,
        u64,
        *mut u64,
    ) -> i32,
    close: unsafe extern "C" fn(Engine),
    _lib: Library,
}
impl Native {
    pub fn new(path: &str, model: &str, cfg: &Config, draft: Option<&str>) -> Result<Self> {
        let model = CString::new(model).map_err(|e| e.to_string())?;
        // SAFETY: operator-supplied trusted library. ABI checked by open before use.
        // The raw handle is !Send, every symbol is kept alive by _lib until drop.
        unsafe {
            let lib = Library::new(path).map_err(|e| e.to_string())?;
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!("rc_direct_", $name).as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            let open: unsafe extern "C" fn(*const c_char, *const Config, *mut Engine) -> i32 =
                sym!("open");
            let flash_open: Option<
                unsafe extern "C" fn(
                    *const c_char,
                    *const Config,
                    *const c_char,
                    *mut Engine,
                ) -> i32,
            > = if draft.is_some() {
                Some(sym!("open_dflash2"))
            } else {
                None
            };
            let mut native = Self {
                ptr: null_mut(),
                error: sym!("error"),
                capacity: sym!("capacity"),
                admit: sym!("admit"),
                step: if draft.is_some() {
                    Step::Dflash(sym!("step8"))
                } else {
                    Step::V1(sym!("step"))
                },
                retire: sym!("retire"),
                drain: sym!("drain"),
                bytes: sym!("state_bytes"),
                export: sym!("export"),
                restore: sym!("restore"),
                close: sym!("close"),
                _lib: lib,
            };
            let rc = if let (Some(path), Some(start)) = (draft, flash_open) {
                let pack = CString::new(path).map_err(|e| e.to_string())?;
                let config = Config { mtp: 0, ..*cfg };
                start(model.as_ptr(), &config, pack.as_ptr(), &mut native.ptr)
            } else {
                open(model.as_ptr(), cfg, &mut native.ptr)
            };
            native.check(rc)?;
            Ok(native)
        }
    }
    fn check(&self, rc: i32) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(unsafe { CStr::from_ptr((self.error)()) }
                .to_string_lossy()
                .into_owned())
        }
    }
}
impl Backend for Native {
    fn export(&mut self, h: u64, pos: u32) -> Result<Vec<u8>> {
        let len = unsafe { (self.bytes)(pos) };
        if len == 0 || len > 2 << 30 {
            return Err("invalid export length".into());
        }
        let mut bytes = vec![0; len as usize];
        self.check(unsafe { (self.export)(self.ptr, h, bytes.as_mut_ptr(), len) })?;
        Ok(bytes)
    }
    fn restore(
        &mut self,
        ids: &[u32],
        limit: u32,
        pos: u32,
        bytes: &[u8],
        sibling: u64,
    ) -> Result<Option<u64>> {
        let mut h = 0;
        let n = ids.len().try_into().map_err(|_| "too many IDs")?;
        let rc = unsafe {
            (self.restore)(
                self.ptr,
                ids.as_ptr(),
                n,
                limit,
                pos,
                bytes.as_ptr(),
                bytes.len() as u64,
                sibling,
                &mut h,
            )
        };
        if rc == 2 {
            return Ok(None);
        }
        self.check(rc)?;
        Ok(Some(h))
    }
    fn capacity(&mut self) -> Result<Capacity> {
        let mut c = Capacity::default();
        self.check(unsafe { (self.capacity)(self.ptr, &mut c) })?;
        Ok(c)
    }
    fn admit(&mut self, ids: &[u32], limit: u32) -> Result<Option<u64>> {
        let mut h = 0;
        let n = ids.len().try_into().map_err(|_| "too many IDs")?;
        let rc = unsafe { (self.admit)(self.ptr, ids.as_ptr(), n, limit, &mut h) };
        if rc == 2 {
            return Ok(None);
        }
        self.check(rc)?;
        Ok(Some(h))
    }
    fn step(&mut self, work: &[Work]) -> Result<Vec<Output>> {
        let n = work.len().try_into().map_err(|_| "too many requests")?;
        match self.step {
            Step::V1(call) => {
                if work.len() > 4 {
                    return Err("batch exceeds four rows".into());
                }
                let mut result = [Output::<4>::default(); 4];
                self.check(unsafe { call(self.ptr, work.as_ptr(), n, result.as_mut_ptr(), n) })?;
                Ok(result
                    .into_iter()
                    .take(work.len())
                    .map(Output::from)
                    .collect())
            }
            Step::Dflash(call) => {
                let mut result = vec![Output::<8>::default(); work.len()];
                self.check(unsafe { call(self.ptr, work.as_ptr(), n, result.as_mut_ptr(), n) })?;
                Ok(result)
            }
        }
    }
    fn retire(&mut self, h: u64) -> Result<()> {
        self.check(unsafe { (self.retire)(self.ptr, h) })
    }
    fn drain(&mut self) -> Result<()> {
        self.check(unsafe { (self.drain)(self.ptr) })
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        unsafe { (self.close)(self.ptr) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn result_layout_and_widening() {
        assert_eq!(std::mem::size_of::<Output<4>>(), 88);
        assert_eq!(std::mem::size_of::<Output<8>>(), 104);
        let old = Output::<4> {
            ids: [1, 2, 3, 4],
            count: 4,
            done: 1,
            accepted: 3,
            ..Default::default()
        };
        let event = Output::<8>::from(old);
        assert_eq!(event.ids, [1, 2, 3, 4, 0, 0, 0, 0]);
        assert_eq!((event.count, event.done, event.accepted), (4, 1, 3));
    }
}
