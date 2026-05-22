//! The hotswap side table.
//!
//! Per-`FuncId` slot of type `AtomicU64` holding the absolute address of the
//! current function body. JIT'd code dispatches through this table to reach
//! the live function: an indirection that can be atomically updated when a
//! function is redefined.
//!
//! ## Design constraints
//!
//! Three properties matter here, and they constrain the layout choice:
//!
//! 1. **Slot addresses must be stable.** JIT'd code embeds a slot address as a
//!    constant (in a per-fn trampoline). If the slot ever moves, every
//!    trampoline that references it points at garbage.
//! 2. **Lookups from JIT'd code must not lock.** The side-table is read on
//!    every cross-fn call; any blocking would tank performance and would not
//!    even be sound from inside a signal-context-ish JIT'd context.
//! 3. **Growth must not stall existing readers.** We don't know the FuncId
//!    upper bound at module-construction time.
//!
//! The chunked design satisfies all three:
//!
//!   * A fixed-size array of [`AtomicPtr`] chunk-pointers (no growth, ever —
//!     bounded at [`MAX_CHUNKS`] = 1024 chunks × [`CHUNK_SIZE`] = 64 slots
//!     each = 65 536 functions per module). The chunk-pointer array itself
//!     is allocated once and never moves.
//!   * Each chunk is `Box::leak`'d on first use and pinned for the table's
//!     lifetime. Slots inside it are stable forever.
//!   * Chunk allocation is lockless: a `compare_exchange` race on the chunk
//!     pointer; the loser frees its losing allocation.
//!
//! Lookup math: `chunk_idx = funcid >> CHUNK_BITS; slot_idx = funcid & (CHUNK_SIZE - 1)`.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// log2 of the slots-per-chunk.
const CHUNK_BITS: u32 = 6;
/// Slots per chunk. Power of two so `funcid % CHUNK_SIZE` is a mask.
pub const CHUNK_SIZE: usize = 1 << CHUNK_BITS;
/// Maximum number of chunks. With [`CHUNK_SIZE`] = 64, this caps the table
/// at 65 536 functions per module — enough for current users; can be raised
/// later by adopting a tree structure or a growable chunk-pointer array.
pub const MAX_CHUNKS: usize = 1024;

type Chunk = [AtomicU64; CHUNK_SIZE];

/// Lockless, growable, per-FuncId table of `AtomicU64` slots.
///
/// Stable slot addresses for the lifetime of the table.
pub struct SideTable {
    chunks: Box<[AtomicPtr<Chunk>; MAX_CHUNKS]>,
}

impl SideTable {
    /// Allocate a new empty side table. No chunks are allocated until the
    /// first slot in each chunk is touched.
    pub fn new() -> Self {
        let chunks: Box<[AtomicPtr<Chunk>; MAX_CHUNKS]> =
            Box::new(std::array::from_fn(
                |_| AtomicPtr::new(std::ptr::null_mut()),
            ));
        Self { chunks }
    }

    /// Return a pointer to the slot for `funcid`, allocating the chunk lazily
    /// if needed. Pointer is stable for the lifetime of `self`.
    pub fn slot_ptr(&self, funcid: u32) -> *const AtomicU64 {
        let funcid = funcid as usize;
        let chunk_idx = funcid >> CHUNK_BITS;
        let slot_idx = funcid & (CHUNK_SIZE - 1);
        assert!(
            chunk_idx < MAX_CHUNKS,
            "FuncId {funcid} exceeds side-table capacity ({} fns)",
            MAX_CHUNKS * CHUNK_SIZE
        );

        let cell = &self.chunks[chunk_idx];
        let mut chunk_ptr = cell.load(Ordering::Acquire);
        if chunk_ptr.is_null() {
            // Allocate a fresh chunk and CAS-install it. If we lose the race,
            // free our losing allocation and use the winner.
            let fresh: Box<Chunk> = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
            let fresh_raw = Box::into_raw(fresh);
            match cell.compare_exchange(
                std::ptr::null_mut(),
                fresh_raw,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => chunk_ptr = fresh_raw,
                Err(winner) => {
                    // Lost the race — free our losing box.
                    // SAFETY: fresh_raw came from Box::into_raw and was never
                    // installed anywhere visible to other threads.
                    let _: Box<Chunk> = unsafe { Box::from_raw(fresh_raw) };
                    chunk_ptr = winner;
                }
            }
        }

        // SAFETY: `chunk_ptr` is non-null (we just installed or read an installed
        // chunk). The chunk lives as long as `self`. `slot_idx` is in bounds
        // because we masked with `CHUNK_SIZE - 1`.
        let slot: &AtomicU64 = unsafe { &(*chunk_ptr)[slot_idx] };
        slot as *const AtomicU64
    }

    /// Atomically load the current fn-pointer-as-u64 for `funcid`.
    /// Returns 0 if no value has been stored yet.
    #[allow(
        dead_code,
        reason = "public API; used by tests, may be used by external consumers"
    )]
    pub fn load(&self, funcid: u32) -> u64 {
        // SAFETY: slot_ptr returns a valid pointer to a slot within this table.
        unsafe { (*self.slot_ptr(funcid)).load(Ordering::Acquire) }
    }

    /// Atomically store `fn_addr` (an absolute function-body address as u64)
    /// into the slot for `funcid`. All future loads observe the new value;
    /// no synchronisation with currently-executing call sites is performed —
    /// callers must arrange quiescence themselves (e.g. via the debugger
    /// having stopped all threads).
    pub fn store(&self, funcid: u32, fn_addr: u64) {
        // SAFETY: same as load.
        unsafe { (*self.slot_ptr(funcid)).store(fn_addr, Ordering::Release) };
    }
}

impl Default for SideTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SideTable {
    fn drop(&mut self) {
        // Reclaim the chunks we allocated. Safe because no other threads
        // reference this table once we're being dropped (Drop has &mut self).
        for cell in self.chunks.iter() {
            let p = cell.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !p.is_null() {
                // SAFETY: we allocated `p` via Box::into_raw; nothing else
                // owns it now.
                let _: Box<Chunk> = unsafe { Box::from_raw(p) };
            }
        }
    }
}

// SAFETY: SideTable is internally synchronised. Sharing across threads is
// always safe because all slot operations go through atomics.
unsafe impl Sync for SideTable {}
unsafe impl Send for SideTable {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn store_load_roundtrip() {
        let t = SideTable::new();
        assert_eq!(t.load(0), 0);
        assert_eq!(t.load(42), 0);
        t.store(0, 0xdeadbeef);
        t.store(42, 0xfeedface);
        assert_eq!(t.load(0), 0xdeadbeef);
        assert_eq!(t.load(42), 0xfeedface);
    }

    #[test]
    fn slot_addresses_stable() {
        let t = SideTable::new();
        let a1 = t.slot_ptr(7);
        t.store(7, 1);
        t.store(99, 2); // forces a different chunk to allocate
        let a2 = t.slot_ptr(7);
        assert_eq!(
            a1, a2,
            "slot pointer for funcid 7 changed after another chunk was allocated"
        );
    }

    #[test]
    fn cross_chunk_addressing() {
        let t = SideTable::new();
        for fid in 0..(CHUNK_SIZE as u32 * 4) {
            t.store(fid, (fid as u64) | 0xC0FFEE_00000000);
        }
        for fid in 0..(CHUNK_SIZE as u32 * 4) {
            assert_eq!(t.load(fid), (fid as u64) | 0xC0FFEE_00000000);
        }
    }

    #[test]
    fn race_on_same_chunk_only_one_winner() {
        // Many threads hammer slots inside chunk 0. Only one chunk-allocation
        // CAS should win; the rest must observe the winner.
        let t = Arc::new(SideTable::new());
        let mut handles = Vec::new();
        for tid in 0..16u32 {
            let t = t.clone();
            handles.push(thread::spawn(move || {
                // Each thread writes its tid+1 into slot tid; reads must see
                // a stable slot-pointer across the race.
                let slot = t.slot_ptr(tid);
                t.store(tid, tid as u64 + 1);
                let slot2 = t.slot_ptr(tid);
                assert_eq!(slot, slot2);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        for tid in 0..16u32 {
            assert_eq!(t.load(tid), tid as u64 + 1);
        }
    }

    #[test]
    fn race_on_different_chunks() {
        // Each thread targets a different chunk, forcing many parallel
        // CAS-allocations.
        let t = Arc::new(SideTable::new());
        let mut handles = Vec::new();
        for chunk in 0..32u32 {
            let t = t.clone();
            handles.push(thread::spawn(move || {
                let fid = chunk * (CHUNK_SIZE as u32);
                t.store(fid, fid as u64);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        for chunk in 0..32u32 {
            let fid = chunk * (CHUNK_SIZE as u32);
            assert_eq!(t.load(fid), fid as u64);
        }
    }

    #[test]
    #[should_panic]
    fn out_of_bounds_funcid_panics() {
        let t = SideTable::new();
        let oob = (MAX_CHUNKS as u32) * (CHUNK_SIZE as u32);
        let _ = t.slot_ptr(oob);
    }
}
