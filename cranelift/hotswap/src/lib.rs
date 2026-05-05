//! `cranelift-hotswap`: a JIT library backed by Cranelift, designed from the
//! ground up for runtime function redefinition.
//!
//! API-similar to `cranelift-jit` but adds first-class hotswap: a function
//! can be re-defined at runtime and all callers atomically observe the new
//! version on their next call. See [`JITModule::redefine_function`].
//!
//! Differs from `cranelift-jit` in three ways that map to lessons learned
//! from the previous (now-removed) hotswap implementation in `cranelift-jit`
//! itself (see wasmtime PRs #2786, #10345, #10390 and issue #5005):
//!
//!   1. **Absolute 64-bit pointers via a side table**, not 32-bit PC-relative
//!      GOT/PLT. No 2 GB range restriction.
//!   2. **Cross-platform from day one** (x86_64 + aarch64 minimum), not
//!      x86_64-only.
//!   3. **Explicit retirement API**, not implicit leak-on-redefine.
//!      v0 leaks by design; v1 will reclaim via epoch-based quiescence.
//!
//! ## Status
//!
//! v0 (this revision) implements the non-hotswap baseline (mirrors
//! `cranelift-jit` semantics). [`JITModule::redefine_function`] returns a
//! `not yet implemented` error. Tasks #13/#14 in the project plan add the
//! side-table dispatch and atomic redefinition.
//!
//! See `cranelift/hotswap/DESIGN.md` for the full design rationale (TBD).

#![deny(missing_docs)]

mod builder;
mod compiled_blob;
pub mod memory;
mod module;
mod side_table;
mod trampoline;

pub use crate::builder::JITBuilder;
pub use crate::memory::{BranchProtection, JITMemoryKind, JITMemoryProvider, SystemMemoryProvider};
pub use crate::module::JITModule;

/// Version number of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
