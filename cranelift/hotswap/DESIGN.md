# `cranelift-hotswap` — design

> Status: alpha. Functional on aarch64 macOS (native) and x86_64 (validated via Rosetta).
> 9 hotswap integration tests + 8 unit tests passing on both architectures.
> Linux paths are believed-good (same code) but not yet exercised on real Linux hardware.
>
> See `examples/redefine.rs` for a minimal redefine demo and
> `examples/live_demo.rs` for an interactive demo (worker thread runs a
> JIT'd `tick(x)` function while stdin commands trigger live redefinition —
> the pattern cg_clif's `--enc-jit` mode will adopt).

## Motivation

`cranelift-jit` once supported function redefinition (`prepare_for_function_redefine`, `JITBuilder::hotswap`, GOT/PLT trampolines). It was [removed in PR #10345 (March 2025)][rm] because:

1. The PLT used 32-bit PC-relative offsets — `i32::try_from(slot - call_site)` panicked outright when the JIT memory allocator placed regions more than 2 GB apart, which is common on 64-bit Linux under ASLR.
2. `prepare_for_function_redefine` allocated fresh executable pages on every redefine but never freed the old ones; safe deallocation would have required RCU/epoch quiescence tracking that was never implemented.
3. PLT emission only covered x86_64. aarch64 and riscv64 had no story.
4. cg_clif (the sole real consumer) had already stopped using it, leaving the broken machinery without an upkeep incentive.

bjorn3, who maintains both `cranelift-jit` and cg_clif and authored both the original hotswap and its removal, wrote: *"better hotswapping support will likely require a fundamentally different implementation."*

`cranelift-hotswap` is that implementation. It lives as a *separate crate* in the wasmtime tree to keep the design space open and avoid touching existing `cranelift-jit` users. We're not pitching it upstream — the goal is to *make it work and use it comprehensively* in the edit-and-continue project that motivates it. Folding back into `cranelift-jit` is not on the agenda.

[rm]: https://github.com/bytecodealliance/wasmtime/pull/10345

## Goals

1. **Atomic per-function redefinition.** `redefine_function(FuncId, &Function)` compiles a new body, applies relocations, and atomically redirects all callers — including currently-running ones not yet inside the function — to the new body on next call.
2. **Cross-platform from day one.** x86_64 and aarch64 minimum; same dispatch model on both; macOS Apple Silicon supported natively.
3. **No 2 GB range restrictions.** Slot pointers are absolute 64-bit. Trampolines use absolute addressing.
4. **Multi-thread safe under heavy load.** Concurrent callers must observe a *consistent* function across the redefine, even with millions of calls per second.
5. **Honest about what's deferred.** Memory of retired versions is leaked in v0 by explicit design. Retirement and DWARF re-registration are documented as future work, not glossed over.

## Non-goals (v0)

- Sub-instruction granularity rollback. We patch at the function-entry level; an in-flight frame finishes the old body, just like every other production EnC system.
- Type-layout / signature changes. Caller's stack frame and ABI assumptions are baked in at its compile time. v0 rejects nothing — it's the user's responsibility to keep the new body ABI-compatible.
- DWARF `.eh_frame` per-version registration. Required for backtraces through redefined frames; tracked separately as task #18.
- Retirement / memory reclamation. v0 leaks; v1 does epoch-based RCU.
- Inlined call sites. Inlined copies of a redefined function continue running the old code. Hotswap consumers should compile with `-Cinline-threshold=0` (or the cranelift equivalent) for callers they want to reach the new body.

## Architecture

```text
┌────────────────────────────────────────────────────────────────────┐
│  JITModule (with hotswap = true)                                   │
│  ─────────────────────────────                                      │
│                                                                     │
│  ┌──────────────────────┐         ┌──────────────────────────┐    │
│  │   side_table         │         │   memory (code arena)    │    │
│  │                      │         │                           │    │
│  │   FuncId → AtomicU64 │ ←────── │   trampoline_A          │    │
│  │   (chunked, lockless)│ ldr,ldr │   trampoline_B          │    │
│  │                      │ ──────→ │   body_A (vN)           │    │
│  │                      │         │   body_A (vN+1)  (leaked)│    │
│  │                      │         │   body_B                 │    │
│  └──────────────────────┘         └──────────────────────────┘    │
│           ↑                                                         │
│           │ Release store(funcid, new_body_addr)                   │
│           │                                                         │
│   redefine_function:                                                │
│     compile new body → allocate page → apply relocs                 │
│     → finalize (W^X flip, icache flush, pipeline flush)             │
│     → atomic-store body_addr into slot                              │
│                                                                     │
└────────────────────────────────────────────────────────────────────┘
```

The shape: every function gets a stable trampoline (its externally-visible entry, the value `get_finalized_function` returns). The trampoline is a tiny stub that loads the *current* body address from a slot in the side table and jumps to it. Define-time allocates the trampoline; redefine-time only writes the slot.

### The side table

`Box<[AtomicPtr<[AtomicU64; 64]>; 1024]>`. Sealed chunks of 64 slots, lockless growth via CAS on chunk pointers, slot addresses stable for the lifetime of the table. Capacity: 65 536 functions per module (raise via tree structure if ever needed).

Lookup math:

```text
chunk_idx = funcid >> 6
slot_idx  = funcid & 0x3F
slot_addr = (load chunks[chunk_idx])[slot_idx]
```

Why chunked rather than `Box<[AtomicU64]>` of fixed size? Because we don't know `MAX_FUNCID` at module construction; growing the array would invalidate slot pointers we already handed out as constants in trampolines. Chunked: each chunk allocates once and never moves; growth is appending a chunk, never rehoming existing slots.

Why not `Vec<AtomicU64>` with dynamic resize? Same reason — `Vec::push` reallocs.

Stored: the absolute u64 of the current body's first instruction. Read by trampolines via natural-aligned 8-byte load (hardware-atomic on both x86_64 and aarch64).

### Per-fn trampoline encoding

**aarch64** (24 bytes, 8-aligned):

```text
+0:   58000090   ldr  x16, [pc + #16]   ; load slot_addr literal at +16
+4:   f9400210   ldr  x16, [x16]        ; load body pointer from slot
+8:   d61f0200   br   x16               ; jump to body
+12:  00000000   <padding for 8-align>
+16:  <slot_addr 8 bytes>
```

`x16` is the AAPCS-defined intra-procedure-call scratch register (IP0). The trampoline does not establish a new frame: it's effectively a tail call, so the body sees the original caller's return address and frame pointer untouched.

**x86_64** (13 bytes):

```text
49 bb <imm64 slot_addr>              ; mov r11, slot_addr   (10 bytes)
41 ff 23                             ; jmp qword ptr [r11]  ( 3 bytes)
```

`r11` is caller-saved on SysV/Windows x64. Same tail-call shape: jump preserves return address.

Why per-fn trampolines rather than rewriting call sites at link time? Because cranelift's call lowering produces `bl rel26` (aarch64) / `call rel32` (x86_64) — direct PC-relative branches into a target whose address is fixed at finalize time. Replacing those with indirect-load-and-call would require rewriting machine code post-codegen, which is fragile. The trampoline, in contrast, is a small interposition the compiler already handles correctly: relocations resolve to the trampoline's address (which IS fixed), the trampoline does the indirection, the body's address can change freely.

### Define / redefine flow

**`define_function`** (hotswap mode):

1. cranelift-codegen compiles body → mach buffer + relocations.
2. Allocate body bytes in the code arena (RW, will be flipped to RX at finalize).
3. Get / lazily allocate the side-table slot for this `FuncId`.
4. Atomically store body's address into the slot.
5. Encode trampoline bytes (with slot_addr literal embedded), allocate trampoline in the code arena.
6. Record both: `compiled_functions[id] = trampoline blob` (this is what `get_finalized_function` returns and what `get_address` resolves cross-fn relocations to); `hotswap_bodies[id] = body blob` (whose relocs get applied at finalize).
7. Push `id` to `functions_to_finalize`.

**`finalize_definitions`**:

1. For each pending function: in hotswap mode, apply relocations on the *body* (not the trampoline; the trampoline has no relocs). Resolution targets: `compiled_functions[callee].ptr` = callee's trampoline address.
2. Flip all newly-allocated pages to RX. icache invalidation. Cross-CPU pipeline flush.

**`redefine_function`**:

1. Compile new body via fresh `Context`.
2. Allocate body in the code arena.
3. Apply body's relocations *immediately* (callees' trampolines are stable, all already finalized).
4. `memory.finalize` flips the new page to RX + icache + pipeline flush.
5. **Release-store** the new body address into the slot. Future calls observe the new body; in-flight calls finish the old.

The crucial property: the trampoline never moves. Cross-fn relocations resolved at finalize time stay valid forever. Only the slot's u64 changes.

## Memory layout & W^X

The code arena is a `SystemMemoryProvider` (anonymous mmap-backed). Pages are RW initially; each `finalize` call flips not-yet-protected pages to RX after writing relocations.

For redefine: a new mmap region is created on demand (the bump-pointer arena exhausts the current region and allocates a fresh one). The new region is RW until finalize. `memory.finalize()` is called after writing to flip RX, clear icache, and pipeline-flush. Older regions stay RX (unchanged).

On macOS, this works without `MAP_JIT` + `pthread_jit_write_protect_np` *for non-hardened binaries* (which is the cargo-test default). The `region` crate maps to Mach `vm_protect`, which accepts the protection change for normal mmap'd anonymous pages on Apple Silicon under our test conditions.

For hardened-runtime users (apps with `com.apple.security.cs.allow-jit` entitlement enabled), the current code will fail at the RX flip — `vm_protect` rejects it without the explicit `MAP_JIT` allocation flag. Task #15 tracks unifying both code paths to always use the macOS two-phase pattern (`MAP_JIT` + write-protect-toggle), which works in both hardened and non-hardened environments. Linux is unaffected.

## Retirement

v0 leaks. Each redefine adds a fresh body allocation; old bodies stay mapped at their original address (callable via stale function pointers if any other code happens to hold them, though in practice nothing does because all dispatch goes through the slot).

Worst-case leak: 50 redefines × 100 functions × 16 KB pages (Apple Silicon) = ~80 MB. Linux x86_64 with 4 KB pages: ~20 MB. Acceptable for prototype use.

v1 plan: epoch-based reclamation.

- Each thread periodically increments a thread-local epoch counter at safe points (function entry, the cranelift `safepoint` mechanism that wasmtime-control already provides).
- Retiring a body records the current global epoch; the body becomes reclaimable when all threads have advanced past that epoch.
- Reclamation page-by-page, tracked per body version.
- API: `JITModule::retire_function(FuncId)` is an explicit hint; the runtime decides when actually to free.

## Multi-thread correctness

Stress-tested with 8 concurrent caller threads on Apple Silicon: 6.95 million calls + 995 redefines in 300 ms, zero corrupted results.

The argument:

1. **Slot reads are atomic.** Naturally-aligned 8-byte loads on aarch64 (`ldr` from 8-aligned addr) and x86_64 (`mov` from 8-aligned addr) are hardware-atomic per ARM ARM and Intel SDM. The slot is `AtomicU64` whose layout matches `u64` (same align, same size), so the trampoline's `ldr x16, [x16]` on a slot pointer cannot tear.

2. **Slot writes are Release.** `side_table.store(funcid, addr)` uses `Ordering::Release`. On aarch64 this lowers to `stlr`; on x86_64 the strong model makes ordinary `mov` sufficient.

3. **Body pages are visible.** The redefine flow calls `memory.finalize()` after writing the body and *before* storing the slot. `finalize` invokes `wasmtime_jit_icache_coherence::pipeline_flush_mt`, which broadcasts an IPI to every CPU to flush its instruction pipeline. By the time the slot store happens, all CPUs see the new body's instructions.

4. **Reader's view of old vs new is well-defined.** A reader either sees the old slot value (and runs the old body, which still exists in memory because we leak), or the new slot value (and runs the new body, which is fully visible because of step 3). Never both. Never partial.

5. **In-flight frames are unaffected.** A thread already inside the old body finishes there and returns normally. Its return address is in the *caller's* code, unchanged.

The only multi-thread concern not yet covered: if a redefine runs concurrently with another redefine on the same `FuncId` from another thread. v0 makes redefine `&mut self`, so this is statically prevented — only one thread holds `&mut JITModule` at a time. If we ever add thread-safe redefinition, the `Release` semantics on the slot store still hold; we'd just need to serialise the body-allocate step (which mutates `self.memory`).

## Performance

The dispatch overhead is one extra load on aarch64 (read the slot via `ldr x16, [x16]`) and equivalent on x86_64 (`mov r11, imm64; jmp [r11]` ≈ a register load + branch). Compared to non-hotswap direct call (`bl rel26` / `call rel32`), this adds:

- 1 cache-line fetch (the slot, ~1-3 cycles if hot) per cross-fn call.
- 1 indirect branch per cross-fn call (mispredictable in pathological cases; but the slot rarely changes in steady state, so the branch predictor learns).

For a debugger-driven EnC use case where the host code is debug-built (`-O0`) anyway, this overhead is invisible. For a long-running "always hot-reloadable" production deployment, profile-guided optimisation could in principle elide the indirection on functions never redefined; out of scope for v0.

## Comparison to alternatives

**Subsecond / Dioxus' `JumpTable`.** Same data structure idea (a `HashMap<old_addr, new_addr>` updated on hot-reload), different installation. Subsecond is *application-cooperative*: the user wraps callsites in `subsecond::call(|| f(...))`, which is what consults the table. We do it transparently: the compiler emits indirection, no annotation needed. Subsecond also keeps the old binary's code untouched and `dlopen`s a fresh patch dylib for the new bodies; we keep both old and new bodies in the same JIT arena.

**The old `cranelift-jit::JITModule::prepare_for_function_redefine`.** GOT/PLT-style with 32-bit PC-relative offsets; suffered the 2 GB range issue. Our design uses absolute 64-bit pointers (in the trampoline literal and in the slot), eliminating the range constraint entirely. We also have a single dispatch model across architectures, where the old design had per-arch PLT logic.

**Live++** (commercial C++ EnC). Patches the original `.text` *in place* with a JMP to the new code. Works on optimised builds, no per-fn trampoline overhead, but requires write access to executable pages and is x86/x64 Windows only. We don't patch existing code; we redirect through a slot. Tradeoff: theirs is faster on the hot path; ours is more portable and works on hardened-runtime macOS.

**hot-lib-reloader / Bevy dylib hot-reload.** Whole-DLL reload via `dlopen`/`dlclose`. Coarser granularity (everything in the dylib reloads at once), known TLS leak on Linux `dlclose`, requires the user to factor their app into a thin host + reloadable dylib. We're per-fn, no TLS leaks (we don't use dlopen), no app refactoring required.

## Future work

- **Task #18: DWARF `.eh_frame` per-version.** Register unwind info for each fn version via `__register_frame` (Linux) / Mach equivalent (macOS) / `RtlAddFunctionTable` (Windows). Required for stack traces through redefined frames.
- **Task #15: Uniform two-phase W^X.** Always use `MAP_JIT` + `pthread_jit_write_protect_np`-equivalent on macOS hardened runtime. Linux can stay simple (`mprotect`).
- **Retirement (v1).** Epoch-based RCU reclamation of old function-body pages. Requires safepoint cooperation from the runtime.
- ~~**x86_64 trampoline runtime test.**~~ ✅ Validated 2026-05-04 via `cargo test -p cranelift-hotswap --target=x86_64-apple-darwin` (Rosetta translation on Apple Silicon). All 9 hotswap tests pass on x86_64 — including the multi-thread stress and mutual-recursion-redefine cases.
- **Veneers for the trampoline.** If a cross-fn `bl` (aarch64) cannot reach its trampoline within ±128 MB, the existing `compiled_blob.rs` veneer mechanism kicks in; verify this composes correctly with hotswap.
- **Profile-guided dispatch elision.** For functions never redefined in a long-running session, consider patching the trampoline to a direct jump.
- **Integration into cg_clif's JIT driver.** The actual edit-and-continue payoff: a `--enc-jit` mode in `rustc_codegen_cranelift` that uses this crate for compilation, so a paused Rust program can have one of its functions recompiled and atomically swapped.

## Open questions

1. **Should `redefine_function` accept a separate `Context` rather than a bare `&Function`?** Cranelift users typically work with `Context` for compilation. Currently we construct an internal `Context` inline. Revisit when the cg_clif integration drives a real call site.
2. **Should trampolines live in their own arena separate from bodies?** Currently both share the code arena (interleaved). Separating could improve cache locality for trampolines (which are accessed on every cross-fn call) and simplify per-body reclamation later.
3. **Should the side table be shared across `JITModule`s?** Currently per-module. Sharing would let a runtime hold a global FuncId space; isolation per-module is simpler.
4. **What's the right policy for redefining the same fn from multiple threads?** v0 disallows by `&mut self`. Allowing concurrent redefines would need either internal locking or an MVCC-style scheme.

## References

- [PR #10345: Remove hotswapping support from cranelift-jit](https://github.com/bytecodealliance/wasmtime/pull/10345)
- [PR #10390: Remove `is_pic` support](https://github.com/bytecodealliance/wasmtime/pull/10390)
- [Issue #5005: PLT panic + hotswap design issues](https://github.com/bytecodealliance/wasmtime/issues/5005)
- [PR #2786: Original hotswap addition (June 2021)](https://github.com/bytecodealliance/wasmtime/pull/2786)
- [Subsecond / Dioxus hot-patching](https://github.com/DioxusLabs/dioxus/tree/main/packages/subsecond)
- [Live++ (commercial C++ EnC)](https://liveplusplus.tech/features.html)
- ARM ARM: section on [self-modifying code](https://developer.arm.com/documentation/ddi0487/latest/)
- Intel SDM Volume 3: section on memory ordering for naturally-aligned accesses.
