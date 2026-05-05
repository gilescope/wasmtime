//! End-to-end hotswap test: define a function, call it, redefine it via the
//! side-table dispatch, call again — observe the new behaviour.
//!
//! This is the milestone test for task #14 of the cranelift-hotswap plan:
//! the trampoline correctly forwards through the side-table slot, and an
//! atomic store of the slot redirects all future calls to the new body.

use cranelift::prelude::*;
use cranelift_codegen::ir::{self, UserFuncName};
use cranelift_hotswap::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Build IR for `f(x: i32) -> i32` returning `x + k`.
fn build_const_add_ir(
    func_id: cranelift_module::FuncId,
    sig: ir::Signature,
    k: i32,
) -> ir::Function {
    let mut func = ir::Function::with_name_signature(
        UserFuncName::user(0, func_id.as_u32()),
        sig,
    );
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];
        let c = bcx.ins().iconst(types::I32, i64::from(k));
        let v = bcx.ins().iadd(x, c);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

fn build_isa() -> cranelift_codegen::isa::OwnedTargetIsa {
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().expect("host ISA must be supported");
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .unwrap()
}

/// Build an `add(a, b) -> a+b` cranelift IR function for `func_id` with the
/// given (i32, i32) -> i32 signature.
fn build_add_ir(func_id: cranelift_module::FuncId, sig: ir::Signature) -> ir::Function {
    let mut func = ir::Function::with_name_signature(
        UserFuncName::user(0, func_id.as_u32()),
        sig,
    );
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let a = bcx.block_params(block)[0];
        let b = bcx.block_params(block)[1];
        let v = bcx.ins().iadd(a, b);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

fn build_mul_ir(func_id: cranelift_module::FuncId, sig: ir::Signature) -> ir::Function {
    let mut func = ir::Function::with_name_signature(
        UserFuncName::user(0, func_id.as_u32()),
        sig,
    );
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let a = bcx.block_params(block)[0];
        let b = bcx.block_params(block)[1];
        let v = bcx.ins().imul(a, b);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

fn build_sub_ir(func_id: cranelift_module::FuncId, sig: ir::Signature) -> ir::Function {
    let mut func = ir::Function::with_name_signature(
        UserFuncName::user(0, func_id.as_u32()),
        sig,
    );
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let a = bcx.block_params(block)[0];
        let b = bcx.block_params(block)[1];
        let v = bcx.ins().isub(a, b);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

#[test]
fn redefine_redirects_future_calls() {
    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);
    assert!(module.hotswap_enabled());

    // Declare add(i32, i32) -> i32.
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let func_id = module
        .declare_function("hot", Linkage::Local, &sig)
        .unwrap();

    // First definition: a + b.
    let mut ctx = module.make_context();
    ctx.func = build_add_ir(func_id, sig.clone());
    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let entry = module.get_finalized_function(func_id);
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { mem::transmute(entry) };

    assert_eq!(f(2, 3), 5, "initial body: 2 + 3 = 5");
    assert_eq!(f(10, 7), 17);

    // Redefine to a * b.
    let mul_ir = build_mul_ir(func_id, sig.clone());
    module.redefine_function(func_id, &mul_ir).unwrap();

    // *Same* externally-visible function pointer; trampoline now forwards
    // to the new body via the side-table slot.
    assert_eq!(f(2, 3), 6, "after redefine to mul: 2 * 3 = 6");
    assert_eq!(f(10, 7), 70);

    // Redefine again to a - b.
    let sub_ir = build_sub_ir(func_id, sig.clone());
    module.redefine_function(func_id, &sub_ir).unwrap();

    assert_eq!(f(2, 3), -1, "after redefine to sub: 2 - 3 = -1");
    assert_eq!(f(10, 7), 3);
}

#[test]
fn redefine_without_hotswap_errors() {
    use cranelift_module::ModuleError;

    let isa = build_isa();
    // Default builder has hotswap = false.
    let builder = JITBuilder::with_isa(isa, default_libcall_names());
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let func_id = module
        .declare_function("nohot", Linkage::Local, &sig)
        .unwrap();

    let mut ctx = module.make_context();
    ctx.func = build_add_ir(func_id, sig.clone());
    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let mul_ir = build_mul_ir(func_id, sig);
    match module.redefine_function(func_id, &mul_ir) {
        Err(ModuleError::Backend(_)) => {} // expected
        other => panic!("expected Backend error in non-hotswap mode, got {other:?}"),
    }
}

#[test]
fn stress_concurrent_callers_with_redefines() {
    // 8 caller threads in tight loops + main thread cycling through 4 body
    // versions. Validates:
    //   1. The trampoline's natural u64 load on aarch64 / x86_64 is
    //      hardware-atomic at 8-aligned addresses, so callers never see torn
    //      slot values.
    //   2. wasmtime-jit-icache-coherence's pipeline_flush_mt gets the new
    //      body's instructions visible to all CPUs before the slot store.
    //   3. The Release store + natural Acquire-ish load on aarch64 (or
    //      x86_64's strong model) means readers see the new pointer
    //      promptly after redefine completes.
    //
    // Each version is `x + k` for k in {1, 2, 3, 4}. With input 10, valid
    // outputs are {11, 12, 13, 14}. Any reading outside that set indicates
    // a corruption (torn read, wrong code, etc).

    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let func_id = module
        .declare_function("hot_stress", Linkage::Local, &sig)
        .unwrap();

    // Initial: x + 1
    let mut ctx = module.make_context();
    ctx.func = build_const_add_ir(func_id, sig.clone(), 1);
    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let entry = module.get_finalized_function(func_id);
    // Cast to usize to send across threads. SAFETY: pointer is to a stable
    // trampoline that lives for the whole test. JITModule is not dropped
    // until after all threads join.
    let entry_addr = entry as usize;

    let stop = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicU64::new(0));
    let bad = Arc::new(AtomicU64::new(0));

    let mut handles = Vec::new();
    for _tid in 0..8 {
        let stop = stop.clone();
        let calls = calls.clone();
        let bad = bad.clone();
        handles.push(thread::spawn(move || {
            // SAFETY: entry_addr points at a fixed trampoline whose target
            // (the slot's body pointer) may change atomically. The
            // trampoline itself is fixed code at a fixed address.
            let f: extern "C" fn(i32) -> i32 =
                unsafe { mem::transmute::<usize, _>(entry_addr) };
            while !stop.load(Ordering::Relaxed) {
                let r = f(10);
                calls.fetch_add(1, Ordering::Relaxed);
                if !(11..=14).contains(&r) {
                    bad.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }

    // Redefiner loop in the main thread.
    let start = Instant::now();
    let mut k = 1i32;
    let mut redefines = 0u64;
    while start.elapsed() < Duration::from_millis(300) {
        k = (k % 4) + 1; // 2, 3, 4, 1, 2, ...
        let new_fn = build_const_add_ir(func_id, sig.clone(), k);
        module.redefine_function(func_id, &new_fn).unwrap();
        redefines += 1;
        // small backoff so we're not just dominating one core
        thread::sleep(Duration::from_micros(100));
    }

    stop.store(true, Ordering::Relaxed);
    for h in handles {
        h.join().unwrap();
    }

    let total_calls = calls.load(Ordering::Relaxed);
    let bad_calls = bad.load(Ordering::Relaxed);
    println!(
        "stress: {total_calls} calls, {redefines} redefines, {bad_calls} bad results"
    );
    assert!(
        total_calls > 1_000,
        "should have executed many calls, got {total_calls}"
    );
    assert!(
        redefines > 100,
        "should have done many redefines, got {redefines}"
    );
    assert_eq!(
        bad_calls, 0,
        "all results must be in {{11,12,13,14}} — torn read or wrong code"
    );
}

#[test]
fn caller_forwards_through_redefined_callee() {
    // The conclusive cross-fn test: `caller(x)` calls `inner(x)` then adds 1.
    // After redefining inner, calling caller (same external entry, unchanged)
    // observes the new inner behaviour — proving the trampoline-through-slot
    // dispatch works across function boundaries.
    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);
    let mut fctx = FunctionBuilderContext::new();

    let mut sig_inner = module.make_signature();
    sig_inner.params.push(AbiParam::new(types::I32));
    sig_inner.returns.push(AbiParam::new(types::I32));
    let inner_id = module
        .declare_function("inner", Linkage::Local, &sig_inner)
        .unwrap();

    let mut sig_caller = module.make_signature();
    sig_caller.params.push(AbiParam::new(types::I32));
    sig_caller.returns.push(AbiParam::new(types::I32));
    let caller_id = module
        .declare_function("caller", Linkage::Local, &sig_caller)
        .unwrap();

    let mut ctx = module.make_context();

    // Define inner: x + 100
    ctx.func = ir::Function::with_name_signature(
        UserFuncName::user(0, inner_id.as_u32()),
        sig_inner.clone(),
    );
    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];
        let c = bcx.ins().iconst(types::I32, 100);
        let v = bcx.ins().iadd(x, c);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.define_function(inner_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);

    // Define caller: inner(x) + 1 — uses cranelift's normal `call funcref`,
    // which lowers to `bl inner_trampoline` after relocation.
    ctx.func = ir::Function::with_name_signature(
        UserFuncName::user(0, caller_id.as_u32()),
        sig_caller.clone(),
    );
    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];

        let inner_ref = module.declare_func_in_func(inner_id, bcx.func);
        let call = bcx.ins().call(inner_ref, &[x]);
        let inner_result = bcx.inst_results(call)[0];

        let one = bcx.ins().iconst(types::I32, 1);
        let v = bcx.ins().iadd(inner_result, one);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.define_function(caller_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);

    module.finalize_definitions().unwrap();

    let caller_entry = module.get_finalized_function(caller_id);
    let f: extern "C" fn(i32) -> i32 = unsafe { mem::transmute(caller_entry) };

    // Initial: caller(x) = inner(x) + 1 = (x + 100) + 1
    assert_eq!(f(5), 106);
    assert_eq!(f(0), 101);
    assert_eq!(f(-50), 51);

    // Redefine inner to x * 100.
    let mut new_inner = ir::Function::with_name_signature(
        UserFuncName::user(0, inner_id.as_u32()),
        sig_inner.clone(),
    );
    let mut fctx2 = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut new_inner, &mut fctx2);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];
        let c = bcx.ins().iconst(types::I32, 100);
        let v = bcx.ins().imul(x, c);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.redefine_function(inner_id, &new_inner).unwrap();

    // Caller's external pointer is unchanged. Its `call` to inner now lands
    // on the same trampoline — but the trampoline's slot now points at the
    // new body. Result: caller(x) = (x * 100) + 1.
    assert_eq!(f(5), 5 * 100 + 1);
    assert_eq!(f(2), 2 * 100 + 1);
    assert_eq!(f(-3), -3 * 100 + 1);

    // And once more, this time to subtraction. inner(x) = x - 100.
    let mut newer_inner = ir::Function::with_name_signature(
        UserFuncName::user(0, inner_id.as_u32()),
        sig_inner.clone(),
    );
    let mut fctx3 = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut newer_inner, &mut fctx3);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];
        let c = bcx.ins().iconst(types::I32, 100);
        let v = bcx.ins().isub(x, c);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.redefine_function(inner_id, &newer_inner).unwrap();

    assert_eq!(f(5), 5 - 100 + 1);
    assert_eq!(f(200), 200 - 100 + 1);
}

#[test]
fn redefine_recursive_function() {
    // A recursive `fact(n) = if n <= 1 { 1 } else { n * fact(n-1) }` self-call
    // goes through the trampoline → slot → body. After redefining `fact` to
    // a constant `99`, *all* future calls (including recursive ones from
    // *new* invocations) reach the new body. In-flight frames already inside
    // the old fact return normally with old behaviour.
    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));
    let fid = module
        .declare_function("fact", Linkage::Local, &sig)
        .unwrap();

    // Build the recursive factorial.
    let mut ctx = module.make_context();
    ctx.func = ir::Function::with_name_signature(
        UserFuncName::user(0, fid.as_u32()),
        sig.clone(),
    );
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let entry = bcx.create_block();
        let recurse_block = bcx.create_block();
        let base_block = bcx.create_block();

        bcx.switch_to_block(entry);
        bcx.append_block_params_for_function_params(entry);
        let n = bcx.block_params(entry)[0];
        let one = bcx.ins().iconst(types::I64, 1);
        let cond = bcx.ins().icmp(IntCC::SignedLessThanOrEqual, n, one);
        bcx.ins().brif(cond, base_block, &[], recurse_block, &[]);

        bcx.switch_to_block(base_block);
        bcx.ins().return_(&[one]);

        bcx.switch_to_block(recurse_block);
        let n_minus_1 = bcx.ins().iadd_imm(n, -1);
        let self_ref = module.declare_func_in_func(fid, bcx.func);
        let call = bcx.ins().call(self_ref, &[n_minus_1]);
        let sub_result = bcx.inst_results(call)[0];
        let result = bcx.ins().imul(n, sub_result);
        bcx.ins().return_(&[result]);

        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.define_function(fid, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let entry = module.get_finalized_function(fid);
    let f: extern "C" fn(i64) -> i64 = unsafe { mem::transmute(entry) };

    // 5! = 120. The recursion happens through the trampoline-slot mechanism;
    // each fact(k) call goes ext-call → tramp → ldr slot → body, then the
    // body re-calls fact(k-1) the same way.
    assert_eq!(f(5), 120);
    assert_eq!(f(0), 1);
    assert_eq!(f(1), 1);
    assert_eq!(f(10), 3_628_800);

    // Redefine fact to ignore its argument and return 99.
    let mut new_fact = ir::Function::with_name_signature(
        UserFuncName::user(0, fid.as_u32()),
        sig.clone(),
    );
    let mut fctx2 = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut new_fact, &mut fctx2);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let _ = bcx.block_params(block)[0];
        let v = bcx.ins().iconst(types::I64, 99);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.redefine_function(fid, &new_fact).unwrap();

    // After redefine: every entry to fact returns 99 immediately. No recursion.
    assert_eq!(f(5), 99);
    assert_eq!(f(10), 99);
    assert_eq!(f(0), 99);
}

#[test]
fn redefine_one_of_a_mutually_recursive_pair() {
    // is_even(0) = 1; is_even(n) = is_odd(n-1)
    // is_odd(0)  = 0; is_odd(n)  = is_even(n-1)
    //
    // Each cross-call goes through a trampoline-slot dispatch. We then
    // redefine is_even to always return 99 and observe that:
    //   * is_even(10) now returns 99 directly
    //   * is_odd(10) calls is_even(9) which returns 99, so is_odd(10) = 99
    // Demonstrates that one redefinition transitively affects callers.
    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));
    let even_id = module
        .declare_function("is_even", Linkage::Local, &sig)
        .unwrap();
    let odd_id = module
        .declare_function("is_odd", Linkage::Local, &sig)
        .unwrap();

    // Helper: build IR that returns `default_v` if n == 0, else recursive_callee(n-1).
    fn build_pair_branch(
        f: &mut ir::Function,
        callee: cranelift_module::FuncId,
        module: &mut JITModule,
        default_v: i64,
    ) {
        let mut fctx = FunctionBuilderContext::new();
        let mut bcx = FunctionBuilder::new(f, &mut fctx);
        let entry = bcx.create_block();
        let zero_block = bcx.create_block();
        let recurse_block = bcx.create_block();

        bcx.switch_to_block(entry);
        bcx.append_block_params_for_function_params(entry);
        let n = bcx.block_params(entry)[0];
        let zero = bcx.ins().iconst(types::I64, 0);
        let cond = bcx.ins().icmp(IntCC::Equal, n, zero);
        bcx.ins().brif(cond, zero_block, &[], recurse_block, &[]);

        bcx.switch_to_block(zero_block);
        let dv = bcx.ins().iconst(types::I64, default_v);
        bcx.ins().return_(&[dv]);

        bcx.switch_to_block(recurse_block);
        let n_minus_1 = bcx.ins().iadd_imm(n, -1);
        let cref = module.declare_func_in_func(callee, bcx.func);
        let call = bcx.ins().call(cref, &[n_minus_1]);
        let r = bcx.inst_results(call)[0];
        bcx.ins().return_(&[r]);

        bcx.seal_all_blocks();
        bcx.finalize();
    }

    // Define is_even.
    let mut ctx = module.make_context();
    ctx.func = ir::Function::with_name_signature(
        UserFuncName::user(0, even_id.as_u32()),
        sig.clone(),
    );
    build_pair_branch(&mut ctx.func, odd_id, &mut module, 1);
    module.define_function(even_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);

    // Define is_odd.
    ctx.func = ir::Function::with_name_signature(
        UserFuncName::user(0, odd_id.as_u32()),
        sig.clone(),
    );
    build_pair_branch(&mut ctx.func, even_id, &mut module, 0);
    module.define_function(odd_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);

    module.finalize_definitions().unwrap();

    let even_entry = module.get_finalized_function(even_id);
    let odd_entry = module.get_finalized_function(odd_id);
    let is_even: extern "C" fn(i64) -> i64 = unsafe { mem::transmute(even_entry) };
    let is_odd: extern "C" fn(i64) -> i64 = unsafe { mem::transmute(odd_entry) };

    assert_eq!(is_even(0), 1);
    assert_eq!(is_even(1), 0);
    assert_eq!(is_even(10), 1);
    assert_eq!(is_even(11), 0);
    assert_eq!(is_odd(7), 1);
    assert_eq!(is_odd(8), 0);

    // Redefine is_even to always return 99 (regardless of input).
    let mut new_even = ir::Function::with_name_signature(
        UserFuncName::user(0, even_id.as_u32()),
        sig.clone(),
    );
    let mut fctx2 = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut new_even, &mut fctx2);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let _ = bcx.block_params(block)[0];
        let v = bcx.ins().iconst(types::I64, 99);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    module.redefine_function(even_id, &new_even).unwrap();

    // is_even now bypasses the recursion entirely.
    assert_eq!(is_even(0), 99);
    assert_eq!(is_even(10), 99);

    // is_odd's body is unchanged. is_odd(10) calls is_even(9) — which now
    // returns 99. So is_odd(10) returns 99 too. The redefine of is_even
    // transitively changed is_odd's behaviour without recompiling is_odd.
    assert_eq!(is_odd(10), 99);
    assert_eq!(is_odd(0), 0); // is_odd(0)'s base case wins; doesn't call is_even
}

#[test]
fn redefine_undeclared_function_errors() {
    use cranelift_module::ModuleError;

    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    // Declare but never define.
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let func_id = module
        .declare_function("undef", Linkage::Local, &sig)
        .unwrap();

    let ir_fn = build_add_ir(func_id, sig);
    match module.redefine_function(func_id, &ir_fn) {
        Err(ModuleError::Backend(_)) => {} // expected: "was never defined"
        other => panic!("expected Backend error for undefined fn, got {other:?}"),
    }
}
