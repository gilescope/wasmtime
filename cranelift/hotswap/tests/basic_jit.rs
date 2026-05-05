//! v0 sanity test: compile `add(a: i32, b: i32) -> i32` via the hotswap JIT
//! and call it. Hotswap itself is not exercised here; tasks #13/#14 add tests
//! for `redefine_function`.

use cranelift::prelude::*;
use cranelift_codegen::ir::UserFuncName;
use cranelift_hotswap::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::mem;

#[test]
fn jit_compiles_and_runs_add() {
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().expect("host ISA must be supported");
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .unwrap();

    let builder = JITBuilder::with_isa(isa, default_libcall_names());
    let mut module = JITModule::new(builder);

    let mut ctx = module.make_context();
    let mut fctx = FunctionBuilderContext::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let func_id = module
        .declare_function("add", Linkage::Local, &sig)
        .unwrap();

    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, func_id.as_u32());

    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let a = bcx.block_params(block)[0];
        let b = bcx.block_params(block)[1];
        let sum = bcx.ins().iadd(a, b);
        bcx.ins().return_(&[sum]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }

    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let ptr = module.get_finalized_function(func_id);
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { mem::transmute(ptr) };
    assert_eq!(f(2, 3), 5);
    assert_eq!(f(-7, 9), 2);
    assert_eq!(f(i32::MAX, 0), i32::MAX);
}

#[test]
fn jit_with_hotswap_enabled_still_runs_basic_add() {
    // In v0, hotswap=true allocates the side table but doesn't change
    // dispatch yet (#14 wires that up). Verify the module still builds and
    // executes correctly.
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().expect("host ISA must be supported");
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .unwrap();

    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);
    assert!(module.hotswap_enabled());

    let mut ctx = module.make_context();
    let mut fctx = FunctionBuilderContext::new();

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let func_id = module
        .declare_function("add_hs", Linkage::Local, &sig)
        .unwrap();

    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, func_id.as_u32());

    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let a = bcx.block_params(block)[0];
        let b = bcx.block_params(block)[1];
        let sum = bcx.ins().iadd(a, b);
        bcx.ins().return_(&[sum]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }

    module.define_function(func_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let ptr = module.get_finalized_function(func_id);
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { mem::transmute(ptr) };
    assert_eq!(f(11, 22), 33);
}
