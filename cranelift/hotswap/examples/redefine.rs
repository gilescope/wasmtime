//! Minimal hotswap demo. Defines `f(a, b) = a + b`, redefines it to `a * b`
//! mid-execution, and prints both results obtained through the same external
//! function pointer.
//!
//! Run with:  cargo run -p cranelift-hotswap --example redefine

use cranelift::prelude::*;
use cranelift_codegen::ir::{self, UserFuncName};
use cranelift_hotswap::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use std::mem;

fn build_isa() -> cranelift_codegen::isa::OwnedTargetIsa {
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().expect("host ISA must be supported");
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .unwrap()
}

/// Build IR for `f(a, b) -> a OP b` where OP is supplied by the caller via
/// the `op` closure (e.g. `|bcx, a, b| bcx.ins().iadd(a, b)`).
fn build_binop_ir<F>(
    func_id: FuncId,
    sig: ir::Signature,
    op: F,
) -> ir::Function
where
    F: FnOnce(&mut FunctionBuilder, ir::Value, ir::Value) -> ir::Value,
{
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
        let v = op(&mut bcx, a, b);
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

fn main() {
    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));
    let fid = module.declare_function("f", Linkage::Local, &sig).unwrap();

    // Initial body: f(a, b) = a + b.
    let mut ctx = module.make_context();
    ctx.func = build_binop_ir(fid, sig.clone(), |bcx, a, b| bcx.ins().iadd(a, b));
    module.define_function(fid, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let entry = module.get_finalized_function(fid);
    let f: extern "C" fn(i32, i32) -> i32 = unsafe { mem::transmute(entry) };

    let r1 = f(7, 3);
    println!("after define   : f(7, 3) = {r1}   [external entry: {entry:p}]");

    // Hot-swap to multiplication.
    let new_body = build_binop_ir(fid, sig.clone(), |bcx, a, b| bcx.ins().imul(a, b));
    let new_addr = module.redefine_function(fid, &new_body).unwrap();

    // *Same* function pointer; trampoline forwards through the side-table slot.
    let r2 = f(7, 3);
    println!(
        "after redefine : f(7, 3) = {r2}  [external entry unchanged: {entry:p}, new body: {new_addr:p}]"
    );

    // And once more — subtraction.
    let new_body = build_binop_ir(fid, sig.clone(), |bcx, a, b| bcx.ins().isub(a, b));
    let _ = module.redefine_function(fid, &new_body).unwrap();
    let r3 = f(7, 3);
    println!("after redefine : f(7, 3) = {r3}   [via the same external entry]");

    assert_eq!(r1, 10);
    assert_eq!(r2, 21);
    assert_eq!(r3, 4);
}
