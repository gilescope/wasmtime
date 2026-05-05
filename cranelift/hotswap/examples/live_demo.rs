//! Live redefinition demo. A worker thread calls a JIT'd `tick(x) -> x'`
//! function in a loop, printing the result. The main thread reads commands
//! from stdin and redefines `tick` accordingly while the worker is running.
//!
//! This is the pattern that cg_clif's `--enc-jit` mode will eventually
//! adopt: the program runs normally; an out-of-band channel (here stdin,
//! eventually a debugger/socket/signal) triggers function redefinition;
//! the worker observes the new behaviour on its next call without restart.
//!
//! Run with:
//!     cargo run -p cranelift-hotswap --example live_demo
//!
//! Then type one of these commands and press Enter:
//!     +1     — tick(x) = x + 1   (the initial body)
//!     +5     — tick(x) = x + 5
//!     *2     — tick(x) = x * 2
//!     reset  — tick(x) = 0       (resets the running counter)
//!     quit   — stop the worker and exit
//!
//! Watch the worker's output change on the very next call.

use cranelift::prelude::*;
use cranelift_codegen::ir::{self, UserFuncName};
use cranelift_hotswap::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use std::io::{self, BufRead, Write};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

fn build_isa() -> cranelift_codegen::isa::OwnedTargetIsa {
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().expect("host ISA must be supported");
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .unwrap()
}

/// IR builder for a 1-arg i64 -> i64 function performing `op` between the
/// argument and a constant.
fn build_op(
    func_id: FuncId,
    sig: ir::Signature,
    op: BinOp,
    k: i64,
) -> ir::Function {
    let mut func =
        ir::Function::with_name_signature(UserFuncName::user(0, func_id.as_u32()), sig);
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut fctx);
        let block = bcx.create_block();
        bcx.switch_to_block(block);
        bcx.append_block_params_for_function_params(block);
        let x = bcx.block_params(block)[0];
        let kv = bcx.ins().iconst(types::I64, k);
        let v = match op {
            BinOp::Add => bcx.ins().iadd(x, kv),
            BinOp::Mul => bcx.ins().imul(x, kv),
            BinOp::Const => kv, // ignore x, return k
        };
        bcx.ins().return_(&[v]);
        bcx.seal_all_blocks();
        bcx.finalize();
    }
    func
}

#[derive(Copy, Clone)]
enum BinOp {
    Add,
    Mul,
    Const,
}

fn parse_command(line: &str) -> Option<(BinOp, i64)> {
    let line = line.trim();
    if line == "reset" {
        return Some((BinOp::Const, 0));
    }
    let (op, rest) = match line.chars().next()? {
        '+' => (BinOp::Add, &line[1..]),
        '*' => (BinOp::Mul, &line[1..]),
        _ => return None,
    };
    rest.parse::<i64>().ok().map(|k| (op, k))
}

fn main() -> io::Result<()> {
    println!("== cranelift-hotswap live demo ==");
    println!("Worker calls tick(x) every 250ms; type +1, +5, *2, reset, quit.\n");

    let isa = build_isa();
    let builder = JITBuilder::with_isa(isa, default_libcall_names()).with_hotswap(true);
    let mut module = JITModule::new(builder);

    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));
    let tick_id = module
        .declare_function("tick", Linkage::Local, &sig)
        .unwrap();

    // Initial body: tick(x) = x + 1
    let mut ctx = module.make_context();
    ctx.func = build_op(tick_id, sig.clone(), BinOp::Add, 1);
    module.define_function(tick_id, &mut ctx).unwrap();
    module.clear_context(&mut ctx);
    module.finalize_definitions().unwrap();

    let entry = module.get_finalized_function(tick_id);
    let entry_addr = entry as usize;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_worker = stop.clone();
    let worker = thread::spawn(move || {
        // SAFETY: entry_addr points to a stable trampoline; the body it
        // forwards to may change atomically across calls, which is the whole
        // point of this demo.
        let f: extern "C" fn(i64) -> i64 = unsafe { mem::transmute::<usize, _>(entry_addr) };
        let mut x: i64 = 0;
        let mut tick = 0u64;
        while !stop_worker.load(Ordering::Relaxed) {
            x = f(x);
            tick += 1;
            // Use \r to overwrite previous line; flush so the user sees it.
            print!("\r  tick #{tick:>4}: x = {x:>20}    ");
            io::stdout().flush().ok();
            thread::sleep(Duration::from_millis(250));
        }
        println!();
        x
    });

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim() == "quit" {
            break;
        }
        match parse_command(&line) {
            Some((op, k)) => {
                let new_ir = build_op(tick_id, sig.clone(), op, k);
                match module.redefine_function(tick_id, &new_ir) {
                    Ok(addr) => {
                        let symbol = match op {
                            BinOp::Add => format!("+{k}"),
                            BinOp::Mul => format!("*{k}"),
                            BinOp::Const => format!("={k}"),
                        };
                        println!("redefined: tick(x) = x {symbol}  (new body @ {addr:p})");
                    }
                    Err(e) => println!("redefine failed: {e}"),
                }
            }
            None => println!("unknown command — try +N, *N, reset, or quit"),
        }
    }

    stop.store(true, Ordering::Relaxed);
    let final_x = worker.join().unwrap();
    println!("worker stopped; final x = {final_x}");
    Ok(())
}
