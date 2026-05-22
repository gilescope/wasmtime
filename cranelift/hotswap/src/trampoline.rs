//! Per-function trampoline encoding.
//!
//! In hotswap mode, every function's externally-visible entry is a small
//! trampoline that loads the current body address from the side-table slot
//! and jumps to it. The trampoline is emitted once at first `define_function`;
//! subsequent `redefine_function` calls just atomic-store a new body address
//! into the slot — the trampoline doesn't move.
//!
//! Encoding is per-arch. v0 ships aarch64; x86_64 lands in task #16.

#![allow(
    dead_code,
    reason = "x86_64 path may be unused on aarch64 builds and vice-versa"
)]

#[cfg(target_arch = "aarch64")]
pub const TRAMPOLINE_SIZE: usize = 24;
#[cfg(target_arch = "aarch64")]
pub const TRAMPOLINE_ALIGN: u64 = 8;

#[cfg(target_arch = "x86_64")]
pub const TRAMPOLINE_SIZE: usize = 13;
#[cfg(target_arch = "x86_64")]
pub const TRAMPOLINE_ALIGN: u64 = 1;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
compile_error!("cranelift-hotswap currently supports only aarch64 and x86_64 hosts");

/// Encode a trampoline that, when called, loads the function-body pointer
/// from the side-table slot at `slot_addr` and jumps to it.
///
/// `slot_addr` is the absolute address (cast to u64) of the `AtomicU64`
/// inside the side table that holds the current body pointer.
///
/// **aarch64 layout (24 bytes, 8-aligned)**:
/// ```text
///     +0:   ldr  x16, [pc + #16]   ; load slot_addr literal at +16
///     +4:   ldr  x16, [x16]        ; load fn body pointer from slot
///     +8:   br   x16               ; jump to fn body
///     +12:  .word 0                ; padding (8-align literal)
///     +16:  .quad slot_addr        ; the slot's absolute address
/// ```
/// x16 (IP0) is the AAPCS-defined intra-procedure-call scratch register;
/// safe to clobber.
///
/// **x86_64 layout (13 bytes, 1-aligned)**:
/// ```text
///     49 bb  <imm64 slot_addr>     ; mov r11, slot_addr     (10 bytes)
///     41 ff 23                     ; jmp qword ptr [r11]    ( 3 bytes)
/// ```
/// r11 is caller-saved on SysV/Windows x64, safe to clobber.
#[cfg(target_arch = "aarch64")]
pub fn encode_trampoline(slot_addr: u64) -> [u8; TRAMPOLINE_SIZE] {
    let mut t = [0u8; TRAMPOLINE_SIZE];
    // ldr x16, [pc + #16] — LDR (literal), 64-bit, imm19 = 4, Rt = 16
    t[0..4].copy_from_slice(&0x58000090u32.to_le_bytes());
    // ldr x16, [x16] — LDR (immediate), 64-bit, unsigned offset 0
    t[4..8].copy_from_slice(&0xf9400210u32.to_le_bytes());
    // br x16
    t[8..12].copy_from_slice(&0xd61f0200u32.to_le_bytes());
    // padding at +12 stays zero
    // slot_addr literal at +16
    t[16..24].copy_from_slice(&slot_addr.to_le_bytes());
    t
}

#[cfg(target_arch = "x86_64")]
pub fn encode_trampoline(slot_addr: u64) -> [u8; TRAMPOLINE_SIZE] {
    let mut t = [0u8; TRAMPOLINE_SIZE];
    // 49 bb — REX.W + 0xB8+r11 = mov r11, imm64
    t[0] = 0x49;
    t[1] = 0xbb;
    t[2..10].copy_from_slice(&slot_addr.to_le_bytes());
    // 41 ff 23 — jmp qword ptr [r11]
    t[10] = 0x41;
    t[11] = 0xff;
    t[12] = 0x23;
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_round_trip() {
        let slot: u64 = 0x1234_5678_9abc_def0;
        let t = encode_trampoline(slot);

        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(t.len(), 24);
            // First three instructions are deterministic regardless of slot.
            assert_eq!(&t[0..4], &0x58000090u32.to_le_bytes());
            assert_eq!(&t[4..8], &0xf9400210u32.to_le_bytes());
            assert_eq!(&t[8..12], &0xd61f0200u32.to_le_bytes());
            // Padding zero
            assert_eq!(&t[12..16], &[0u8; 4]);
            // Literal at +16 contains slot
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&t[16..24]);
            assert_eq!(u64::from_le_bytes(buf), slot);
        }

        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(t.len(), 13);
            // mov r11, imm64 prefix
            assert_eq!(&t[0..2], &[0x49, 0xbb]);
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&t[2..10]);
            assert_eq!(u64::from_le_bytes(buf), slot);
            // jmp [r11]
            assert_eq!(&t[10..13], &[0x41, 0xff, 0x23]);
        }
    }
}
