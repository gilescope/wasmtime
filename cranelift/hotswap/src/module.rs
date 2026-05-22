//! The [`JITModule`].
//!
//! v0 mirrors `cranelift_jit::JITModule` (no hotswap; direct calls). Tasks #13+
//! layer side-table indirection on top.

use crate::builder::{JITBuilder, SendWrapper};
use crate::compiled_blob::CompiledBlob;
use crate::memory::{BranchProtection, JITMemoryKind, JITMemoryProvider, SystemMemoryProvider};
use crate::side_table::SideTable;
use crate::trampoline::{self, TRAMPOLINE_ALIGN};
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::isa::{OwnedTargetIsa, TargetIsa};
use cranelift_codegen::{ir, settings};
use cranelift_control::ControlPlane;
use cranelift_entity::SecondaryMap;
use cranelift_module::{
    DataDescription, DataId, FuncId, Init, Linkage, Module, ModuleDeclarations, ModuleError,
    ModuleReloc, ModuleRelocTarget, ModuleResult,
};
use log::info;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use target_lexicon::PointerWidth;

const WRITABLE_DATA_ALIGNMENT: u64 = 0x8;
const READONLY_DATA_ALIGNMENT: u64 = 0x1;

/// A `JITModule` implements `Module` and emits code and data into memory where it can be
/// directly called and accessed.
///
/// See [`JITBuilder`] for construction.
///
/// In v0 the API and behaviour are equivalent to `cranelift_jit::JITModule`.
/// Hotswap features (side-table dispatch, `redefine_function`, retirement)
/// land in tasks #13+.
pub struct JITModule {
    isa: OwnedTargetIsa,
    symbols: RefCell<HashMap<String, SendWrapper<*const u8>>>,
    lookup_symbols: Vec<Box<dyn Fn(&str) -> Option<*const u8> + Send>>,
    libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
    memory: Box<dyn JITMemoryProvider + Send>,
    declarations: ModuleDeclarations,
    compiled_functions: SecondaryMap<FuncId, Option<CompiledBlob>>,
    compiled_data_objects: SecondaryMap<DataId, Option<CompiledBlob>>,
    functions_to_finalize: Vec<FuncId>,
    data_objects_to_finalize: Vec<DataId>,
    /// Whether hotswap is enabled. Controls dispatch lowering.
    hotswap: bool,
    /// The hotswap side table. Allocated only when `hotswap = true`.
    /// JIT'd code dispatches through this table to reach the current
    /// function-body address; per-fn trampolines load from these slots.
    side_table: Option<Box<SideTable>>,
    /// In hotswap mode, the *body* CompiledBlob for each fn (separate from
    /// the trampoline blob in `compiled_functions`). The body is what holds
    /// the actual machine code and the relocations to apply at finalize.
    hotswap_bodies: SecondaryMap<FuncId, Option<CompiledBlob>>,
}

impl JITModule {
    /// Create a new [`JITModule`].
    pub fn new(builder: JITBuilder) -> Self {
        assert!(
            !builder.isa.flags().is_pic(),
            "cranelift-hotswap needs is_pic=false (v0)"
        );

        let memory = builder
            .memory
            .unwrap_or_else(|| Box::new(SystemMemoryProvider::new()));

        let side_table = if builder.hotswap {
            Some(Box::new(SideTable::new()))
        } else {
            None
        };

        Self {
            isa: builder.isa,
            symbols: RefCell::new(builder.symbols),
            lookup_symbols: builder.lookup_symbols,
            libcall_names: builder.libcall_names,
            memory,
            declarations: ModuleDeclarations::default(),
            compiled_functions: SecondaryMap::new(),
            compiled_data_objects: SecondaryMap::new(),
            functions_to_finalize: Vec::new(),
            data_objects_to_finalize: Vec::new(),
            hotswap: builder.hotswap,
            side_table,
            hotswap_bodies: SecondaryMap::new(),
        }
    }

    /// Returns true if hotswap is enabled for this module.
    pub fn hotswap_enabled(&self) -> bool {
        self.hotswap
    }

    /// Free memory allocated for code and data segments.
    ///
    /// # Safety
    ///
    /// Invalidates pointers retrieved from this module. Caller must ensure
    /// no JIT'd code is currently executing and no fn pointers will be
    /// called afterwards.
    pub unsafe fn free_memory(mut self) {
        unsafe { self.memory.free_memory() };
    }

    fn lookup_symbol(&self, name: &str) -> Option<*const u8> {
        match self.symbols.borrow_mut().entry(name.to_owned()) {
            std::collections::hash_map::Entry::Occupied(occ) => Some(occ.get().0),
            std::collections::hash_map::Entry::Vacant(vac) => {
                let ptr = self
                    .lookup_symbols
                    .iter()
                    .rev()
                    .find_map(|lookup| lookup(name));
                if let Some(ptr) = ptr {
                    vac.insert(SendWrapper(ptr));
                }
                ptr
            }
        }
    }

    fn get_address(&self, name: &ModuleRelocTarget) -> *const u8 {
        match name {
            ModuleRelocTarget::User { .. } => {
                let (name, linkage) = if ModuleDeclarations::is_function(name) {
                    let func_id = FuncId::from_name(name);
                    // In hotswap mode `compiled_functions[id].ptr` is the
                    // trampoline address; non-hotswap, it's the body. Either
                    // way that's the externally-visible entry callers use.
                    match &self.compiled_functions[func_id] {
                        Some(compiled) => return compiled.ptr(),
                        None => {
                            let decl = self.declarations.get_function_decl(func_id);
                            (&decl.name, decl.linkage)
                        }
                    }
                } else {
                    let data_id = DataId::from_name(name);
                    match &self.compiled_data_objects[data_id] {
                        Some(compiled) => return compiled.ptr(),
                        None => {
                            let decl = self.declarations.get_data_decl(data_id);
                            (&decl.name, decl.linkage)
                        }
                    }
                };
                let name = name
                    .as_ref()
                    .expect("anonymous symbol must be defined locally");
                if let Some(ptr) = self.lookup_symbol(name) {
                    ptr
                } else if linkage == Linkage::Preemptible {
                    0 as *const u8
                } else {
                    panic!("can't resolve symbol {name}");
                }
            }
            ModuleRelocTarget::LibCall(libcall) => {
                let sym = (self.libcall_names)(*libcall);
                self.lookup_symbol(&sym)
                    .unwrap_or_else(|| panic!("can't resolve libcall {sym}"))
            }
            ModuleRelocTarget::FunctionOffset(func_id, offset) => {
                match &self.compiled_functions[*func_id] {
                    Some(compiled) => return compiled.ptr().wrapping_add(*offset as usize),
                    None => todo!(),
                }
            }
            name => panic!("invalid name {name:?}"),
        }
    }

    /// Returns the address of a finalized function.
    pub fn get_finalized_function(&self, func_id: FuncId) -> *const u8 {
        let info = &self.compiled_functions[func_id];
        assert!(
            !self.functions_to_finalize.iter().any(|x| *x == func_id),
            "function not yet finalized"
        );
        info.as_ref()
            .expect("function must be compiled before it can be finalized")
            .ptr()
    }

    /// Returns the address and size of a finalized data object.
    pub fn get_finalized_data(&self, data_id: DataId) -> (*const u8, usize) {
        let info = &self.compiled_data_objects[data_id];
        assert!(
            !self.data_objects_to_finalize.iter().any(|x| *x == data_id),
            "data object not yet finalized"
        );
        let compiled = info
            .as_ref()
            .expect("data object must be compiled before it can be finalized");

        (compiled.ptr(), compiled.size())
    }

    /// Re-define a previously-defined function. Requires hotswap mode.
    ///
    /// Compiles the new body, allocates a fresh code page, applies relocations
    /// (callees resolve to existing trampolines, which never move), flips the
    /// page to RX with icache flush, and atomically stores the new body
    /// address into the side-table slot. All future calls through any
    /// trampoline pointing at this slot will reach the new body.
    ///
    /// Currently-executing frames continue running the old body until they
    /// return; the next call observes the new body. This is the well-known
    /// "stale-code on the stack" caveat shared with VS C++ EnC and Live++.
    ///
    /// Old body memory is not reclaimed (v0 design choice — see
    /// [`Self::retire_function`]).
    ///
    /// Returns the absolute address of the new body. The externally-visible
    /// function entry (returned by [`Self::get_finalized_function`]) is the
    /// trampoline and is unchanged across redefinitions.
    pub fn redefine_function(
        &mut self,
        func_id: FuncId,
        func: &ir::Function,
    ) -> ModuleResult<*const u8> {
        if !self.hotswap {
            return Err(ModuleError::Backend(anyhow::anyhow!(
                "redefine_function requires hotswap mode (use JITBuilder::with_hotswap(true))"
            )));
        }

        // Must already have an initial definition.
        if self.compiled_functions[func_id].is_none() {
            let decl = self.declarations.get_function_decl(func_id);
            return Err(ModuleError::Backend(anyhow::anyhow!(
                "redefine_function: {} was never defined",
                decl.linkage_name(func_id),
            )));
        }

        // Compile the new body with a fresh control plane and context.
        let mut ctx = cranelift_codegen::Context::new();
        ctx.func = func.clone();
        let mut ctrl_plane = ControlPlane::default();
        let res = ctx.compile(self.isa(), &mut ctrl_plane)?;
        let alignment = res.buffer.alignment as u64;
        let compiled_code = ctx.compiled_code().unwrap();

        let align = alignment
            .max(self.isa.function_alignment().minimum as u64)
            .max(self.isa.symbol_alignment());

        let relocs = compiled_code
            .buffer
            .relocs()
            .iter()
            .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &ctx.func, func_id))
            .collect();

        // Allocate the body in the code arena (RW, will be flipped to RX
        // when finalize runs).
        let body = CompiledBlob::new(
            &mut *self.memory,
            compiled_code.code_buffer(),
            align,
            relocs,
            JITMemoryKind::Executable,
        )?;

        // Apply relocations *now* (not deferred). All callee trampolines are
        // already finalized at the point a redefine is legal.
        body.perform_relocations(|name| self.get_address(name));

        let new_body_ptr = body.ptr();

        // Flip the new page to RX + icache flush + pipeline flush.
        let branch_protection = if cfg!(target_arch = "aarch64") && use_bti(&self.isa.isa_flags()) {
            BranchProtection::BTI
        } else {
            BranchProtection::None
        };
        self.memory.finalize(branch_protection)?;

        // Atomically publish the new body in the slot. Trampolines pointing
        // at this slot now route to the new body on next call.
        let side_table = self
            .side_table
            .as_ref()
            .expect("hotswap=true implies side_table is allocated");
        side_table.store(func_id.as_u32(), new_body_ptr as u64);

        // Track the new body (replaces the previous; old body is leaked,
        // see retire_function for v1 plan).
        self.hotswap_bodies[func_id] = Some(body);

        Ok(new_body_ptr)
    }

    /// Mark a function as retired. v0 documented no-op (memory is leaked
    /// until module drop). v1 will implement epoch-based reclamation.
    pub fn retire_function(&mut self, _func_id: FuncId) -> ModuleResult<()> {
        Ok(())
    }

    /// Finalize all defined functions and data objects.
    pub fn finalize_definitions(&mut self) -> ModuleResult<()> {
        for func_id in std::mem::take(&mut self.functions_to_finalize) {
            let decl = self.declarations.get_function_decl(func_id);
            assert!(decl.linkage.is_definable());

            // In hotswap mode the externally-visible CompiledBlob is a
            // standalone trampoline (no relocs); the body lives in
            // hotswap_bodies and carries the real relocs. Apply them.
            if self.hotswap {
                if let Some(body) = self.hotswap_bodies[func_id].as_ref() {
                    body.perform_relocations(|name| self.get_address(name));
                }
            } else {
                let body = self.compiled_functions[func_id]
                    .as_ref()
                    .expect("function must be compiled before it can be finalized");
                body.perform_relocations(|name| self.get_address(name));
            }
        }

        for data in std::mem::take(&mut self.data_objects_to_finalize) {
            let decl = self.declarations.get_data_decl(data);
            assert!(decl.linkage.is_definable());
            let data = self.compiled_data_objects[data]
                .as_ref()
                .expect("data object must be compiled before it can be finalized");
            data.perform_relocations(|name| self.get_address(name));
        }

        let branch_protection = if cfg!(target_arch = "aarch64") && use_bti(&self.isa.isa_flags()) {
            BranchProtection::BTI
        } else {
            BranchProtection::None
        };
        self.memory.finalize(branch_protection)?;

        Ok(())
    }
}

impl Module for JITModule {
    fn isa(&self) -> &dyn TargetIsa {
        &*self.isa
    }

    fn declarations(&self) -> &ModuleDeclarations {
        &self.declarations
    }

    fn declare_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        signature: &ir::Signature,
    ) -> ModuleResult<FuncId> {
        let (id, _linkage) = self
            .declarations
            .declare_function(name, linkage, signature)?;
        Ok(id)
    }

    fn declare_anonymous_function(&mut self, signature: &ir::Signature) -> ModuleResult<FuncId> {
        let id = self.declarations.declare_anonymous_function(signature)?;
        Ok(id)
    }

    fn declare_data(
        &mut self,
        name: &str,
        linkage: Linkage,
        writable: bool,
        tls: bool,
    ) -> ModuleResult<DataId> {
        assert!(!tls, "JIT doesn't yet support TLS");
        let (id, _linkage) = self
            .declarations
            .declare_data(name, linkage, writable, tls)?;
        Ok(id)
    }

    fn declare_anonymous_data(&mut self, writable: bool, tls: bool) -> ModuleResult<DataId> {
        assert!(!tls, "JIT doesn't yet support TLS");
        let id = self.declarations.declare_anonymous_data(writable, tls)?;
        Ok(id)
    }

    fn define_function_with_control_plane(
        &mut self,
        id: FuncId,
        ctx: &mut cranelift_codegen::Context,
        ctrl_plane: &mut ControlPlane,
    ) -> ModuleResult<()> {
        info!("defining function {}: {}", id, ctx.func.display());
        let decl = self.declarations.get_function_decl(id);
        if !decl.linkage.is_definable() {
            return Err(ModuleError::InvalidImportDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        if !self.compiled_functions[id].is_none() {
            return Err(ModuleError::DuplicateDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        let res = ctx.compile(self.isa(), ctrl_plane)?;
        let alignment = res.buffer.alignment as u64;
        let compiled_code = ctx.compiled_code().unwrap();

        let align = alignment
            .max(self.isa.function_alignment().minimum as u64)
            .max(self.isa.symbol_alignment());

        let relocs = compiled_code
            .buffer
            .relocs()
            .iter()
            .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &ctx.func, id))
            .collect();

        let body = CompiledBlob::new(
            &mut *self.memory,
            compiled_code.code_buffer(),
            align,
            relocs,
            JITMemoryKind::Executable,
        )?;

        if self.hotswap {
            // Store body addr in the side-table slot, allocate a fresh
            // trampoline that loads from that slot, and use the trampoline
            // as the externally-visible entry.
            let body_ptr = body.ptr() as u64;
            let st = self
                .side_table
                .as_ref()
                .expect("hotswap=true implies side_table is allocated");
            let slot_addr = st.slot_ptr(id.as_u32()) as u64;
            st.store(id.as_u32(), body_ptr);

            let tramp_bytes = trampoline::encode_trampoline(slot_addr);
            let tramp_blob = CompiledBlob::new(
                &mut *self.memory,
                &tramp_bytes,
                TRAMPOLINE_ALIGN,
                Vec::new(),
                JITMemoryKind::Executable,
            )?;

            self.compiled_functions[id] = Some(tramp_blob);
            self.hotswap_bodies[id] = Some(body);
        } else {
            self.compiled_functions[id] = Some(body);
        }

        self.functions_to_finalize.push(id);

        Ok(())
    }

    fn define_function_bytes(
        &mut self,
        id: FuncId,
        alignment: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> ModuleResult<()> {
        info!("defining function {id} with bytes");
        let decl = self.declarations.get_function_decl(id);
        if !decl.linkage.is_definable() {
            return Err(ModuleError::InvalidImportDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        if !self.compiled_functions[id].is_none() {
            return Err(ModuleError::DuplicateDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        let align = alignment
            .max(self.isa.function_alignment().minimum as u64)
            .max(self.isa.symbol_alignment());

        self.compiled_functions[id] = Some(CompiledBlob::new(
            &mut *self.memory,
            bytes,
            align,
            relocs.to_owned(),
            JITMemoryKind::Executable,
        )?);

        self.functions_to_finalize.push(id);

        Ok(())
    }

    fn define_data(&mut self, id: DataId, data: &DataDescription) -> ModuleResult<()> {
        let decl = self.declarations.get_data_decl(id);
        if !decl.linkage.is_definable() {
            return Err(ModuleError::InvalidImportDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        if !self.compiled_data_objects[id].is_none() {
            return Err(ModuleError::DuplicateDefinition(
                decl.linkage_name(id).into_owned(),
            ));
        }

        assert!(!decl.tls, "JIT doesn't yet support TLS");

        let &DataDescription {
            ref init,
            function_decls: _,
            data_decls: _,
            function_relocs: _,
            data_relocs: _,
            custom_segment_section: _,
            align,
            used: _,
        } = data;

        let (align, kind) = if decl.writable {
            (
                align.unwrap_or(WRITABLE_DATA_ALIGNMENT),
                JITMemoryKind::Writable,
            )
        } else {
            (
                align.unwrap_or(READONLY_DATA_ALIGNMENT),
                JITMemoryKind::ReadOnly,
            )
        };

        let pointer_reloc = match self.isa.triple().pointer_width().unwrap() {
            PointerWidth::U16 => panic!(),
            PointerWidth::U32 => Reloc::Abs4,
            PointerWidth::U64 => Reloc::Abs8,
        };
        let relocs = data.all_relocs(pointer_reloc).collect::<Vec<_>>();

        self.compiled_data_objects[id] = Some(match *init {
            Init::Uninitialized => panic!("data is not initialized yet"),
            Init::Zeros { size } => {
                CompiledBlob::new_zeroed(&mut *self.memory, size.max(1), align, relocs, kind)?
            }
            Init::Bytes { ref contents } => CompiledBlob::new(
                &mut *self.memory,
                if contents.is_empty() {
                    &[0]
                } else {
                    &contents[..]
                },
                align,
                relocs,
                kind,
            )?,
        });

        self.data_objects_to_finalize.push(id);

        Ok(())
    }
}

#[cfg(not(windows))]
pub(crate) fn lookup_with_dlsym(name: &str) -> Option<*const u8> {
    let c_str = CString::new(name).unwrap();
    let c_str_ptr = c_str.as_ptr();
    let sym = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_str_ptr) };
    if sym.is_null() {
        None
    } else {
        Some(sym as *const u8)
    }
}

#[cfg(windows)]
pub(crate) fn lookup_with_dlsym(name: &str) -> Option<*const u8> {
    use std::os::windows::io::RawHandle;
    use std::ptr;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader;

    const UCRTBASE: &[u8] = b"ucrtbase.dll\0";

    let c_str = CString::new(name).unwrap();
    let c_str_ptr = c_str.as_ptr();

    unsafe {
        let handles = [
            ptr::null_mut(),
            LibraryLoader::GetModuleHandleA(UCRTBASE.as_ptr()) as RawHandle,
        ];

        for handle in &handles {
            let addr = LibraryLoader::GetProcAddress(*handle as HMODULE, c_str_ptr.cast());
            match addr {
                None => continue,
                Some(addr) => return Some(addr as *const u8),
            }
        }

        None
    }
}

fn use_bti(isa_flags: &Vec<settings::Value>) -> bool {
    isa_flags
        .iter()
        .find(|&f| f.name == "use_bti")
        .map_or(false, |f| f.as_bool().unwrap_or(false))
}

const _ASSERT_JIT_MODULE_IS_SEND: () = {
    const fn assert_is_send<T: Send>() {}
    assert_is_send::<JITModule>();
};
