//! Builder for [`crate::JITModule`].

use crate::JITModule;
use crate::memory::JITMemoryProvider;
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::Configurable;
use cranelift_codegen::{ir, settings};
use cranelift_module::ModuleResult;
use std::collections::HashMap;

/// Builder for [`JITModule`].
pub struct JITBuilder {
    pub(crate) isa: OwnedTargetIsa,
    pub(crate) symbols: HashMap<String, SendWrapper<*const u8>>,
    pub(crate) lookup_symbols: Vec<Box<dyn Fn(&str) -> Option<*const u8> + Send>>,
    pub(crate) libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
    pub(crate) memory: Option<Box<dyn JITMemoryProvider + Send>>,
    pub(crate) hotswap: bool,
}

/// A wrapper that impls Send for the contents.
///
/// SAFETY: Must only be used for types where Send is sound for the wrapped value.
#[derive(Copy, Clone)]
pub(crate) struct SendWrapper<T>(pub(crate) T);
unsafe impl<T> Send for SendWrapper<T> {}

impl JITBuilder {
    /// Create a new [`JITBuilder`] using the host as the target.
    pub fn new(
        libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
    ) -> ModuleResult<Self> {
        Self::with_flags(&[], libcall_names)
    }

    /// Create a new [`JITBuilder`] with the given codegen flags, using the host as the target.
    pub fn with_flags(
        flags: &[(&str, &str)],
        libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
    ) -> ModuleResult<Self> {
        let mut flag_builder = settings::builder();
        for (name, value) in flags {
            flag_builder.set(name, value)?;
        }
        flag_builder.set("use_colocated_libcalls", "false").unwrap();
        flag_builder.set("is_pic", "false").unwrap();
        let isa_builder = cranelift_native::builder().unwrap_or_else(|msg| {
            panic!("host machine is not supported: {msg}");
        });
        let isa = isa_builder.finish(settings::Flags::new(flag_builder))?;
        Ok(Self::with_isa(isa, libcall_names))
    }

    /// Create a new [`JITBuilder`] with an arbitrary target ISA. Useful for testing.
    pub fn with_isa(
        isa: OwnedTargetIsa,
        libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
    ) -> Self {
        let symbols = HashMap::new();
        let lookup_symbols = vec![Box::new(crate::module::lookup_with_dlsym) as Box<_>];
        Self {
            isa,
            symbols,
            lookup_symbols,
            libcall_names,
            memory: None,
            hotswap: false,
        }
    }

    /// Enable hotswap. v0: this is a no-op flag — the module is constructed
    /// in non-hotswap mode regardless. Tasks #13/#14 wire this up.
    pub fn with_hotswap(mut self, enabled: bool) -> Self {
        self.hotswap = enabled;
        self
    }

    /// Define a symbol in the internal symbol table.
    pub fn symbol<K>(&mut self, name: K, ptr: *const u8) -> &mut Self
    where
        K: Into<String>,
    {
        self.symbols.insert(name.into(), SendWrapper(ptr));
        self
    }

    /// Define multiple symbols in the internal symbol table.
    pub fn symbols<It, K>(&mut self, symbols: It) -> &mut Self
    where
        It: IntoIterator<Item = (K, *const u8)>,
        K: Into<String>,
    {
        for (name, ptr) in symbols {
            self.symbols.insert(name.into(), SendWrapper(ptr));
        }
        self
    }

    /// Add a symbol lookup fn used as a fallback when the internal symbol table doesn't contain a name.
    pub fn symbol_lookup_fn(
        &mut self,
        symbol_lookup_fn: Box<dyn Fn(&str) -> Option<*const u8> + Send>,
    ) -> &mut Self {
        self.lookup_symbols.push(symbol_lookup_fn);
        self
    }

    /// Set the memory provider for the module. Defaults to [`crate::SystemMemoryProvider`].
    pub fn memory_provider(&mut self, provider: Box<dyn JITMemoryProvider + Send>) -> &mut Self {
        self.memory = Some(provider);
        self
    }

    /// Finish the builder and produce a [`JITModule`].
    pub fn finish(self) -> JITModule {
        JITModule::new(self)
    }
}
