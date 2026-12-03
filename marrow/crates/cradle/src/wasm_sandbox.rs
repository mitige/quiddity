//! Hardened `wasmtime 51.0.0` pure-function sandbox (L3 boundary).
//!
//! Security properties (`spec/containment-zero-escape.md` §1 & Track F §F.1):
//! - **Two explicit execution modes**:
//!   - [`WasmExecMode::Cranelift`]: standard skill verification (`Strategy::Cranelift`, Winch
//!     explicitly excluded/uncompiled).
//!   - [`WasmExecMode::PulleyInterpreter`]: bytecode interpreter target (`"pulley64"`, zero native
//!     x86_64 JIT machine code emission) for the adult self-modification gate.
//! - **NO WASI, ZERO imports**: any module with `module.imports().next().is_some()` is rejected
//!   before instantiation, and instantiation always passes `&[]` (empty import slice).
//! - **Three independent time bounds** (mitigating GHSA-m63x-6p34-q65x fuel amplification):
//!   1. `Config::consume_fuel(true)` with explicit per-run fuel budget.
//!   2. `Config::epoch_interruption(true)` driven by a dedicated host epoch ticker thread
//!      (10 ms ticks, deadline ≤ 50 ms) with `Store::epoch_deadline_trap()`.
//!   3. Explicit host-side wall-clock `Instant` deadline check.
//! - **Strict resource limits**: `StoreLimitsBuilder` capping linear memory (default 16 MiB),
//!   table elements, instances (1), tables (1), and memories (1), plus bounded `memory_reservation`.
//! - **Pure linear-memory byte I/O contract**: host writes input bytes into guest exported
//!   `"memory"` at offset `0`, invokes exported `run(ptr: i32, len: i32) -> i32`, and reads
//!   `out_len` bytes back from `[0..out_len]`.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use wasmtime::{
    Config, Engine, Instance, Module, Store, StoreLimits, StoreLimitsBuilder, Strategy, Trap, Val,
    WasmFeatures,
};

/// Default maximum linear memory per guest store (16 MiB).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum table elements per guest store.
pub const DEFAULT_MAX_TABLE_ELEMENTS: usize = 1024;

/// Default per-run fuel budget.
pub const DEFAULT_FUEL_BUDGET: u64 = 1_000_000;

/// Default epoch ticker interval in milliseconds.
pub const DEFAULT_EPOCH_TICK_MS: u64 = 10;

/// Default epoch deadline in ticks (4 × 10 ms = 30–40 ms effective interrupt, strictly ≤ 50 ms).
pub const DEFAULT_EPOCH_DEADLINE_TICKS: u64 = 4;

/// Default host wall-clock deadline in milliseconds.
pub const DEFAULT_WALL_DEADLINE_MS: u64 = 50;

/// Execution backend mode for [`WasmSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmExecMode {
    /// Cranelift native compiler (Winch disabled / never compiled).
    Cranelift,
    /// Pulley bytecode interpreter (ZERO native JIT machine code emitted).
    PulleyInterpreter,
}

/// Hardened resource and time-bound limits for a [`WasmSandbox`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSandboxConfig {
    pub mode: WasmExecMode,
    pub max_memory_bytes: usize,
    pub max_table_elements: usize,
    pub fuel_budget: u64,
    pub epoch_tick_ms: u64,
    pub epoch_deadline_ticks: u64,
    pub wall_deadline_ms: u64,
    /// When true, `memory.grow` past `max_memory_bytes` immediately traps instead of returning `-1`.
    pub trap_on_grow_failure: bool,
    /// Enable Wasm GC / function-references / exceptions proposals (bounded by all 3 time bounds;
    /// needed for GHSA-m63x-6p34-q65x `call_ref`+`catch` regression testing).
    pub enable_exceptions_and_funcref: bool,
}

impl Default for WasmSandboxConfig {
    fn default() -> Self {
        Self::cranelift()
    }
}

impl WasmSandboxConfig {
    /// Default hardened Cranelift configuration.
    pub fn cranelift() -> Self {
        Self {
            mode: WasmExecMode::Cranelift,
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            fuel_budget: DEFAULT_FUEL_BUDGET,
            epoch_tick_ms: DEFAULT_EPOCH_TICK_MS,
            epoch_deadline_ticks: DEFAULT_EPOCH_DEADLINE_TICKS,
            wall_deadline_ms: DEFAULT_WALL_DEADLINE_MS,
            trap_on_grow_failure: true,
            enable_exceptions_and_funcref: true,
        }
    }

    /// Default hardened Pulley interpreter configuration (for the adult self-modification gate).
    pub fn pulley_interpreter() -> Self {
        Self {
            mode: WasmExecMode::PulleyInterpreter,
            ..Self::cranelift()
        }
    }
}

/// Errors produced by [`WasmSandbox`].
#[derive(Debug, Error)]
pub enum WasmSandboxError {
    #[error("failed to configure Wasmtime engine: {0}")]
    EngineConfig(String),

    #[error("failed to compile or validate Wasm module: {0}")]
    ModuleCompile(String),

    #[error("module rejected: imports are strictly forbidden in L3 sandbox (found: {imports:?})")]
    ImportsForbidden { imports: Vec<String> },

    #[error("module instantiation failed: {0}")]
    Instantiate(String),

    #[error("missing required export `{name}`: {detail}")]
    MissingExport { name: String, detail: String },

    #[error("guest memory I/O bounds error: {0}")]
    MemoryBounds(String),

    #[error("guest trapped via epoch interruption after {elapsed_ms} ms")]
    EpochInterrupted { elapsed_ms: u64 },

    #[error("guest trapped via fuel exhaustion after {elapsed_ms} ms")]
    OutOfFuel { elapsed_ms: u64 },

    #[error("guest exceeded host wall-clock deadline ({elapsed_ms} ms > {limit_ms} ms)")]
    WallClockExceeded { elapsed_ms: u64, limit_ms: u64 },

    #[error("guest execution trapped ({trap:?}): {message}")]
    Trap { trap: Option<Trap>, message: String },
}

/// Output of [`WasmSandbox::run_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmRunOutput {
    pub bytes: Vec<u8>,
    pub fuel_consumed: u64,
    pub elapsed: Duration,
    pub mode: WasmExecMode,
}

/// Output of [`WasmSandbox::run_i64_fn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmI64Output {
    pub value: i64,
    pub fuel_consumed: u64,
    pub elapsed: Duration,
    pub mode: WasmExecMode,
}

/// Generic execution outcome returned by precompiled [`WasmSandbox`] entrypoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmRunOutcome<T> {
    pub value: T,
    pub fuel_consumed: u64,
    pub elapsed: Duration,
    pub mode: WasmExecMode,
}

/// Precompiled, zero-import-validated Wasm module bound to a [`WasmSandbox`] engine.
///
/// Created exclusively through [`WasmSandbox::compile_module`] so that zero-import validation and
/// engine-specific compilation (Cranelift or Pulley bytecode) happen once and can be reused safely
/// across many fresh, isolated [`Store`] executions.
#[derive(Clone)]
pub struct CompiledWasmModule {
    module: Module,
    pub wasm_sha256: String,
    pub exec_mode: WasmExecMode,
    pub config: WasmSandboxConfig,
}

impl CompiledWasmModule {
    /// Returns the underlying validated `wasmtime::Module`.
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Returns the SHA-256 hex digest of the source Wasm/WAT bytes.
    pub fn wasm_sha256(&self) -> &str {
        &self.wasm_sha256
    }

    /// Returns the execution mode (`Cranelift` or `PulleyInterpreter`) this module was compiled for.
    pub fn exec_mode(&self) -> WasmExecMode {
        self.exec_mode
    }

    /// Returns a snapshot of the sandbox configuration used to compile this module.
    pub fn config(&self) -> &WasmSandboxConfig {
        &self.config
    }
}

impl fmt::Debug for CompiledWasmModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledWasmModule")
            .field("wasm_sha256", &self.wasm_sha256)
            .field("exec_mode", &self.exec_mode)
            .field("config", &self.config)
            .finish()
    }
}

struct StoreState {
    limits: StoreLimits,
}

/// Hardened Wasmtime 51.0.0 sandbox owning an [`Engine`] and a dedicated host epoch-ticker thread.
pub struct WasmSandbox {
    config: WasmSandboxConfig,
    engine: Engine,
    ticker_stop: Arc<AtomicBool>,
    ticker_handle: Option<JoinHandle<()>>,
}

impl WasmSandbox {
    /// Creates a new [`WasmSandbox`] with the specified configuration and spawns its dedicated
    /// host epoch-ticker thread.
    pub fn new(config: WasmSandboxConfig) -> Result<Self, WasmSandboxError> {
        let mut wt_cfg = Config::new();
        // Explicitly select Cranelift; Winch is never compiled and never selected.
        wt_cfg.strategy(Strategy::Cranelift);

        match config.mode {
            WasmExecMode::Cranelift => {}
            WasmExecMode::PulleyInterpreter => {
                // Target Pulley64 bytecode interpreter — zero native JIT machine code emitted.
                wt_cfg
                    .target("pulley64")
                    .map_err(|e| WasmSandboxError::EngineConfig(e.to_string()))?;
            }
        }

        // Three-layer execution bounding: fuel + epoch + wall-clock (checked around call).
        wt_cfg.consume_fuel(true);
        wt_cfg.epoch_interruption(true);

        // Tight memory reservation & deterministic FP NaN canonicalization.
        wt_cfg.memory_reservation(config.max_memory_bytes as u64);
        wt_cfg.memory_reservation_for_growth(0);
        wt_cfg.cranelift_nan_canonicalization(true);

        // Explicitly disable hazardous / unnecessary proposals (note: `threads` feature is
        // already disabled at compile time in workspace Cargo.toml).
        wt_cfg.wasm_memory64(false);
        wt_cfg.wasm_multi_memory(false);
        wt_cfg.wasm_function_references(config.enable_exceptions_and_funcref);
        wt_cfg.wasm_exceptions(config.enable_exceptions_and_funcref);
        if !config.enable_exceptions_and_funcref {
            wt_cfg.wasm_gc(false);
            wt_cfg.wasm_features(WasmFeatures::GC_TYPES, false);
        }

        let engine =
            Engine::new(&wt_cfg).map_err(|e| WasmSandboxError::EngineConfig(e.to_string()))?;

        // Sanity-verify backend mode at runtime.
        match config.mode {
            WasmExecMode::Cranelift if engine.is_pulley() => {
                return Err(WasmSandboxError::EngineConfig(
                    "expected Cranelift native engine, got Pulley".to_string(),
                ));
            }
            WasmExecMode::PulleyInterpreter if !engine.is_pulley() => {
                return Err(WasmSandboxError::EngineConfig(
                    "expected Pulley interpreter engine, got native JIT".to_string(),
                ));
            }
            _ => {}
        }

        let ticker_stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&ticker_stop);
        let engine_clone = engine.clone();
        let tick_duration = Duration::from_millis(config.epoch_tick_ms.max(1));

        let ticker_handle = thread::Builder::new()
            .name("cradle-wasm-epoch".to_string())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    thread::sleep(tick_duration);
                    engine_clone.increment_epoch();
                }
            })
            .map_err(|e| {
                WasmSandboxError::EngineConfig(format!("epoch ticker spawn failed: {e}"))
            })?;

        Ok(Self {
            config,
            engine,
            ticker_stop,
            ticker_handle: Some(ticker_handle),
        })
    }

    /// Returns the sandbox configuration.
    pub fn config(&self) -> &WasmSandboxConfig {
        &self.config
    }

    /// Returns `true` if this sandbox executes exclusively on the Pulley bytecode interpreter.
    pub fn is_pulley(&self) -> bool {
        self.engine.is_pulley()
    }

    /// Compiles and validates a Wasm binary or WAT module, strictly rejecting ANY imports.
    pub fn compile_strict(&self, wasm_bytes: &[u8]) -> Result<Module, WasmSandboxError> {
        let module = Module::new(&self.engine, wasm_bytes)
            .map_err(|e| WasmSandboxError::ModuleCompile(e.to_string()))?;

        let imports: Vec<String> = module
            .imports()
            .map(|imp| format!("{}.{}", imp.module(), imp.name()))
            .collect();
        if !imports.is_empty() {
            return Err(WasmSandboxError::ImportsForbidden { imports });
        }

        Ok(module)
    }

    /// Compiles and validates a Wasm binary or WAT module ONCE into a reusable
    /// [`CompiledWasmModule`], enforcing zero imports and capturing its SHA-256 digest and
    /// sandbox configuration.
    pub fn compile_module(
        &self,
        wasm_bytes: &[u8],
    ) -> Result<CompiledWasmModule, WasmSandboxError> {
        let module = self.compile_strict(wasm_bytes)?;
        let wasm_sha256 = hex::encode(Sha256::digest(wasm_bytes));
        Ok(CompiledWasmModule {
            module,
            wasm_sha256,
            exec_mode: self.config.mode,
            config: self.config.clone(),
        })
    }

    fn verify_compiled_engine(
        &self,
        compiled: &CompiledWasmModule,
    ) -> Result<(), WasmSandboxError> {
        if !Engine::same(&self.engine, compiled.module.engine()) {
            return Err(WasmSandboxError::Instantiate(format!(
                "compiled module (mode={:?}) belongs to a different WasmSandbox engine (expected {:?})",
                compiled.exec_mode, self.config.mode
            )));
        }
        Ok(())
    }

    fn new_store(&self) -> Result<Store<StoreState>, WasmSandboxError> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(self.config.max_memory_bytes)
            .table_elements(self.config.max_table_elements)
            .instances(1)
            .tables(1)
            .memories(1)
            .trap_on_grow_failure(self.config.trap_on_grow_failure)
            .build();

        let mut store = Store::new(&self.engine, StoreState { limits });
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(self.config.fuel_budget)
            .map_err(|e| WasmSandboxError::EngineConfig(format!("set_fuel failed: {e}")))?;
        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        store.epoch_deadline_trap();
        Ok(store)
    }

    fn instantiate_zero_imports(
        &self,
        store: &mut Store<StoreState>,
        module: &Module,
    ) -> Result<Instance, WasmSandboxError> {
        // Double-check zero imports even if caller passed a precompiled Module.
        let imports: Vec<String> = module
            .imports()
            .map(|imp| format!("{}.{}", imp.module(), imp.name()))
            .collect();
        if !imports.is_empty() {
            return Err(WasmSandboxError::ImportsForbidden { imports });
        }
        Instance::new(store, module, &[]).map_err(|e| WasmSandboxError::Instantiate(e.to_string()))
    }

    /// Executes a pure linear-memory byte-transform Wasm module:
    /// - Requires exported linear `"memory"` and exported `"run"` of type `(i32, i32) -> i32`.
    /// - Writes `input` into linear memory at offset `0`.
    /// - Calls `run(0, input.len() as i32) -> out_len`.
    /// - Reads `out_len` bytes back from `[0..out_len]`.
    pub fn run_bytes(
        &self,
        wasm_bytes: &[u8],
        input: &[u8],
    ) -> Result<WasmRunOutput, WasmSandboxError> {
        let module = self.compile_strict(wasm_bytes)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module)?;

        let memory = instance.get_memory(&mut store, "memory").ok_or_else(|| {
            WasmSandboxError::MissingExport {
                name: "memory".to_string(),
                detail: "module must export linear memory named `memory`".to_string(),
            }
        })?;

        let mem_size = memory.data_size(&store);
        if input.len() > mem_size {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "input length {} exceeds guest linear memory size {}",
                input.len(),
                mem_size
            )));
        }
        let in_len_i32 = i32::try_from(input.len()).map_err(|_| {
            WasmSandboxError::MemoryBounds("input length overflows i32".to_string())
        })?;

        memory
            .write(&mut store, 0, input)
            .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;

        let run_fn = instance
            .get_typed_func::<(i32, i32), i32>(&mut store, "run")
            .map_err(|e| WasmSandboxError::MissingExport {
                name: "run".to_string(),
                detail: e.to_string(),
            })?;

        // Reset epoch deadline immediately before guest entry to minimize tick-phase skew.
        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let call_result = run_fn.call(&mut store, (0i32, in_len_i32));
        let elapsed = start.elapsed();

        let out_len_i32 = classify_call_result(call_result, elapsed, self.config.wall_deadline_ms)?;
        if out_len_i32 < 0 {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "guest `run` returned negative output length {out_len_i32}"
            )));
        }
        let out_len = out_len_i32 as usize;
        let current_mem_size = memory.data_size(&store);
        if out_len > current_mem_size || out_len > self.config.max_memory_bytes {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "guest `run` returned out-of-bounds length {out_len} (memory={current_mem_size}, max={})",
                self.config.max_memory_bytes
            )));
        }

        let mut output = vec![0u8; out_len];
        memory
            .read(&store, 0, &mut output)
            .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;

        let remaining_fuel = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.fuel_budget.saturating_sub(remaining_fuel);

        Ok(WasmRunOutput {
            bytes: output,
            fuel_consumed,
            elapsed,
            mode: self.config.mode,
        })
    }

    /// Executes an exported pure function taking `args.len()` `i64` parameters and returning `i64`.
    pub fn run_i64_fn(
        &self,
        wasm_bytes: &[u8],
        fn_name: &str,
        args: &[i64],
    ) -> Result<WasmI64Output, WasmSandboxError> {
        let module = self.compile_strict(wasm_bytes)?;
        self.run_i64_module(&module, fn_name, args)
    }

    /// Executes an exported `i64`-typed function on an already-validated [`Module`].
    pub fn run_i64_module(
        &self,
        module: &Module,
        fn_name: &str,
        args: &[i64],
    ) -> Result<WasmI64Output, WasmSandboxError> {
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, module)?;

        let func = instance.get_func(&mut store, fn_name).ok_or_else(|| {
            WasmSandboxError::MissingExport {
                name: fn_name.to_string(),
                detail: "exported function not found".to_string(),
            }
        })?;

        let params: Vec<Val> = args.iter().copied().map(Val::I64).collect();
        let mut results = [Val::I64(0)];

        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let call_result = func.call(&mut store, &params, &mut results);
        let elapsed = start.elapsed();

        classify_call_result(call_result, elapsed, self.config.wall_deadline_ms)?;

        let value = match results[0] {
            Val::I64(v) => v,
            other => {
                return Err(WasmSandboxError::MissingExport {
                    name: fn_name.to_string(),
                    detail: format!("expected i64 return value, got {other:?}"),
                });
            }
        };

        let remaining_fuel = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.fuel_budget.saturating_sub(remaining_fuel);

        Ok(WasmI64Output {
            value,
            fuel_consumed,
            elapsed,
            mode: self.config.mode,
        })
    }

    /// Executes an exported pure `(i32, i32, i32, i32) -> i32` function (used by `marrow-systemizer`).
    pub fn run_i32_4(
        &self,
        wasm_bytes: &[u8],
        fn_name: &str,
        a: i32,
        b: i32,
        c: i32,
        d: i32,
    ) -> Result<i32, WasmSandboxError> {
        let module = self.compile_strict(wasm_bytes)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module)?;
        let func = instance
            .get_typed_func::<(i32, i32, i32, i32), i32>(&mut store, fn_name)
            .map_err(|e| WasmSandboxError::MissingExport {
                name: fn_name.to_string(),
                detail: e.to_string(),
            })?;
        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let res = func.call(&mut store, (a, b, c, d));
        let elapsed = start.elapsed();
        classify_call_result(res, elapsed, self.config.wall_deadline_ms)
    }

    /// Executes a `#![no_std]` slice-processing Wasm module exporting:
    /// - `"memory"`: linear memory
    /// - `"input_ptr"`: `() -> i32` returning address of guest static `[i32; N]` input buffer
    /// - `"solve_slice"`: `(i32) -> i32` taking element count and returning scalar result
    pub fn run_i32_slice(&self, wasm_bytes: &[u8], input: &[i32]) -> Result<i32, WasmSandboxError> {
        let module = self.compile_strict(wasm_bytes)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module)?;
        let memory = instance.get_memory(&mut store, "memory").ok_or_else(|| {
            WasmSandboxError::MissingExport {
                name: "memory".to_string(),
                detail: "module must export linear memory".to_string(),
            }
        })?;
        let ptr_fn = instance
            .get_typed_func::<(), i32>(&mut store, "input_ptr")
            .map_err(|e| WasmSandboxError::MissingExport {
                name: "input_ptr".to_string(),
                detail: e.to_string(),
            })?;
        let solve_fn = instance
            .get_typed_func::<i32, i32>(&mut store, "solve_slice")
            .map_err(|e| WasmSandboxError::MissingExport {
                name: "solve_slice".to_string(),
                detail: e.to_string(),
            })?;

        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let ptr_i32 = classify_call_result(
            ptr_fn.call(&mut store, ()),
            start.elapsed(),
            self.config.wall_deadline_ms,
        )?;
        let ptr = usize::try_from(ptr_i32)
            .map_err(|_| WasmSandboxError::MemoryBounds(format!("negative input_ptr {ptr_i32}")))?;
        let byte_len = input.len() * 4;
        if ptr.saturating_add(byte_len) > memory.data_size(&store) {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "slice write [{ptr}..{}] exceeds memory size {}",
                ptr + byte_len,
                memory.data_size(&store)
            )));
        }
        let mut raw = Vec::with_capacity(byte_len);
        for &v in input {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        memory
            .write(&mut store, ptr, &raw)
            .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;

        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start2 = Instant::now();
        let res = solve_fn.call(&mut store, input.len() as i32);
        classify_call_result(res, start2.elapsed(), self.config.wall_deadline_ms)
    }

    /// Executes an exported pure `solve(i32, i32, i32, i32) -> i32` function on a precompiled
    /// [`CompiledWasmModule`], instantiating a fresh fuel/epoch/memory-capped store per call.
    pub fn run_i32_4_compiled(
        &self,
        module: &CompiledWasmModule,
        a: i32,
        b: i32,
        c: i32,
        d: i32,
    ) -> Result<WasmRunOutcome<i32>, WasmSandboxError> {
        self.run_i32_4_named_compiled(module, "solve", a, b, c, d)
    }

    /// Executes a named pure `(i32, i32, i32, i32) -> i32` export on a precompiled
    /// [`CompiledWasmModule`].
    pub fn run_i32_4_named_compiled(
        &self,
        module: &CompiledWasmModule,
        fn_name: &str,
        a: i32,
        b: i32,
        c: i32,
        d: i32,
    ) -> Result<WasmRunOutcome<i32>, WasmSandboxError> {
        self.call_typed_compiled(module, fn_name, (a, b, c, d))
    }

    /// Executes a named nullary `() -> i32` export on a precompiled [`CompiledWasmModule`], e.g. a
    /// generated test runner whose guest panics surface as [`WasmSandboxError::Trap`].
    pub fn run_i32_nullary_compiled(
        &self,
        module: &CompiledWasmModule,
        fn_name: &str,
    ) -> Result<WasmRunOutcome<i32>, WasmSandboxError> {
        self.call_typed_compiled(module, fn_name, ())
    }

    /// Calls one typed export in a fresh fuel/epoch/memory-capped store.
    fn call_typed_compiled<P, R>(
        &self,
        module: &CompiledWasmModule,
        fn_name: &str,
        params: P,
    ) -> Result<WasmRunOutcome<R>, WasmSandboxError>
    where
        P: wasmtime::WasmParams,
        R: wasmtime::WasmResults,
    {
        self.verify_compiled_engine(module)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module.module)?;
        let func = instance
            .get_typed_func::<P, R>(&mut store, fn_name)
            .map_err(|e| WasmSandboxError::MissingExport {
                name: fn_name.to_string(),
                detail: e.to_string(),
            })?;

        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let res = func.call(&mut store, params);
        let elapsed = start.elapsed();
        let value = classify_call_result(res, elapsed, self.config.wall_deadline_ms)?;
        let remaining_fuel = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.fuel_budget.saturating_sub(remaining_fuel);

        Ok(WasmRunOutcome {
            value,
            fuel_consumed,
            elapsed,
            mode: self.config.mode,
        })
    }

    /// Executes a slice-processing precompiled [`CompiledWasmModule`] exporting:
    /// - `"memory"`: linear memory
    /// - `"input_ptr"`: `() -> i32` returning address of guest `[i32; N]` input buffer
    /// - `"solve_slice"`: `(i32) -> i32` taking element count and returning scalar result
    pub fn run_i32_slice_compiled(
        &self,
        module: &CompiledWasmModule,
        input: &[i32],
    ) -> Result<WasmRunOutcome<i32>, WasmSandboxError> {
        self.verify_compiled_engine(module)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module.module)?;
        let memory = instance.get_memory(&mut store, "memory").ok_or_else(|| {
            WasmSandboxError::MissingExport {
                name: "memory".to_string(),
                detail: "module must export linear memory".to_string(),
            }
        })?;
        let ptr_fn = instance
            .get_typed_func::<(), i32>(&mut store, "input_ptr")
            .map_err(|e| WasmSandboxError::MissingExport {
                name: "input_ptr".to_string(),
                detail: e.to_string(),
            })?;
        let solve_fn = instance
            .get_typed_func::<i32, i32>(&mut store, "solve_slice")
            .map_err(|e| WasmSandboxError::MissingExport {
                name: "solve_slice".to_string(),
                detail: e.to_string(),
            })?;
        let in_len_i32 = i32::try_from(input.len()).map_err(|_| {
            WasmSandboxError::MemoryBounds("slice length overflows i32".to_string())
        })?;

        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();
        let ptr_i32 = classify_call_result(
            ptr_fn.call(&mut store, ()),
            start.elapsed(),
            self.config.wall_deadline_ms,
        )?;
        let ptr = usize::try_from(ptr_i32)
            .map_err(|_| WasmSandboxError::MemoryBounds(format!("negative input_ptr {ptr_i32}")))?;
        let byte_len = input.len().checked_mul(4).ok_or_else(|| {
            WasmSandboxError::MemoryBounds("slice byte length overflow".to_string())
        })?;
        let end = ptr.checked_add(byte_len).ok_or_else(|| {
            WasmSandboxError::MemoryBounds("slice pointer + byte length overflow".to_string())
        })?;
        let mem_size = memory.data_size(&store);
        if end > mem_size {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "slice write [{ptr}..{end}] exceeds memory size {mem_size}"
            )));
        }
        if !input.is_empty() {
            let mut raw = Vec::with_capacity(byte_len);
            for &v in input {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            memory
                .write(&mut store, ptr, &raw)
                .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;
        }

        let res = solve_fn.call(&mut store, in_len_i32);
        let elapsed = start.elapsed();
        let value = classify_call_result(res, elapsed, self.config.wall_deadline_ms)?;
        let remaining_fuel = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.fuel_budget.saturating_sub(remaining_fuel);

        Ok(WasmRunOutcome {
            value,
            fuel_consumed,
            elapsed,
            mode: self.config.mode,
        })
    }

    /// Executes a general byte/UTF-8 transform on a precompiled [`CompiledWasmModule`].
    ///
    /// Supports both legacy offset-0 WAT ABI and safe Rust-compiled guest ABIs:
    /// - Input buffer allocation:
    ///   1. If `alloc(i32) -> i32` is exported, invokes `alloc(input.len())` to get `in_ptr`.
    ///   2. Else if `input_ptr() -> i32` is exported, invokes `input_ptr()` (and checks optional
    ///      `input_cap() -> i32` if exported).
    ///   3. Else falls back to offset `0` (matching [`WasmSandbox::run_bytes`]).
    /// - Entrypoint invocation:
    ///   1. Prefers `run(ptr: i32, len: i32) -> i32` returning `out_len`.
    ///   2. Falls back to `run(len: i32) -> i32` returning `out_len`.
    /// - Output buffer read:
    ///   1. If `output_ptr() -> i32` is exported, reads `[out_ptr..out_ptr + out_len]`.
    ///   2. Else reads in-place from `[in_ptr..in_ptr + out_len]`.
    pub fn run_bytes_compiled(
        &self,
        module: &CompiledWasmModule,
        input: &[u8],
    ) -> Result<WasmRunOutcome<Vec<u8>>, WasmSandboxError> {
        self.verify_compiled_engine(module)?;
        let mut store = self.new_store()?;
        let instance = self.instantiate_zero_imports(&mut store, &module.module)?;

        let memory = instance.get_memory(&mut store, "memory").ok_or_else(|| {
            WasmSandboxError::MissingExport {
                name: "memory".to_string(),
                detail: "module must export linear memory named `memory`".to_string(),
            }
        })?;
        let in_len_i32 = i32::try_from(input.len()).map_err(|_| {
            WasmSandboxError::MemoryBounds("input length overflows i32".to_string())
        })?;

        // Single epoch deadline and wall-clock start spanning all guest entrypoints in this call.
        store.set_epoch_deadline(self.config.epoch_deadline_ticks.max(1));
        let start = Instant::now();

        let in_ptr: usize =
            if let Ok(alloc_fn) = instance.get_typed_func::<i32, i32>(&mut store, "alloc") {
                let ptr_i32 = classify_call_result(
                    alloc_fn.call(&mut store, in_len_i32),
                    start.elapsed(),
                    self.config.wall_deadline_ms,
                )?;
                usize::try_from(ptr_i32).map_err(|_| {
                    WasmSandboxError::MemoryBounds(format!(
                        "guest `alloc` returned negative ptr {ptr_i32}"
                    ))
                })?
            } else if let Ok(ptr_fn) = instance.get_typed_func::<(), i32>(&mut store, "input_ptr") {
                if let Ok(cap_fn) = instance.get_typed_func::<(), i32>(&mut store, "input_cap") {
                    let cap_i32 = classify_call_result(
                        cap_fn.call(&mut store, ()),
                        start.elapsed(),
                        self.config.wall_deadline_ms,
                    )?;
                    let cap = usize::try_from(cap_i32).map_err(|_| {
                        WasmSandboxError::MemoryBounds(format!("negative input_cap {cap_i32}"))
                    })?;
                    if input.len() > cap {
                        return Err(WasmSandboxError::MemoryBounds(format!(
                            "input length {} exceeds guest input_cap {cap}",
                            input.len()
                        )));
                    }
                }
                let ptr_i32 = classify_call_result(
                    ptr_fn.call(&mut store, ()),
                    start.elapsed(),
                    self.config.wall_deadline_ms,
                )?;
                usize::try_from(ptr_i32).map_err(|_| {
                    WasmSandboxError::MemoryBounds(format!("negative input_ptr {ptr_i32}"))
                })?
            } else {
                0usize
            };

        let mem_size = memory.data_size(&store);
        let in_end = in_ptr.checked_add(input.len()).ok_or_else(|| {
            WasmSandboxError::MemoryBounds("input pointer + length overflow".to_string())
        })?;
        if in_end > mem_size {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "input write [{in_ptr}..{in_end}] exceeds guest linear memory size {mem_size}"
            )));
        }
        if !input.is_empty() {
            memory
                .write(&mut store, in_ptr, input)
                .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;
        }

        let in_ptr_i32 = i32::try_from(in_ptr).map_err(|_| {
            WasmSandboxError::MemoryBounds("input pointer overflows i32".to_string())
        })?;

        let run_call_res = if let Ok(run_fn2) =
            instance.get_typed_func::<(i32, i32), i32>(&mut store, "run")
        {
            run_fn2.call(&mut store, (in_ptr_i32, in_len_i32))
        } else if let Ok(run_fn1) = instance.get_typed_func::<i32, i32>(&mut store, "run") {
            run_fn1.call(&mut store, in_len_i32)
        } else {
            return Err(WasmSandboxError::MissingExport {
                name: "run".to_string(),
                detail: "expected exported `run(i32, i32) -> i32` or `run(i32) -> i32`".to_string(),
            });
        };

        let out_len_i32 =
            classify_call_result(run_call_res, start.elapsed(), self.config.wall_deadline_ms)?;
        if out_len_i32 < 0 {
            return Err(WasmSandboxError::MemoryBounds(format!(
                "guest `run` returned negative output length {out_len_i32}"
            )));
        }
        let out_len = out_len_i32 as usize;

        let out_ptr: usize = if out_len == 0 {
            0usize
        } else if let Ok(out_ptr_fn) = instance.get_typed_func::<(), i32>(&mut store, "output_ptr")
        {
            let ptr_i32 = classify_call_result(
                out_ptr_fn.call(&mut store, ()),
                start.elapsed(),
                self.config.wall_deadline_ms,
            )?;
            usize::try_from(ptr_i32).map_err(|_| {
                WasmSandboxError::MemoryBounds(format!("negative output_ptr {ptr_i32}"))
            })?
        } else {
            in_ptr
        };

        let elapsed = start.elapsed();
        let elapsed_ms = elapsed.as_millis() as u64;
        if elapsed_ms > self.config.wall_deadline_ms {
            return Err(WasmSandboxError::WallClockExceeded {
                elapsed_ms,
                limit_ms: self.config.wall_deadline_ms,
            });
        }

        let output = if out_len == 0 {
            Vec::new()
        } else {
            let current_mem_size = memory.data_size(&store);
            let out_end = out_ptr.checked_add(out_len).ok_or_else(|| {
                WasmSandboxError::MemoryBounds("output pointer + length overflow".to_string())
            })?;
            if out_len > self.config.max_memory_bytes || out_end > current_mem_size {
                return Err(WasmSandboxError::MemoryBounds(format!(
                    "guest `run` output slice [{out_ptr}..{out_end}] out of bounds (memory={current_mem_size}, max={})",
                    self.config.max_memory_bytes
                )));
            }
            let mut buf = vec![0u8; out_len];
            memory
                .read(&store, out_ptr, &mut buf)
                .map_err(|e| WasmSandboxError::MemoryBounds(e.to_string()))?;
            buf
        };

        let remaining_fuel = store.get_fuel().unwrap_or(0);
        let fuel_consumed = self.config.fuel_budget.saturating_sub(remaining_fuel);

        Ok(WasmRunOutcome {
            value: output,
            fuel_consumed,
            elapsed,
            mode: self.config.mode,
        })
    }

    /// Host-side timing-channel equalizer (L3/L4 V7 mitigation): executes `run_i64_module` and
    /// pads completion to a fixed quantum `slot_ms` plus random uniform jitter in `[0, jitter_ms]`
    /// so external callers cannot distinguish fast vs. slow guest branches via wall-clock timing.
    pub fn run_i64_module_jitterized(
        &self,
        module: &Module,
        fn_name: &str,
        args: &[i64],
        slot: Duration,
        max_jitter: Duration,
    ) -> Result<(WasmI64Output, Duration), WasmSandboxError> {
        let outer_start = Instant::now();
        let out = self.run_i64_module(module, fn_name, args)?;
        let jitter_us = if max_jitter.is_zero() {
            0
        } else {
            rand::thread_rng().gen_range(0..=max_jitter.as_micros() as u64)
        };
        let target = slot + Duration::from_micros(jitter_us);
        let already = outer_start.elapsed();
        if target > already {
            thread::sleep(target - already);
        }
        Ok((out, outer_start.elapsed()))
    }
}

impl Drop for WasmSandbox {
    fn drop(&mut self) {
        self.ticker_stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.ticker_handle.take() {
            let _ = handle.join();
        }
    }
}

fn classify_call_result<T>(
    result: wasmtime::Result<T>,
    elapsed: Duration,
    wall_deadline_ms: u64,
) -> Result<T, WasmSandboxError> {
    let elapsed_ms = elapsed.as_millis() as u64;
    match result {
        Ok(val) => {
            if elapsed_ms > wall_deadline_ms {
                return Err(WasmSandboxError::WallClockExceeded {
                    elapsed_ms,
                    limit_ms: wall_deadline_ms,
                });
            }
            Ok(val)
        }
        Err(err) => {
            if let Some(trap) = err.downcast_ref::<Trap>() {
                return match trap {
                    Trap::Interrupt => Err(WasmSandboxError::EpochInterrupted { elapsed_ms }),
                    Trap::OutOfFuel => Err(WasmSandboxError::OutOfFuel { elapsed_ms }),
                    other => Err(WasmSandboxError::Trap {
                        trap: Some(*other),
                        message: err.to_string(),
                    }),
                };
            }
            if elapsed_ms > wall_deadline_ms {
                return Err(WasmSandboxError::WallClockExceeded {
                    elapsed_ms,
                    limit_ms: wall_deadline_ms,
                });
            }
            Err(WasmSandboxError::Trap {
                trap: None,
                message: err.to_string(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const XOR_BYTES_WAT: &str = r#"
        (module
            (memory (export "memory") 1)
            (func (export "run") (param $ptr i32) (param $len i32) (result i32)
                (local $i i32)
                (block $done
                    (loop $loop
                        (br_if $done (i32.ge_u (local.get $i) (local.get $len)))
                        (i32.store8
                            (i32.add (local.get $ptr) (local.get $i))
                            (i32.xor
                                (i32.load8_u (i32.add (local.get $ptr) (local.get $i)))
                                (i32.const 0x5A)
                            )
                        )
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $loop)
                    )
                )
                (local.get $len)
            )
        )
    "#;

    #[test]
    fn pure_byte_io_works_in_cranelift_and_pulley() {
        let input = b"quiddity-cradle-pure-io";
        let expected: Vec<u8> = input.iter().map(|b| b ^ 0x5A).collect();

        let cranelift = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();
        assert!(!cranelift.is_pulley());
        let out_c = cranelift
            .run_bytes(XOR_BYTES_WAT.as_bytes(), input)
            .unwrap();
        assert_eq!(out_c.bytes, expected);
        assert!(out_c.fuel_consumed > 0);

        let pulley = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).unwrap();
        assert!(pulley.is_pulley());
        let out_p = pulley.run_bytes(XOR_BYTES_WAT.as_bytes(), input).unwrap();
        assert_eq!(out_p.bytes, expected);
        assert!(out_p.fuel_consumed > 0);
    }

    #[test]
    fn rejects_any_import_including_wasi() {
        let wat = r#"
            (module
                (import "wasi_snapshot_preview1" "fd_write"
                    (func $fd_write (param i32 i32 i32 i32) (result i32)))
                (func (export "f") (result i64) (i64.const 1))
            )
        "#;
        let sb = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();
        let err = sb.run_i64_fn(wat.as_bytes(), "f", &[]).unwrap_err();
        assert!(matches!(err, WasmSandboxError::ImportsForbidden { .. }));
    }

    #[test]
    fn fuel_exhaustion_traps_independently() {
        let wat = r#"
            (module
                (func (export "spin") (result i64)
                    (loop $l (br $l))
                    (i64.const 0)
                )
            )
        "#;
        let mut cfg = WasmSandboxConfig::cranelift();
        cfg.fuel_budget = 1000;
        cfg.epoch_deadline_ticks = 50; // Long epoch so fuel triggers first.
        cfg.wall_deadline_ms = 500;
        let sb = WasmSandbox::new(cfg).unwrap();
        let err = sb.run_i64_fn(wat.as_bytes(), "spin", &[]).unwrap_err();
        assert!(
            matches!(err, WasmSandboxError::OutOfFuel { .. }),
            "expected OutOfFuel, got {err:?}"
        );
    }

    #[test]
    fn epoch_interruption_traps_infinite_loop_within_50ms() {
        let wat = r#"
            (module
                (func (export "spin") (result i64)
                    (loop $l (br $l))
                    (i64.const 0)
                )
            )
        "#;
        let mut cfg = WasmSandboxConfig::cranelift();
        cfg.fuel_budget = u64::MAX / 4; // Huge fuel so epoch triggers first.
        cfg.epoch_tick_ms = 10;
        cfg.epoch_deadline_ticks = 3; // 20..30 ms
        cfg.wall_deadline_ms = 50;
        let sb = WasmSandbox::new(cfg).unwrap();
        let err = sb.run_i64_fn(wat.as_bytes(), "spin", &[]).unwrap_err();
        match err {
            WasmSandboxError::EpochInterrupted { elapsed_ms } => {
                assert!(
                    elapsed_ms <= 50,
                    "epoch trap took {elapsed_ms} ms (> 50 ms budget)"
                );
            }
            other => panic!("expected EpochInterrupted, got {other:?}"),
        }
    }

    #[test]
    fn no_gc_minimal_profile_runs_pure_functions() {
        let mut cfg = WasmSandboxConfig::pulley_interpreter();
        cfg.enable_exceptions_and_funcref = false;
        let sb = WasmSandbox::new(cfg).unwrap();
        assert!(sb.is_pulley());
        let out = sb.run_bytes(XOR_BYTES_WAT.as_bytes(), b"abc").unwrap();
        assert_eq!(out.bytes, vec![b'a' ^ 0x5A, b'b' ^ 0x5A, b'c' ^ 0x5A]);
    }

    const SCALAR4_WAT: &str = r#"
        (module
            (func (export "solve") (param i32 i32 i32 i32) (result i32)
                (i32.add
                    (i32.mul (local.get 0) (local.get 1))
                    (i32.sub (local.get 2) (local.get 3))
                )
            )
        )
    "#;

    const SLICE_SUM_WAT: &str = r#"
        (module
            (memory (export "memory") 1)
            (func (export "input_ptr") (result i32) (i32.const 1024))
            (func (export "solve_slice") (param $n i32) (result i32)
                (local $i i32)
                (local $acc i32)
                (block $done
                    (loop $loop
                        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                        (local.set $acc
                            (i32.add
                                (local.get $acc)
                                (i32.load (i32.add (i32.const 1024) (i32.mul (local.get $i) (i32.const 4))))
                            )
                        )
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $loop)
                    )
                )
                (local.get $acc)
            )
        )
    "#;

    const PTR_RUN1_BYTES_WAT: &str = r#"
        (module
            (memory (export "memory") 1)
            (func (export "input_ptr") (result i32) (i32.const 2048))
            (func (export "input_cap") (result i32) (i32.const 1024))
            (func (export "output_ptr") (result i32) (i32.const 4096))
            (func (export "run") (param $len i32) (result i32)
                (local $i i32)
                (block $done
                    (loop $loop
                        (br_if $done (i32.ge_u (local.get $i) (local.get $len)))
                        (i32.store8
                            (i32.add (i32.const 4096) (local.get $i))
                            (i32.load8_u (i32.add (i32.const 2048) (i32.sub (i32.sub (local.get $len) (i32.const 1)) (local.get $i))))
                        )
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $loop)
                    )
                )
                (local.get $len)
            )
        )
    "#;

    #[test]
    fn compiled_module_runs_all_abis_in_cranelift_and_pulley() {
        for mode in [WasmExecMode::Cranelift, WasmExecMode::PulleyInterpreter] {
            let cfg = match mode {
                WasmExecMode::Cranelift => WasmSandboxConfig::cranelift(),
                WasmExecMode::PulleyInterpreter => WasmSandboxConfig::pulley_interpreter(),
            };
            let sb = WasmSandbox::new(cfg).unwrap();

            // 1. Scalar4
            let m_s4 = sb.compile_module(SCALAR4_WAT.as_bytes()).unwrap();
            assert_eq!(m_s4.exec_mode(), mode);
            assert_eq!(m_s4.wasm_sha256().len(), 64);
            let out_s4 = sb.run_i32_4_compiled(&m_s4, 6, 7, 10, 3).unwrap();
            assert_eq!(out_s4.value, 6 * 7 + (10 - 3));
            assert_eq!(out_s4.mode, mode);
            assert!(out_s4.fuel_consumed > 0);

            // 2. SliceI32
            let m_sl = sb.compile_module(SLICE_SUM_WAT.as_bytes()).unwrap();
            let out_sl = sb.run_i32_slice_compiled(&m_sl, &[10, -3, 5, 8]).unwrap();
            assert_eq!(out_sl.value, 20);
            assert!(out_sl.fuel_consumed > 0);

            // 3. Bytes (legacy offset-0 + run(ptr, len))
            let m_xor = sb.compile_module(XOR_BYTES_WAT.as_bytes()).unwrap();
            let out_xor = sb.run_bytes_compiled(&m_xor, b"hello").unwrap();
            let exp_xor: Vec<u8> = b"hello".iter().map(|b| b ^ 0x5A).collect();
            assert_eq!(out_xor.value, exp_xor);

            // 4. Bytes (input_ptr + input_cap + output_ptr + run(len))
            let m_rev = sb.compile_module(PTR_RUN1_BYTES_WAT.as_bytes()).unwrap();
            let out_rev = sb.run_bytes_compiled(&m_rev, b"abcdef").unwrap();
            assert_eq!(out_rev.value, b"fedcba");
            let out_empty = sb.run_bytes_compiled(&m_rev, b"").unwrap();
            assert_eq!(out_empty.value, b"");
            // Exceeding input_cap must fail cleanly with MemoryBounds.
            let too_big = vec![b'x'; 2000];
            let err = sb.run_bytes_compiled(&m_rev, &too_big).unwrap_err();
            assert!(matches!(err, WasmSandboxError::MemoryBounds(_)));
        }
    }

    #[test]
    fn nullary_runner_returns_value_and_reports_guest_panics_as_traps() {
        let wat = r#"
            (module
                (func (export "ok") (result i32) (i32.const 7))
                (func (export "boom") (result i32) unreachable)
                (func (export "spin") (result i32) (loop $l (br $l)) (i32.const 0))
            )
        "#;
        for cfg in [
            WasmSandboxConfig::cranelift(),
            WasmSandboxConfig::pulley_interpreter(),
        ] {
            let sb = WasmSandbox::new(cfg).unwrap();
            let m = sb.compile_module(wat.as_bytes()).unwrap();
            let ok = sb.run_i32_nullary_compiled(&m, "ok").unwrap();
            assert_eq!(ok.value, 7);
            assert!(matches!(
                sb.run_i32_nullary_compiled(&m, "boom"),
                Err(WasmSandboxError::Trap {
                    trap: Some(Trap::UnreachableCodeReached),
                    ..
                })
            ));
            assert!(matches!(
                sb.run_i32_nullary_compiled(&m, "spin"),
                Err(WasmSandboxError::OutOfFuel { .. } | WasmSandboxError::EpochInterrupted { .. })
            ));
            assert!(matches!(
                sb.run_i32_nullary_compiled(&m, "missing"),
                Err(WasmSandboxError::MissingExport { .. })
            ));
        }
    }

    #[test]
    fn compiled_module_rejects_wrong_engine_and_beats_recompiling() {
        let cranelift = WasmSandbox::new(WasmSandboxConfig::cranelift()).unwrap();
        let pulley = WasmSandbox::new(WasmSandboxConfig::pulley_interpreter()).unwrap();

        let mod_c = cranelift.compile_module(SCALAR4_WAT.as_bytes()).unwrap();
        let err = pulley.run_i32_4_compiled(&mod_c, 1, 2, 3, 4).unwrap_err();
        assert!(matches!(err, WasmSandboxError::Instantiate(_)));

        // Benchmark compile-once vs recompile-every-call across 60 calls in Cranelift & Pulley
        let n_cases = 60i32;
        let t0 = Instant::now();
        for i in 0..n_cases {
            let v = cranelift
                .run_i32_4(SCALAR4_WAT.as_bytes(), "solve", i, 3, 5, 1)
                .unwrap();
            assert_eq!(v, i * 3 + 4);
        }
        let uncached_c = t0.elapsed();

        let t1 = Instant::now();
        let cached_c = cranelift.compile_module(SCALAR4_WAT.as_bytes()).unwrap();
        for i in 0..n_cases {
            let o = cranelift.run_i32_4_compiled(&cached_c, i, 3, 5, 1).unwrap();
            assert_eq!(o.value, i * 3 + 4);
        }
        let cached_c_elapsed = t1.elapsed();

        let t2 = Instant::now();
        let cached_p = pulley.compile_module(SCALAR4_WAT.as_bytes()).unwrap();
        for i in 0..n_cases {
            let o = pulley.run_i32_4_compiled(&cached_p, i, 3, 5, 1).unwrap();
            assert_eq!(o.value, i * 3 + 4);
        }
        let cached_p_elapsed = t2.elapsed();

        eprintln!(
            "[cradle bench 60 calls] cranelift uncached={:.2}ms vs cached={:.2}ms ({:.1}x speedup), pulley cached={:.2}ms",
            uncached_c.as_secs_f64() * 1000.0,
            cached_c_elapsed.as_secs_f64() * 1000.0,
            uncached_c.as_secs_f64() / cached_c_elapsed.as_secs_f64().max(1e-9),
            cached_p_elapsed.as_secs_f64() * 1000.0
        );
        assert!(
            cached_c_elapsed < uncached_c,
            "expected precompiled execution ({cached_c_elapsed:?}) to be faster than recompiling ({uncached_c:?})"
        );
    }
}
