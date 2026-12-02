pub mod nvml;
pub mod provenance;

use anyhow::{Context, Result, anyhow, bail};
use core::ffi::c_void;
use cudarc::cublas::{
    CudaBlas, Gemm, GemmConfig, StridedBatchedConfig, result as cublas_result, sys as cublas_sys,
};
use cudarc::cublaslt::{CudaBlasLT, Matmul, MatmulConfig};
use cudarc::cudnn::Cudnn;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    PinnedHostSlice, sys as cu_sys,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nvml::NvmlMonitor;

/// Overrides the NVRTC target, e.g. `compute_89` or `sm_86`; default: the device's own SM.
pub const CUDA_ARCH_ENV: &str = "MARROW_CUDA_ARCH";
/// Minimum compute capability (major, minor): the FlashAttention-2 and BF16 tensor-core
/// kernels emit `mma.sync.aligned.m16n8k16` with bf16 operands, which needs SM 8.0+.
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 0);

/// NVRTC `--gpu-architecture` for a device of compute capability `sm_major.sm_minor`,
/// or the validated `override_arch` (the [`CUDA_ARCH_ENV`] value) when given.
pub fn nvrtc_arch(sm_major: u32, sm_minor: u32, override_arch: Option<&str>) -> Result<String> {
    let (arch, cc) = match override_arch.map(str::trim).filter(|v| !v.is_empty()) {
        Some(arch) => {
            let digits = arch
                .strip_prefix("compute_")
                .or_else(|| arch.strip_prefix("sm_"))
                .map(|rest| rest.trim_end_matches(|c: char| c.is_ascii_alphabetic()))
                .filter(|d| (2..=3).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()))
                .ok_or_else(|| {
                    anyhow!(
                        "{CUDA_ARCH_ENV}={arch:?}: expected compute_XY or sm_XY (e.g. compute_86)"
                    )
                })?;
            let cc: u32 = digits.parse()?;
            (arch.to_string(), (cc / 10, cc % 10))
        }
        None => (
            format!("compute_{sm_major}{sm_minor}"),
            (sm_major, sm_minor),
        ),
    };
    if cc < MIN_COMPUTE_CAPABILITY {
        let (min_major, min_minor) = MIN_COMPUTE_CAPABILITY;
        bail!(
            "{arch} (SM {}.{}) is below the SM {min_major}.{min_minor} minimum: marrow's \
             FlashAttention-2 / BF16 kernels use mma.sync.aligned.m16n8k16",
            cc.0,
            cc.1
        );
    }
    Ok(arch)
}

/// Writes `bytes` to a unique sibling temp file, then renames it over `path`, so concurrent
/// readers (parallel test processes sharing the PTX cache) see either no file or a complete one.
fn write_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(tmp);
    let result = fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Environment variable cuBLAS reads (once, when a handle is created) to pick its workspace.
pub const CUBLAS_WORKSPACE_CONFIG_ENV: &str = "CUBLAS_WORKSPACE_CONFIG";
/// Workspace configuration that makes cuBLAS GEMMs bit-reproducible run to run.
pub const CUBLAS_WORKSPACE_DETERMINISTIC: &str = ":4096:8";

/// Values cuBLAS documents as deterministic (`:4096:8` and `:16:8`, optionally repeated).
fn is_deterministic_cublas_workspace(cfg: &str) -> bool {
    !cfg.is_empty()
        && cfg
            .split(',')
            .all(|part| matches!(part.trim(), ":4096:8" | ":16:8"))
}

/// Returns the number of live threads in this process (Linux `/proc/self/task`).
fn live_thread_count() -> Result<usize> {
    Ok(fs::read_dir("/proc/self/task")
        .context("listing /proc/self/task to count live threads")?
        .count())
}

/// Exports `CUBLAS_WORKSPACE_CONFIG=:4096:8` when the caller's shell did not set it.
///
/// Call this first thing in `main()`. Mutating the environment while another thread may read it
/// is undefined behaviour (Rust 2024 marks `set_var` unsafe for this reason), so this function
/// proves soundness at runtime: it only writes when `/proc/self/task` shows a single live thread,
/// and otherwise returns an error instead of racing. An already-exported value is left untouched.
pub fn ensure_deterministic_cublas_env() -> Result<()> {
    if std::env::var_os(CUBLAS_WORKSPACE_CONFIG_ENV).is_some() {
        return Ok(());
    }
    let threads = live_thread_count()?;
    if threads != 1 {
        return Err(anyhow!(
            "refusing to set {CUBLAS_WORKSPACE_CONFIG_ENV} with {threads} live threads; \
             call ensure_deterministic_cublas_env() before spawning threads or export it in the shell"
        ));
    }
    // SAFETY: `/proc/self/task` lists exactly one thread (the caller), and only the caller can
    // spawn new ones, so no other thread can read or write the environment concurrently.
    unsafe {
        std::env::set_var(CUBLAS_WORKSPACE_CONFIG_ENV, CUBLAS_WORKSPACE_DETERMINISTIC);
    }
    Ok(())
}

/// Logs (once per process) when cuBLAS will run with a non-deterministic workspace.
fn warn_if_cublas_nondeterministic() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let cfg = std::env::var(CUBLAS_WORKSPACE_CONFIG_ENV).unwrap_or_default();
    if !is_deterministic_cublas_workspace(&cfg) {
        WARNED.call_once(|| {
            eprintln!(
                "warning: {CUBLAS_WORKSPACE_CONFIG_ENV}={cfg:?} is not deterministic; cuBLAS GEMMs \
                 may differ run to run (export {CUBLAS_WORKSPACE_CONFIG_ENV}={CUBLAS_WORKSPACE_DETERMINISTIC})"
            );
        });
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub max_threads_per_block: i32,
    pub shared_mem_per_block: i32,
    pub warp_size: i32,
    pub total_vram_mib: f64,
    pub free_vram_mib: f64,
    pub cublas_workspace_config: String,
    pub cudnn_available: bool,
}

pub struct CudaEnv {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub copy_stream: Arc<CudaStream>,
    pub blas: CudaBlas,
    pub blas_tf32: CudaBlas,
    pub blas_lt: CudaBlasLT,
    pub nvml: Option<NvmlMonitor>,
    /// NVRTC target for every kernel this env compiles (see [`nvrtc_arch`]).
    pub arch: String,
    pub cache_dir: PathBuf,
    modules: Mutex<HashMap<String, Arc<CudaModule>>>,
}

impl CudaEnv {
    pub fn new(ordinal: usize) -> Result<Self> {
        // Never mutate the process environment here: `CudaEnv::new` routinely runs on worker
        // threads (e.g. the harness GPU engine), where `set_var` is UB. Binaries call
        // [`ensure_deterministic_cublas_env`] at the top of `main()` instead.
        warn_if_cublas_nondeterministic();

        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("Failed to initialize CUDA context on ordinal {ordinal}"))?;
        let sm_major = ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let sm_minor = ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let arch = nvrtc_arch(
            sm_major as u32,
            sm_minor as u32,
            std::env::var(CUDA_ARCH_ENV).ok().as_deref(),
        )
        .with_context(|| format!("selecting the NVRTC target for CUDA device {ordinal}"))?;
        let stream = ctx.default_stream();
        let copy_stream = ctx
            .new_stream()
            .context("Failed to create async H2D/D2H copy stream")?;
        let blas = CudaBlas::new(stream.clone()).context("Failed to initialize cuBLAS")?;
        let blas_tf32 =
            CudaBlas::new(stream.clone()).context("Failed to initialize cuBLAS TF32")?;
        unsafe {
            let _ = cublas_sys::cublasSetMathMode(
                *blas_tf32.handle(),
                cublas_sys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH,
            );
        }
        let blas_lt = CudaBlasLT::new(stream.clone()).context("Failed to initialize cuBLASLt")?;
        let nvml = NvmlMonitor::init(ordinal as u32).ok();

        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        let cache_dir = PathBuf::from(home).join(".cache/marrow/nvrtc");
        let _ = fs::create_dir_all(&cache_dir);

        Ok(Self {
            ctx,
            stream,
            copy_stream,
            blas,
            blas_tf32,
            blas_lt,
            nvml,
            arch,
            cache_dir,
            modules: Mutex::new(HashMap::new()),
        })
    }

    pub fn device_info(&self) -> Result<DeviceInfo> {
        let name = self
            .ctx
            .name()
            .unwrap_or_else(|_| "Unknown CUDA GPU".to_string());
        let sm_major = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let sm_minor = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let multiprocessor_count = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_threads_per_block = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let shared_mem_per_block = self.ctx.attribute(
            cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        )?;
        let warp_size = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;

        let (free_vram_mib, total_vram_mib) = match self.ctx.mem_get_info() {
            Ok((free, total)) => (
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
            ),
            Err(_) => self
                .nvml
                .as_ref()
                .and_then(|n| n.snapshot().ok())
                .map(|s| (s.free_vram_mib, s.total_vram_mib))
                .unwrap_or((0.0, 0.0)),
        };

        let cudnn_available = Cudnn::new(self.stream.clone()).is_ok();
        let cublas_workspace_config =
            std::env::var("CUBLAS_WORKSPACE_CONFIG").unwrap_or_else(|_| "unset".to_string());

        Ok(DeviceInfo {
            ordinal: self.ctx.ordinal(),
            name,
            sm_major,
            sm_minor,
            multiprocessor_count,
            max_threads_per_block,
            shared_mem_per_block,
            warp_size,
            total_vram_mib,
            free_vram_mib,
            cublas_workspace_config,
            cudnn_available,
        })
    }

    /// Compile CUDA-C source via NVRTC for [`Self::arch`] with deterministic flags,
    /// caching PTX by content SHA-256 on disk and in memory.
    pub fn compile_and_load(&self, name: &str, cuda_src: &str) -> Result<Arc<CudaModule>> {
        let mut hasher = Sha256::new();
        hasher.update(self.arch.as_bytes());
        hasher.update(b"|fast_math=false|");
        hasher.update(cuda_src.as_bytes());
        let hash_hex = hex::encode(hasher.finalize());

        {
            let guard = self.modules.lock().unwrap();
            if let Some(m) = guard.get(&hash_hex) {
                return Ok(m.clone());
            }
        }

        let cache_file = self.cache_dir.join(format!("{name}_{hash_hex}.ptx"));
        let cached = cache_file
            .is_file()
            .then(|| self.ctx.load_module(Ptx::from_file(&cache_file)));
        let module = match cached {
            Some(Ok(module)) => module,
            // Missing, or unloadable (e.g. truncated by a writer predating atomic writes):
            // compile afresh and replace the entry.
            stale => {
                if stale.is_some() {
                    let _ = fs::remove_file(&cache_file);
                }
                let opts = CompileOptions {
                    // `arch` wants a `&'static str`; pass the runtime target as a raw flag.
                    options: vec![format!("--gpu-architecture={}", self.arch)],
                    use_fast_math: Some(false),
                    name: Some(format!("{name}.cu")),
                    ..Default::default()
                };
                let compiled = compile_ptx_with_opts(cuda_src, opts)
                    .map_err(|e| anyhow!("NVRTC compile failed for {name}: {e}"))?;
                // The cache is best-effort: a failed write only costs a recompile next time.
                let _ = write_atomically(&cache_file, compiled.to_src().as_bytes());
                self.ctx
                    .load_module(compiled)
                    .with_context(|| format!("Failed to load PTX module for {name}"))?
            }
        };

        let mut guard = self.modules.lock().unwrap();
        guard.insert(hash_hex, module.clone());
        Ok(module)
    }

    pub fn load_kernel(
        &self,
        module_name: &str,
        cuda_src: &str,
        fn_name: &str,
    ) -> Result<CudaFunction> {
        let m = self.compile_and_load(module_name, cuda_src)?;
        m.load_function(fn_name)
            .with_context(|| format!("Kernel function {fn_name} not found in {module_name}"))
    }

    /// Allocate page-locked pinned host memory for async H2D/D2H transfers.
    pub fn alloc_pinned_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<PinnedHostSlice<T>> {
        let mut slice =
            unsafe { self.ctx.alloc_pinned::<T>(len) }.context("alloc_pinned failed")?;
        let host_mut = slice.as_mut_slice()?;
        unsafe {
            std::ptr::write_bytes(host_mut.as_mut_ptr(), 0, host_mut.len());
        }
        Ok(slice)
    }

    /// Row-major strict IEEE FP32 GEMM via cuBLAS (no TF32 truncation).
    /// Computes C[M, N] = alpha * opA(A) @ opB(B) + beta * C.
    /// If trans_a == false, A is [M, K]; if trans_a == true, A is [K, M].
    /// If trans_b == false, B is [K, N]; if trans_b == true, B is [N, K].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_strict<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = GemmConfig {
            transa: op_b,
            transb: op_a,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
        };
        unsafe { self.blas.gemm(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS strict f32 GEMM failed: {e:?}"))
    }

    /// Row-major batched strict IEEE FP32 GEMM via cuBLAS.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f32_strict<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        C: DevicePtrMut<f32>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: op_b,
                transb: op_a,
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha,
                lda: ldb,
                ldb: lda,
                beta,
                ldc,
            },
            batch_size: batch_size as i32,
            stride_a: stride_b as i64,
            stride_b: stride_a as i64,
            stride_c: stride_c as i64,
        };
        unsafe { self.blas.gemm_strided_batched(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS strided batched f32 GEMM failed: {e:?}"))
    }

    /// Zero-overhead TF32 tensor-core GEMM via cuBLAS (`CUBLAS_TF32_TENSOR_OP_MATH`).
    /// Accepts heterogeneous `DevicePtr` types (e.g., `CudaView` + `CudaSlice`) with zero descriptor churn.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_tf32<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = GemmConfig {
            transa: op_b,
            transb: op_a,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
        };
        unsafe { self.blas_tf32.gemm(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS TF32 GEMM failed: {e:?}"))
    }

    /// Zero-overhead strided batched TF32 tensor-core GEMM via cuBLAS.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f32_tf32<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        C: DevicePtrMut<f32>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: op_b,
                transb: op_a,
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha,
                lda: ldb,
                ldb: lda,
                beta,
                ldc,
            },
            batch_size: batch_size as i32,
            stride_a: stride_b as i64,
            stride_b: stride_a as i64,
            stride_c: stride_c as i64,
        };
        unsafe { self.blas_tf32.gemm_strided_batched(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS strided batched TF32 GEMM failed: {e:?}"))
    }

    /// Row-major TF32 tensor-core GEMM via cuBLASLt (`CUBLAS_COMPUTE_32F_FAST_TF32`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_lt_tf32<I: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &I,
        b: &I,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        let ldb = if trans_b { k } else { n } as i64;
        let lda = if trans_a { m } else { k } as i64;
        let ldc = n as i64;

        let cfg = MatmulConfig {
            transa: trans_b,
            transb: trans_a,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        unsafe { self.blas_lt.matmul(cfg, b, a, c, None, None) }
            .map_err(|e| anyhow!("cuBLASLt TF32 matmul failed: {e:?}"))
    }

    /// Row-major BF16 tensor-core GEMM (fp32 accumulate) via cuBLASLt.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_lt_bf16<I: DevicePtr<bf16>, C: DevicePtrMut<bf16>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &I,
        b: &I,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        let ldb = if trans_b { k } else { n } as i64;
        let lda = if trans_a { m } else { k } as i64;
        let ldc = n as i64;

        let cfg = MatmulConfig {
            transa: trans_b,
            transb: trans_a,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        unsafe { self.blas_lt.matmul(cfg, b, a, c, None, None) }
            .map_err(|e| anyhow!("cuBLASLt BF16 matmul failed: {e:?}"))
    }

    /// Zero-churn row-major BF16 Tensor-Core GEMM via `cublasGemmEx`
    /// (`CUDA_R_16BF x CUDA_R_16BF -> CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`).
    /// Computes C[M, N] = alpha * opA(A) @ opB(B) + beta * C (matches `gemm_f32_tf32` convention).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<bf16>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldc,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmEx BF16->BF16 failed: {e:?}"))
    }

    /// Zero-churn row-major BF16 Tensor-Core GEMM accumulating directly into FP32 via `cublasGemmEx`
    /// (`CUDA_R_16BF x CUDA_R_16BF -> CUDA_R_32F`, `CUBLAS_COMPUTE_32F`).
    /// Supports direct `beta = 1.0` FP32 weight gradient accumulation with zero casts.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                ldc,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmEx BF16->F32 failed: {e:?}"))
    }

    /// Zero-churn strided batched row-major BF16 Tensor-Core GEMM via `cublasGemmStridedBatchedEx`
    /// (`CUDA_R_16BF x CUDA_R_16BF -> CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_bf16<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        C: DevicePtrMut<bf16>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_strided_batched_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                stride_b as i64,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                stride_a as i64,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldc,
                stride_c as i64,
                batch_size as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmStridedBatchedEx BF16->BF16 failed: {e:?}"))
    }

    /// Zero-churn strided batched row-major BF16 Tensor-Core GEMM into FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_bf16_to_f32<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        C: DevicePtrMut<f32>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_strided_batched_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                stride_b as i64,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                stride_a as i64,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                ldc,
                stride_c as i64,
                batch_size as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmStridedBatchedEx BF16->F32 failed: {e:?}"))
    }

    pub fn sync(&self) -> Result<()> {
        self.stream.synchronize().context("stream sync failed")
    }

    pub fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        self.stream
            .alloc_zeros::<f32>(len)
            .context("alloc_zeros f32 failed")
    }

    /// Allocate uninitialized device f32 buffer (avoids redundant memset_d8 bandwidth when overwritten).
    pub fn alloc_uninit_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        unsafe { self.stream.alloc::<f32>(len) }.context("alloc f32 failed")
    }

    /// Allocate zero-initialized device bf16 buffer directly on GPU (zero host Vec / H2D copy).
    pub fn alloc_bf16(&self, len: usize) -> Result<CudaSlice<bf16>> {
        self.stream
            .alloc_zeros::<bf16>(len)
            .context("alloc_zeros bf16 failed")
    }

    /// Allocate uninitialized device bf16 buffer (avoids redundant memset bandwidth when overwritten).
    pub fn alloc_bf16_uninit(&self, len: usize) -> Result<CudaSlice<bf16>> {
        unsafe { self.stream.alloc::<bf16>(len) }.context("alloc bf16 failed")
    }

    pub fn check_vram_cap(&self) -> Result<()> {
        if let Some(nvml) = &self.nvml {
            let _ = nvml.check_vram_cap()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_atomically_replaces_without_leaving_temp_files() {
        let dir = std::env::temp_dir().join(format!("marrow_cuda_atomic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("k_0123.ptx");

        let writers: Vec<_> = (0..8u8)
            .map(|i| {
                let file = file.clone();
                std::thread::spawn(move || write_atomically(&file, &[i; 4096]).unwrap())
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        let bytes = fs::read(&file).unwrap();
        assert_eq!(bytes.len(), 4096);
        assert!(bytes.iter().all(|&b| b == bytes[0]), "torn write");
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec!["k_0123.ptx"]);

        assert!(write_atomically(&dir.join("missing/k.ptx"), b"x").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvrtc_arch_follows_the_device_and_rejects_pre_ampere() {
        assert_eq!(nvrtc_arch(8, 6, None).unwrap(), "compute_86");
        assert_eq!(nvrtc_arch(8, 9, Some("")).unwrap(), "compute_89");
        assert_eq!(nvrtc_arch(9, 0, None).unwrap(), "compute_90");
        assert_eq!(nvrtc_arch(12, 0, None).unwrap(), "compute_120");
        let err = nvrtc_arch(7, 5, None).unwrap_err().to_string();
        assert!(err.contains("SM 7.5") && err.contains("SM 8.0"), "{err}");
    }

    #[test]
    fn nvrtc_arch_override_is_validated() {
        assert_eq!(nvrtc_arch(8, 6, Some("compute_80")).unwrap(), "compute_80");
        assert_eq!(nvrtc_arch(8, 6, Some(" sm_89 ")).unwrap(), "sm_89");
        assert_eq!(
            nvrtc_arch(9, 0, Some("compute_90a")).unwrap(),
            "compute_90a"
        );
        assert!(nvrtc_arch(8, 6, Some("compute_75")).is_err());
        for bad in ["86", "compute_", "compute_8x", "gfx1100", "compute_8"] {
            let err = nvrtc_arch(8, 6, Some(bad)).unwrap_err().to_string();
            assert!(err.contains(CUDA_ARCH_ENV), "{bad}: {err}");
        }
    }

    #[test]
    fn recognises_documented_deterministic_cublas_workspaces() {
        for ok in [":4096:8", ":16:8", ":4096:8,:16:8"] {
            assert!(is_deterministic_cublas_workspace(ok), "{ok}");
        }
        for bad in ["", ":4096:2", "4096:8", ":16:8,"] {
            assert!(!is_deterministic_cublas_workspace(bad), "{bad}");
        }
    }

    #[test]
    fn ensure_env_never_races_other_threads() {
        // The libtest harness is multi-threaded, so the write path must refuse; when the value is
        // already exported (as `.cargo/config.toml` does) the call is a no-op success.
        assert!(live_thread_count().unwrap() >= 1);
        let res = ensure_deterministic_cublas_env();
        if std::env::var_os(CUBLAS_WORKSPACE_CONFIG_ENV).is_some() {
            assert!(res.is_ok());
        } else {
            assert!(
                res.is_err(),
                "must not call set_var with other threads alive"
            );
        }
    }

    fn cpu_gemm(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    acc += (av as f64) * (bv as f64);
                }
                c[i * n + j] = (alpha as f64 * acc + beta as f64 * c[i * n + j] as f64) as f32;
            }
        }
    }

    #[test]
    fn test_gemm_all_transposes_vs_cpu() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let (m, n, k) = (17, 23, 31);
        for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
            let a_host: Vec<f32> = (0..(m * k))
                .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
                .collect();
            let b_host: Vec<f32> = (0..(k * n))
                .map(|i| ((i as f32 * 0.71).cos()) * 0.5)
                .collect();
            let c_init: Vec<f32> = (0..(m * n))
                .map(|i| ((i as f32 * 0.13).sin()) * 0.1)
                .collect();

            let mut c_cpu = c_init.clone();
            cpu_gemm(ta, tb, m, n, k, 1.25, &a_host, &b_host, 0.35, &mut c_cpu);

            let a_dev = env.stream.clone_htod(&a_host).unwrap();
            let b_dev = env.stream.clone_htod(&b_host).unwrap();
            let mut c_dev = env.stream.clone_htod(&c_init).unwrap();
            env.gemm_f32_strict(ta, tb, m, n, k, 1.25, &a_dev, &b_dev, 0.35, &mut c_dev)
                .unwrap();
            let c_gpu = env.stream.clone_dtoh(&c_dev).unwrap();

            let max_err = c_cpu
                .iter()
                .zip(c_gpu.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "ta={ta}, tb={tb}: max_err={max_err}");
        }
    }

    #[test]
    fn test_alloc_bf16_zeros_and_uninit() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let z = env.alloc_bf16(4096).expect("alloc_bf16");
        let h = env.stream.clone_dtoh(&z).unwrap();
        assert_eq!(h.len(), 4096);
        assert!(h.iter().all(|v| v.to_bits() == 0));

        let u = env.alloc_bf16_uninit(4096).expect("alloc_bf16_uninit");
        assert_eq!(u.len(), 4096);
    }

    #[test]
    fn test_gemm_bf16_all_transposes_vs_cpu() {
        let env = CudaEnv::new(0).expect("CUDA init");
        for &(m, n, k) in &[(17usize, 23usize, 31usize), (64, 96, 128)] {
            for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
                let a_bf16: Vec<bf16> = (0..(m * k))
                    .map(|i| bf16::from_f32(((i as f32 * 0.37).sin()) * 0.5))
                    .collect();
                let b_bf16: Vec<bf16> = (0..(k * n))
                    .map(|i| bf16::from_f32(((i as f32 * 0.71).cos()) * 0.5))
                    .collect();
                let c_init_bf16: Vec<bf16> = (0..(m * n))
                    .map(|i| bf16::from_f32(((i as f32 * 0.13).sin()) * 0.1))
                    .collect();

                let a_f32: Vec<f32> = a_bf16.iter().map(|v| v.to_f32()).collect();
                let b_f32: Vec<f32> = b_bf16.iter().map(|v| v.to_f32()).collect();
                let mut c_cpu: Vec<f32> = c_init_bf16.iter().map(|v| v.to_f32()).collect();
                cpu_gemm(ta, tb, m, n, k, 1.25, &a_f32, &b_f32, 0.35, &mut c_cpu);

                let a_dev = env.stream.clone_htod(&a_bf16).unwrap();
                let b_dev = env.stream.clone_htod(&b_bf16).unwrap();
                let mut c_dev = env.stream.clone_htod(&c_init_bf16).unwrap();
                env.gemm_bf16(ta, tb, m, n, k, 1.25, &a_dev, &b_dev, 0.35, &mut c_dev)
                    .unwrap();
                let c_gpu = env.stream.clone_dtoh(&c_dev).unwrap();

                let max_err = c_cpu
                    .iter()
                    .zip(c_gpu.iter())
                    .map(|(&x, &y)| (bf16::from_f32(x).to_f32() - y.to_f32()).abs())
                    .fold(0.0f32, f32::max);
                // Output quantization is BF16 (~1 ULP around values of O(1) is ~0.008)
                assert!(
                    max_err < 2e-2,
                    "gemm_bf16 ({m}x{n}x{k}) ta={ta}, tb={tb}: max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn test_gemm_bf16_to_f32_all_transposes_and_accum_vs_cpu() {
        let env = CudaEnv::new(0).expect("CUDA init");
        for &(m, n, k) in &[(17usize, 23usize, 31usize), (64, 96, 128)] {
            for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
                let a_bf16: Vec<bf16> = (0..(m * k))
                    .map(|i| bf16::from_f32(((i as f32 * 0.29).sin()) * 0.5))
                    .collect();
                let b_bf16: Vec<bf16> = (0..(k * n))
                    .map(|i| bf16::from_f32(((i as f32 * 0.53).cos()) * 0.5))
                    .collect();
                let c_init_f32: Vec<f32> = (0..(m * n))
                    .map(|i| ((i as f32 * 0.17).sin()) * 0.25)
                    .collect();

                let a_f32: Vec<f32> = a_bf16.iter().map(|v| v.to_f32()).collect();
                let b_f32: Vec<f32> = b_bf16.iter().map(|v| v.to_f32()).collect();
                let mut c_cpu = c_init_f32.clone();
                // Accumulate twice with beta = 1.0 (mimics gradient accumulation across microbatches)
                cpu_gemm(ta, tb, m, n, k, 1.0, &a_f32, &b_f32, 1.0, &mut c_cpu);
                cpu_gemm(ta, tb, m, n, k, 0.5, &a_f32, &b_f32, 1.0, &mut c_cpu);

                let a_dev = env.stream.clone_htod(&a_bf16).unwrap();
                let b_dev = env.stream.clone_htod(&b_bf16).unwrap();
                let mut c_dev = env.stream.clone_htod(&c_init_f32).unwrap();
                env.gemm_bf16_to_f32(ta, tb, m, n, k, 1.0, &a_dev, &b_dev, 1.0, &mut c_dev)
                    .unwrap();
                env.gemm_bf16_to_f32(ta, tb, m, n, k, 0.5, &a_dev, &b_dev, 1.0, &mut c_dev)
                    .unwrap();
                let c_gpu = env.stream.clone_dtoh(&c_dev).unwrap();

                let max_err = c_cpu
                    .iter()
                    .zip(c_gpu.iter())
                    .map(|(&x, &y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                // FP32 accumulation from BF16 inputs should match CPU f64 to ~1e-5!
                assert!(
                    max_err < 1e-4,
                    "gemm_bf16_to_f32 ({m}x{n}x{k}) ta={ta}, tb={tb}: max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn test_gemm_strided_batched_bf16_vs_cpu() {
        let env = CudaEnv::new(0).expect("CUDA init");
        let (batch, m, n, k) = (5, 32, 48, 64);
        for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
            let a_bf16: Vec<bf16> = (0..(batch * m * k))
                .map(|i| bf16::from_f32(((i as f32 * 0.19).sin()) * 0.5))
                .collect();
            let b_bf16: Vec<bf16> = (0..(batch * k * n))
                .map(|i| bf16::from_f32(((i as f32 * 0.41).cos()) * 0.5))
                .collect();
            let c_init_bf16: Vec<bf16> = (0..(batch * m * n))
                .map(|i| bf16::from_f32(((i as f32 * 0.07).sin()) * 0.1))
                .collect();

            let mut c_cpu: Vec<f32> = c_init_bf16.iter().map(|v| v.to_f32()).collect();
            for bi in 0..batch {
                let a_sl: Vec<f32> = a_bf16[bi * m * k..(bi + 1) * m * k]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                let b_sl: Vec<f32> = b_bf16[bi * k * n..(bi + 1) * k * n]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
                cpu_gemm(
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    0.75,
                    &a_sl,
                    &b_sl,
                    0.25,
                    &mut c_cpu[bi * m * n..(bi + 1) * m * n],
                );
            }

            let a_dev = env.stream.clone_htod(&a_bf16).unwrap();
            let b_dev = env.stream.clone_htod(&b_bf16).unwrap();
            let mut c_dev = env.stream.clone_htod(&c_init_bf16).unwrap();
            env.gemm_strided_batched_bf16(
                batch,
                ta,
                tb,
                m,
                n,
                k,
                0.75,
                &a_dev,
                m * k,
                &b_dev,
                k * n,
                0.25,
                &mut c_dev,
                m * n,
            )
            .unwrap();
            let c_gpu = env.stream.clone_dtoh(&c_dev).unwrap();

            let max_err = c_cpu
                .iter()
                .zip(c_gpu.iter())
                .map(|(&x, &y)| (bf16::from_f32(x).to_f32() - y.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-2,
                "gemm_strided_batched_bf16 ta={ta}, tb={tb}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn test_bench_gemm_bf16_tflops() {
        use std::time::Instant;
        let env = CudaEnv::new(0).expect("CUDA init");
        // Benchmark realistic Transformer MLP shape [M=8192, N=2048, K=768] and square [2048, 2048, 2048]
        for &(m, n, k, iters) in &[
            (8192usize, 2048usize, 768usize, 40usize),
            (2048, 2048, 2048, 40),
        ] {
            let a_bf = env.alloc_bf16(m * k).unwrap();
            let b_bf = env.alloc_bf16(k * n).unwrap();
            let mut c_bf = env.alloc_bf16(m * n).unwrap();
            let mut c_f32 = env.alloc_f32(m * n).unwrap();
            let a_f32 = env.alloc_f32(m * k).unwrap();
            let b_f32 = env.alloc_f32(k * n).unwrap();

            // Warmup
            for _ in 0..5 {
                env.gemm_bf16(false, false, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_bf)
                    .unwrap();
                env.gemm_bf16_to_f32(false, false, m, n, k, 1.0, &a_bf, &b_bf, 1.0, &mut c_f32)
                    .unwrap();
                env.gemm_f32_tf32(false, false, m, n, k, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32)
                    .unwrap();
            }
            env.sync().unwrap();

            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

            let t0 = Instant::now();
            for _ in 0..iters {
                env.gemm_bf16(false, false, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_bf)
                    .unwrap();
            }
            env.sync().unwrap();
            let dt_bf = t0.elapsed().as_secs_f64() / iters as f64;
            let tf_bf = flops / dt_bf / 1e12;

            let t1 = Instant::now();
            for _ in 0..iters {
                env.gemm_bf16_to_f32(false, false, m, n, k, 1.0, &a_bf, &b_bf, 1.0, &mut c_f32)
                    .unwrap();
            }
            env.sync().unwrap();
            let dt_bf32 = t1.elapsed().as_secs_f64() / iters as f64;
            let tf_bf32 = flops / dt_bf32 / 1e12;

            let t2 = Instant::now();
            for _ in 0..iters {
                env.gemm_lt_bf16(false, false, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_bf)
                    .unwrap();
            }
            env.sync().unwrap();
            let dt_lt = t2.elapsed().as_secs_f64() / iters as f64;
            let tf_lt = flops / dt_lt / 1e12;

            let t3 = Instant::now();
            for _ in 0..iters {
                env.gemm_f32_tf32(false, false, m, n, k, 1.0, &a_f32, &b_f32, 0.0, &mut c_f32)
                    .unwrap();
            }
            env.sync().unwrap();
            let dt_tf32 = t3.elapsed().as_secs_f64() / iters as f64;
            let tf_tf32 = flops / dt_tf32 / 1e12;

            println!(
                "[BENCH GEMM {m}x{n}x{k}] gemm_bf16: {:.3}ms ({:.2} TFLOPS) | gemm_bf16_to_f32: {:.3}ms ({:.2} TFLOPS) | gemm_lt_bf16: {:.3}ms ({:.2} TFLOPS) | gemm_f32_tf32: {:.3}ms ({:.2} TFLOPS)",
                dt_bf * 1e3,
                tf_bf,
                dt_bf32 * 1e3,
                tf_bf32,
                dt_lt * 1e3,
                tf_lt,
                dt_tf32 * 1e3,
                tf_tf32
            );
        }
    }
}
