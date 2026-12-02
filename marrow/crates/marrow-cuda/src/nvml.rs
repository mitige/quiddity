use anyhow::{Context, Result, anyhow};
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::Arc;

/// KS-2 VRAM hard cap: 10.5 GiB (per plan/evaluation-protocol.md §4 and adam discipline),
/// sized for the 12 GiB reference GPU. See [`vram_cap_bytes`] for other cards.
pub const VRAM_HARD_CAP_BYTES: u64 = 10_752 * 1024 * 1024;
/// Overrides the KS-2 cap, in MiB (e.g. `20480` on a 24 GiB card).
pub const VRAM_CAP_ENV: &str = "MARROW_VRAM_CAP_MIB";

/// KS-2 cap for a device with `total_bytes` of VRAM: the [`VRAM_CAP_ENV`] value when given,
/// else the protocol's 10.5 GiB, lowered on smaller cards to the same 7/8 share it
/// leaves on the reference 12 GiB GPU (10 GiB RTX 3080 → 8.75 GiB, 8 GiB → 7 GiB).
pub fn vram_cap_bytes(total_bytes: u64, override_mib: Option<&str>) -> Result<u64> {
    if let Some(raw) = override_mib.map(str::trim).filter(|v| !v.is_empty()) {
        let mib: u64 =
            raw.parse().ok().filter(|&mib| mib > 0).ok_or_else(|| {
                anyhow!("{VRAM_CAP_ENV}={raw:?}: expected a positive integer of MiB")
            })?;
        return Ok(mib * 1024 * 1024);
    }
    if total_bytes == 0 {
        return Ok(VRAM_HARD_CAP_BYTES);
    }
    Ok(VRAM_HARD_CAP_BYTES.min(total_bytes / 8 * 7))
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

type NvmlReturn = u32;
type NvmlDevice = *mut c_void;

const NVML_SUCCESS: NvmlReturn = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvmlSnapshot {
    pub total_vram_mib: f64,
    pub used_vram_mib: f64,
    pub free_vram_mib: f64,
    pub power_watts: f64,
    pub total_energy_joules: Option<f64>,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub temp_c: u32,
}

pub struct NvmlMonitor {
    _lib: Arc<Library>,
    device: NvmlDevice,
    fn_shutdown: unsafe extern "C" fn() -> NvmlReturn,
    fn_mem_info: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
    fn_power_usage: unsafe extern "C" fn(NvmlDevice, *mut u32) -> NvmlReturn,
    fn_total_energy: Option<unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn>,
    fn_util_rates: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
    fn_temperature: unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn,
}

unsafe impl Send for NvmlMonitor {}
unsafe impl Sync for NvmlMonitor {}

impl NvmlMonitor {
    pub fn init(device_index: u32) -> Result<Self> {
        let candidates = [
            "/run/opengl-driver/lib/libnvidia-ml.so.1",
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
        ];
        let mut last_err = None;
        let mut loaded = None;
        for path in candidates {
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    loaded = Some(Arc::new(lib));
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let lib =
            loaded.ok_or_else(|| anyhow!("Failed to dlopen libnvidia-ml.so.1: {:?}", last_err))?;

        unsafe {
            let fn_init: Symbol<unsafe extern "C" fn() -> NvmlReturn> = lib
                .get(b"nvmlInit_v2\0")
                .or_else(|_| lib.get(b"nvmlInit\0"))
                .context("nvmlInit_v2 symbol missing")?;
            // Resolved before init so every early return below can balance it.
            let fn_shutdown: Symbol<unsafe extern "C" fn() -> NvmlReturn> =
                lib.get(b"nvmlShutdown\0")?;
            let fn_shutdown = *fn_shutdown;
            let rc = fn_init();
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlInit_v2 failed with code {rc}"));
            }
            // NVML reference-counts init/shutdown: until `Self` owns the session,
            // any `?` or error return must call nvmlShutdown exactly once.
            let session = ShutdownGuard(Some(fn_shutdown));

            let fn_get_handle: Symbol<unsafe extern "C" fn(u32, *mut NvmlDevice) -> NvmlReturn> =
                lib.get(b"nvmlDeviceGetHandleByIndex_v2\0")
                    .or_else(|_| lib.get(b"nvmlDeviceGetHandleByIndex\0"))?;
            let fn_mem_info: Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetMemoryInfo\0")?;
            let fn_power_usage: Symbol<unsafe extern "C" fn(NvmlDevice, *mut u32) -> NvmlReturn> =
                lib.get(b"nvmlDeviceGetPowerUsage\0")?;
            let fn_total_energy: Option<unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn> =
                lib.get::<unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn>(
                    b"nvmlDeviceGetTotalEnergyConsumption\0",
                )
                .ok()
                .map(|s| *s);
            let fn_util_rates: Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetUtilizationRates\0")?;
            let fn_temperature: Symbol<
                unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetTemperature\0")?;

            let mut device: NvmlDevice = std::ptr::null_mut();
            let rc = fn_get_handle(device_index, &mut device);
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlDeviceGetHandleByIndex failed with code {rc}"));
            }

            session.disarm();
            Ok(Self {
                fn_shutdown,
                fn_mem_info: *fn_mem_info,
                fn_power_usage: *fn_power_usage,
                fn_total_energy,
                fn_util_rates: *fn_util_rates,
                fn_temperature: *fn_temperature,
                device,
                _lib: lib,
            })
        }
    }

    pub fn snapshot(&self) -> Result<NvmlSnapshot> {
        let mut mem = NvmlMemory::default();
        let mut power_mw: u32 = 0;
        let mut util = NvmlUtilization::default();
        let mut temp: u32 = 0;

        unsafe {
            let rc = (self.fn_mem_info)(self.device, &mut mem);
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlDeviceGetMemoryInfo failed: {rc}"));
            }
            let _ = (self.fn_power_usage)(self.device, &mut power_mw);
            let _ = (self.fn_util_rates)(self.device, &mut util);
            let _ =
                (self.fn_temperature)(self.device, 0 /* NVML_TEMPERATURE_GPU */, &mut temp);
        }

        let total_energy_joules = self.fn_total_energy.and_then(|f| {
            let mut mj: u64 = 0;
            let rc = unsafe { f(self.device, &mut mj) };
            if rc == NVML_SUCCESS {
                Some(mj as f64 / 1000.0)
            } else {
                None
            }
        });

        Ok(NvmlSnapshot {
            total_vram_mib: mem.total as f64 / (1024.0 * 1024.0),
            used_vram_mib: mem.used as f64 / (1024.0 * 1024.0),
            free_vram_mib: mem.free as f64 / (1024.0 * 1024.0),
            power_watts: power_mw as f64 / 1000.0,
            total_energy_joules,
            gpu_util_pct: util.gpu,
            mem_util_pct: util.memory,
            temp_c: temp,
        })
    }

    /// Enforces the KS-2 VRAM hard cap ([`vram_cap_bytes`]). Returns Err if exceeded,
    /// or if [`VRAM_CAP_ENV`] is malformed (a typo must not silently disable the cap).
    pub fn check_vram_cap(&self) -> Result<NvmlSnapshot> {
        let snap = self.snapshot()?;
        let mib = |v: f64| (v * 1024.0 * 1024.0) as u64;
        let cap = vram_cap_bytes(
            mib(snap.total_vram_mib),
            std::env::var(VRAM_CAP_ENV).ok().as_deref(),
        )?;
        if mib(snap.used_vram_mib) > cap {
            return Err(anyhow!(
                "KS-2 VRAM_HARD_CAP tripped: {:.1} MiB used > {:.1} MiB cap",
                snap.used_vram_mib,
                cap as f64 / (1024.0 * 1024.0)
            ));
        }
        Ok(snap)
    }
}

/// Calls `nvmlShutdown` on drop unless disarmed (ownership passed to `NvmlMonitor`).
struct ShutdownGuard(Option<unsafe extern "C" fn() -> NvmlReturn>);

impl ShutdownGuard {
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        if let Some(shutdown) = self.0.take() {
            // SAFETY: only armed after a successful nvmlInit from the same library,
            // which the caller keeps loaded for the guard's whole lifetime.
            unsafe {
                let _ = shutdown();
            }
        }
    }
}

impl Drop for NvmlMonitor {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fn_shutdown)();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static FAKE_SHUTDOWNS: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn fake_shutdown() -> NvmlReturn {
        FAKE_SHUTDOWNS.fetch_add(1, Ordering::SeqCst);
        NVML_SUCCESS
    }

    #[test]
    fn vram_cap_scales_to_the_card_and_honours_override() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(vram_cap_bytes(12 * GIB, None).unwrap(), VRAM_HARD_CAP_BYTES);
        assert_eq!(vram_cap_bytes(24 * GIB, None).unwrap(), VRAM_HARD_CAP_BYTES);
        assert_eq!(vram_cap_bytes(10 * GIB, None).unwrap(), 10 * GIB / 8 * 7);
        assert_eq!(vram_cap_bytes(8 * GIB, None).unwrap(), 7 * GIB);
        assert_eq!(vram_cap_bytes(0, None).unwrap(), VRAM_HARD_CAP_BYTES);
        assert_eq!(vram_cap_bytes(24 * GIB, Some("20480")).unwrap(), 20 * GIB);
        assert_eq!(vram_cap_bytes(8 * GIB, Some(" ")).unwrap(), 7 * GIB);
        for bad in ["0", "-1", "10.5", "lots"] {
            let err = vram_cap_bytes(8 * GIB, Some(bad)).unwrap_err().to_string();
            assert!(err.contains(VRAM_CAP_ENV), "{bad}: {err}");
        }
    }

    #[test]
    fn shutdown_guard_balances_init_unless_disarmed() {
        drop(ShutdownGuard(Some(fake_shutdown)));
        assert_eq!(FAKE_SHUTDOWNS.load(Ordering::SeqCst), 1);
        ShutdownGuard(Some(fake_shutdown)).disarm();
        assert_eq!(FAKE_SHUTDOWNS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn failed_handle_lookup_leaves_nvml_usable() {
        // A bogus index fails after nvmlInit succeeded: the guard must shut that
        // session down, and a later init must still work normally.
        assert!(NvmlMonitor::init(u32::MAX).is_err());
        if let Ok(nvml) = NvmlMonitor::init(0) {
            assert!(nvml.snapshot().is_ok());
        }
    }
}
