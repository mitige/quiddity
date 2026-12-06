//! `LlmExpertPool`: `llama-server` subprocess lifecycle, VRAM-aware `--models-max`, health check,
//! model discovery and the rotating stderr log.

use super::*;

/// `llama-server` stderr lines kept in memory for diagnostics.
pub(super) const STDERR_TAIL_LINES: usize = 64;

/// `llama-server` stderr lines attached to a boot error.
pub(super) const BOOT_ERROR_TAIL_LINES: usize = 20;

/// The on-disk stderr log rotates to `*.log.1` past this size.
pub(super) const STDERR_LOG_MAX_BYTES: u64 = 4 * 1024 * 1024;

/// A line longer than this is split, so a stream without newlines stays bounded.
pub(super) const STDERR_MAX_LINE_BYTES: u64 = 16 * 1024;

/// `$XDG_STATE_HOME/quiddity/llama-server.log`, falling back to `~/.local/state`.
pub(super) fn llama_server_log_path() -> Option<PathBuf> {
    let non_empty = |key: &str| std::env::var_os(key).filter(|v| !v.is_empty());
    let state = non_empty("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| non_empty("HOME").map(|home| PathBuf::from(home).join(".local/state")))?;
    Some(state.join("quiddity").join("llama-server.log"))
}

/// Append-only log that rotates to `<path>.1` once it exceeds `max_bytes`.
/// Opening it also rotates the previous run's log, so the file never grows
/// across runs and the last run before a crash stays readable.
pub(super) struct RotatingLog {
    pub(super) path: PathBuf,
    pub(super) file: File,
    pub(super) written: u64,
    pub(super) max_bytes: u64,
}

impl RotatingLog {
    pub(super) fn open(path: PathBuf, max_bytes: u64) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
            fs::rename(&path, Self::rotated(&path))?;
        }
        let file = File::create(&path)?;
        Ok(Self {
            path,
            file,
            written: 0,
            max_bytes,
        })
    }

    pub(super) fn rotated(path: &Path) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(".1");
        PathBuf::from(name)
    }

    pub(super) fn write_line(&mut self, line: &[u8]) -> std::io::Result<()> {
        if self.written > 0 && self.written + line.len() as u64 > self.max_bytes {
            fs::rename(&self.path, Self::rotated(&self.path))?;
            self.file = File::create(&self.path)?;
            self.written = 0;
        }
        self.file.write_all(line)?;
        self.written += line.len() as u64;
        Ok(())
    }
}

/// Drains a child's stderr on a background thread (so the child never blocks on
/// a full pipe), mirrors it to a rotating log and keeps the last lines in memory.
pub(super) struct StderrTail {
    pub(super) lines: Arc<Mutex<VecDeque<String>>>,
    pub(super) reader: thread::JoinHandle<()>,
    pub(super) log_path: Option<PathBuf>,
}

impl StderrTail {
    pub(super) fn spawn(stream: impl Read + Send + 'static, log_path: Option<PathBuf>) -> Self {
        Self::spawn_with_limit(stream, log_path, STDERR_LOG_MAX_BYTES)
    }

    pub(super) fn spawn_with_limit(
        stream: impl Read + Send + 'static,
        log_path: Option<PathBuf>,
        max_log_bytes: u64,
    ) -> Self {
        let lines = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        let mut log = log_path
            .clone()
            .and_then(|p| RotatingLog::open(p, max_log_bytes).ok());
        let log_path = log.as_ref().map(|l| l.path.clone());
        let sink = Arc::clone(&lines);
        let reader = thread::spawn(move || {
            let mut reader = BufReader::new(stream);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match (&mut reader)
                    .take(STDERR_MAX_LINE_BYTES)
                    .read_until(b'\n', &mut buf)
                {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
                if let Some(l) = log.as_mut()
                    && l.write_line(&buf).is_err()
                {
                    log = None;
                }
                let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                let mut ring = sink.lock().unwrap_or_else(|p| p.into_inner());
                if ring.len() == STDERR_TAIL_LINES {
                    ring.pop_front();
                }
                ring.push_back(line);
            }
        });
        Self {
            lines,
            reader,
            log_path,
        }
    }

    /// Waits (bounded) for the stream to hit EOF, e.g. after the child exited.
    pub(super) fn wait_drained(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while !self.reader.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The last `n` lines formatted as an error suffix, or "" when nothing was captured.
    pub(super) fn render(&self, n: usize) -> String {
        let ring = self.lines.lock().unwrap_or_else(|p| p.into_inner());
        let skip = ring.len().saturating_sub(n);
        let tail: Vec<&str> = ring.iter().skip(skip).map(String::as_str).collect();
        if tail.is_empty() {
            return String::new();
        }
        let log = self
            .log_path
            .as_ref()
            .map(|p| format!(", full log: {}", p.display()))
            .unwrap_or_default();
        format!(
            "\n--- last {} line(s) of llama-server stderr{log} ---\n{}",
            tail.len(),
            tail.join("\n")
        )
    }
}

/// Manages the local loopback `llama-server` router subprocess serving discovered GGUF experts.
pub struct LlmExpertPool {
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) child: Option<Child>,
    pub catalog: ExpertCatalog,
}

impl Drop for LlmExpertPool {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl LlmExpertPool {
    /// Boots (or attaches to via `HAEC_LLM_URL`) the local loopback `llama-server` router.
    ///
    /// Automatically adapts `--models-max` to live NVML free VRAM (`2` when `>= 9.4 GiB` free
    /// so 4B + 9B stay hot simultaneously; `1` otherwise with `--fit on` for zero-OOM LRU swap).
    pub fn start(workspace_root: &Path, nvml_free_mib: f32) -> Result<Self> {
        // Optional attachment to an already-running local OpenAI-compatible server.
        if let Ok(url) = std::env::var("HAEC_LLM_URL")
            && let Some((host, port)) = parse_http_host_port(&url)
        {
            let mut pool = Self {
                host,
                port,
                child: None,
                catalog: ExpertCatalog {
                    models_max: 2,
                    ..Default::default()
                },
            };
            pool.discover_models_from_server()?;
            return Ok(pool);
        }

        let models_dir = workspace_root.join("models");
        if !models_dir.is_dir() || !dir_has_gguf(&models_dir) {
            return Err(anyhow!(
                "no GGUF expert models found in {}",
                models_dir.display()
            ));
        }

        let llama_bin = find_llama_server_bin()
            .ok_or_else(|| anyhow!("llama-server binary not found (set LLAMA_SERVER_BIN)"))?;

        let port = pick_ephemeral_loopback_port()?;
        let models_max = if nvml_free_mib >= 9_400.0 { 2 } else { 1 };

        let mut cmd = Command::new(&llama_bin);
        cmd.arg("--models-dir")
            .arg(&models_dir)
            .arg("--models-max")
            .arg(models_max.to_string())
            .arg("--parallel")
            .arg("1")
            .arg("--ctx-size")
            .arg("8192")
            .arg("--fit")
            .arg("on")
            .arg("--fit-target")
            .arg("512")
            .arg("--flash-attn")
            .arg("auto")
            .arg("--jinja")
            .arg("--reasoning-format")
            .arg("deepseek")
            .arg("--sleep-idle-seconds")
            .arg("300")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        if let Some(icd) = nixos_vulkan_icd() {
            cmd.env("VK_ICD_FILENAMES", icd);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", llama_bin.display()))?;
        let stderr_tail = child
            .stderr
            .take()
            .map(|stderr| StderrTail::spawn(stderr, llama_server_log_path()));
        let boot_log = |tail: &Option<StderrTail>| {
            tail.as_ref()
                .map(|t| t.render(BOOT_ERROR_TAIL_LINES))
                .unwrap_or_default()
        };

        let mut pool = Self {
            host: "127.0.0.1".to_string(),
            port,
            child: Some(child),
            catalog: ExpertCatalog {
                models_max,
                ..Default::default()
            },
        };

        // Wait up to 12 seconds for router `/health` readiness (fast: router starts before loading weights).
        let deadline = Instant::now() + Duration::from_secs(12);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Some(ch) = pool.child.as_mut()
                && let Ok(Some(status)) = ch.try_wait()
            {
                if let Some(tail) = &stderr_tail {
                    tail.wait_drained(Duration::from_millis(500));
                }
                return Err(anyhow!(
                    "llama-server exited prematurely with {status}{}",
                    boot_log(&stderr_tail)
                ));
            }
            if pool.check_health() {
                ready = true;
                break;
            }
            thread::sleep(Duration::from_millis(120));
        }
        if !ready {
            return Err(anyhow!(
                "timed out waiting for local llama-server on 127.0.0.1:{port}{}",
                boot_log(&stderr_tail)
            ));
        }

        pool.discover_models_from_server()?;
        Ok(pool)
    }

    pub(super) fn check_health(&self) -> bool {
        let Ok((status, _)) = self.http_get("/health", Duration::from_secs(1)) else {
            return false;
        };
        status == 200
    }

    pub(super) fn discover_models_from_server(&mut self) -> Result<()> {
        let (status, body) = self
            .http_get("/v1/models", Duration::from_secs(3))
            .context("querying /v1/models")?;
        if status != 200 {
            return Err(anyhow!("GET /v1/models returned HTTP {status}: {body}"));
        }
        let parsed: Value = serde_json::from_str(&body).context("parsing /v1/models JSON")?;
        let mut ids: Vec<String> = Vec::new();
        if let Some(arr) = parsed.get("data").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    ids.push(id.to_string());
                }
            }
        }

        for id in &ids {
            self.catalog.register_model_id(id);
        }

        // Fallback if model filenames didn't contain size hints. The helper
        // applies the same preview exclusion to this alternate assignment path.
        if !self.catalog.has_4b && !self.catalog.has_9b {
            for id in &ids {
                self.catalog.register_fallback_model_id(id);
            }
        }

        if let Ok(preferred) = std::env::var("HAEC_DEEP_MODEL")
            && !preferred.trim().is_empty()
        {
            let selected = ids
                .iter()
                .find(|id| {
                    *id == &preferred
                        || id
                            .trim_end_matches(".gguf")
                            .eq_ignore_ascii_case(&preferred)
                })
                .ok_or_else(|| {
                    anyhow!(
                        "HAEC_DEEP_MODEL={preferred:?} was not reported by llama-server; available: {}",
                        ids.join(", ")
                    )
                })?;
            self.catalog.model_9b_id = Some(selected.clone());
            self.catalog.has_9b = true;
        }

        if !self.catalog.has_any_llm() {
            return Err(anyhow!("llama-server reported 0 models in /v1/models"));
        }
        Ok(())
    }
}

pub(super) fn dir_has_gguf(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.path()
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    })
}

pub(super) fn pick_ephemeral_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// NixOS keeps the NVIDIA Vulkan ICD outside the loader's search path, so point llama-server
/// at it there. Elsewhere (or when the user already exported `VK_ICD_FILENAMES`, which the
/// child inherits) the Vulkan loader's own discovery is left alone.
pub(super) fn nixos_vulkan_icd() -> Option<&'static Path> {
    const NIXOS_NVIDIA_ICD: &str = "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json";
    let icd = Path::new(NIXOS_NVIDIA_ICD);
    (std::env::var_os("VK_ICD_FILENAMES").is_none() && icd.is_file()).then_some(icd)
}

/// Locates `llama-server` from `LLAMA_SERVER_BIN`, `PATH`, or (on Nix) `/nix/store/*-llama-cpp-*`.
pub fn find_llama_server_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LLAMA_SERVER_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("llama-server");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    // Scan `/nix/store` preferring Vulkan-linked builds (`libggml-vulkan.so` present).
    if let Ok(entries) = fs::read_dir("/nix/store") {
        let mut vulkan_match: Option<PathBuf> = None;
        let mut any_match: Option<PathBuf> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if !name_s.contains("llama-cpp") || name_s.ends_with(".drv") {
                continue;
            }
            let bin = entry.path().join("bin").join("llama-server");
            if !bin.is_file() {
                continue;
            }
            if entry.path().join("bin").join("libggml-vulkan.so").is_file()
                || entry.path().join("lib").join("libggml-vulkan.so").is_file()
            {
                vulkan_match = Some(bin);
                break;
            }
            if any_match.is_none() {
                any_match = Some(bin);
            }
        }
        return vulkan_match.or(any_match);
    }
    None
}
