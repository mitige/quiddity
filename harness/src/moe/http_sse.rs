//! Loopback HTTP/1.1 client: chunked bodies, cancellable reads, UTF-8-safe SSE line buffering
//! and the streamed chat completion with mid-stream `<retrieve>` detection.

use super::*;

/// One streamed chunk emitted during local LLM SSE completion.
#[derive(Debug, Clone)]
pub struct StreamChunk {
    pub raw_text: String,
    pub tokens_out: usize,
    pub tok_per_s: f32,
    pub thinking_s: f32,
}

/// Result of one SSE chat-completion call to a local expert.
#[derive(Debug, Clone)]
pub struct LlmTurnOutcome {
    pub raw_text: String,
    pub tokens_out: usize,
    pub elapsed_s: f32,
    pub thinking_s: f32,
    pub stopped_at_retrieve: bool,
    pub cancelled: bool,
}

impl LlmExpertPool {
    pub(super) fn http_get(&self, path: &str, timeout: Duration) -> Result<(u16, String)> {
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
            self.host, self.port
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let status = parse_http_status(&status_line)?;

        let mut is_chunked = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if line.to_ascii_lowercase().starts_with("transfer-encoding:")
                && line.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }

        let body = if is_chunked {
            read_chunked_body_to_string(&mut reader)?
        } else {
            let mut s = String::new();
            reader.read_to_string(&mut s)?;
            s
        };
        Ok((status, body))
    }

    /// Streams a chat completion from the selected local expert over loopback SSE.
    ///
    /// Automatically merges `delta.reasoning_content` (wrapped in `<think>...</think>`) and
    /// `delta.content`, supports `prefix_raw` (when continuing after `<retrieve>` or `<err>`),
    /// stops cleanly at `</retrieve>` when `stop_on_retrieve` is enabled, and honors `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_chat_completion(
        &self,
        expert: ActiveExpert,
        messages: &[(String, String)],
        mode: GenerationMode,
        max_tokens: usize,
        temperature: f32,
        stop_on_retrieve: bool,
        prefix_raw: &str,
        cancel: &AtomicBool,
        mut on_chunk: impl FnMut(StreamChunk),
    ) -> Result<LlmTurnOutcome> {
        let model_id = self.catalog.model_id_for(expert).ok_or_else(|| {
            anyhow!(
                "expert {:?} is not available in local model catalog",
                expert
            )
        })?;

        let msg_json: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({ "role": role, "content": content }))
            .collect();

        let enable_thinking = mode != GenerationMode::Fast;
        let reasoning_budget: i32 = match mode {
            GenerationMode::Fast => 0,
            GenerationMode::Adaptive => 320,
            GenerationMode::DeepThink => 768,
        };
        let is_qwen4 = model_id.to_ascii_lowercase().contains("qwen4");
        // Qwen4's model card recommends top_p=0.95/top_k=20 without penalties
        // for thinking, and top_p=0.80/top_k=20/presence=1.5 for non-thinking.
        // Preserve the caller's temperature, including low-temperature Rust repair.
        let (top_p, top_k, presence_penalty, repeat_penalty) = if is_qwen4 {
            if enable_thinking {
                (0.95, 20, 0.0, 1.0)
            } else {
                (0.80, 20, 1.5, 1.0)
            }
        } else {
            (0.92, 24, 0.0, 1.08)
        };

        let mut payload = json!({
            "model": model_id,
            "messages": msg_json,
            "stream": true,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "repeat_penalty": repeat_penalty,
            "reasoning_budget": reasoning_budget,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            }
        });

        if stop_on_retrieve {
            payload["stop"] = json!(["</retrieve>"]);
        }

        let body_bytes = serde_json::to_vec(&payload)?;
        let mut stream =
            TcpStream::connect((self.host.as_str(), self.port)).with_context(|| {
                format!("connecting to llama-server on {}:{}", self.host, self.port)
            })?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        // Short read timeout so cancel button is responsive even while llama-server swaps/prefills!
        stream.set_read_timeout(Some(Duration::from_millis(250)))?;

        let header = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            body_bytes.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&body_bytes)?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let t0 = Instant::now();

        // Read HTTP status line (may wait briefly while llama-server hot-swaps 4B <-> 9B!).
        let status_line = read_line_cancellable(&mut reader, cancel, Duration::from_secs(45))?;
        if cancel.load(Ordering::SeqCst) {
            return Ok(LlmTurnOutcome {
                raw_text: prefix_raw.to_string(),
                tokens_out: 0,
                elapsed_s: t0.elapsed().as_secs_f32(),
                thinking_s: 0.0,
                stopped_at_retrieve: false,
                cancelled: true,
            });
        }
        let status = parse_http_status(&status_line)?;

        let mut is_chunked = false;
        loop {
            let line = read_line_cancellable(&mut reader, cancel, Duration::from_secs(10))?;
            if line.is_empty() || line == "\r\n" || line == "\n" {
                break;
            }
            let low = line.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
                is_chunked = true;
            }
        }

        if status != 200 {
            let err_body = if is_chunked {
                read_chunked_body_to_string(&mut reader).unwrap_or_default()
            } else {
                let mut s = String::new();
                let _ = reader.read_to_string(&mut s);
                s
            };
            return Err(anyhow!(
                "llama-server returned HTTP {status} for {model_id}: {}",
                err_body.chars().take(280).collect::<String>()
            ));
        }

        let mut raw_text = prefix_raw.to_string();
        let mut reasoning_open = false;
        let mut think_start: Option<Instant> = None;
        let mut thinking_s = 0.0f32;
        let mut tokens_out = 0usize;
        let mut first_token_at: Option<Instant> = None;
        let mut last_emit = Instant::now();
        let mut sse_buf = SseLineBuffer::default();
        let mut done = false;
        let mut cancelled = false;
        let mut stopped_at_retrieve = false;

        let mut process_sse_line = |line: &str| -> bool {
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                return false;
            };
            let data = data.trim();
            if data == "[DONE]" {
                return true;
            }
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                return false;
            };
            let Some(choice) = val
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            else {
                return false;
            };

            if let Some(delta) = choice.get("delta") {
                if let Some(rc) = delta.get("reasoning_content").and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    if first_token_at.is_none() {
                        first_token_at = Some(Instant::now());
                    }
                    if !reasoning_open {
                        raw_text.push_str("<think>");
                        reasoning_open = true;
                        think_start = Some(Instant::now());
                    }
                    raw_text.push_str(rc);
                    tokens_out += 1;
                }
                if let Some(ct) = delta.get("content").and_then(Value::as_str)
                    && !ct.is_empty()
                {
                    if first_token_at.is_none() {
                        first_token_at = Some(Instant::now());
                    }
                    if reasoning_open {
                        raw_text.push_str("</think>\n");
                        if let Some(ts) = think_start.take() {
                            thinking_s += ts.elapsed().as_secs_f32();
                        }
                        reasoning_open = false;
                    }
                    raw_text.push_str(ct);
                    tokens_out += 1;
                }
            }

            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str)
                && fr == "stop"
            {
                // Detect if generation stopped right at `</retrieve>` stop sequence.
                if stop_on_retrieve && has_unclosed_retrieve(&raw_text) {
                    raw_text.push_str("</retrieve>");
                    stopped_at_retrieve = true;
                }
            }

            let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
            let gen_s = first_token_at.map_or(elapsed_s, |ft| ft.elapsed().as_secs_f32().max(0.02));
            let tok_per_s = tokens_out as f32 / gen_s;
            let live_think = if reasoning_open {
                thinking_s + think_start.map_or(0.0, |ts| ts.elapsed().as_secs_f32())
            } else {
                thinking_s
            };
            if tokens_out <= 3 || last_emit.elapsed().as_millis() >= 24 {
                on_chunk(StreamChunk {
                    raw_text: raw_text.clone(),
                    tokens_out,
                    tok_per_s,
                    thinking_s: live_think,
                });
                last_emit = Instant::now();
            }
            false
        };

        if is_chunked {
            while !done {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                let size_line =
                    match read_line_cancellable(&mut reader, cancel, Duration::from_secs(30)) {
                        Ok(l) if !l.is_empty() => l,
                        Ok(_) => break,
                        Err(_) if cancel.load(Ordering::SeqCst) => {
                            cancelled = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    };
                let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
                if hex_part.is_empty() {
                    continue;
                }
                let chunk_len = usize::from_str_radix(hex_part, 16)
                    .with_context(|| format!("invalid chunk size '{hex_part}'"))?;
                if chunk_len == 0 {
                    break;
                }
                let chunk_bytes = read_exact_cancellable(&mut reader, chunk_len, cancel)?;
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                // Consume trailing \r\n after chunk payload.
                let _ = read_line_cancellable(&mut reader, cancel, Duration::from_secs(2));
                // Buffer raw bytes: a chunk boundary may split a multi-byte UTF-8 character, so
                // only complete `\n`-terminated lines are decoded (P0-3).
                sse_buf.push(&chunk_bytes);
                while let Some(line) = sse_buf.next_line() {
                    if process_sse_line(&line) {
                        done = true;
                        break;
                    }
                }
            }
        } else {
            while !done {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                let line = match read_line_cancellable(&mut reader, cancel, Duration::from_secs(30))
                {
                    Ok(l) if !l.is_empty() => l,
                    Ok(_) => break,
                    Err(_) if cancel.load(Ordering::SeqCst) => {
                        cancelled = true;
                        break;
                    }
                    Err(e) => return Err(e),
                };
                if process_sse_line(&line) {
                    done = true;
                }
            }
        }

        if reasoning_open {
            raw_text.push_str("</think>");
            if let Some(ts) = think_start.take() {
                thinking_s += ts.elapsed().as_secs_f32();
            }
        }

        // Also catch case where the model emitted literal `</retrieve>` inline without tripping stop.
        if stop_on_retrieve && !stopped_at_retrieve && ends_with_unanswered_retrieve(&raw_text) {
            stopped_at_retrieve = true;
        }

        let elapsed_s = t0.elapsed().as_secs_f32().max(0.001);
        Ok(LlmTurnOutcome {
            raw_text,
            tokens_out,
            elapsed_s,
            thinking_s,
            stopped_at_retrieve,
            cancelled,
        })
    }
}

/// Extracts the query inside the final `<retrieve>...</retrieve>` block (if unanswered by `<result>`).
pub fn extract_last_retrieve_query(raw: &str) -> Option<String> {
    let start = raw.rfind("<retrieve>")?;
    let after = start + "<retrieve>".len();
    let end_rel = raw[after..].find("</retrieve>")?;
    let tail = &raw[after + end_rel + "</retrieve>".len()..];
    if tail.contains("<result>") {
        return None;
    }
    let q = raw[after..after + end_rel].trim();
    if q.is_empty() {
        None
    } else {
        Some(q.to_string())
    }
}

pub(super) fn has_unclosed_retrieve(raw: &str) -> bool {
    let Some(open) = raw.rfind("<retrieve>") else {
        return false;
    };
    !raw[open..].contains("</retrieve>")
}

pub(super) fn ends_with_unanswered_retrieve(raw: &str) -> bool {
    extract_last_retrieve_query(raw).is_some()
}

pub(super) fn parse_http_host_port(url: &str) -> Option<(String, u16)> {
    let trimmed = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let host_port = trimmed.split('/').next()?;
    if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().ok()?;
        Some((h.to_string(), port))
    } else {
        Some((host_port.to_string(), 8080))
    }
}

pub(super) fn parse_http_status(status_line: &str) -> Result<u16> {
    let mut parts = status_line.split_whitespace();
    let _http = parts
        .next()
        .ok_or_else(|| anyhow!("empty HTTP response status line"))?;
    let code_str = parts
        .next()
        .ok_or_else(|| anyhow!("malformed HTTP status line: '{status_line}'"))?;
    code_str
        .parse::<u16>()
        .with_context(|| format!("invalid HTTP status code '{code_str}'"))
}

/// Accumulates raw SSE bytes and yields complete lines.
///
/// `\n` (0x0A) never occurs inside a multi-byte UTF-8 sequence, so decoding whole lines can never
/// split a character, whereas decoding each HTTP chunk eagerly turns split characters into U+FFFD.
#[derive(Debug, Default)]
pub(super) struct SseLineBuffer {
    pub(super) buf: Vec<u8>,
}

impl SseLineBuffer {
    pub(super) fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Pops the next complete line (without its `\n`), decoded as UTF-8.
    pub(super) fn next_line(&mut self) -> Option<String> {
        let nl = self.buf.iter().position(|&b| b == b'\n')?;
        let line: Vec<u8> = self.buf.drain(..=nl).collect();
        Some(String::from_utf8_lossy(&line[..nl]).into_owned())
    }
}

/// Reads one `\n`-terminated line, tolerating socket read timeouts until `max_wait` elapses.
///
/// Bytes are accumulated with `read_until`, which keeps what it already consumed when a read
/// times out mid-line. (`BufRead::read_line` into a `String` truncates its partial output on
/// error even though the bytes were consumed, silently losing data.)
pub(super) fn read_line_cancellable<R: BufRead>(
    reader: &mut R,
    cancel: &AtomicBool,
    max_wait: Duration,
) -> Result<String> {
    let deadline = Instant::now() + max_wait;
    let mut buf = Vec::new();
    let decode = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Ok(decode(&buf));
        }
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => return Ok(decode(&buf)),
            Ok(_) => {
                if buf.ends_with(b"\n") {
                    return Ok(decode(&buf));
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::Interrupted =>
            {
                if Instant::now() >= deadline {
                    return Err(anyhow!("timed out waiting for local llama-server response"));
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
}

pub(super) fn read_exact_cancellable<R: Read>(
    reader: &mut R,
    len: usize,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    let mut filled = 0usize;
    let deadline = Instant::now() + Duration::from_secs(30);
    while filled < len {
        if cancel.load(Ordering::SeqCst) {
            out.truncate(filled);
            return Ok(out);
        }
        match reader.read(&mut out[filled..]) {
            Ok(0) => {
                out.truncate(filled);
                break;
            }
            Ok(n) => filled += n,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::Interrupted =>
            {
                if Instant::now() >= deadline {
                    return Err(anyhow!("timed out reading chunk from llama-server"));
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

pub(super) fn read_chunked_body_to_string<R: BufRead>(reader: &mut R) -> Result<String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() {
            continue;
        }
        let chunk_len = usize::from_str_radix(hex_part, 16)?;
        if chunk_len == 0 {
            break;
        }
        let mut buf = vec![0u8; chunk_len];
        reader.read_exact(&mut buf)?;
        out.extend_from_slice(&buf);
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(String::from_utf8_lossy(&out).to_string())
}
