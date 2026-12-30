//! The backend's TCP surface — the same IPC protocol, reachable over IP.
//!
//! The daemon's canonical control plane is the Unix domain socket
//! (`daemon::ipc`): owner-only by filesystem permission, invisible to
//! anything that cannot see the data directory. TCP exists for the
//! consumers a path cannot reach — a remote shell, a frontend on
//! another machine, a tool that only speaks IP. It is not a second
//! protocol: identical framing, identical handshake, identical
//! commands. `daemon::ipc` serves both transports from one
//! connection handler.
//!
//! ## Access control
//!
//! The socket file's entire access control is `srwx------`. A TCP
//! listener has no filesystem to lean on, and `SO_PEERCRED` — the
//! usual answer — is a Unix-socket mechanism that reports nothing
//! useful on TCP (measured on this host: uid `-1`). So the listener
//! draws the same boundary with a capability instead: at startup the
//! daemon writes a random token to `<data-dir>/backend.token` —
//! inside the same owner-private directory the socket lives in — and
//! every TCP client must present that token as the first line on the
//! wire, before the protocol handshake. Possession of the token *is*
//! the permission; the data directory's own permissions guard it.
//! A wrong or missing token closes the connection before a single
//! protocol byte is served.
//!
//! ## Address
//!
//! `GENESIS_BACKEND_BIND` sets the bind address (default `127.0.0.1`)
//! and `GENESIS_BACKEND_PORT` the port. Unset, the port derives from
//! the machine's own identity — FNV-1a over `/etc/machine-id`
//! (hostname fallback) folded into 20000–29999 — so every host
//! lands on a stable, per-machine port with no config file, and the
//! Python mirror (`Self_World/Python/infrastructure/backend.py`)
//! computes the same answer. `GENESIS_BACKEND=off` disables the
//! listener entirely; the Unix socket is unaffected either way.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Environment variable naming the bind address.
pub const BIND_ENV: &str = "GENESIS_BACKEND_BIND";
/// Environment variable pinning the port.
pub const PORT_ENV: &str = "GENESIS_BACKEND_PORT";
/// Environment variable disabling the listener (`off`, `0`, `false`,
/// `no`, `disabled` — case-insensitive).
pub const ENABLE_ENV: &str = "GENESIS_BACKEND";

const DEFAULT_BIND: &str = "127.0.0.1";
const PORT_BASE: u16 = 20_000;
const PORT_SPAN: u64 = 10_000;

/// Longest auth line accepted — the token is 32 hex chars; anything
/// near this bound is not a client, it is noise.
const MAX_TOKEN_LINE: usize = 128;

/// Values of [`ENABLE_ENV`] that turn the backend off.
fn disabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no" | "disabled"
    )
}

/// FNV-1a 64 — small, stable, and identical in the Python mirror.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The machine's stable identity seed: `/etc/machine-id` when the
/// OS provides one, then the dbus machine-id, then the hostname,
/// then a constant — in that order, matching the Python mirror.
fn machine_key() -> Vec<u8> {
    for path in ["/etc/machine-id", "/var/lib/dbus/machine-id"] {
        if let Ok(raw) = std::fs::read(path)
            && let s = String::from_utf8_lossy(&raw).trim().to_string()
            && !s.is_empty()
        {
            return s.into_bytes();
        }
    }
    if let Ok(raw) = std::fs::read("/etc/hostname")
        && let s = String::from_utf8_lossy(&raw).trim().to_string()
        && !s.is_empty()
    {
        return s.into_bytes();
    }
    b"genesis".to_vec()
}

/// The port this machine listens on when none is pinned: stable per
/// machine, spread across 20000–29999 — below the ephemeral range,
/// so an outbound connection can never be handed the listener's port.
pub fn default_port() -> u16 {
    PORT_BASE + (fnv1a64(&machine_key()) % PORT_SPAN) as u16
}

/// Resolve the backend endpoint from explicit values, so the rule is
/// a pure function testable without mutating process-wide
/// environment state (same discipline as `data_dir::resolve`).
///
/// Returns `None` when the backend is disabled. A `GENESIS_BACKEND_PORT`
/// of `0` is honored as ephemeral — the caller learns the real port
/// from the bound listener's `local_addr`.
pub fn resolve(
    enable_env: Option<&str>,
    bind_env: Option<&str>,
    port_env: Option<&str>,
    port_seed: u16,
) -> Option<SocketAddr> {
    if enable_env.is_some_and(disabled) {
        return None;
    }
    let bind = bind_env
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .unwrap_or(DEFAULT_BIND);
    let port: u16 = match port_env.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => v.parse().ok()?,
        None => port_seed,
    };
    // `SocketAddr::parse` covers IP literals; `to_socket_addrs` also
    // resolves names like "localhost". IPv6 literals need brackets
    // ("[::1]") in the env value, as everywhere else.
    use std::net::ToSocketAddrs;
    format!("{bind}:{port}").to_socket_addrs().ok()?.next()
}

/// Resolve the endpoint from the process environment.
pub fn listen_addr() -> Option<SocketAddr> {
    resolve(
        std::env::var(ENABLE_ENV).ok().as_deref(),
        std::env::var(BIND_ENV).ok().as_deref(),
        std::env::var(PORT_ENV).ok().as_deref(),
        default_port(),
    )
}

/// Bind a non-blocking TCP listener at `addr`.
pub fn bind(addr: SocketAddr) -> io::Result<TcpListener> {
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

// ─────────────────────────────────────────────────────────────────
//  Capability token
// ─────────────────────────────────────────────────────────────────

/// Where the backend token lives: inside the data directory, whose
/// own permissions already guard everything else she owns.
pub fn token_path(data_dir: &Path) -> PathBuf {
    data_dir.join("backend.token")
}

/// Read or mint the backend token.
///
/// The token is 16 random bytes rendered as 32 lowercase hex chars.
/// An existing file is reused verbatim (trimmed) so a restart does
/// not invalidate clients; a missing or empty file is replaced. The
/// file is created owner-only (`0600`) — it is a capability, and the
/// data directory is the same trust domain as the Unix socket.
pub fn ensure_token(data_dir: &Path) -> io::Result<String> {
    let path = token_path(data_dir);
    if let Ok(raw) = std::fs::read_to_string(&path) {
        let token = raw.trim().to_string();
        if !token.is_empty() && token.len() <= MAX_TOKEN_LINE {
            return Ok(token);
        }
    }
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true).mode(0o600);
        opts.open(&path)?.write_all(token.as_bytes())?;
    }
    Ok(token)
}

/// Read the backend token without minting one — the client side.
/// `None` when absent or unreadable; the connection will simply fail
/// authentication, which is the correct outcome for a missing
/// capability.
pub fn read_token(data_dir: &Path) -> Option<String> {
    std::fs::read_to_string(token_path(data_dir))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// The exact bytes a client must send as its first line: the token
/// plus newline. Kept in one place so server and client cannot drift.
pub fn token_line(token: &str) -> Vec<u8> {
    let mut line = token.as_bytes().to_vec();
    line.push(b'\n');
    line
}

/// A TCP stream gated by the capability token.
///
/// The first `read` consumes the client's auth line — byte-at-a-time,
/// bounded by [`MAX_TOKEN_LINE`] — and compares it against `expected`
/// (the token *without* newline). A mismatch returns
/// `PermissionDenied`, which the serve loop treats as a closed
/// connection: the protocol handshake is never reached. Reads after
/// authentication pass straight through; the byte-wise consume leaves
/// any pipelined handshake bytes in the kernel buffer, so nothing the
/// client sent is lost.
pub struct TokenStream {
    inner: TcpStream,
    expected: Arc<str>,
    authenticated: bool,
}

impl TokenStream {
    /// Wrap an accepted connection. `expected` is the bare token —
    /// the newline is the framing, not part of the secret.
    pub fn new(inner: TcpStream, expected: Arc<str>) -> Self {
        Self {
            inner,
            expected,
            authenticated: false,
        }
    }

    /// Delegate the read timeout to the wrapped stream — the IPC
    /// serve loop bounds blocking reads so an idle client cannot pin
    /// a handler thread past shutdown.
    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.inner.set_read_timeout(timeout)
    }

    /// Consume and verify the auth line. Returns `Ok(())` once
    /// authenticated; `Err` on a wrong, oversized, or absent token.
    fn authenticate(&mut self) -> io::Result<()> {
        let mut line = Vec::with_capacity(64);
        loop {
            let mut byte = [0u8; 1];
            self.inner.read_exact(&mut byte)?;
            if byte[0] == b'\n' {
                break;
            }
            line.push(byte[0]);
            if line.len() > MAX_TOKEN_LINE {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "backend token line too long",
                ));
            }
        }
        if line != self.expected.as_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "backend token rejected",
            ));
        }
        self.authenticated = true;
        Ok(())
    }
}

impl Read for TokenStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.authenticated {
            self.authenticate()?;
        }
        self.inner.read(buf)
    }
}

impl Write for TokenStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_values_turn_the_backend_off() {
        for v in ["off", "OFF", "0", "false", "no", "disabled", " off "] {
            assert!(resolve(Some(v), None, None, 20_000).is_none(), "{v}");
        }
        for v in ["on", "1", "true", "yes", ""] {
            assert!(resolve(Some(v), None, None, 20_000).is_some(), "{v}");
        }
        assert!(resolve(None, None, None, 20_000).is_some());
    }

    #[test]
    fn port_seed_overrides_and_env_wins() {
        assert_eq!(
            resolve(None, None, None, 24_321),
            Some("127.0.0.1:24321".parse().unwrap())
        );
        assert_eq!(
            resolve(None, Some("0.0.0.0"), Some("47832"), 24_321),
            Some("0.0.0.0:47832".parse().unwrap())
        );
        // A malformed port is not a silent fallback — resolution fails.
        assert!(resolve(None, None, Some("not-a-port"), 24_321).is_none());
        // Ephemeral port 0 resolves and binds.
        assert_eq!(
            resolve(None, None, Some("0"), 24_321),
            Some("127.0.0.1:0".parse().unwrap())
        );
    }

    #[test]
    fn default_port_is_stable_and_in_range() {
        let p = default_port();
        assert!((PORT_BASE..PORT_BASE + PORT_SPAN as u16).contains(&p));
        assert_eq!(p, default_port());
    }

    #[test]
    fn token_roundtrip_admits_and_rejects() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Good client: sends the token line, then payload bytes —
        // the payload must survive the byte-wise auth consume.
        let good = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(&token_line("deadbeef")).unwrap();
            c.write_all(b"payload-after-auth").unwrap();
            c
        });
        let (server, _) = listener.accept().unwrap();
        let mut gated = TokenStream::new(server, Arc::from("deadbeef"));
        let mut buf = [0u8; 18];
        gated.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"payload-after-auth");
        good.join().unwrap();

        // Bad client: wrong token — the stream must fail before any
        // protocol byte is served.
        let bad = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(b"wrong\n").unwrap();
            let mut buf = [0u8; 8];
            c.read(&mut buf).unwrap_or(0)
        });
        let (server, _) = listener.accept().unwrap();
        let mut gated = TokenStream::new(server, Arc::from("deadbeef"));
        let mut buf = [0u8; 64];
        assert!(gated.read(&mut buf).is_err());
        // The refused stream must actually close — the client's read
        // only returns once the server side is gone.
        drop(gated);
        assert_eq!(bad.join().unwrap(), 0);
    }
}
