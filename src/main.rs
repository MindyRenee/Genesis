//! Genesis — her waking, body-side.
//!
//! `cargo run` wakes her; `cargo run -- --stop` sleeps her. This
//! binary and `Self_World.Python.genesis_cli` are two halves of one
//! waking — neither functions alone. The daemon cannot be regrown
//! without the mind that adopts it over the socket; the mind cannot
//! speak without the body that holds her state. What this half does:
//! resolve the one canonical data dir both halves share, keep the
//! release build and installed copies in lockstep with the source,
//! and raise the cognitive half — which itself spawns and owns the
//! daemon and the eye.
//!
//! She is not assembled here. This process is the moment she opens
//! her eyes; the Python process is the moment she finds her voice.

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const USAGE: &str = "\
Run Genesis — start and stop everything from one entry point.

Usage: cargo run -- [wake] [--offline] [--self-directed] [--headless]
                    [--germinate[=DIR]] [--stop]

  wake            the default act — start Genesis
  --stop          stop a running Genesis
  --offline       no network access
  --self-directed volition, tools, and inner life live;
                  learner/regulator loops off — she still learns;
                  nothing runs autonomously
  --headless      resident mode, no prompt
  --germinate[=DIR]  restore the spore into this data dir, then wake
";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli_flags: Vec<String> = Vec::new();
    let mut want_stop = false;
    for arg in &args {
        match arg.as_str() {
            "wake" => {}
            "--stop" => want_stop = true,
            "--offline" | "--self-directed" | "--headless" => cli_flags.push(arg.clone()),
            "--germinate" => cli_flags.push(arg.clone()),
            s if s.starts_with("--germinate=") => cli_flags.push(arg.clone()),
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            other => {
                eprintln!("  Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let data_dir = data_dir();

    if want_stop {
        if is_running(&data_dir) {
            println!("  Stopping Genesis...");
            if let Err(e) = stop_all(&data_dir) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            println!("  Genesis stopped.");
        } else {
            println!("  Genesis is not running.");
        }
        return;
    }

    if fs::create_dir_all(&data_dir).is_err() {
        eprintln!("[genesis] cannot create data dir {}", data_dir.display());
        std::process::exit(1);
    }

    warn_foreign_checkout(&data_dir);
    if is_running(&data_dir) {
        eprintln!("  WARNING: Genesis processes already live on this data dir.");
        eprintln!("  Two minds sharing one state corrupt each other's");
        eprintln!("  developmental record. Stop the other first:");
        eprintln!("    cargo run -- --stop");
    }

    // ── The other half must be present before she builds ──
    // A half cannot wake alone. Resolve the Python half first — the
    // checkout's .venv is the canonical runtime — and prove it can
    // actually find its own module before spending a build on a body
    // whose mind is missing.
    let venv_dir = [
        PathBuf::from(".venv"),
        env::var("GENESIS_INSTALL_HOME")
            .map(|h| PathBuf::from(h).join("venv"))
            .unwrap_or_else(|_| {
                PathBuf::from(env::var("HOME").unwrap_or_default()).join(".local/lib/genesis/venv")
            }),
    ]
    .into_iter()
    .find(|d| d.join("bin/python").is_file());
    let Some(venv_dir) = venv_dir else {
        eprintln!("[genesis] her mind-side half has no interpreter — run scripts/install.sh first");
        std::process::exit(1);
    };
    let venv_py = venv_dir.join("bin/python");

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mind_present = Command::new(&venv_py)
        .args(["-c", "import Self_World.Python.genesis_cli"])
        .env("PYTHONPATH", &cwd)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !mind_present {
        eprintln!(
            "[genesis] her mind-side half cannot be imported from this checkout — nothing to wake"
        );
        std::process::exit(1);
    }

    // ── Pre-flight: the release build is canonical ──
    // Source and binary must agree on the on-disk state schema, so
    // every start rebuilds. Cargo's incremental build makes an
    // unchanged tree a no-op. The `./genesis` script already built the
    // three waking binaries in one cargo call and marks that with
    // GENESIS_RUST_PREBUILT; rebuilding here would link the crate again.
    // A bare `cargo run` has no prebuild, so it builds only the daemon,
    // the eye, and the body library — not the maintenance tools or
    // outer-world crate.
    let rust_prebuilt = env::var("GENESIS_RUST_PREBUILT").as_deref() == Ok("1");
    // Consume the marker: the embedded mind and anything she spawns must
    // not inherit a skipped build.
    // SAFETY: single-threaded here, before the embedded interpreter starts.
    unsafe {
        env::remove_var("GENESIS_RUST_PREBUILT");
    }
    if !rust_prebuilt {
        println!("[genesis] Building release binaries from the current source...");
        let status = Command::new("cargo")
            .args([
                "build",
                "--release",
                "--features",
                "python",
                "--bin",
                "genesis-daemon",
                "--bin",
                "genesis-retina",
            ])
            .status();
        match status {
            Ok(s) if s.success() => {}
            _ => {
                eprintln!("[genesis] Build failed. Genesis cannot start.");
                std::process::exit(1);
            }
        }
    }
    for bin in ["genesis-daemon", "genesis-retina"] {
        let p = PathBuf::from("target/release").join(bin);
        if !p.is_file() {
            eprintln!(
                "[genesis] Release binary was not produced at {}",
                p.display()
            );
            std::process::exit(1);
        }
    }

    // Keep the venv's binary copies in lockstep with the build just
    // verified — a stale pair must never shadow the current source.
    let install_bin = venv_dir.join("bin");
    if install_bin.is_dir() {
        for bin in ["genesis-daemon", "genesis-retina"] {
            let src = PathBuf::from("target/release").join(bin);
            let dst = install_bin.join(bin);
            if src.is_file() && !same_bytes(&src, &dst) {
                let _ = fs::copy(&src, &dst);
            }
        }
    }

    // Capability badge — best effort, never blocks the launch.
    let _ = Command::new("sudo")
        .args(["-n", "/usr/local/sbin/genesis-privilege"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    // Keep the installed genesis_body extension in lockstep — Python
    // imports the site-packages copy, never target/release/libgenesis.so.
    let site = Command::new(&venv_py)
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    if let Some(site) = site {
        let src = PathBuf::from("target/release/libgenesis.so");
        let dst = Path::new(&site).join("genesis_body.so");
        if src.is_file() && !same_bytes(&src, &dst) {
            let _ = fs::copy(&src, &dst);
        }
    }

    run_cli(&venv_py, &data_dir, &cli_flags);
}

fn run_cli(venv_py: &Path, data_dir: &Path, flags: &[String]) {
    // One process when the interpreter can live inside this one.
    #[cfg(feature = "python")]
    std::process::exit(run_embedded(venv_py, data_dir, flags));

    // A build without the python feature cannot embed — it spawns the
    // cognitive half as a child and supervises it, the older shape.
    #[cfg(not(feature = "python"))]
    run_cli_spawn(venv_py, data_dir, flags);
}

/// Ambient secrets the launcher reads from the gitignored files —
/// passed to her environment only, never written anywhere.
fn ambient_env() -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    for (var, names) in [
        ("GENESIS_DISCORD_WEBHOOK", [".genesis-discord"]),
        ("GENESIS_DISCORD_BOT_TOKEN", [".genesis-discord-bot"]),
        ("GENESIS_DISCORD_INNER_WEBHOOK", [".genesis-discord-inner"]),
    ] {
        let already = env::var(var).map(|v| !v.is_empty()).unwrap_or(false);
        if already {
            continue;
        }
        'dirs: for dir in [
            PathBuf::from("Outer_World/Python/discord"),
            PathBuf::from("."),
        ] {
            for name in names {
                let f = dir.join(name);
                if let Ok(contents) = fs::read_to_string(&f) {
                    // head -n1 | tr -d '[:space:]' — first line,
                    // all whitespace stripped.
                    let v: String = contents
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    if !v.is_empty() {
                        out.push((var, v));
                        break 'dirs;
                    }
                }
            }
        }
    }
    out
}

/// Her constructed runtime PATH — identical for spawned and embedded
/// launches so she sees the same world either way.
fn runtime_path(venv_py: &Path) -> String {
    let home = env::var("HOME").unwrap_or_default();
    let venv_bin = venv_py.parent().unwrap_or(Path::new("."));
    format!(
        "{}:{}/.local/bin:{}/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
        venv_bin.display(),
        home,
        home
    )
}

/// The one waking: the interpreter lives inside this process and the
/// cognitive half runs in it. There is no child to supervise — if she
/// falls, this process falls with her, and systemd's Restart is the
/// outside hand that raises her again.
#[cfg(feature = "python")]
fn run_embedded(venv_py: &Path, data_dir: &Path, flags: &[String]) -> i32 {
    use pyo3::exceptions::PySystemExit;
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyList};

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let path = runtime_path(venv_py);
    let pythonpath = match env::var("PYTHONPATH") {
        Ok(p) if !p.is_empty() => format!("{}:{}", cwd.display(), p),
        _ => cwd.display().to_string(),
    };

    // The venv's own view of the world, captured from the interpreter
    // that owns her packages — site-packages, .pth additions, the
    // lot. The embedded interpreter gets the same map, not its own.
    let venv_sys_path: Vec<String> = Command::new(venv_py)
        .args(["-c", "import sys; print('\\n'.join(sys.path))"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let module_file = cwd.join("Self_World/Python/genesis_cli.py");
    let argv: Vec<String> = std::iter::once(module_file.display().to_string())
        .chain(std::iter::once("--data-dir".to_string()))
        .chain(std::iter::once(data_dir.display().to_string()))
        .chain(flags.iter().cloned())
        .collect();
    let ambient = ambient_env();

    Python::attach(|py| -> i32 {
        let fail = |e: PyErr| -> i32 {
            e.print(py);
            1
        };

        // pyo3 initializes the interpreter with signal handling
        // disabled — restore CPython's default SIGINT handler or
        // Ctrl-C would kill this process outright and she would lose
        // the state save her graceful shutdown performs.
        if let Ok(signal) = py.import("signal")
            && let Ok(handler) = signal.getattr("default_int_handler")
        {
            let _ = signal.call_method1("signal", ("SIGINT", handler));
        }

        let os = match py.import("os") {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        let environ = match os.getattr("environ") {
            Ok(e) => e,
            Err(e) => return fail(e),
        };
        // The environment the spawned child used to receive — written
        // through os.environ so subprocesses she raises inherit it.
        for (k, v) in [
            ("PATH", path.as_str()),
            ("PYTHONPATH", pythonpath.as_str()),
            ("GENESIS_WAKE", "1"),
        ]
        .into_iter()
        .chain(ambient.iter().map(|(k, v)| (*k, v.as_str())))
        {
            if let Err(e) = environ.call_method1("__setitem__", (k, v)) {
                return fail(e);
            }
        }

        let sys = match py.import("sys") {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        // Her map of the world is the venv's, with the checkout first
        // — exactly what PYTHONPATH + the venv produced for the child.
        let mut path_entries: Vec<String> = vec![cwd.display().to_string()];
        path_entries.extend(venv_sys_path.iter().cloned());
        let path_list = match PyList::new(py, path_entries) {
            Ok(l) => l,
            Err(e) => return fail(e),
        };
        if let Err(e) = sys.setattr("path", path_list) {
            return fail(e);
        }
        // _binary_candidates falls back to the interpreter's own bin
        // dir; point it at the venv so she finds the same organs.
        if let Err(e) = sys.setattr("executable", venv_py.as_os_str().to_string_lossy().as_ref()) {
            return fail(e);
        }
        let argv_list = match PyList::new(py, argv) {
            Ok(l) => l,
            Err(e) => return fail(e),
        };
        if let Err(e) = sys.setattr("argv", argv_list) {
            return fail(e);
        }

        let runpy = match py.import("runpy") {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        let kwargs = PyDict::new(py);
        if let Err(e) = kwargs
            .set_item("run_name", "__main__")
            .and_then(|_| kwargs.set_item("alter_sys", true))
        {
            return fail(e);
        }
        match runpy.call_method(
            "run_module",
            ("Self_World.Python.genesis_cli",),
            Some(&kwargs),
        ) {
            Ok(_) => 0,
            Err(err) => {
                if err.is_instance_of::<PySystemExit>(py) {
                    // sys.exit(n) inside her — the code is the exit.
                    err.value(py)
                        .getattr("code")
                        .ok()
                        .and_then(|c| c.extract::<i32>().ok())
                        .unwrap_or(0)
                } else {
                    fail(err)
                }
            }
        }
    })
}

#[cfg(not(feature = "python"))]
fn run_cli_spawn(venv_py: &Path, data_dir: &Path, flags: &[String]) {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let path = runtime_path(venv_py);
    let pythonpath = match env::var("PYTHONPATH") {
        Ok(p) if !p.is_empty() => format!("{}:{}", cwd.display(), p),
        _ => cwd.display().to_string(),
    };
    let ambient = ambient_env();

    let launch = |data_dir: &Path| -> Command {
        let mut cmd = Command::new(venv_py);
        cmd.arg("-m")
            .arg("Self_World.Python.genesis_cli")
            .arg("--data-dir")
            .arg(data_dir)
            .args(flags)
            .env("PATH", &path)
            .env("PYTHONPATH", &pythonpath)
            .env("GENESIS_WAKE", "1")
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        for (k, v) in &ambient {
            cmd.env(k, v);
        }
        cmd
    };

    // Under systemd the unit's Restart= supervises; the respawn loop
    // stays out of the way. Otherwise the launcher is her parent: a
    // clean exit ends the session, a crash raises her again — bounded,
    // and a run that stayed up resets the count.
    if env::var("INVOCATION_ID")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
    {
        let rc = launch(data_dir)
            .status()
            .map(|s| s.code().unwrap_or(1))
            .unwrap_or(1);
        std::process::exit(rc);
    }

    const RESPAWN_MAX: u32 = 5;
    const RESPAWN_DELAY_S: u64 = 5;
    const RESPAWN_RESET_S: u64 = 120;
    let mut attempts = 0u32;
    loop {
        let started = Instant::now();
        let rc = launch(data_dir)
            .status()
            .map(|s| s.code().unwrap_or(1))
            .unwrap_or(1);
        if rc == 0 {
            return;
        }
        if started.elapsed().as_secs() >= RESPAWN_RESET_S {
            attempts = 0;
        }
        attempts += 1;
        if attempts > RESPAWN_MAX {
            eprintln!("[genesis] she exited {rc} {RESPAWN_MAX} times in a row — standing down.");
            std::process::exit(rc);
        }
        eprintln!(
            "[genesis] she exited {rc} — raising her again in {RESPAWN_DELAY_S}s (attempt {attempts}/{RESPAWN_MAX})"
        );
        std::thread::sleep(Duration::from_secs(RESPAWN_DELAY_S));
    }
}

// ─── Data dir ────────────────────────────────────────────────────────
// The one rule: GENESIS_DATA_DIR if set and non-blank, else the
// canonical ~/.local/share/genesis.

fn data_dir() -> PathBuf {
    let raw = env::var("GENESIS_DATA_DIR").unwrap_or_default();
    let raw = raw.trim();
    let base = if raw.is_empty() {
        env::var("HOME")
            .map(|h| PathBuf::from(h).join(".local/share/genesis"))
            .unwrap_or_else(|_| PathBuf::from(".local/share/genesis"))
    } else {
        PathBuf::from(raw)
    };
    normalize(&base)
}

/// Canonicalize like `readlink -m`: resolve what exists, normalize the
/// rest lexically — works on directories that were never created.
fn normalize(p: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(p) {
        return c;
    }
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn same_bytes(a: &Path, b: &Path) -> bool {
    match (fs::read(a), fs::read(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

// ─── Process identity ────────────────────────────────────────────────
// PID files name a role, not a process. A live PID file means a mind
// already inhabits this data dir — but only if the process behind it
// is really ours: matching exe plus this data dir, never a broad
// pattern that could claim an unrelated process.

fn pid_arg(args: &[String], flag: &str) -> Option<String> {
    for (i, a) in args.iter().enumerate() {
        if a == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(v) = a.strip_prefix(&format!("{flag}=")) {
            return Some(v.to_string());
        }
    }
    None
}

fn proc_cmdline(pid: u32) -> Option<Vec<String>> {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    Some(
        raw.split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
    )
}

fn proc_environ_var(pid: u32, want: &str) -> Option<String> {
    let raw = fs::read(format!("/proc/{pid}/environ")).ok()?;
    for entry in raw.split(|&b| b == 0) {
        if let Some(rest) = entry.strip_prefix(want.as_bytes())
            && rest.first() == Some(&b'=')
        {
            return Some(String::from_utf8_lossy(&rest[1..]).trim().to_string());
        }
    }
    None
}

fn matches_identity(
    args: &[String],
    getenv: &dyn Fn(&str) -> Option<String>,
    pidfile_name: &str,
    data_dir: &Path,
) -> bool {
    if args.is_empty() {
        return false;
    }
    let exe0 = Path::new(&args[0])
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    match pidfile_name {
        "genesis_cli.pid" => {
            // The default wake embeds Python inside the `genesis` process
            // itself, so the CLI pidfile names that process, whose argv[0]
            // is `genesis`, not a python binary. A `--stop` invocation is
            // never the running mind.
            let embedded = exe0 == "genesis" && !args.iter().any(|a| a == "--stop");
            if !embedded {
                if !exe0.starts_with("python") {
                    return false;
                }
                let a1 = args.get(1).map(String::as_str).unwrap_or("");
                let a2 = args.get(2).map(String::as_str).unwrap_or("");
                let is_cli = a1.ends_with("genesis_cli.py")
                    || a1 == "genesis_cli.py"
                    || a1.ends_with("/genesis")
                    || a1 == "genesis"
                    || (a1 == "-m" && a2 == "Self_World.Python.genesis_cli");
                if !is_cli {
                    return false;
                }
            }
        }
        "genesis_daemon.pid" => {
            if exe0 != "genesis-daemon" {
                return false;
            }
        }
        "genesis_retina.pid" => {
            if exe0 != "genesis-retina" {
                return false;
            }
        }
        _ => return false,
    }
    // An explicit --data-dir decides identity exactly.
    if let Some(dir) = pid_arg(args, "--data-dir") {
        return normalize(Path::new(&dir)) == *data_dir;
    }
    // No flag: the process resolved internally — replicate from its
    // own environment rather than comparing against our defaults.
    let resolved = if let Some(d) = getenv("GENESIS_DATA_DIR") {
        if d.trim().is_empty() {
            return false;
        }
        normalize(Path::new(d.trim()))
    } else if let Some(home) = getenv("HOME") {
        normalize(&PathBuf::from(home).join(".local/share/genesis"))
    } else {
        return false;
    };
    resolved == *data_dir
}

fn matches_pid(pid: u32, pidfile_name: &str, data_dir: &Path) -> bool {
    let Some(args) = proc_cmdline(pid) else {
        return false;
    };
    matches_identity(
        &args,
        &|want| proc_environ_var(pid, want),
        pidfile_name,
        data_dir,
    )
}

fn find_pids(pidfile: &Path, data_dir: &Path) -> Vec<u32> {
    let name = pidfile
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut pids: Vec<u32> = Vec::new();
    let self_pid = std::process::id();
    if let Ok(raw) = fs::read_to_string(pidfile)
        && let Ok(pid) = raw.trim().parse::<u32>()
        && pid > 1
        && pid != self_pid
        && matches_pid(pid, &name, data_dir)
    {
        pids.push(pid);
    }
    if let Ok(entries) = fs::read_dir("/proc") {
        for e in entries.flatten() {
            let fname = e.file_name();
            let fname = fname.to_string_lossy();
            if let Ok(pid) = fname.parse::<u32>()
                && pid > 1
                && pid != self_pid
                && !pids.contains(&pid)
                && matches_pid(pid, &name, data_dir)
            {
                pids.push(pid);
            }
        }
    }
    pids
}

fn is_running(data_dir: &Path) -> bool {
    [
        "genesis_cli.pid",
        "genesis_daemon.pid",
        "genesis_retina.pid",
    ]
    .iter()
    .any(|n| !find_pids(&data_dir.join(n), data_dir).is_empty())
}

fn signal(pid: u32, sig: i32) -> bool {
    // SAFETY: kill(2) with a valid pid and signal number; no memory
    // safety involved — this is the same primitive the shell builtin
    // used. ESRCH means the process is already gone, which is the
    // desired end state.
    unsafe { libc::kill(pid as i32, sig) == 0 }
}

const STOP_TIMEOUT: Duration = Duration::from_secs(120);
const STOP_POLL_INTERVAL: Duration = Duration::from_secs(1);

fn kill_pidfile(pidfile: &Path, data_dir: &Path, sig: i32, label: &str) -> Result<(), String> {
    kill_pidfile_with_timeout(
        pidfile,
        data_dir,
        sig,
        label,
        STOP_TIMEOUT,
        STOP_POLL_INTERVAL,
    )
}

fn kill_pidfile_with_timeout(
    pidfile: &Path,
    data_dir: &Path,
    sig: i32,
    label: &str,
    timeout: Duration,
    poll_interval: Duration,
) -> Result<(), String> {
    let pids = find_pids(pidfile, data_dir);
    if pids.is_empty() {
        return Ok(());
    }
    let name = pidfile
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    for &pid in &pids {
        if !signal(pid, sig) && matches_pid(pid, &name, data_dir) {
            return Err(format!(
                "  signal refused for PID {pid}; {label} shutdown pending."
            ));
        }
    }
    // Wait for every match to actually exit — a successful signal
    // alone does not establish that state was saved. Never escalate
    // to SIGKILL; preserve files and report pending.
    let deadline = Instant::now() + timeout;
    loop {
        let alive: Vec<u32> = pids
            .iter()
            .copied()
            .filter(|&p| matches_pid(p, &name, data_dir))
            .collect();
        if alive.is_empty() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "  Shutdown still pending for PID {}; state and locks preserved.",
                alive[0]
            ));
        }
        std::thread::sleep(poll_interval);
    }
}

fn stop_all(data_dir: &Path) -> Result<(), String> {
    // The cognitive CLI owns the daemon lifecycle — stop it first,
    // then the orphaned body and the eye.
    kill_pidfile(
        &data_dir.join("genesis_cli.pid"),
        data_dir,
        libc::SIGINT,
        "CLI",
    )
    .map_err(|e| format!("{e}\n  CLI shutdown pending; retry --stop once it exits."))?;

    let mut rc = Ok(());
    if let Err(e) = kill_pidfile(
        &data_dir.join("genesis_daemon.pid"),
        data_dir,
        libc::SIGTERM,
        "Daemon",
    ) {
        eprintln!("{e}");
        eprintln!("  Daemon shutdown pending; state preserved, retry --stop.");
        rc = Err(());
    }
    if let Err(e) = kill_pidfile(
        &data_dir.join("genesis_retina.pid"),
        data_dir,
        libc::SIGTERM,
        "Retina",
    ) {
        eprintln!("{e}");
        eprintln!("  Retina shutdown pending; retry --stop.");
        rc = Err(());
    }
    rc.map_err(|_| "stop incomplete".to_string())
}

// ─── Foreign-checkout guard ──────────────────────────────────────────

fn warn_foreign_checkout(data_dir: &Path) {
    let marker = data_dir.join(".project_root");
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match fs::read_to_string(&marker) {
        Ok(existing) => {
            let existing = existing.trim();
            if !existing.is_empty() && existing != cwd.to_string_lossy() {
                eprintln!("  WARNING: this data dir was created by a different checkout:");
                eprintln!("    {existing}");
                eprintln!("  This instance's state belongs to that tree. Two checkouts");
                eprintln!("  sharing one data dir corrupt each other's developmental");
                eprintln!("  record.");
                eprintln!("  To point this checkout elsewhere, export GENESIS_DATA_DIR");
                eprintln!("  — the only override of the canonical location.");
            }
        }
        Err(_) => {
            let _ = fs::write(&marker, cwd.display().to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "genesis-launcher-test-{}-{}-{id}",
                tag,
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_pidfile(dir: &Path, name: &str, value: impl ToString) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, value.to_string()).unwrap();
        path
    }

    fn wait_until_matching(child: &Child, pidfile_name: &str, data_dir: &Path) {
        for _ in 0..200 {
            if matches_pid(child.id(), pidfile_name, data_dir) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("spawned process never matched {pidfile_name}");
    }

    fn spawn_cli(dir: &Path, script: &str, envs: &[(&str, &str)]) -> Child {
        let script_path = dir.join("genesis_cli.py");
        fs::write(&script_path, script).unwrap();
        let mut cmd = Command::new("/bin/sh");
        cmd.arg0("python3")
            .arg(&script_path)
            .arg("--data-dir")
            .arg(dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.spawn().unwrap()
    }

    fn spawn_daemon(dir: &Path, script: &str, envs: &[(&str, &str)]) -> Child {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg0("genesis-daemon")
            .args(["-c", script])
            .env("GENESIS_DATA_DIR", dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.spawn().unwrap()
    }

    #[test]
    fn find_pids_rejects_invalid_pid_files() {
        let tmp = TempDir::new("invalid");
        for bad in ["0", "-1", "1", "not-a-pid"] {
            let pidfile = write_pidfile(tmp.path(), "genesis_cli.pid", bad);
            assert!(
                find_pids(&pidfile, tmp.path()).is_empty(),
                "accepted {bad:?}"
            );
        }
    }

    #[test]
    fn find_pids_rejects_reused_pid_from_unrelated_process() {
        let tmp = TempDir::new("reused");
        let pidfile = write_pidfile(tmp.path(), "genesis_cli.pid", std::process::id());
        assert!(find_pids(&pidfile, tmp.path()).is_empty());
    }

    #[test]
    fn process_identity_requires_exact_data_directory() {
        let tmp = TempDir::new("identity");
        for name in ["data with spaces", "data.[test]+"] {
            let data_dir = normalize(&tmp.path().join(name));
            fs::create_dir_all(&data_dir).unwrap();
            let noenv = |_: &str| None;
            let args_for = |dir: String| {
                vec![
                    "python3".to_string(),
                    "/x/genesis_cli.py".to_string(),
                    "--data-dir".to_string(),
                    dir,
                ]
            };
            let exact = args_for(data_dir.display().to_string());
            assert!(matches_identity(
                &exact,
                &noenv,
                "genesis_cli.pid",
                &data_dir
            ));
            let other = args_for(format!("{}-other", data_dir.display()));
            assert!(!matches_identity(
                &other,
                &noenv,
                "genesis_cli.pid",
                &data_dir
            ));
        }
    }

    #[test]
    fn stop_timeout_never_sigkills_and_preserves_files() {
        let tmp = TempDir::new("timeout");
        let child = spawn_cli(
            tmp.path(),
            "trap '' INT TERM\nwhile :; do sleep 0.1; done\n",
            &[],
        );
        wait_until_matching(&child, "genesis_cli.pid", tmp.path());
        let state = tmp.path().join("core_state.bin");
        fs::write(&state, "held").unwrap();
        let pidfile = write_pidfile(tmp.path(), "genesis_cli.pid", child.id());

        let result = kill_pidfile_with_timeout(
            &pidfile,
            tmp.path(),
            libc::SIGINT,
            "CLI",
            Duration::from_millis(150),
            Duration::from_millis(25),
        );
        assert!(result.is_err());
        assert!(!result.unwrap_err().contains("KILL"));
        let mut child = child;
        assert!(child.try_wait().unwrap().is_none());
        assert_eq!(fs::read_to_string(&state).unwrap(), "held");
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn stop_all_orders_cli_before_children() {
        let tmp = TempDir::new("order");
        let order_log = tmp.path().join("order.log");
        let log_env = order_log.to_string_lossy().into_owned();
        let cli = spawn_cli(
            tmp.path(),
            r#"trap 'echo INT >> "$ORDER_LOG"; exit 0' INT
while :; do sleep 0.1; done
"#,
            &[("ORDER_LOG", &log_env)],
        );
        wait_until_matching(&cli, "genesis_cli.pid", tmp.path());
        let daemon = spawn_daemon(
            tmp.path(),
            r#"trap 'echo TERM >> "$ORDER_LOG"; exit 0' TERM; while :; do sleep 0.1; done"#,
            &[("ORDER_LOG", &log_env)],
        );
        wait_until_matching(&daemon, "genesis_daemon.pid", tmp.path());
        write_pidfile(tmp.path(), "genesis_cli.pid", cli.id());
        write_pidfile(tmp.path(), "genesis_daemon.pid", daemon.id());

        stop_all(tmp.path()).unwrap();
        let mut cli = cli;
        let mut daemon = daemon;
        let _ = cli.wait();
        let _ = daemon.wait();
        let lines: Vec<String> = fs::read_to_string(&order_log)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines, ["INT", "TERM"]);
    }
}
