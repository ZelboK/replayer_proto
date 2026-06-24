//! `detr` - the det_replay command-line tool.

use std::path::PathBuf;
use std::process::Command;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

mod bench;

#[derive(Parser)]
#[command(
    name = "detr",
    version,
    about = "Deterministic ROCm replayer: capture and replay GPU dispatches"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a workload under the HSA interception shim to record a capsule.
    Record(RecordArgs),
    /// Print a capsule's manifest and per-kernel summary.
    Inspect(InspectArgs),
    /// Replay every dispatch in a capsule and verify against golden output.
    Verify(VerifyArgs),
    /// Alias of `verify` (replay + diff).
    Replay(VerifyArgs),
    /// Profile a capsule's replay with rocprofiler (rocprofv3).
    Profile(ProfileArgs),
    /// Run a synthetic storage benchmark (dedup + compression).
    Bench(bench::BenchArgs),
}

#[derive(Parser)]
struct RecordArgs {
    /// Output capsule directory.
    #[arg(short, long)]
    out: PathBuf,
    /// Per-signature invocation cap (0 = unlimited).
    #[arg(long, default_value_t = 2)]
    cap: u32,
    /// Read-set strategy: kernarg | all
    #[arg(long, default_value = "kernarg")]
    readset: String,
    /// Compression: zstd[:level] | lz4 | raw
    #[arg(long, default_value = "zstd:3")]
    codec: String,
    /// The command (and args) to run, e.g. `-- python train.py`.
    #[arg(last = true, required = true)]
    command: Vec<String>,
}

#[derive(Parser)]
struct InspectArgs {
    capsule: PathBuf,
    /// Show per-kernel records.
    #[arg(short, long)]
    verbose: bool,
}

#[derive(Parser)]
struct VerifyArgs {
    capsule: PathBuf,
}

#[derive(Parser)]
struct ProfileArgs {
    capsule: PathBuf,
    /// rocprofiler binary to use.
    #[arg(long, default_value = "rocprofv3")]
    rocprof: String,
    /// Extra args passed to the profiler (default: --kernel-trace).
    #[arg(long, default_value = "--kernel-trace")]
    rocprof_args: String,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Record(a) => record(a),
        Cmd::Inspect(a) => inspect(a),
        Cmd::Verify(a) | Cmd::Replay(a) => verify(a),
        Cmd::Profile(a) => profile(a),
        Cmd::Bench(a) => bench::run(a),
    }
}

/// Run the (clean) replay under rocprofiler. Because replay re-runs each kernel
/// in isolation with no capture overhead, the resulting metrics are unperturbed
/// by the recording step - this is where trustworthy perf numbers come from.
fn profile(a: ProfileArgs) -> Result<()> {
    let exe = std::env::current_exe().context("locating detr executable")?;
    let mut cmd = Command::new(&a.rocprof);
    for arg in a.rocprof_args.split_whitespace() {
        cmd.arg(arg);
    }
    cmd.arg("--")
        .arg(&exe)
        .arg("verify")
        .arg(&a.capsule);
    println!("det_replay: launching {} over replay of {}", a.rocprof, a.capsule.display());
    let status = cmd
        .status()
        .with_context(|| format!("failed to launch {}; is ROCm's profiler installed?", a.rocprof))?;
    if !status.success() {
        bail!("{} exited with {status}", a.rocprof);
    }
    Ok(())
}

/// Locate the built interception shim (`libdetr_hsa_intercept.so`).
fn find_shim() -> Result<PathBuf> {
    // Allow override.
    if let Ok(p) = std::env::var("DETR_SHIM") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Ok(p);
        }
    }
    // Search alongside the executable and in common target dirs.
    let lib = "libdetr_hsa_intercept.so";
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(lib));
            candidates.push(dir.join("deps").join(lib));
        }
    }
    for profile in ["debug", "release"] {
        candidates.push(PathBuf::from("target").join(profile).join(lib));
    }
    for c in &candidates {
        if c.exists() {
            return Ok(c.canonicalize().unwrap_or_else(|_| c.clone()));
        }
    }
    bail!(
        "could not find {lib}; build it with `cargo build -p hsa-intercept` and/or set DETR_SHIM"
    )
}

fn record(a: RecordArgs) -> Result<()> {
    let shim = find_shim()?;
    let (program, args) = a
        .command
        .split_first()
        .context("empty command")?;

    println!("det_replay: recording to {}", a.out.display());
    println!("det_replay: shim = {}", shim.display());

    let status = Command::new(program)
        .args(args)
        .env("HSA_TOOLS_LIB", &shim)
        // Some ROCm versions consult this list var instead.
        .env("ROCR_TOOLS_LIB", &shim)
        .env("DETR_OUT", &a.out)
        .env("DETR_CAP", a.cap.to_string())
        .env("DETR_READSET", &a.readset)
        .env("DETR_CODEC", &a.codec)
        .status()
        .with_context(|| format!("failed to launch {program}"))?;

    if !status.success() {
        eprintln!("det_replay: workload exited with {status}");
    }
    println!("det_replay: capsule at {}", a.out.display());
    Ok(())
}

fn inspect(a: InspectArgs) -> Result<()> {
    let reader = capsule_format::CapsuleReader::open(&a.capsule)
        .with_context(|| format!("opening capsule {}", a.capsule.display()))?;
    let m = reader.manifest();
    println!("Capsule: {}", a.capsule.display());
    println!("  format version : {}", m.format_version);
    println!("  tool version   : {}", m.tool_version);
    println!("  agent          : {} (isa={})", m.agent.name, m.agent.isa);
    println!("  mode           : {:?}", m.config.mode);
    println!("  read-set       : {:?}", m.config.read_set_strategy);
    println!("  codec          : {}", m.config.codec);
    println!("  page size      : {}", m.config.page_size);
    println!("  invocation cap : {:?}", m.config.invocation_cap);
    println!("  dispatches seen: {}", m.stats.dispatches_seen);
    println!("  captured       : {}", m.stats.dispatches_captured);
    println!(
        "  storage        : logical={} stored={} ({:.1}x reduction)",
        human(m.stats.logical_bytes),
        human(m.stats.stored_bytes),
        m.stats.reduction_ratio()
    );
    println!(
        "  cas objects    : {} unique, {} deduped",
        m.stats.objects_written, m.stats.objects_deduped
    );

    if a.verbose {
        println!("\nKernels:");
        for r in reader.records() {
            let rs: u64 = r.read_set.iter().map(|b| b.size).sum();
            let ws: u64 = r.write_set.iter().map(|b| b.size).sum();
            println!(
                "  #{:<5} {:<28} grid={:?} wg={:?} read-set={} ({} bufs) write-set={} ({} bufs){}",
                r.index,
                r.symbol_name,
                r.geometry.grid_size,
                r.geometry.workgroup_size,
                human(rs),
                r.read_set.len(),
                human(ws),
                r.write_set.len(),
                r.failure
                    .as_ref()
                    .map(|f| format!("  FAILURE: {f}"))
                    .unwrap_or_default(),
            );
        }
    }
    Ok(())
}

fn verify(a: VerifyArgs) -> Result<()> {
    #[cfg(feature = "hsa-exec")]
    {
        verify_hsa(&a.capsule)
    }
    #[cfg(not(feature = "hsa-exec"))]
    {
        let reader = capsule_format::CapsuleReader::open(&a.capsule)
            .with_context(|| format!("opening capsule {}", a.capsule.display()))?;
        println!(
            "det_replay: capsule has {} records. This `detr` build was compiled without the \
             `hsa-exec` feature, so on-GPU replay/verify is unavailable.\n\
             Rebuild with `cargo build -p detr-cli --features hsa-exec` on a ROCm host to replay.",
            reader.records().len()
        );
        // Still validate capsule integrity (all referenced blobs resolve).
        let mut ok = true;
        for r in reader.records() {
            for snap in r.read_set.iter().chain(r.write_set.iter()) {
                if reader.read_snapshot(snap).is_err() {
                    ok = false;
                    eprintln!("  record #{} buffer {:#x} unreadable", r.index, snap.va);
                }
            }
        }
        if ok {
            println!("det_replay: capsule integrity OK (all blobs resolve).");
        } else {
            bail!("capsule integrity check failed");
        }
        Ok(())
    }
}

#[cfg(feature = "hsa-exec")]
fn verify_hsa(capsule: &std::path::Path) -> Result<()> {
    use replay_engine::{hsa::HsaExecutor, ReplayEngine};
    let engine = ReplayEngine::open(capsule)?;
    let mut exec = HsaExecutor::new().context("init HSA executor")?;
    // Replay record-by-record so a GPU memory fault (which aborts the process)
    // can be attributed to a specific dispatch via the pre-dispatch log line.
    let records = engine.records().to_vec();
    let total = records.len();
    let mut passed = 0;
    let mut reports = Vec::with_capacity(total);
    for rec in &records {
        log::info!(
            "replaying #{} {} (read-set={}, write-set={})",
            rec.index,
            rec.symbol_name,
            rec.read_set.len(),
            rec.write_set.len()
        );
        let r = engine.replay_record(&mut exec, rec)?;
        let tag = if r.ok { "PASS" } else { "FAIL" };
        println!(
            "  [{}] #{:<5} {:<28} mismatched={}",
            tag,
            r.index,
            r.symbol,
            r.total_mismatched_bytes()
        );
        passed += r.ok as usize;
        reports.push(r);
    }
    println!("det_replay: {}/{} dispatches verified", passed, total);
    if passed != total {
        bail!("verification failed for {} dispatches", total - passed);
    }
    Ok(())
}

fn human(bytes: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.2} {}", UNITS[u])
    }
}
