//! `detr` - the det_replay command-line tool.

use std::path::PathBuf;
use std::process::Command;
use std::{collections::BTreeSet, fs};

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
    /// Print a capsule's manifest and per-kernel summary.
    Inspect(InspectArgs),
    /// Replay every dispatch in a capsule and verify against golden output.
    Verify(VerifyArgs),
    /// Alias of `verify` (replay + diff).
    Replay(VerifyArgs),
    /// Extract one kernel into a reduced, independently replayable capsule.
    Extract(ExtractArgs),
    /// Profile a capsule's replay with rocprofiler (rocprofv3).
    Profile(ProfileArgs),
    /// Run a synthetic storage benchmark (dedup + compression).
    Bench(bench::BenchArgs),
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
    /// Physical HIP/ROCr device ordinal to use for replay.
    #[arg(long, default_value_t = 0)]
    device: u32,
    /// Replay only records whose symbol contains this text.
    #[arg(long)]
    symbol: Option<String>,
    capsule: PathBuf,
}

#[derive(Parser)]
struct ExtractArgs {
    /// Source capsule.
    capsule: PathBuf,
    /// Select a kernel whose captured symbol contains this text.
    #[arg(long)]
    symbol: String,
    /// Output directory for the reduced capsule and replay launcher.
    #[arg(short, long)]
    out: PathBuf,
    /// Default physical GPU ordinal embedded in replay.sh.
    #[arg(long, default_value_t = 0)]
    device: u32,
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
        Cmd::Inspect(a) => inspect(a),
        Cmd::Verify(a) | Cmd::Replay(a) => verify(a),
        Cmd::Extract(a) => extract(a),
        Cmd::Profile(a) => profile(a),
        Cmd::Bench(a) => bench::run(a),
    }
}

fn extract(a: ExtractArgs) -> Result<()> {
    let reader = capsule_format::CapsuleReader::open(&a.capsule)
        .with_context(|| format!("opening capsule {}", a.capsule.display()))?;
    let matching_symbols: BTreeSet<_> = reader
        .records()
        .iter()
        .filter(|record| record.symbol_name.contains(&a.symbol))
        .map(|record| record.symbol_name.as_str())
        .collect();
    if matching_symbols.is_empty() {
        bail!("no captured kernel symbol contains '{}'", a.symbol);
    }
    if matching_symbols.len() > 1 {
        bail!(
            "symbol filter '{}' is ambiguous; matching symbols: {}",
            a.symbol,
            matching_symbols.into_iter().collect::<Vec<_>>().join(", ")
        );
    }
    let selected_symbol = *matching_symbols.iter().next().unwrap();
    let records: Vec<_> = reader
        .records()
        .iter()
        .filter(|record| record.symbol_name == selected_symbol)
        .cloned()
        .collect();
    let out = reader
        .extract_records(&a.out, &records)
        .with_context(|| format!("extracting capsule to {}", a.out.display()))?;

    let launcher = out.join("replay.sh");
    let script = format!(
        "#!/usr/bin/env sh\n\
         set -eu\n\
         here=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\n\
         detr_bin=${{DETR_BIN:-detr}}\n\
         device=${{DETR_DEVICE:-{}}}\n\
         exec \"$detr_bin\" replay --device \"$device\" \"$here\"\n",
        a.device
    );
    fs::write(&launcher, script)
        .with_context(|| format!("writing replay launcher {}", launcher.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755))
            .with_context(|| format!("making {} executable", launcher.display()))?;
    }

    println!(
        "det_replay: extracted {} invocation(s) of '{}' to {}",
        records.len(),
        selected_symbol,
        out.display()
    );
    println!("det_replay: run {}", launcher.display());
    Ok(())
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
    cmd.arg("--").arg(&exe).arg("verify").arg(&a.capsule);
    println!(
        "det_replay: launching {} over replay of {}",
        a.rocprof,
        a.capsule.display()
    );
    let status = cmd.status().with_context(|| {
        format!(
            "failed to launch {}; is ROCm's profiler installed?",
            a.rocprof
        )
    })?;
    if !status.success() {
        bail!("{} exited with {status}", a.rocprof);
    }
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
    println!(
        "  kernel filter  : {}",
        m.config.kernel_filter.as_deref().unwrap_or("<all>")
    );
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
        // HSA is not initialized until HsaExecutor::new(), so setting visibility
        // here deterministically makes the requested physical GPU the first
        // (and only) HSA GPU agent seen by replay.
        let device = a.device.to_string();
        std::env::set_var("DETR_DEVICE", &device);
        std::env::set_var("HIP_VISIBLE_DEVICES", &device);
        std::env::set_var("ROCR_VISIBLE_DEVICES", &device);
        verify_hsa(&a.capsule, a.symbol.as_deref())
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
fn verify_hsa(capsule: &std::path::Path, symbol_filter: Option<&str>) -> Result<()> {
    use replay_engine::{hsa::HsaExecutor, ReplayEngine};
    let engine = ReplayEngine::open(capsule)?;
    let mut exec = HsaExecutor::new().context("init HSA executor")?;
    let recorded_isa = engine.manifest().agent.isa.trim();
    if recorded_isa.is_empty() {
        bail!("capsule does not identify its recording ISA");
    }
    if recorded_isa != exec.isa() {
        bail!(
            "capsule ISA '{}' does not match selected replay device ISA '{}'",
            recorded_isa,
            exec.isa()
        );
    }
    // Replay record-by-record so a GPU memory fault (which aborts the process)
    // can be attributed to a specific dispatch via the pre-dispatch log line.
    let records: Vec<_> = engine
        .records()
        .iter()
        .filter(|rec| {
            symbol_filter
                .map(|needle| rec.symbol_name.contains(needle))
                .unwrap_or(true)
        })
        .cloned()
        .collect();
    if records.is_empty() {
        match symbol_filter {
            Some(filter) => bail!("no captured kernel symbol contains '{filter}'"),
            None => bail!("capsule contains no dispatch records"),
        }
    }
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
