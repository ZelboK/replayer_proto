//! `detr` - the det_replay command-line tool.

use std::path::PathBuf;
use std::process::Command;
use std::{
    collections::{BTreeSet, VecDeque},
    fs,
};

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
    /// Replay each selected dispatch this many times in one persistent HSA
    /// session. Inputs are restored and every repetition is verified.
    #[arg(long, default_value_t = 1)]
    repeat: u32,
    /// AegisBit replay slices as BEGIN:COUNT pairs. One slice is selected
    /// before each repetition; requires libaegisbit to be preloaded.
    #[arg(long, value_delimiter = ',')]
    aegis_site_ranges: Vec<String>,
    /// Profile every modeled site in one persistent session. Failed batches
    /// are split recursively down to a single site.
    #[arg(long)]
    aegis_batch_sites: Option<u32>,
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
        verify_hsa(
            &a.capsule,
            a.symbol.as_deref(),
            a.repeat,
            &a.aegis_site_ranges,
            a.aegis_batch_sites,
        )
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
fn verify_hsa(
    capsule: &std::path::Path,
    symbol_filter: Option<&str>,
    repeat: u32,
    aegis_site_ranges: &[String],
    aegis_batch_sites: Option<u32>,
) -> Result<()> {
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
    if repeat == 0 {
        bail!("--repeat must be greater than zero");
    }
    let ranges = parse_site_ranges(aegis_site_ranges)?;
    if aegis_batch_sites.is_some() && (!ranges.is_empty() || repeat != 1) {
        bail!("--aegis-batch-sites cannot be combined with --repeat or --aegis-site-ranges");
    }
    if let Some(batch_sites) = aegis_batch_sites {
        if batch_sites == 0 {
            bail!("--aegis-batch-sites must be greater than zero");
        }
        let rec = &records[0];
        log::info!(
            "preparing adaptive replay #{} {} (read-set={}, write-set={})",
            rec.index,
            rec.symbol_name,
            rec.read_set.len(),
            rec.write_set.len()
        );
        let prepared = engine.prepare_record(&mut exec, rec)?;
        let mut pending = VecDeque::from([(0_u32, batch_sites)]);
        let mut discovered = None;
        let mut covered = Vec::<bool>::new();
        let mut successful_ranges = Vec::new();
        let mut largest_successful_batch = 0_u32;
        let mut attempts = 0_u32;
        let mut splits = 0_u32;

        loop {
            if pending.is_empty() {
                let Some(total_sites) = discovered else {
                    bail!("AegisBit did not report the modeled site count");
                };
                if let Some(begin) = covered.iter().position(|value| !*value) {
                    let begin = begin as u32;
                    let learned = largest_successful_batch.max(1).min(batch_sites);
                    pending.push_back((begin, learned.min(total_sites - begin)));
                } else {
                    break;
                }
            }

            let (begin, mut count) = pending.pop_front().unwrap();
            if let Some(total_sites) = discovered {
                if begin >= total_sites {
                    continue;
                }
                count = count.min(total_sites - begin);
            }
            set_aegis_site_range(begin, count)?;
            attempts += 1;
            let replay = engine.replay_prepared(&mut exec, &prepared, None)?;
            if !replay.ok {
                bail!(
                    "verification failed for adaptive profiling range {begin}:{count} ({} mismatched bytes)",
                    replay.total_mismatched_bytes()
                );
            }
            let pass = get_aegis_pass_result()?;
            let complete = pass.status == 3
                && pass.selected_sites > 0
                && pass.selected_sites == pass.instrumented_sites;
            if !complete {
                if count <= 1 {
                    bail!(
                        "profiling failure: modeled site {} cannot be instrumented (status={}, discovered={}, selected={}, instrumented={})",
                        begin,
                        pass.status,
                        pass.discovered_sites,
                        pass.selected_sites,
                        pass.instrumented_sites
                    );
                }
                splits += 1;
                let left = count / 2;
                pending.push_front((begin + left, count - left));
                pending.push_front((begin, left));
                eprintln!("det_replay: split failed AegisBit range {begin}:{count}");
                continue;
            }

            match discovered {
                Some(total) if total != pass.discovered_sites => bail!(
                    "modeled site count changed between passes: {total} -> {}",
                    pass.discovered_sites
                ),
                None => {
                    discovered = Some(pass.discovered_sites);
                    covered.resize(pass.discovered_sites as usize, false);
                }
                _ => {}
            }
            let end = begin
                .checked_add(pass.selected_sites)
                .context("site range overflow")?;
            if end > pass.discovered_sites {
                bail!("AegisBit returned an invalid selected site range {begin}..{end}");
            }
            for index in begin..end {
                if std::mem::replace(&mut covered[index as usize], true) {
                    bail!("duplicate modeled site index {index} between profiling passes");
                }
            }
            successful_ranges.push((begin, pass.selected_sites));
            largest_successful_batch = largest_successful_batch.max(pass.selected_sites);
            println!(
                "  [PASS] #{:<5} {:<28} sites={}..{} mismatched=0",
                replay.index, replay.symbol, begin, end
            );
        }

        let total_sites = discovered.unwrap_or(0);
        if total_sites == 0 || covered.iter().any(|value| !*value) {
            bail!("profiling failure: incomplete modeled-site coverage");
        }
        let mut verified_passes = successful_ranges.len();
        for rec in records.iter().skip(1) {
            log::info!(
                "preparing captured invocation #{} {}",
                rec.index,
                rec.symbol_name
            );
            let prepared = engine.prepare_record(&mut exec, rec)?;
            for &(begin, count) in &successful_ranges {
                set_aegis_site_range(begin, count)?;
                attempts += 1;
                let replay = engine.replay_prepared(&mut exec, &prepared, None)?;
                if !replay.ok {
                    bail!(
                        "verification failed for invocation #{} range {begin}:{count} ({} mismatched bytes)",
                        rec.index,
                        replay.total_mismatched_bytes()
                    );
                }
                let pass = get_aegis_pass_result()?;
                if pass.status != 3
                    || pass.selected_sites != count
                    || pass.instrumented_sites != count
                    || pass.discovered_sites != total_sites
                {
                    bail!(
                        "profiling failure for invocation #{} range {begin}:{count}: status={}, discovered={}, selected={}, instrumented={}",
                        rec.index,
                        pass.status,
                        pass.discovered_sites,
                        pass.selected_sites,
                        pass.instrumented_sites
                    );
                }
                verified_passes += 1;
            }
        }
        println!(
            "det_replay: adaptive profile complete: {} sites, {} verified passes, {} attempts, {} splits",
            total_sites, verified_passes, attempts, splits
        );
        return Ok(());
    }
    if !ranges.is_empty() && ranges.len() != repeat as usize {
        bail!(
            "--aegis-site-ranges supplied {} slices but --repeat is {}",
            ranges.len(),
            repeat
        );
    }
    let total = records.len() * repeat as usize;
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
        let prepared = engine.prepare_record(&mut exec, rec)?;
        for repetition in 0..repeat {
            if let Some(&(begin, count)) = ranges.get(repetition as usize) {
                set_aegis_site_range(begin, count)?;
            }
            let r = engine.replay_prepared(&mut exec, &prepared, None)?;
            if !ranges.is_empty() {
                let pass = get_aegis_pass_result()?;
                if pass.status != 3 {
                    bail!(
                        "AegisBit profiling pass {}:{} failed (status={}, discovered={}, selected={}, instrumented={}); golden verification alone does not make an original-kernel fallback valid",
                        pass.range_begin,
                        pass.range_count,
                        pass.status,
                        pass.discovered_sites,
                        pass.selected_sites,
                        pass.instrumented_sites
                    );
                }
            }
            let tag = if r.ok { "PASS" } else { "FAIL" };
            println!(
                "  [{}] #{:<5} {:<28} repetition={}/{} mismatched={}",
                tag,
                r.index,
                r.symbol,
                repetition + 1,
                repeat,
                r.total_mismatched_bytes()
            );
            passed += r.ok as usize;
            reports.push(r);
        }
    }
    println!("det_replay: {}/{} dispatches verified", passed, total);
    if passed != total {
        bail!("verification failed for {} dispatches", total - passed);
    }
    Ok(())
}

#[cfg(feature = "hsa-exec")]
fn parse_site_ranges(values: &[String]) -> Result<Vec<(u32, u32)>> {
    values
        .iter()
        .map(|value| {
            let (begin, count) = value
                .split_once(':')
                .with_context(|| format!("invalid site range '{value}', expected BEGIN:COUNT"))?;
            let begin = begin
                .parse::<u32>()
                .with_context(|| format!("invalid site-range begin in '{value}'"))?;
            let count = count
                .parse::<u32>()
                .with_context(|| format!("invalid site-range count in '{value}'"))?;
            if count == 0 {
                bail!("site-range count must be greater than zero in '{value}'");
            }
            Ok((begin, count))
        })
        .collect()
}

#[cfg(feature = "hsa-exec")]
fn set_aegis_site_range(begin: u32, count: u32) -> Result<()> {
    use std::ffi::{c_char, c_int, c_void};

    type Setter = unsafe extern "C" fn(u32, u32) -> c_int;
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    let symbol = b"aegisbit_replay_set_site_range\0";
    let address = unsafe { dlsym(std::ptr::null_mut(), symbol.as_ptr().cast()) };
    if address.is_null() {
        bail!("--aegis-site-ranges requires a replay-capable libaegisbit in LD_PRELOAD");
    }
    let setter: Setter = unsafe { std::mem::transmute(address) };
    let status = unsafe { setter(begin, count) };
    if status != 0 {
        bail!("AegisBit rejected site range {begin}:{count}; a prior pass may still be active");
    }
    Ok(())
}

#[cfg(feature = "hsa-exec")]
#[repr(C)]
#[derive(Default)]
struct AegisReplayPassResult {
    abi_version: u32,
    status: u32,
    generation: u64,
    range_begin: u32,
    range_count: u32,
    discovered_sites: u32,
    selected_sites: u32,
    instrumented_sites: u32,
}

#[cfg(feature = "hsa-exec")]
fn get_aegis_pass_result() -> Result<AegisReplayPassResult> {
    use std::ffi::{c_char, c_int, c_void};

    type Getter = unsafe extern "C" fn(*mut AegisReplayPassResult, u32) -> c_int;
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    let symbol = b"aegisbit_replay_get_pass_result\0";
    let address = unsafe { dlsym(std::ptr::null_mut(), symbol.as_ptr().cast()) };
    if address.is_null() {
        bail!("loaded libaegisbit does not expose replay pass status");
    }
    let getter: Getter = unsafe { std::mem::transmute(address) };
    let mut result = AegisReplayPassResult::default();
    let status = unsafe {
        getter(
            &mut result,
            std::mem::size_of::<AegisReplayPassResult>() as u32,
        )
    };
    if status != 0 || result.abi_version != 1 {
        bail!("could not read compatible AegisBit replay pass status");
    }
    Ok(result)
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
