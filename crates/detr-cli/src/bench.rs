//! Synthetic storage benchmark demonstrating why dedup (not compression) is what
//! makes per-kernel capture viable.
//!
//! Models a transformer-style inference loop: every iteration re-reads the same
//! large weight buffer (which dedups to one copy) plus a smaller, changing
//! activation buffer (high-entropy, stored each time).

use anyhow::Result;
use cas_store::{CasStore, Codec, DEFAULT_PAGE_SIZE};
use clap::Parser;

#[derive(Parser)]
pub struct BenchArgs {
    /// Size of the reused weight buffer, in MiB.
    #[arg(long, default_value_t = 512)]
    weight_mb: u64,
    /// Size of the per-iteration activation buffer, in MiB.
    #[arg(long, default_value_t = 4)]
    activation_mb: u64,
    /// Number of dispatch iterations.
    #[arg(long, default_value_t = 100)]
    iters: u64,
    /// Compression: zstd[:level] | lz4 | raw
    #[arg(long, default_value = "zstd:3")]
    codec: String,
}

fn parse_codec(s: &str) -> Codec {
    match s {
        "raw" => Codec::Raw,
        "lz4" => Codec::Lz4,
        z if z.starts_with("zstd") => {
            let level = z.split(':').nth(1).and_then(|l| l.parse().ok()).unwrap_or(3);
            Codec::Zstd(level)
        }
        _ => Codec::Zstd(3),
    }
}

pub fn run(a: BenchArgs) -> Result<()> {
    let codec = parse_codec(&a.codec);
    let dir = std::env::temp_dir().join(format!("detr-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let store = CasStore::open(&dir, codec)?;

    let wbytes = (a.weight_mb * 1024 * 1024) as usize;
    let abytes = (a.activation_mb * 1024 * 1024) as usize;

    // Weights: high-entropy but constant across iterations.
    let weights = pseudo_random(wbytes, 0xC0FFEE);

    let start = std::time::Instant::now();
    let mut rng = 0x1234_5678u64;
    for it in 0..a.iters {
        // Same weights every iteration -> dedups to a single stored copy.
        store.put_buffer(&weights, DEFAULT_PAGE_SIZE)?;
        // Fresh activations every iteration -> genuinely new bytes.
        rng = rng.wrapping_add(it.wrapping_mul(0x9E3779B97F4A7C15));
        let act = pseudo_random(abytes, rng);
        store.put_buffer(&act, DEFAULT_PAGE_SIZE)?;
    }
    let elapsed = start.elapsed();

    let s = store.stats();
    let naive = a.iters * (wbytes as u64 + abytes as u64);

    println!("Synthetic per-kernel storage benchmark");
    println!(
        "  workload       : {} iters, weights={} MiB (reused), activations={} MiB (changing)",
        a.iters, a.weight_mb, a.activation_mb
    );
    println!("  codec          : {}", a.codec);
    println!("  naive (no dedup, no compression): {}", human(naive));
    println!(
        "  logical bytes  : {}  (what flows through capture)",
        human(s.logical_bytes)
    );
    println!(
        "  stored bytes   : {}  (on disk after dedup + compression)",
        human(s.stored_bytes)
    );
    println!("  reduction      : {:.1}x", naive as f64 / s.stored_bytes.max(1) as f64);
    println!(
        "  cas objects    : {} unique, {} deduped",
        s.objects_written, s.objects_deduped
    );
    println!("  elapsed        : {:.2}s", elapsed.as_secs_f64());

    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// Deterministic high-entropy bytes via a splitmix64 stream.
fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed;
    for chunk in out.chunks_mut(8) {
        x = x.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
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
