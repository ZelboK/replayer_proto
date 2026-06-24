# det_replay

A deterministic, per-kernel **record/replay** tool for ROCm GPU workloads.

`det_replay` intercepts work at the **HSA layer** - the universal chokepoint that
every framework (PyTorch, JAX, **Triton**, ...) funnels through - and captures the
*exact inputs* (and golden outputs) of each GPU dispatch into a portable
**capsule**. Any single kernel can then be replayed standalone and verified
bit-for-bit, or benchmarked/profiled in isolation.

The primary use case is **new-silicon bring-up**: run a real workload on the chip
under test, and when something misbehaves, extract the precise failing kernel +
the exact input bytes that triggered it as a minimal, framework-free reproducer.

See [design/DESIGN.md](design/DESIGN.md) for the full rationale, trade-offs, and
prior-art positioning (vs Nsight Systems, Nsight Compute, and `rr`).

## How it works

```
Workload (PyTorch / JAX / Triton)
        │
   HIP runtime
        │
   HSA runtime  ◄── hsa-intercept (HSA_TOOLS_LIB OnLoad wraps the HSA API table)
        │              • tracks allocations (memory_pool_allocate/free)
        │              • captures code objects (code_object_reader)
        │              • intercept-queue observes every AQL dispatch packet
   amdkfd / GPU
```

For each kernel dispatch we snapshot the **read-set** (inputs) before it runs,
let it run, then snapshot the **write-set** (outputs) after - diffing at page
granularity to find what changed. Everything is stored content-addressed, so the
same bytes (e.g. weights re-read every iteration) are stored exactly once.

## Workspace layout

| Crate | Role |
|-------|------|
| `crates/hsa-sys` | bindgen FFI to the ROCm HSA runtime (core + AMD ext + loader + api-trace table) |
| `crates/hsa-intercept` | `cdylib` `HSA_TOOLS_LIB` shim: patches the API table, records dispatches |
| `crates/capture-core` | allocation registry, read/write-set determination, capture policy (GPU-free, unit-tested) |
| `crates/cas-store` | content-addressed blob store: page-level dedup + zstd/lz4 |
| `crates/capsule-format` | versioned on-disk capsule format (manifest + records + CAS) |
| `crates/replay-engine` | reconstruct → pointer-patch → dispatch → diff-vs-golden (HSA executor behind `hsa-exec`) |
| `crates/detr-cli` | the `detr` command-line tool |

## Building

Requires a Rust toolchain and ROCm (headers under `$ROCM_PATH`, default
`/opt/rocm`). `libclang` is needed for bindgen.

```bash
cargo build --release                      # builds everything (host-safe)
cargo build --release -p detr-cli --features hsa-exec   # enable on-GPU replay/verify
```

The interception shim is produced at
`target/release/libdetr_hsa_intercept.so`.

## Usage

### Record

```bash
detr record --out ./capsule --cap 2 -- python my_workload.py
```

This launches the workload with the shim installed via `HSA_TOOLS_LIB` and the
capture configured through environment variables (set automatically by `record`):

| Env | Meaning | Default |
|-----|---------|---------|
| `DETR_OUT` | capsule output directory (enables recording) | - |
| `DETR_CODEC` | `zstd[:level]` \| `lz4` \| `raw` | `zstd:3` |
| `DETR_CAP` | per-signature invocation cap (`0` = unlimited) | `2` |
| `DETR_READSET` | `kernarg` (pointer-scan) \| `all` (all live allocations) | `kernarg` |
| `DETR_NANCHECK` | `1` to flag dispatches with non-finite f32 outputs | off |
| `DETR_SHIM` | explicit path to the shim `.so` | auto-detected |

### Inspect

```bash
detr inspect ./capsule -v
```

Prints the manifest (agent, config, storage/dedup stats) and, with `-v`, a
per-kernel summary including read/write-set sizes and any failure annotations.

### Replay & verify (requires `hsa-exec` build on a ROCm host)

```bash
detr verify ./capsule
```

Reconstructs each dispatch, runs it, and diffs the result against the captured
golden output. Without the `hsa-exec` feature, `verify` performs a capsule
integrity check instead.

### Profile

```bash
detr profile ./capsule
```

Runs the clean replay under `rocprofv3`. Because replay carries no capture
overhead, these metrics are unperturbed by recording.

### Storage benchmark

```bash
detr bench --weight-mb 256 --activation-mb 4 --iters 50
```

Demonstrates why dedup (not compression) is what makes per-kernel capture
viable.

## Status

- Implemented and unit-tested on host: capture engine (read/write-set, policy,
  flight-recorder NaN detection), content-addressed dedup + compression, capsule
  format, and the reconstruct→dispatch→verify pipeline (via a mock executor).
- The HSA interception shim and the real HSA replay executor compile and link
  against `libhsa-runtime64`; on-GPU validation is the next step (see DESIGN.md
  "Known gaps").

## License

MIT OR Apache-2.0
