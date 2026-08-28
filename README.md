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
| `crates/hsa-intercept` | in-process capture C API and HSA `OnLoad` shim |
| `crates/capture-core` | allocation registry, read/write-set determination, capture policy (GPU-free, unit-tested) |
| `crates/cas-store` | content-addressed blob store: page-level dedup + zstd/lz4 |
| `crates/capsule-format` | versioned on-disk capsule format (manifest + records + CAS) |
| `crates/replay-engine` | reconstruct → pointer-patch → dispatch → diff-vs-golden (HSA executor behind `hsa-exec`) |
| `crates/detr-cli` | the `detr` command-line tool |

## Building

Requires Rust 1.85 or newer and ROCm (headers under `$ROCM_PATH`, default
`/opt/rocm`). `libclang` is needed for bindgen.

```bash
cargo build --release                      # builds everything (host-safe)
cargo build --release -p detr-cli --features hsa-exec   # enable on-GPU replay/verify
```

The interception shim is produced at
`target/release/libdetr_hsa_intercept.so`.

## Usage

### Capture

Link the HIP application against `libdetr_hsa_intercept.so`, include
`include/detr_capture.h`, and start capture before the first HIP or HSA call:

```cpp
detr_capture_options options = {};
options.struct_size = sizeof(options);
options.output_dir = "./capsule";
options.codec = "zstd:3";
options.device = 0;
options.invocation_cap = 2; // 0 means unlimited
options.read_set = DETR_READ_SET_KERNARG_POINTERS;
options.detect_nonfinite = false;
options.kernel_filter = "my_kernel"; // optional symbol substring

if (detr_capture_start(&options) != DETR_STATUS_OK) {
    fprintf(stderr, "capture start failed: %s\n", detr_last_error());
    return 1;
}

// Make HIP calls and run the workload normally.

if (detr_capture_finish() != DETR_STATUS_OK) {
    fprintf(stderr, "capture finish failed: %s\n", detr_last_error());
    return 1;
}
```

`detr_capture_start` configures device visibility and arms the already-loaded
library for HSA's `OnLoad` callback. Calling it after HIP/HSA initialization is
an error. `detr_capture_finish` writes the capsule and disables recording; the
application may continue using HIP afterward. Only one capture session can be
active at a time. When `kernel_filter` is non-null and non-empty, other kernels
are forwarded without snapshotting and do not consume the invocation cap.

### Inspect

```bash
detr inspect ./capsule -v
```

Prints the manifest (agent, config, storage/dedup stats) and, with `-v`, a
per-kernel summary including read/write-set sizes and any failure annotations.

### Replay & verify (requires `hsa-exec` build on a ROCm host)

```bash
detr verify --device 0 ./capsule
```

Reconstructs each dispatch, runs it, and diffs the result against the captured
golden output. Without the `hsa-exec` feature, `verify` performs a capsule
integrity check instead.

Use `--symbol <substring>` to replay only a selected user kernel, which is
useful when a HIP process also captured runtime-internal initialization/copy
kernels:

```bash
detr verify --device 0 --symbol vec_add ./capsule
```

### Extract a standalone kernel repro

```bash
detr extract ./capsule --symbol vec_add --out ./vec_add_repro
./vec_add_repro/replay.sh
```

`extract` requires the substring to identify one unique kernel symbol. It
copies every captured invocation of that symbol and only its reachable code
object, kernargs, and buffer pages into a reduced capsule. The generated
executable launcher invokes `detr replay` on that capsule. Set `DETR_BIN` if
`detr` is not on `PATH`, and `DETR_DEVICE` to override its default GPU ordinal.

### MI450 smoke test

On an MI450 host exposed as `gfx1250`, the smoke driver builds the HIP example
with the capture library, runs it once to validate its result and record a
capsule in-process, then replays the captured `vec_add` kernel:

```bash
ROCM_PATH=/opt/rocm scripts/mi450-smoke.sh
```

The script deliberately isolates the selected ROCm HIP headers so distro
headers under `/usr/include/hip` cannot shadow them. Set `DETR_DEVICE` to select
a physical GPU ordinal and `DETR_SMOKE_DIR` to change the temporary output
directory.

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
- The minimal HIP vector-add path has been validated end-to-end on an MI450
  engineering system exposed as `gfx1250`: native execution, HSA capture,
  capsule inspection, isolated replay, and bit-exact verification.
- Runtime-internal HIP kernels may depend on state not represented by the v1
  kernarg-pointer capture model. Use `verify --symbol` to select the user kernel
  until those runtime records are classified or filtered automatically.

## License

MIT OR Apache-2.0
