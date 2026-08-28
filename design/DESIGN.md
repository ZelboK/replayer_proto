# det_replay - Design & Rationale

This document records the design decisions behind det_replay, the trade-offs we
considered, and how it relates to existing tooling. It is meant to be read as the
research rationale, not just API docs.

## 1. Goal

A **deterministic replayer** for ROCm workloads that can intercept **any** GPU
work - including Triton-generated kernels - and capture the **identical inputs**
to each dispatch. "Deterministic" here means: we freeze the exact bytes a kernel
consumed, so re-running it reproduces its behaviour.

Primary use case: **new-silicon bring-up** (e.g. running on an MI-class chip under
test). Run a real workload; when something fails, extract the precise failing
kernel and the exact inputs that triggered it as a minimal, standalone
reproducer - one you can hand to the compiler/hardware team without needing
PyTorch, the model, or the data pipeline to work on the immature stack.

Secondary use cases (same capture, different consumer): isolated **performance**
benchmarking and **profiling** of individual kernels.

## 2. Where to intercept: HSA

The ROCm stack is a funnel:

```
Frameworks (PyTorch / JAX / Triton)
  → HIP runtime (libamdhip64)
    → HSA runtime (libhsa-runtime64)   ← every dispatch becomes an AQL packet here
      → libhsakmt thunk → amdkfd (/dev/kfd) → hardware
```

Triton compiles to GCN/RDNA ISA and launches through HIP/HSA like everything
else, so **HSA is the universal chokepoint**: every dispatch, regardless of
framework, becomes an **AQL kernel-dispatch packet** on a queue. Intercepting
there catches "any workload" by construction.

The application links the capture library and calls `detr_capture_start` before
its first HIP/HSA API. Start validates and owns the capture options, configures
device visibility, and points the supported `HSA_TOOLS_LIB` mechanism at the
already-loaded library. When HIP initializes HSA, the runtime calls our exported
`OnLoad(HsaApiTable*)` in that same process and we overwrite the function-pointer
slots we care about. For dispatch observation we turn each created queue into an
**intercept queue**
(`hsa_amd_queue_intercept_create` + `_register`), which hands us every AQL packet
before it executes, with a `writer` callback to forward it onward.

`detr_capture_finish` finalizes the capsule and removes the active recorder
without shutting HSA down, so the application can continue. A duplicate start,
a finish without an active session, and a start after HSA initialization are
reported as distinct API errors.

An optional capture-time symbol substring is applied after executable metadata
resolves the dispatch's kernel name and before snapshots begin. Non-matching
dispatches are forwarded unchanged. A captured symbol can later be extracted
into a reduced capsule containing only its records and reachable CAS objects;
the generated launcher runs that capsule through the normal isolated replay
engine.

## 3. Replay model: per-kernel isolated

We chose **per-kernel isolated replay** over whole-program (rr-style) record/replay.

- **Whole-program**: record only external inputs + the op timeline, then
  re-execute the whole sequence so intermediates regenerate themselves. Storage
  is tiny, but correctness is *global and fragile* (any uncaptured nondeterminism
  - a float `atomicAdd` in nondeterministic order, a cross-queue race, an
  uninitialized buffer - makes replay diverge, and divergence compounds). It also
  gives no random access.
- **Per-kernel**: snapshot each dispatch's read-set, store it as a self-contained
  capsule. Correctness is *local* (we froze the actual bytes consumed, so we don't
  care if the producer was racy or whether the whole program is deterministic),
  and we get random access to any kernel. This matches both the "identical inputs"
  definition and the bring-up/perf goals, where you frequently cannot run the full
  stack on immature silicon.

The on-disk format is versioned and able to express a future checkpoint /
whole-program mode without a breaking change.

## 4. Read-set and write-set

- **Read-set** = memory the kernel reads (inputs). At the HSA layer the
  dispatch packet only gives a kernarg pointer + geometry, not "which buffers".
  We determine the read-set by **scanning the kernarg blob for 8-byte values that
  point into live allocations** (we track allocations via
  `hsa_amd_memory_pool_allocate`/`_free`). Fallback strategy: snapshot **all live
  allocations** (robust, relies on dedup to control size).
- **Write-set** = memory the kernel writes (outputs). We determine it the portable
  way: snapshot candidate buffers **before** the dispatch, run it, snapshot
  **after**, and diff at page granularity. Pages whose content hash changed are the
  write-set - simultaneously the **golden output** (for verification) and the
  **restore set** (for repeated replay).

This mirrors NVIDIA Nsight Compute's published Kernel Replay mechanism ("all GPU
memory that can be accessed by the kernel is saved... the subset of memory that is
written by the kernel is determined... restored before each pass"). The
difference is forced, not philosophical: NVIDIA gets the write-set from closed
CUDA/CUPTI access tracking; AMD exposes no equivalent, so we compute it ourselves.

## 5. Storage: dedup does the work, not compression

Per-kernel capture materializes every kernel's inputs to disk, so the same bytes
get written repeatedly (e.g. weights re-read on every iteration). The fix is
**content-addressed dedup** plus **page-level chunking** (dirty-delta):

- Each buffer is split into fixed-size pages; each page is stored under the
  BLAKE3 hash of its content. Identical pages collapse to one object.
- This turns "store the weights N times" into "store them once".
- Compression (zstd/lz4) is applied per object on top, but it is a minor factor
  (~1.3x on high-entropy fp16 weights); **dedup is the ~1000x lever**.

Back-of-envelope for Llama-2-7B fp16 inference, 1000 decode tokens:

| | bytes |
|---|---|
| naive per-kernel (no dedup) | ~14 TB |
| + dedup + dirty-delta (before compression) | ~15-18 GB |
| + zstd | ~12-15 GB |
| filtered (a few invocations per signature) | single-digit GB |

The `detr bench` command reproduces this effect synthetically.

**Capture policy** is the biggest practical lever: for perf/bring-up you rarely
need every invocation, so we cap captured invocations **per unique kernel
signature** (default 2).

## 6. Speed & the observer effect

Capture **perturbs** timing: to snapshot a read-set we must D2H-copy and order
buffers before the kernel runs, and we wait on the completion signal before
snapshotting outputs. That is deliberate and acceptable because:

> **Perf is measured during replay, not capture.** Replay re-runs each kernel in
> isolation with zero capture overhead, so its timings/metrics are unperturbed.

This is why `detr profile` runs the profiler over the *replay*, and why the
capture path is allowed to be synchronous.

### GPU-side hashing (optimization, not yet implemented)

The capture path currently D2H-copies a buffer and hashes it on the CPU; dedup
still works but pays PCIe bandwidth for duplicates. The planned optimization is to
**hash in VRAM first** (a small hash kernel at HBM bandwidth), check the
content-address index, and only D2H content that is novel - cutting PCIe traffic
for unchanged data (weights cross PCIe once, not once per iteration). The CAS and
format already support this; only the GPU hash kernel + "hash-before-copy" gate
remain.

## 7. Reproduction fidelity

- **Input-dependent failures** (wrong numerics for specific values/shapes, bad
  codegen on edge cases, overflow on certain data) get a **fully deterministic
  repro**: replay the kernel with the captured inputs and it fails every time.
- **Timing/race failures** (wavefront-scheduling races, missing barriers, memory
  ordering) are **not** deterministically reproduced from inputs alone, because
  the nondeterminism lives in scheduling. But the capsule still helps: replay the
  one kernel in a tight loop to surface a rare race on demand.

The `detect_nonfinite` capture option scans outputs for non-finite f32 and
annotates the offending dispatch, so a NaN can be traced to the exact kernel and
its exact inputs.

## 8. ISA portability

A capsule stores the final compiled code object (ISA for the recording target).

- **Same architecture** (another board/stepping/sample of a supported `gfx`
  target): the capsule runs as-is.
- **New ISA**: the old code object will not run; the kernel must be recompiled for
  the new target. The captured inputs + golden outputs + geometry remain valuable
  as a **test vector**. v1 assumes same-architecture replay.

## 9. Prior art / positioning

- **Nsight Systems (nsys)** - fast system-wide *tracer*; no replay, no memory
  capture. Fast precisely because it only observes.
- **Nsight Compute (ncu)** - replays one kernel many times via save/restore of
  the accessed memory to collect HW counters across passes. Transient,
  same-session, profiling-oriented. We adopt its *mechanism* but **persist** it as
  a portable capsule for failure-repro/bring-up, and we build the write-set
  determination ourselves (no CUPTI on AMD).
- **rr** - whole-program CPU record/replay. We are per-kernel and GPU-focused.
- **rocprof / rocprofiler-sdk** - AMD's profilers; historically do
  *application-level* multi-pass (re-run the whole app) rather than per-kernel
  save/restore. We integrate them as a *consumer* of our clean replay
  (`detr profile`) rather than rebuilding a counter profiler.

## 10. Known gaps / next steps

1. **Runtime-internal kernels.** HIP initialization/copy kernels can depend on
   hidden runtime state outside the v1 kernarg-pointer capture model. User
   kernels can be selected for replay with `detr verify --symbol`.
2. **GPU-side hashing** (section 6) to avoid re-copying duplicates over PCIe.
3. **Interior/relocated pointers & exact VA reproduction** during replay
   (currently we remap kernarg pointers via an interval map, including interior
   offsets, but exotic pointer encodings are out of scope for v1).
4. **True ring-buffer flight-recorder** that only persists on failure (today we
   persist eagerly; failure annotation is implemented).
