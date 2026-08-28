#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rocm_path="${ROCM_PATH:-/opt/rocm}"
device="${DETR_DEVICE:-0}"
work_dir="${DETR_SMOKE_DIR:-/tmp/detr-mi450-smoke}"
capsule_dir="${work_dir}/capsule"
extracted_dir="${work_dir}/vec_add_repro"
capture_log="${work_dir}/capture.log"
inspect_log="${work_dir}/inspect.log"
include_facade="${work_dir}/include"
vecadd="${work_dir}/vecadd"

hipcc="${rocm_path}/bin/hipcc"
amdgpu_arch="${rocm_path}/lib/llvm/bin/amdgpu-arch"

for tool in "${hipcc}" "${amdgpu_arch}"; do
    if [[ ! -x "${tool}" ]]; then
        echo "missing ROCm tool: ${tool}" >&2
        exit 1
    fi
done

arch="$("${amdgpu_arch}" | sed -n '1p')"
if [[ "${arch}" != "gfx1250" ]]; then
    echo "MI450 smoke requires gfx1250; detected '${arch:-none}'" >&2
    exit 1
fi

rm -rf "${work_dir}"
mkdir -p "${include_facade}"
# The ROCm compiler adds its HIP include directory with low precedence. A
# distinct facade keeps distro HIP headers in /usr/include from shadowing the
# selected ROCm installation.
ln -s "${rocm_path}/include/hip" "${include_facade}/hip"

if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo is required for capture/replay; install Rust 1.85 or newer" >&2
    exit 1
fi

export ROCM_PATH="${rocm_path}"
export LIBCLANG_PATH="${rocm_path}/lib/llvm/lib"

echo "MI450 smoke: building det_replay"
cargo build --release --manifest-path "${repo_root}/Cargo.toml"
cargo build --release --manifest-path "${repo_root}/Cargo.toml" \
    -p detr-cli --features hsa-exec

detr="${repo_root}/target/release/detr"
capture_lib_dir="${repo_root}/target/release"

echo "MI450 smoke: ROCM_PATH=${rocm_path} arch=${arch} device=${device}"
"${hipcc}" \
    -I"${include_facade}" \
    -I"${repo_root}/include" \
    --offload-arch="${arch}" \
    -O2 \
    "${repo_root}/examples/vecadd/vecadd.hip" \
    -L"${capture_lib_dir}" \
    -Wl,-rpath,"${capture_lib_dir}" \
    -ldetr_hsa_intercept \
    -o "${vecadd}"

if ! strings "${vecadd}" | grep -q "amdgcn-amd-amdhsa--${arch}"; then
    echo "compiled workload does not contain a ${arch} code object" >&2
    exit 1
fi

rm -rf "${capsule_dir}"

echo "MI450 smoke: integrated capture"
RUST_LOG=info DETR_DEVICE="${device}" "${vecadd}" "${capsule_dir}" 2>&1 | tee "${capture_log}"

for phase in "capture armed" "interception installed" "capture finished"; do
    if ! grep -q "${phase}" "${capture_log}"; then
        echo "capture log is missing '${phase}'" >&2
        exit 1
    fi
done
if [[ "$(grep -Eo 'pid [0-9]+' "${capture_log}" | sort -u | wc -l)" -ne 1 ]]; then
    echo "capture phases did not all execute in one PID" >&2
    exit 1
fi

echo "MI450 smoke: inspect"
"${detr}" inspect "${capsule_dir}" --verbose | tee "${inspect_log}"

if ! grep -q '"isa": "gfx1250"' "${capsule_dir}/manifest.json"; then
    echo "capsule manifest does not identify gfx1250" >&2
    exit 1
fi
if ! grep -q '"dispatches_captured": 1' "${capsule_dir}/manifest.json"; then
    echo "capture filter did not produce exactly one dispatch" >&2
    exit 1
fi
if ! grep -q 'vec_add' "${inspect_log}"; then
    echo "capsule does not contain vec_add" >&2
    exit 1
fi

echo "MI450 smoke: replay and verify"
"${detr}" verify --device "${device}" --symbol vec_add "${capsule_dir}"

echo "MI450 smoke: extract standalone repro"
"${detr}" extract \
    --device "${device}" \
    --symbol vec_add \
    --out "${extracted_dir}" \
    "${capsule_dir}"
DETR_BIN="${detr}" DETR_DEVICE="${device}" "${extracted_dir}/replay.sh"
