// Minimal HIP workload to exercise det_replay capture on real hardware.
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <vector>

#include "detr_capture.h"

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

#define CK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        std::fprintf(stderr, "hip error %d (%s) at %s\n", \
                     static_cast<int>(e), hipGetErrorString(e), #x); \
        return 1; \
    } \
} while (0)

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    std::printf("vecadd: pid %ld\n", static_cast<long>(getpid()));
    const char* capsule_dir = argc > 1 ? argv[1] : "./capsule";
    detr_capture_options capture = {};
    capture.struct_size = sizeof(capture);
    capture.output_dir = capsule_dir;
    capture.codec = "zstd:3";
    const char* device = std::getenv("DETR_DEVICE");
    capture.device = device ? static_cast<uint32_t>(std::strtoul(device, nullptr, 10)) : 0;
    capture.invocation_cap = 1;
    capture.read_set = DETR_READ_SET_KERNARG_POINTERS;
    capture.detect_nonfinite = true;
    capture.kernel_filter = "vec_add";
    int capture_status = detr_capture_start(&capture);
    if (capture_status != DETR_STATUS_OK) {
        std::fprintf(stderr, "capture start failed (%d): %s\n",
                     capture_status, detr_last_error());
        return 1;
    }

    const int n = 1024;
    const size_t bytes = n * sizeof(float);
    std::vector<float> ha(n), hb(n), hc(n, 0.f);
    for (int i = 0; i < n; ++i) { ha[i] = (float)i; hb[i] = (float)(2 * i); }

    float *da, *db, *dc;
    CK(hipMalloc(&da, bytes));
    CK(hipMalloc(&db, bytes));
    CK(hipMalloc(&dc, bytes));
    CK(hipMemcpy(da, ha.data(), bytes, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, hb.data(), bytes, hipMemcpyHostToDevice));

    dim3 block(256), grid((n + 255) / 256);
    hipLaunchKernelGGL(vec_add, grid, block, 0, 0, da, db, dc, n);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(hc.data(), dc, bytes, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int i = 0; i < n; ++i) if (hc[i] != ha[i] + hb[i]) { ok = false; break; }
    printf("vecadd: %s (c[1]=%f expected %f)\n", ok ? "OK" : "MISMATCH", hc[1], ha[1] + hb[1]);

    CK(hipFree(da)); CK(hipFree(db)); CK(hipFree(dc));
    capture_status = detr_capture_finish();
    if (capture_status != DETR_STATUS_OK) {
        std::fprintf(stderr, "capture finish failed (%d): %s\n",
                     capture_status, detr_last_error());
        return 1;
    }
    return ok ? 0 : 2;
}
