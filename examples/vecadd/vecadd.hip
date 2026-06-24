// Minimal HIP workload to exercise det_replay capture on real hardware.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

#define CK(x) do { hipError_t e = (x); if (e) { printf("hip error %d at %s\n", e, #x); return 1; } } while (0)

int main() {
    setbuf(stdout, nullptr);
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
    // Launch a few times so the per-signature invocation cap is exercised.
    for (int it = 0; it < 3; ++it) {
        hipLaunchKernelGGL(vec_add, grid, block, 0, 0, da, db, dc, n);
    }
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(hc.data(), dc, bytes, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int i = 0; i < n; ++i) if (hc[i] != ha[i] + hb[i]) { ok = false; break; }
    printf("vecadd: %s (c[1]=%f expected %f)\n", ok ? "OK" : "MISMATCH", hc[1], ha[1] + hb[1]);

    CK(hipFree(da)); CK(hipFree(db)); CK(hipFree(dc));
    return ok ? 0 : 2;
}
