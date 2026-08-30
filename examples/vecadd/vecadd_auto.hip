// Standalone workload for environment-driven det_replay capture.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void replay_profile_vec_add(const float *a, const float *b,
                                       float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}

#define HIP_CHECK(expr)                                                        \
  do {                                                                         \
    hipError_t status = (expr);                                                 \
    if (status != hipSuccess) {                                                 \
      std::fprintf(stderr, "HIP failure %s: %s\n", #expr,                     \
                   hipGetErrorString(status));                                 \
      return 1;                                                                \
    }                                                                          \
  } while (false)

int main() {
  constexpr int n = 4096;
  constexpr size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), out(n);
  for (int i = 0; i < n; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = static_cast<float>(i * 2);
  }
  float *da = nullptr, *db = nullptr, *dout = nullptr;
  HIP_CHECK(hipMalloc(&da, bytes));
  HIP_CHECK(hipMalloc(&db, bytes));
  HIP_CHECK(hipMalloc(&dout, bytes));
  HIP_CHECK(hipMemcpy(da, a.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b.data(), bytes, hipMemcpyHostToDevice));
  hipLaunchKernelGGL(replay_profile_vec_add, dim3((n + 255) / 256),
                     dim3(256), 0, 0, da, db, dout, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), dout, bytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(da));
  HIP_CHECK(hipFree(db));
  HIP_CHECK(hipFree(dout));
  for (int i = 0; i < n; ++i) {
    if (out[i] != a[i] + b[i])
      return 2;
  }
  std::puts("replay_profile_vec_add: OK");
  return 0;
}
