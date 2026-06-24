// Aggregated header for bindgen. hsa_api_trace.h is C++ (uses decltype), so the
// whole translation unit is compiled as C++; the HSA symbols themselves are
// declared `extern "C"` inside the headers, so the generated bindings remain
// C-ABI compatible.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <hsa/hsa_api_trace.h>
