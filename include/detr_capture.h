#ifndef DETR_CAPTURE_H
#define DETR_CAPTURE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DETR_CAPTURE_API_VERSION 2u

typedef enum detr_status {
    DETR_STATUS_OK = 0,
    DETR_STATUS_INVALID_CONFIGURATION = 1,
    DETR_STATUS_CAPTURE_ALREADY_ACTIVE = 2,
    DETR_STATUS_HSA_ALREADY_INITIALIZED = 3,
    DETR_STATUS_CAPTURE_NOT_ACTIVE = 4,
    DETR_STATUS_INTERNAL_FAILURE = 5
} detr_status;

typedef enum detr_read_set {
    DETR_READ_SET_KERNARG_POINTERS = 0,
    DETR_READ_SET_ALL_LIVE = 1
} detr_read_set;

typedef struct detr_capture_options {
    uint32_t struct_size;
    const char* output_dir;
    const char* codec;
    uint32_t device;
    uint32_t invocation_cap;
    uint32_t read_set;
    bool detect_nonfinite;
    /* Optional symbol substring. NULL or empty captures every kernel. */
    const char* kernel_filter;
} detr_capture_options;

int detr_capture_start(const detr_capture_options* options);
int detr_capture_finish(void);
const char* detr_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
