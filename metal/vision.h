#ifndef MALM_VISION_H
#define MALM_VISION_H

#include <stdint.h>
#include <stddef.h>

// Opaque handle (0 = unavailable) for Qwen4-35B-A3B mmproj Vision Encoder
uint64_t malm_vision_create(
    uint64_t dev_handle,
    void    *mtl_library_ptr,
    void    *mtl_queue_ptr,
    const char *mmproj_path
);

void malm_vision_destroy(uint64_t vis_handle);

// Encode an image from a data:image/...;base64,... URL or file:// or local file path
// into [out_n_tokens, 2048] FP32 embeddings (caller frees *out_embd via free()).
// Also returns merged grid dimensions (out_ph, out_pw) where out_n_tokens == out_ph * out_pw
// and a 64-bit content hash for prefix-cache keying.
// Returns 1 on success, 0 on failure.
int malm_vision_encode_url(
    uint64_t vis_handle,
    const char *url,
    size_t url_len,
    float **out_embd,
    uint32_t *out_n_tokens,
    uint32_t *out_ph,
    uint32_t *out_pw,
    uint64_t *out_hash
);

#define MALM_VIS_ERR_NONE          0u
#define MALM_VIS_ERR_INVALID_INPUT 1u
#define MALM_VIS_ERR_GPU_CB        2u
#define MALM_VIS_ERR_ALLOC         3u
#define MALM_VIS_ERR_IO            4u

// Returns the MALM_VIS_ERR_* code from the most recent malm_vision_encode_url call.
uint32_t malm_vision_last_error(uint64_t vis_handle);

// Returns the content fingerprint of the attached mmproj GGUF weights (0 if unavailable).
uint64_t malm_vision_fingerprint(uint64_t vis_handle);

// Compute canonical content hash for an image URL/path (hashes loaded image bytes + max_pixels).
// Returns 0 if the image data cannot be loaded.
uint64_t malm_vision_content_hash_url(const char *url, size_t url_len, uint32_t max_pixels);

// Release/restore the vision encoder's dedicated MTLCommandQueue across engine idle unpins.
void malm_vision_set_resident(uint64_t vis_handle, uint32_t resident);

// Apply EXIF orientation 2..8 CTM transform to a CGContextRef (width Wf, height Hf)
// and write the raw draw dimensions to *out_draw_w / *out_draw_h.
void malm_vision_apply_exif_transform(
    void *cg_ctx,
    int exif_orient,
    double Wf,
    double Hf,
    double *out_draw_w,
    double *out_draw_h
);

#endif
