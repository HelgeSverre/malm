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

// Compute canonical content hash for an image URL/path (hashes loaded image bytes + max_pixels).
// Returns 0 if the image data cannot be loaded.
uint64_t malm_vision_content_hash_url(const char *url, size_t url_len, uint32_t max_pixels);

#endif
