#ifndef MALM_METAL_BRIDGE_H
#define MALM_METAL_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t recommended_working_set_bytes;
    uint64_t max_buffer_bytes;
    uint64_t max_threadgroup_mem_bytes;
    uint32_t has_unified_memory;
    uint32_t _pad;
} MalmDeviceInfo;

uint64_t malm_metal_init(void);
void     malm_metal_destroy(uint64_t ctx_handle);
int32_t  malm_metal_device_info(uint64_t ctx_handle, MalmDeviceInfo *out);
uint64_t malm_metal_device_name(uint64_t ctx_handle, uint8_t *dst, uint64_t cap);

uint64_t malm_metal_compile_kernel(
    uint64_t ctx_handle,
    const uint8_t *src, uint64_t src_len,
    const uint8_t *fn_name, uint64_t fn_len
);
void malm_metal_pipeline_free(uint64_t pipe_handle);

uint64_t malm_metal_buf_alloc(uint64_t ctx_handle, uint64_t bytes);
uint64_t malm_metal_buf_mmap_fd(uint64_t ctx_handle, int32_t fd, uint64_t file_offset, uint64_t len);
void     malm_metal_buf_free(uint64_t buf_handle);
int32_t  malm_metal_buf_write(uint64_t buf_handle, uint64_t offset, const uint8_t *src, uint64_t len);
int32_t  malm_metal_buf_read(uint64_t buf_handle, uint64_t offset, uint8_t *dst, uint64_t len);

double malm_metal_dispatch_1d(
    uint64_t ctx_handle,
    uint64_t pipe_handle,
    const uint64_t *buf_handles, uint64_t n_bufs,
    uint32_t grid_x, uint32_t tg_x
);

uint64_t malm_metal_device_allocated_bytes(uint64_t ctx_handle);
uint64_t malm_metal_residency_create(uint64_t ctx_handle, const uint64_t *buf_handles, uint64_t n_bufs);
void     malm_metal_residency_free(uint64_t ctx_handle, uint64_t rset_handle);
void     malm_metal_set_resident(uint64_t ctx_handle, uint32_t resident);
uint32_t malm_metal_is_resident(uint64_t ctx_handle);
int64_t  malm_metal_buf_pread_fd(uint64_t buf_handle, uint64_t buf_offset, int32_t fd, uint64_t file_offset, uint64_t len);

int32_t malm_io_open_ro(const uint8_t *path, uint64_t path_len, uint32_t nocache);
int64_t malm_io_file_size(int32_t fd);
int64_t malm_io_pread(int32_t fd, uint64_t offset, uint8_t *dst, uint64_t len);
void    malm_io_close(int32_t fd);
uint64_t malm_io_file_identity(const uint8_t *path, uint64_t path_len, uint64_t max_header_bytes);

void    malm_io_net_ignore_sigpipe(void);
void    malm_io_net_install_shutdown_signals(void);
int32_t malm_io_net_shutdown_requested(void);
int32_t malm_io_net_wait_accept(int32_t listener_fd, uint32_t timeout_ms);
int32_t malm_io_net_configure_client(int32_t fd, uint32_t rcv_timeout_ms);
int32_t malm_io_net_peer_closed(int32_t fd);
void    malm_io_sleep_ms(uint32_t ms);

int32_t malm_io_convert_dflash2(
    const uint8_t *in_dir, uint64_t in_dir_len,
    const uint8_t *out_path, uint64_t out_path_len,
    uint32_t flags
);
int32_t malm_io_fetch_models(
    const uint8_t *dest_dir, uint64_t dest_dir_len,
    const uint8_t *quant, uint64_t quant_len,
    uint32_t flags
);

#ifdef __cplusplus
}
#endif

#endif
