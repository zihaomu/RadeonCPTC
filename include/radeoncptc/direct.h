// SPDX-License-Identifier: Apache-2.0
#ifndef RADEONCPTC_DIRECT_H
#define RADEONCPTC_DIRECT_H
#include <stdint.h>
#define RC_DIRECT_MAX_CONTEXT 1048576u
#ifdef __cplusplus
extern "C" {
#endif

/* ABI v1. Create, use and destroy an engine on one thread. No callbacks.
   All arrays are borrowed only until return. A successful admit owns a copy.
   Time values are cumulative microseconds relative to admission. */
typedef struct rcptc_engine rcptc_engine;
enum { RC_OK=0, RC_INVALID=1, RC_FULL=2, RC_FATAL=3, RC_ABI=1 };
typedef struct {
    uint32_t abi, size, context, chunk, slots, tp, mtp, graph, bf16_index, packed;
} rc_config;
typedef struct {
    uint64_t weights, peer_weights, temporary, peer_calls, peer_bytes;
    uint32_t free_pages, free_slots, page_size, max_batch;
} rc_capacity;
typedef struct {
    uint64_t handle;
    uint32_t position, rows;
} rc_work;
typedef struct {
    uint64_t handle, first_us, last_us, capture_us, replays;
    uint32_t position, count, ids[4], done, eos, rounds, proposed, accepted;
} rc_result;
/* DFlash2 uses a separate result type. ABI v1 clients retain four ID slots. */
typedef struct {
    uint64_t handle, first_us, last_us, capture_us, replays;
    uint32_t position, count, ids[8], done, eos, rounds, proposed, accepted;
} rc_result8;

/* The error string belongs to the calling thread. RC_FULL is retryable.
   After RC_FATAL, close the engine. No output of that batch may be used. */
const char* rc_direct_error(void);
int rc_direct_open(const char* model,const rc_config* cfg,rcptc_engine** out);
int rc_direct_capacity(rcptc_engine*,rc_capacity*);
int rc_direct_admit(rcptc_engine*,const uint32_t* ids,uint32_t n,uint32_t limit,uint64_t* out);
/* A work item advances at most rows prompt positions or one decode round.
   Each request occurs once. The result may contain 0 to mtp+1 IDs.
   Validation of the whole command precedes any execution. */
int rc_direct_step(rcptc_engine*,const rc_work*,uint32_t n,rc_result*,uint32_t capacity);
/* Single-slot DFlash2 engines require mtp=0, chunk>=8 and step8.
   The wide entry point also accepts ordinary engines. */
int rc_direct_open_dflash2(const char* model,const rc_config*,const char* draft,rcptc_engine**);
int rc_direct_step8(rcptc_engine*,const rc_work*,uint32_t n,rc_result8*,uint32_t capacity);
/* Version 1 committed MTP0 state. Trusted caller validates checkpoint identity,
   history and checksum. pos counts consumed tokens. ids[pos] is the next input.
   An optional live sibling may supply full immutable pages of the same snapshot.
   Never pass a snapshot between different models or math configurations. */
uint64_t rc_direct_state_bytes(uint32_t pos);
int rc_direct_export(rcptc_engine*,uint64_t handle,void* buffer,uint64_t len);
int rc_direct_restore(rcptc_engine*,const uint32_t* ids,uint32_t n,uint32_t limit,
                      uint32_t pos,const void* buffer,uint64_t len,uint64_t sibling,uint64_t* out);
/* Retire even after EOS. Drain waits for both streams. Close retires all. */
int rc_direct_retire(rcptc_engine*,uint64_t handle);
int rc_direct_drain(rcptc_engine*);
void rc_direct_close(rcptc_engine*);
#ifdef __cplusplus
}
#endif
#endif
