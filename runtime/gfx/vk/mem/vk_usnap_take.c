// MKW_USNAP_AT_SUBMIT (default 0; "ab"): the uniform snapshot's bytes taken at the submit, on the game's thread, instead
// of where the replay starts recording the submission (vk_usnap.c). With the replay ~3 submits behind the game, the
// game is already writing the next frame's per-object blocks when the snapshot reads them: an object drawn with
// another's matrix for one frame, the flickering cacti and bushes (16 in 2 400 race frames
// without MKW_SUBMIT_CATCHUP, pop0p). The take collects the submission's uniform ranges as vk_usnap_begin does, merges
// them and copies their bytes; vk_usnap_begin pops it in submit order and copies regions from it. Costs the game's
// thread the walk and the copy (~0.3-1 ms a submission, the snapshot's own cost when it ran there, vk_usnap.c).
// MKW_USNAP_CMP=1 (a measurement, without MKW_USNAP_AT_SUBMIT): taken, but the snapshot still copies guest memory where
// the recording starts; vk_usnap.c counts
// per frame the ranges whose bytes changed in between (the replay drawing with the next frame's uniforms or handles,
// Hookshot's "MKW shadows in bands for a frame"; candados-lectura, the kart's shadow).
// The take travels with its submission (the replay item, or the held submission of the queue order: nvn_qorder.c,
// taken when its ops are filled in) and is handed to the recording by vk_usnap_take_use. A queue in submit order lost
// them: about half the submissions of a race are held and reordered (2-player race, Steam Machine, 29/11/2026: 0.4 of
// ~1450 regions a submission came from the take, the rest from guest memory at the recording).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "vk_usnap_int.h"
#include "platform/platform.h"
#include "tex.h"

// MKW_USNAP_CMP_X=1 (a measurement, with MKW_USNAP_AT_SUBMIT): the take also copies the storage and vertex buffer
// ranges the submission binds (xr), and the recording counts per frame those the game rewrote since the submit: what
// else the GPU reads late with MKW_UDMABUF=1, where it reads guest memory itself.
typedef struct { uint64_t lo, hi, off; int kind; } XRng;   // kind 0 SSBO, 1 vertex buffer

struct UsnapTake {
    UsnapTake *next;
    uint64_t cap;  // bytes' size (MKW_USNAP_TAKE_FAST: a pooled buffer may be larger than the ranges)
    XRng *xr;
    int nxr;
    uint8_t *xbytes;
    uint64_t h0;   // the submission's first handle: a take that does not match its submission is dropped
    int n;
    Rng *rng;      // merged ranges, sorted by lo
    uint64_t *off; // where each range's bytes start in bytes
    int nrng;
    uint8_t *bytes;
    // MKW_USNAP_TAKE_PROMISE: a promise of a held submission's take (vk_usnap_take_promise): h0 and n as the take's,
    // the take itself in fut_take once fut_ready (vk_usnap_take_keep)
    int fut, fut_ready;
    UsnapTake *fut_take;
};

static int mode(void);
static PlatMutex fut_lock = PLAT_MUTEX_INIT;
static PlatCond fut_cv = PLAT_COND_INIT;

// MKW_USNAP_TAKE_PROMISE (perf fork; default 0, 1 on): a held submission (nvn_qorder.c) became ready only after
// the queue order's thread had taken its uniform blocks, ~1.9 ms of a four-player race's big submission (hf0-hf1,
// s248, 03/12/2026) the replay thread spent in held_wait. With a promise it is handed over at once and the take follows;
// the recording needs it only where its uniform snapshot is made ("vk usnap", MKW_USNAP_TAKE_ASYNC, or the first
// binding), and does the mirror's start, the prescan and the slot checks meanwhile. The submitting thread still takes
// the bytes before it returns to the game, so they are the same bytes. Off by default: the take itself got slower beside
// the recording (2.27 -> 2.86 ms median), and submit to recording start -2 ms came back as recording +2 ms (s249 against
// s248, 4 players, 30 fps): within the runs' spread. NULL: no promise (take as before).
void *vk_usnap_take_promise(const uint64_t *handles, int n) {
    static int on = -1;
    if (on < 0) on = rt_knob("USNAP_TAKE_PROMISE", "0");
    int m = mode();
    if (!RT_KNOB_ON(on) || !m || !RT_KNOB_ON(m) || n <= 0) return NULL;
    UsnapTake *f = calloc(1, sizeof *f);
    if (!f) rt_fatal("vk_usnap: out of memory (take promise)");
    f->fut = 1, f->h0 = handles[0], f->n = n;
    return f;
}

void vk_usnap_take_keep(void *promise, void *take) {
    UsnapTake *f = promise;
    plat_mutex_lock(&fut_lock);
    f->fut_take = take, f->fut_ready = 1;
    plat_cond_broadcast(&fut_cv);
    plat_mutex_unlock(&fut_lock);
}

// The take of a promise once kept (waits for it; the promise is freed), any other take as it is.
UsnapTake *usnap_take_resolve(UsnapTake *t) {
    if (!t || !t->fut) return t;
    plat_mutex_lock(&fut_lock);
    while (!t->fut_ready) plat_cond_wait(&fut_cv, &fut_lock);
    plat_mutex_unlock(&fut_lock);
    UsnapTake *r = t->fut_take;
    free(t);
    return r;
}

static _Thread_local UsnapTake *pending;   // vk_usnap_take_use: the replay thread's next submission's take
static int x_vbuf;   // MKW_USNAP_CMP_X=2: vertex buffers too (none changed in a 2-player race)
static void take_extra(UsnapTake *t, const uint64_t *handles, int n);   // MKW_USNAP_CMP_X

static int cmp_on = -1;

static int mode(void) {
    static int m = -1;
    if (m < 0) {
        m = rt_knob("USNAP_AT_SUBMIT", "0");
        cmp_on = !m && cfg_get("MKW_USNAP_CMP") && atoi(cfg_get("MKW_USNAP_CMP")) > 0;
        if (cmp_on) m = 1, rt_log("vk_usnap: uniform ranges the game rewrites between its submit and the recording "
                                  "counted per frame (MKW_USNAP_CMP)");
    }
    return m;
}

// MKW_USNAP_TAKE_FAST (perf fork; default 1, 0 as before, "ab"): the take's byte buffer comes from a pool of kept ones
// instead of a malloc a submission, and the copy is split over the texture workers. The take runs on the game's thread
// under the queue order's lock for a held submission (nvn_qorder.c close_episode -> held_fill), and the replay cannot
// start the frame's big submission before it: 4 players, Steam Machine, 4.7 ms a frame closing the episode, the replay
// starting 7.4 ms after the submit (s149, simtrace gr/gd, 01/12/2026). A fresh malloc of several MiB is fresh pages
// from the kernel each time: a fault per 4 KiB page at the first write (#1007 found the same for the recording copies).
#define POOL_N 16
#define POOL_MAX (128ull << 20)
static PlatMutex pool_lock = PLAT_MUTEX_INIT;
static struct { uint8_t *p; uint64_t cap; } pool[POOL_N];
static int npool;
static uint64_t pool_bytes;
static uint64_t st_n, st_bytes, st_ns_collect, st_ns_alloc, st_ns_copy, st_reused, st_made;

static int fast(void) {
    static int m = -1;
    if (m < 0) m = rt_knob("USNAP_TAKE_FAST", "1");
    return RT_KNOB_ON(m);
}

static uint8_t *buf_get(uint64_t need, uint64_t *cap) {
    plat_mutex_lock(&pool_lock);
    int best = -1;
    for (int i = 0; i < npool; i++)   // the smallest that fits, at most half as large again
        if (pool[i].cap >= need && pool[i].cap <= need + need / 2 && (best < 0 || pool[i].cap < pool[best].cap)) best = i;
    if (best >= 0) {
        uint8_t *p = pool[best].p;
        *cap = pool[best].cap, pool_bytes -= pool[best].cap;
        pool[best] = pool[--npool];
        st_reused++;
        plat_mutex_unlock(&pool_lock);
        return p;
    }
    st_made++;
    plat_mutex_unlock(&pool_lock);
    *cap = ((need + need / 8) + 0xffff) & ~0xffffull;   // an eighth more, rounded to 64 KiB: the next frame's differs a little
    return malloc(*cap);
}

static void buf_put(uint8_t *p, uint64_t cap) {
    if (!p) return;
    plat_mutex_lock(&pool_lock);
    while (npool && (npool == POOL_N || pool_bytes + cap > POOL_MAX)) {   // the oldest goes
        free(pool[0].p), pool_bytes -= pool[0].cap;
        for (int i = 1; i < npool; i++) pool[i - 1] = pool[i];
        npool--;
    }
    if (cap <= POOL_MAX) pool[npool].p = p, pool[npool].cap = cap, npool++, pool_bytes += cap, p = NULL;
    plat_mutex_unlock(&pool_lock);
    free(p);
}

typedef struct { const UsnapTake *t; int from[17]; } CopyJob;
static void copy_part(void *ctx, uint32_t k) {
    const CopyJob *j = ctx;
    const UsnapTake *t = j->t;
    for (int i = j->from[k]; i < j->from[k + 1]; i++)
        mem_copy_out(t->bytes + t->off[i], t->rng[i].lo, t->rng[i].hi - t->rng[i].lo);
}

static UsnapTake *take_now(const uint64_t *handles, int n) {
    int f = fast();
    uint64_t t0 = plat_now_ns();
    static _Thread_local RngVec v;
    v.n = 0;
    for (int i = 0; i < n; i++)
        if (handles[i]) usnap_collect(&v, nvn_op_first(handles[i]), 0);
    usnap_sort(&v);
    UsnapTake *t = calloc(1, sizeof *t);
    if (!t) rt_fatal("vk_usnap: out of memory (take)");
    t->h0 = handles[0], t->n = n;
    if (v.n && (!(t->rng = malloc(sizeof *t->rng * (size_t)v.n)) || !(t->off = malloc(sizeof *t->off * (size_t)v.n))))
        rt_fatal("vk_usnap: out of memory (take)");
    uint64_t total = 0;
    for (int i = 0; i < v.n;) {
        uint64_t lo = v.r[i].lo, hi = v.r[i].hi;
        for (i++; i < v.n && v.r[i].lo <= hi; i++)
            if (v.r[i].hi > hi) hi = v.r[i].hi;
        t->rng[t->nrng] = (Rng){lo, hi}, t->off[t->nrng++] = total, total += hi - lo;
    }
    uint64_t t1 = plat_now_ns();
    if (total) {
        if (f) t->bytes = buf_get(total, &t->cap);
        else t->bytes = malloc(total), t->cap = 0;
        if (!t->bytes) rt_fatal("vk_usnap: out of memory (take of %llu bytes)", (unsigned long long)total);
    }
    uint64_t t2 = plat_now_ns();
    int parts = f && total >= (1u << 20) && t->nrng >= 16 ? tex_par_threads() : 1;
    if (parts > 16) parts = 16;
    if (parts > 1) {   // cut by bytes: ranges of about total / parts each
        CopyJob j = {t, {0}};
        int k = 1;
        uint64_t per = total / (uint64_t)parts;
        for (int i = 0; i < t->nrng && k < parts; i++)
            if (t->off[i] >= per * (uint64_t)k) j.from[k++] = i;
        while (k <= parts) j.from[k++] = t->nrng;
        tex_par_for((uint32_t)parts, copy_part, &j);
    } else {
        for (int i = 0; i < t->nrng; i++) mem_copy_out(t->bytes + t->off[i], t->rng[i].lo, t->rng[i].hi - t->rng[i].lo);
    }
    uint64_t t3 = plat_now_ns();
    plat_mutex_lock(&pool_lock);
    st_n++, st_bytes += total, st_ns_collect += t1 - t0, st_ns_alloc += t2 - t1, st_ns_copy += t3 - t2;
    if (st_n == 1800) {
        rt_log("vk_usnap: take on the game's thread per submission: %.0f KiB, %.3f ms collecting and merging, %.3f ms "
               "for the buffer, %.3f ms copying%s; buffers kept %d (%.1f MiB), reused %llu, made %llu (MKW_USNAP_TAKE_FAST)",
               st_bytes / 1800.0 / 1024.0, st_ns_collect / 1800.0 / 1e6, st_ns_alloc / 1800.0 / 1e6,
               st_ns_copy / 1800.0 / 1e6, f ? " (pooled, split over the texture workers)" : "", npool,
               pool_bytes / 1048576.0, (unsigned long long)st_reused, (unsigned long long)st_made);
        st_n = st_bytes = st_ns_collect = st_ns_alloc = st_ns_copy = st_reused = st_made = 0;
    }
    plat_mutex_unlock(&pool_lock);
    static int xon = -1;
    if (xon < 0) xon = cfg_get("MKW_USNAP_CMP_X") ? atoi(cfg_get("MKW_USNAP_CMP_X")) > 0 : 0, x_vbuf = xon && atoi(cfg_get("MKW_USNAP_CMP_X")) > 1;
    if (xon) take_extra(t, handles, n);
    return t;
}

// MKW_USNAP_TAKE_EARLY (perf fork; default 0 since s166, 1 on): each submit's own take starts when the submit comes in
// (vk_usnap_take_note, before the queue order decides), on a worker thread, and the take of what the replay records -
// a submission as it came, or a queue order episode's stream - is the chain of those (newest first). The stream holds
// only the episode's submissions' ops, so their takes cover it. Before, the stream's take ran after the episode closed,
// on the closing game thread while the replay waited: 4 players, Steam Machine, 1.9 ms of the 4.4 between the frame's
// big submit and its replay (s159, simtrace qc/hf0/hf1, 01/12/2026). The bytes are also nearer to each submit's own.
typedef struct { uint64_t *h; int n; volatile int done; UsnapTake *t; } TakeJob;
#define JOBS_MAX 64
static PlatMutex job_lock = PLAT_MUTEX_INIT;
static PlatCond job_cv = PLAT_COND_INIT, job_done_cv = PLAT_COND_INIT;
static TakeJob *jq[JOBS_MAX];   // the worker's queue
static int jq_n, jq_head;
static TakeJob *ep[JOBS_MAX];   // submitted since the last take that used them (the episode so far)
static int ep_n;
static PlatOnce job_once = PLAT_ONCE_INIT;

static int early(void) {
    static int m = -1;
    if (m < 0) {
        // Off by default: in the frame trace it shortened the wait for the replay (s160), but without the trace 4 players
        // ran 24.6 fps with it against 28.4-29.0 without (s166, 01/12/2026): the worker took the game threads' CPU.
        m = rt_knob("USNAP_TAKE_EARLY", "0");
        if (m == 1) rt_log("vk_usnap: each submit's take starts at its submit, on a worker (MKW_USNAP_TAKE_EARLY)");
    }
    return m == 1;   // not "ab": a switch between a submit and its episode's fill would lose takes
}

static void job_worker(void *arg) {
    (void)arg;
    plat_mutex_lock(&job_lock);
    for (;;) {
        while (!jq_n) plat_cond_wait(&job_cv, &job_lock);
        TakeJob *j = jq[jq_head];
        jq_head = (jq_head + 1) % JOBS_MAX, jq_n--;
        plat_mutex_unlock(&job_lock);
        UsnapTake *t = take_now(j->h, j->n);
        plat_mutex_lock(&job_lock);
        j->t = t, j->done = 1;
        plat_cond_broadcast(&job_done_cv);
    }
}

static void job_start(void *arg) {
    (void)arg;
    if (!plat_thread_spawn(job_worker, NULL, "vk take", 0)) rt_fatal("vk_usnap: cannot start the take worker");
}

static UsnapTake *job_join_locked(TakeJob *j) {   // job_lock held
    while (!j->done) plat_cond_wait(&job_done_cv, &job_lock);
    UsnapTake *t = j->t;
    free(j->h), free(j);
    return t;
}

// The submit (game thread, under the front end's submit lock): its take starts now.
void vk_usnap_take_note(const uint64_t *handles, int n) {
    int m = mode();
    if (!m || !RT_KNOB_ON(m) || n <= 0 || !early()) return;
    plat_once(&job_once, job_start, NULL);
    TakeJob *j = calloc(1, sizeof *j);
    if (!j || !(j->h = malloc(sizeof *j->h * (size_t)n))) rt_fatal("vk_usnap: out of memory (take job)");
    memcpy(j->h, handles, sizeof *j->h * (size_t)n), j->n = n;
    plat_mutex_lock(&job_lock);
    UsnapTake *old = NULL;
    if (ep_n == JOBS_MAX) {   // never filled (an episode left empty): the oldest goes
        old = job_join_locked(ep[0]);
        for (int i = 1; i < ep_n; i++) ep[i - 1] = ep[i];
        ep_n--;
    }
    while (jq_n == JOBS_MAX) plat_cond_wait(&job_done_cv, &job_lock);
    ep[ep_n++] = j;
    jq[(jq_head + jq_n++) % JOBS_MAX] = j;
    plat_cond_signal(&job_cv);
    plat_mutex_unlock(&job_lock);
    usnap_take_free(old);
}

void *vk_usnap_take(const uint64_t *handles, int n) {
    int m = mode();
    if (!m || !RT_KNOB_ON(m) || n <= 0) return NULL;
    if (!early()) return take_now(handles, n);
    plat_mutex_lock(&job_lock);
    if (!ep_n) {   // (a submit not noted: as before)
        plat_mutex_unlock(&job_lock);
        return take_now(handles, n);
    }
    UsnapTake *head = calloc(1, sizeof *head);
    if (!head) rt_fatal("vk_usnap: out of memory (take)");
    head->h0 = handles[0], head->n = n;
    for (int i = ep_n - 1; i >= 0; i--) {   // newest first
        UsnapTake *t = job_join_locked(ep[i]), *tail = head;
        while (tail->next) tail = tail->next;
        tail->next = t;
    }
    ep_n = 0;
    plat_mutex_unlock(&job_lock);
    return head;
}

static void xr_add(XRng **v, int *n, int *cap, uint64_t a, uint64_t size, int kind) {
    if (!a || !size) return;
    if (size > MAX_RANGE) size = MAX_RANGE;
    if (*n == *cap && !(*v = realloc(*v, sizeof **v * (size_t)(*cap = *cap ? *cap * 2 : 256))))
        rt_fatal("vk_usnap: out of memory (cmp x)");
    (*v)[(*n)++] = (XRng){a, a + size, 0, kind};
}

static int xr_cmp(const void *a, const void *b) {
    const XRng *x = a, *y = b;
    return x->lo != y->lo ? (x->lo < y->lo ? -1 : 1) : x->hi != y->hi ? (x->hi < y->hi ? -1 : 1) : 0;
}

static void x_collect(XRng **v, int *n, int *cap, const op_hdr *h, int depth) {
    for (;;) {
        const void *a = nvn_op_payload(h);
        if (h->op == OP_END) return;
        if (h->op == OP_JUMP) { h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue; }
        if (h->op == OP_CALL && depth < 8) x_collect(v, n, cap, nvn_op_first(((const p_jump *)a)->target), depth + 1);
        if (h->op == OP_BIND_SSBO) {   // those the snapshot copies itself (MKW_USNAP_SSBO) are not late reads
            const p_bind_buf *b = a;
            if (!usnap_ssbo_wanted(b)) xr_add(v, n, cap, b->addr, b->size, 0);
        }
        if (h->op == OP_BIND_VBUF && x_vbuf) {
            const p_bind_vbuf *b = a;
            for (int i = 0; i < b->n && i < 16; i++)   // those the snapshot copies (MKW_USNAP_VBUF) left out
                if (!(vk_usnap_vbuf_max() && b->r[i].size <= vk_usnap_vbuf_max() && usnap_dynamic(b->r[i].address, b->r[i].size)))
                    xr_add(v, n, cap, b->r[i].address, b->r[i].size, 1);
        }
        h = nvn_op_next(h);
    }
}

static void take_extra(UsnapTake *t, const uint64_t *handles, int n) {
    int cap = 0;
    for (int i = 0; i < n; i++)
        if (handles[i]) x_collect(&t->xr, &t->nxr, &cap, nvn_op_first(handles[i]), 0);
    if (t->nxr > 1) {   // each range once: a buffer bound by many draws was compared as often (0.07x speed)
        qsort(t->xr, (size_t)t->nxr, sizeof *t->xr, xr_cmp);
        int m = 1;
        for (int i = 1; i < t->nxr; i++)
            if (t->xr[i].lo != t->xr[m - 1].lo || t->xr[i].hi != t->xr[m - 1].hi) t->xr[m++] = t->xr[i];
        t->nxr = m;
    }
    uint64_t total = 0;
    for (int i = 0; i < t->nxr; i++) t->xr[i].off = total, total += t->xr[i].hi - t->xr[i].lo;
    if (total && !(t->xbytes = malloc(total))) rt_fatal("vk_usnap: out of memory (cmp x)");
    for (int i = 0; i < t->nxr; i++) mem_copy_out(t->xbytes + t->xr[i].off, t->xr[i].lo, t->xr[i].hi - t->xr[i].lo);
}

// The recording begins: the extra ranges compared with guest memory now (MKW_USNAP_CMP_X), logged once per frame.
void usnap_take_cmp_extra(const UsnapTake *t) {
    static uint64_t frame, nr[2], ch[2], bytes[2];
    static char first[400];
    static int k;
    if (!t || !t->nxr) return;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f != frame) {
        if (ch[0] || ch[1])
            rt_log("vk_usnap: f%llu cmp x: storage %llu of %llu ranges changed, vertex %llu of %llu (%llu bytes) since the "
                   "submit:%s", (unsigned long long)frame, (unsigned long long)ch[0], (unsigned long long)nr[0],
                   (unsigned long long)ch[1], (unsigned long long)nr[1], (unsigned long long)(bytes[0] + bytes[1]), first);
        frame = f, nr[0] = nr[1] = ch[0] = ch[1] = bytes[0] = bytes[1] = 0, k = 0, first[0] = 0;
    }
    uint8_t live[512];
    for (int i = 0; i < t->nxr; i++) {
        const XRng *r = &t->xr[i];
        uint64_t n = r->hi - r->lo, diff = 0;
        nr[r->kind]++;
        for (uint64_t o = 0; o < n; o += sizeof live) {
            uint64_t m = n - o < sizeof live ? n - o : sizeof live;
            mem_copy_out(live, r->lo + o, m);
            for (uint64_t b = 0; b < m; b++) diff += live[b] != t->xbytes[r->off + o + b];
        }
        if (!diff) continue;
        ch[r->kind]++, bytes[r->kind] += diff;
        if (k < (int)sizeof first - 60)
            k += snprintf(first + k, sizeof first - (size_t)k, " %c%#llx+%#llx(%llu)", r->kind ? 'v' : 's',
                          (unsigned long long)r->lo, (unsigned long long)n, (unsigned long long)diff);
    }
}

void vk_usnap_take_use(void *take) {
    usnap_take_free(pending);   // one the recording did not begin with
    pending = take;
}

int usnap_take_compare(void) { return mode() && cmp_on; }

UsnapTake *usnap_take_pop(const uint64_t *handles, int n) {
    UsnapTake *t = pending;
    pending = NULL;
    if (t && (n <= 0 || t->h0 != handles[0] || t->n != n)) {   // not this submission's: guest memory as before
        static volatile int32_t said;
        if (plat_inc32(&said) <= 3) rt_log("vk_usnap: a submit's copy did not match its submission: left out");
        usnap_take_free(t);
        return NULL;
    }
    return t;
}

int usnap_take_ranges(const UsnapTake *t, RngVec *v) {
    int any = 0;
    for (; t; t = t->next) {
        if (!t->nrng) continue;
        if (v->n + t->nrng > v->cap) {
            int cap = v->cap ? v->cap : 1024;
            while (cap < v->n + t->nrng) cap *= 2;
            Rng *r = realloc(v->r, sizeof *r * (size_t)cap);
            if (!r) rt_fatal("vk_usnap: out of memory (ranges from the take)");
            v->r = r, v->cap = cap;
        }
        memcpy(v->r + v->n, t->rng, sizeof *t->rng * (size_t)t->nrng);
        v->n += t->nrng, any = 1;
    }
    return any;
}

static const uint8_t *take_bytes_one(const UsnapTake *t, uint64_t lo, uint64_t hi) {
    int a = 0, b = t->nrng;   // the last range starting at or before lo
    while (b - a > 1) {
        int m = (a + b) / 2;
        if (t->rng[m].lo <= lo) a = m;
        else b = m;
    }
    if (!t->nrng || t->rng[a].lo > lo || t->rng[a].hi < hi) return NULL;
    return t->bytes + t->off[a] + (lo - t->rng[a].lo);
}

const uint8_t *usnap_take_bytes(const UsnapTake *t, uint64_t lo, uint64_t hi) {   // a chain (MKW_USNAP_TAKE_EARLY): the first that has it
    for (; t; t = t->next) {
        const uint8_t *b = take_bytes_one(t, lo, hi);
        if (b) return b;
    }
    return NULL;
}

void usnap_take_free(UsnapTake *t) {
    t = usnap_take_resolve(t);   // a promise: once kept, its take
    while (t) {
        UsnapTake *next = t->next;
        if (t->cap) buf_put(t->bytes, t->cap);
        else free(t->bytes);
        free(t->rng), free(t->off), free(t->xr), free(t->xbytes), free(t);
        t = next;
    }
}
