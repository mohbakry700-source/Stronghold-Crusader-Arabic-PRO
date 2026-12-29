/*
 * libalbakry_cheat.so — Singleplayer Sandbox Cheat Engine for Stronghold Crusader Android
 * Package / JNI Class: org.stronghold.port.AlbakryCheat
 * Target ABI: arm64-v8a (16KB page-size aligned: -Wl,-z,max-page-size=16384)
 * License: GNU General Public License v3.0 (GPL-3.0)
 *
 * Security & Stability Guarantees:
 *  - Standalone JNI shared library; zero modifications to original game .so binaries.
 *  - Strictly uses documented guest virtual addresses over VOID_GUEST_BASE (0x2000000000ULL).
 *  - Every guest DWORD read/write is validated against /proc/self/maps rw- regions
 *    (with coalesced VMA intervals and low-overhead monotonic TTL caching) to prevent SIGSEGV.
 *  - Lock-ordered pthread + C11 atomic background freeze engine (~25ms tick, instant stop).
 */

#define _GNU_SOURCE

#include <jni.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "AlbakryCheat", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "AlbakryCheat", __VA_ARGS__)
#else
#define LOGI(...) ((void)0)
#define LOGW(...) ((void)0)
#endif

/* ============================================================================
 * 1. Architectural Constants & Verified Guest Virtual Addresses
 * ============================================================================ */

#define VOID_GUEST_BASE  0x2000000000ULL
#define VOID_GUEST_LIMIT (VOID_GUEST_BASE + 0x100000000ULL)

/* Detected Engine Variants */
enum {
    VARIANT_NONE         = 0,
    VARIANT_CLASSIC      = 1, /* libstronghold_classic.so */
    VARIANT_EXTREME      = 2, /* /libstronghold.so        */
    VARIANT_STRONGHOLD_1 = 3  /* libstronghold_sh.so      */
};

/* Return / Error Codes (all errors are < 0; valid return values are >= 0) */
enum {
    ERR_NO_GAME             = -1, /* No Stronghold engine .so mapped yet            */
    ERR_UNSUPPORTED_VARIANT = -2, /* Stronghold 1 detected (Crusader-only memory)   */
    ERR_MEM_UNMAPPED        = -3, /* Guest VA is not inside a valid rw- VMA         */
    ERR_INVALID_ACTION      = -4, /* Unknown action code or invalid resource index  */
    ERR_THREAD_FAIL         = -5  /* Failed to spawn background freeze pthread      */
};

/* nativeCheatAction(int action, int arg) Action Constants */
enum {
    ACTION_ADD_GOLD_10K        = 1,  /* +10,000 gold (returns new gold)                         */
    ACTION_ADD_GOLD_50K        = 2,  /* +50,000 gold (returns new gold)                         */
    ACTION_ADD_GOLD_100K       = 3,  /* +100,000 gold (returns new gold)                        */
    ACTION_ADD_GOLD            = 4,  /* Add custom `arg` delta to gold (returns new gold)       */
    ACTION_SET_GOLD            = 5,  /* Set exact gold to `arg` [0..9,999,999]                  */
    ACTION_MAX_POPULARITY      = 6,  /* Set popularity to 100% (10000), or custom `arg` > 0     */
    ACTION_SET_FREE_BUILD      = 7,  /* Set Free Build: arg != 0 ? 1 : 0 (returns 0 or 1)       */
    ACTION_TOGGLE_FREE_BUILD   = 8,  /* Toggle Free Build ON/OFF (returns new state 0 or 1)     */
    ACTION_UNLOCK_MISSIONS     = 9,  /* Unlock all campaign missions (writes 1; arg==-1 locks)  */
    ACTION_FILL_STOCKPILE      = 10, /* Fill 12 stockpile & granary/food slots (default 999)    */
    ACTION_FILL_ARMORY         = 11, /* Fill 8 armory weapon/armor slots (default 999)          */
    ACTION_ROYAL_SANDBOX       = 12, /* All-in-One Royal Mode (arg==1 also enables FREEZE_ALL)  */
    ACTION_GET_GOLD            = 13, /* Read current Player 1 gold                              */
    ACTION_GET_POPULARITY      = 14, /* Read current Player 1 popularity (10000 = 100%)         */
    ACTION_GET_FREE_BUILD      = 15, /* Read current Free Build flag (1 = ON, 0 = OFF)          */
    ACTION_GET_GAME_MODE       = 16, /* Read current GAME_MODE (6 = Mode 6)                     */
    ACTION_GET_FREEZE_MASK     = 17, /* Read active background freeze bitmask (0..0x1F)         */
    ACTION_IS_READY            = 18, /* 1 if Crusader variant & rw- memory are ready, else 0    */
    ACTION_SET_SINGLE_RESOURCE = 19, /* Packed arg = ((resId & 0xFF) << 16) | (amount & 0xFFFF) */
    ACTION_GET_SINGLE_RESOURCE = 20  /* Read quantity of documented resource `arg = resId`      */
};

/* nativeSetFreezeMask(int mask) Bitmask Constants */
enum {
    FREEZE_NONE       = 0,
    FREEZE_GOLD       = (1 << 0), /* 0x01: Gold never drops below 500,000                    */
    FREEZE_POPULARITY = (1 << 1), /* 0x02: Popularity locked at 100% (10000)                 */
    FREEZE_FREE_BUILD = (1 << 2), /* 0x04: Free Build kept ON (survives new match reset)     */
    FREEZE_STOCKPILE  = (1 << 3), /* 0x08: Stockpile & food kept filled every 25ms           */
    FREEZE_ARMORY     = (1 << 4), /* 0x10: Armory weapons & armor kept filled every 25ms     */
    FREEZE_ALL        = 0x1F      /* All 5 freezes enabled                                   */
};

/* Safe Gameplay Bounds (prevents signed 32-bit overflow & HUD string clipping) */
#define MAX_SAFE_GOLD           9999999
#define ROYAL_MIN_GOLD          500000
#define POPULARITY_100_PERCENT  10000
#define DEFAULT_RESOURCE_FILL   999
#define MAX_SAFE_RESOURCE       9999
#define GAME_MODE_EXTREME_TRAIL 6U

/* Timing Constants */
#define FREEZE_TICK_NS          25000000L   /* 25 ms background freeze interval     */
#define MAPS_CACHE_TTL_NS       100000000ULL /* 100 ms /proc/self/maps cache window */
#define MAX_RW_REGIONS          512

typedef struct {
    uint32_t free_build;
    uint32_t unlock_missions;
    uint32_t game_mode;
    uint32_t p1_popularity;
    uint32_t p1_gold;
    uint32_t p1_res_base;
    uint32_t p1_res_mode6;
} VariantAddresses;

/* Verified Crusader Classic (libstronghold_classic.so) Addresses */
static const VariantAddresses kClassicAddrs = {
    .free_build      = 0x02125A9CU,
    .unlock_missions = 0x021259F8U,
    .game_mode       = 0x02125A08U,
    .p1_popularity   = 0x0119CC94U,
    .p1_gold         = 0x0119D140U,
    .p1_res_base     = 0x0119D104U,
    .p1_res_mode6    = 0x0119D0A0U
};

/* Verified Crusader Extreme (/libstronghold.so) Addresses */
static const VariantAddresses kExtremeAddrs = {
    .free_build      = 0x02BB8F7CU,
    .unlock_missions = 0x02BB8ED8U,
    .game_mode       = 0x02BB8EE8U,
    .p1_popularity   = 0x0122F8B4U,
    .p1_gold         = 0x0122FD60U,
    .p1_res_base     = 0x0122FD24U,
    .p1_res_mode6    = 0x0122FCC0U
};

/* Verified Stockpile & Granary Resource Indices (base + id * 4) */
static const uint32_t kStockpileFoodIds[] = {
    2U,  /* Wood   (خشب)  */
    3U,  /* Hops   (جنجل) */
    4U,  /* Stone  (حجر)  */
    6U,  /* Iron   (حديد) */
    7U,  /* Pitch  (قار)  */
    9U,  /* Wheat  (قمح)  */
    10U, /* Apples (تفاح) */
    11U, /* Cheese (جبن)  */
    12U, /* Meat   (لحم)  */
    13U, /* Bread  (خبز)  */
    14U, /* Ale    (جعة)  */
    16U  /* Flour  (دقيق) */
};

/* Verified Armory Weapon & Armor Indices (base + id * 4) */
static const uint32_t kArmoryIds[] = {
    17U, /* Bows          (أقواس)       */
    18U, /* Crossbows     (نشاب)        */
    19U, /* Spears        (رماح)        */
    20U, /* Pikes         (حراب)        */
    21U, /* Maces         (صولجانات)    */
    22U, /* Swords        (سيوف)        */
    23U, /* Leather Armor (دروع جلدية)  */
    24U  /* Metal Armor   (دروع حديدية) */
};

#define ARRAY_LEN(arr) (sizeof(arr) / sizeof((arr)[0]))

/* ============================================================================
 * 2. /proc/self/maps Validation, Variant Detection & Safe Memory Access
 * ============================================================================ */

typedef struct {
    uintptr_t start;
    uintptr_t end;
} MemRegion;

static pthread_mutex_t g_maps_mutex    = PTHREAD_MUTEX_INITIALIZER;
static MemRegion       g_rw_regions[MAX_RW_REGIONS];
static size_t          g_rw_count      = 0;
static int             g_cached_variant = VARIANT_NONE;
static uint64_t        g_last_maps_ns  = 0;

static uint64_t monotonic_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

static bool match_so_token(const char *line, const char *needle) {
    size_t nlen = strlen(needle);
    const char *p = line;
    while ((p = strstr(p, needle)) != NULL) {
        char next = p[nlen];
        if (next == '\0' || next == '\n' || next == '\r' || next == ' ' || next == '\t') {
            return true;
        }
        p += nlen;
    }
    return false;
}

/* Caller must hold g_maps_mutex. Scans /proc/self/maps for variant & guest rw- VMAs. */
static void refresh_maps_locked(void) {
    FILE *fp = fopen("/proc/self/maps", "re");
    if (fp == NULL) {
        g_rw_count = 0;
        return;
    }

    size_t count = 0;
    int detected = VARIANT_NONE;
    char *line = NULL;
    size_t cap = 0;

    while (getline(&line, &cap, fp) != -1) {
        /* 1. Detect loaded Stronghold engine library */
        if (detected == VARIANT_NONE) {
            if (match_so_token(line, "libstronghold_classic.so")) {
                detected = VARIANT_CLASSIC;
            } else if (match_so_token(line, "libstronghold_sh.so")) {
                detected = VARIANT_STRONGHOLD_1;
            } else if (match_so_token(line, "/libstronghold.so")) {
                detected = VARIANT_EXTREME;
            }
        }

        /* 2. Record rw- regions overlapping the 32-bit guest window [0x2000000000, 0x2100000000) */
        char *endptr = NULL;
        unsigned long long start = strtoull(line, &endptr, 16);
        if (endptr == line || *endptr != '-') {
            continue;
        }
        char *dash = endptr + 1;
        unsigned long long end = strtoull(dash, &endptr, 16);
        if (endptr == dash || *endptr != ' ') {
            continue;
        }

        const char *perms = endptr + 1;
        if (perms[0] == 'r' && perms[1] == 'w' && perms[2] == '-') {
            if (end > start && end > VOID_GUEST_BASE && start < VOID_GUEST_LIMIT) {
                uintptr_t c_start = (uintptr_t)(start < VOID_GUEST_BASE ? VOID_GUEST_BASE : start);
                uintptr_t c_end   = (uintptr_t)(end > VOID_GUEST_LIMIT ? VOID_GUEST_LIMIT : end);

                /* Coalesce contiguous rw- pages into single intervals */
                if (count > 0 && g_rw_regions[count - 1].end == c_start) {
                    g_rw_regions[count - 1].end = c_end;
                } else if (count < MAX_RW_REGIONS) {
                    g_rw_regions[count].start = c_start;
                    g_rw_regions[count].end   = c_end;
                    count++;
                }
            }
        }
    }

    free(line);
    fclose(fp);

    if (detected != g_cached_variant && detected != VARIANT_NONE) {
        LOGI("Detected Stronghold variant: %d (rw_segments=%zu)", detected, count);
    }

    g_rw_count       = count;
    g_cached_variant = detected;
    g_last_maps_ns   = monotonic_now_ns();
}

static void ensure_maps_fresh_locked(bool force_refresh) {
    if (force_refresh || g_last_maps_ns == 0 || g_cached_variant == VARIANT_NONE) {
        refresh_maps_locked();
        return;
    }
    uint64_t now = monotonic_now_ns();
    if (now == 0 || (now - g_last_maps_ns) >= MAPS_CACHE_TTL_NS) {
        refresh_maps_locked();
    }
}

/* Binary search over sorted, coalesced rw- intervals. Caller holds g_maps_mutex. */
static bool is_range_rw_locked(uintptr_t addr, size_t size) {
    if (size == 0 || UINTPTR_MAX - addr < size) {
        return false;
    }
    uintptr_t end = addr + size;
    size_t lo = 0;
    size_t hi = g_rw_count;

    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (g_rw_regions[mid].end <= addr) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo < g_rw_count) {
        return (addr >= g_rw_regions[lo].start && end <= g_rw_regions[lo].end);
    }
    return false;
}

static const VariantAddresses *get_addrs_for_variant(int variant) {
    if (variant == VARIANT_CLASSIC) {
        return &kClassicAddrs;
    }
    if (variant == VARIANT_EXTREME) {
        return &kExtremeAddrs;
    }
    return NULL;
}

static inline uintptr_t guest_to_host(uint32_t guest_va) {
    return (uintptr_t)(VOID_GUEST_BASE + (uintptr_t)guest_va);
}

/* Safe 32-bit atomic guest read. Caller must hold g_maps_mutex. */
static bool guest_read_u32_locked(uint32_t guest_va, uint32_t *out_val, bool retry_refresh) {
    uintptr_t host_addr = guest_to_host(guest_va);
    if ((host_addr & 0x3ULL) != 0ULL) {
        return false;
    }
    if (!is_range_rw_locked(host_addr, sizeof(uint32_t))) {
        if (!retry_refresh) {
            return false;
        }
        refresh_maps_locked();
        if (!is_range_rw_locked(host_addr, sizeof(uint32_t))) {
            return false;
        }
    }
    *out_val = __atomic_load_n((const uint32_t *)host_addr, __ATOMIC_RELAXED);
    return true;
}

/* Safe 32-bit atomic guest write. Caller must hold g_maps_mutex. */
static bool guest_write_u32_locked(uint32_t guest_va, uint32_t val, bool retry_refresh) {
    uintptr_t host_addr = guest_to_host(guest_va);
    if ((host_addr & 0x3ULL) != 0ULL) {
        return false;
    }
    if (!is_range_rw_locked(host_addr, sizeof(uint32_t))) {
        if (!retry_refresh) {
            return false;
        }
        refresh_maps_locked();
        if (!is_range_rw_locked(host_addr, sizeof(uint32_t))) {
            return false;
        }
    }
    __atomic_store_n((uint32_t *)host_addr, val, __ATOMIC_RELAXED);
    return true;
}

static bool is_valid_documented_resource_id(int id) {
    for (size_t i = 0; i < ARRAY_LEN(kStockpileFoodIds); ++i) {
        if ((int)kStockpileFoodIds[i] == id) {
            return true;
        }
    }
    for (size_t i = 0; i < ARRAY_LEN(kArmoryIds); ++i) {
        if ((int)kArmoryIds[i] == id) {
            return true;
        }
    }
    return false;
}

static int clamp_int(int val, int min_val, int max_val) {
    if (val < min_val) {
        return min_val;
    }
    if (val > max_val) {
        return max_val;
    }
    return val;
}

/* Resolves active resource array base (RES_MODE6 when GAME_MODE == 6, else RES_BASE). */
static bool resolve_resource_base_locked(const VariantAddresses *addrs,
                                         uint32_t *out_base,
                                         bool retry_refresh) {
    uint32_t mode = 0;
    if (!guest_read_u32_locked(addrs->game_mode, &mode, retry_refresh)) {
        return false;
    }
    *out_base = (mode == GAME_MODE_EXTREME_TRAIL) ? addrs->p1_res_mode6 : addrs->p1_res_base;
    return true;
}

/* Fills an array of documented resource indices. If only_raise is true, never lowers > target. */
static int fill_resource_group_locked(const VariantAddresses *addrs,
                                      const uint32_t *ids,
                                      size_t id_count,
                                      uint32_t target_amount,
                                      bool only_raise,
                                      bool retry_refresh) {
    uint32_t res_base = 0;
    if (!resolve_resource_base_locked(addrs, &res_base, retry_refresh)) {
        return ERR_MEM_UNMAPPED;
    }

    int updated = 0;
    for (size_t i = 0; i < id_count; ++i) {
        uint32_t slot_va = res_base + (ids[i] * 4U);
        uint32_t cur = 0;
        if (!guest_read_u32_locked(slot_va, &cur, false)) {
            return ERR_MEM_UNMAPPED;
        }
        if (!only_raise || (int32_t)cur < (int32_t)target_amount) {
            if (cur != target_amount) {
                if (!guest_write_u32_locked(slot_va, target_amount, false)) {
                    return ERR_MEM_UNMAPPED;
                }
            }
        }
        updated++;
    }
    return updated;
}

/* ============================================================================
 * 3. Background Freeze Engine (~25ms Monotonic Thread + Atomic Flags)
 * ============================================================================
 * Lock ordering (deadlock-free):
 *   g_lifecycle_mutex (API callers only) -> g_sleep_mutex (condvar)
 *   Worker thread uses ONLY g_maps_mutex (during tick) and g_sleep_mutex (during wait).
 */

static pthread_once_t  g_sync_once       = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_lifecycle_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sleep_mutex     = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_sleep_cond;

static pthread_t       g_freeze_thread;
static bool            g_thread_joined_state = false;
static atomic_int      g_freeze_mask         = 0;
static atomic_bool     g_thread_should_run   = false;

static void init_sync_primitives(void) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(&g_sleep_cond, &attr);
    pthread_condattr_destroy(&attr);
}

static void apply_freeze_tick(int mask) {
    if (mask == 0) {
        return;
    }

    pthread_mutex_lock(&g_maps_mutex);
    ensure_maps_fresh_locked(false);

    const VariantAddresses *addrs = get_addrs_for_variant(g_cached_variant);
    if (addrs == NULL) {
        pthread_mutex_unlock(&g_maps_mutex);
        return;
    }

    /* Bit 0: Freeze Gold (never drops below 500,000; clamp runaway overflow) */
    if ((mask & FREEZE_GOLD) != 0) {
        uint32_t raw_gold = 0;
        if (guest_read_u32_locked(addrs->p1_gold, &raw_gold, false)) {
            int32_t signed_gold = (int32_t)raw_gold;
            if (signed_gold < ROYAL_MIN_GOLD) {
                (void)guest_write_u32_locked(addrs->p1_gold, (uint32_t)ROYAL_MIN_GOLD, false);
            } else if (signed_gold > MAX_SAFE_GOLD) {
                (void)guest_write_u32_locked(addrs->p1_gold, (uint32_t)MAX_SAFE_GOLD, false);
            }
        }
    }

    /* Bit 1: Freeze Popularity at 100% (10000) */
    if ((mask & FREEZE_POPULARITY) != 0) {
        uint32_t raw_pop = 0;
        if (guest_read_u32_locked(addrs->p1_popularity, &raw_pop, false)) {
            if (raw_pop != (uint32_t)POPULARITY_100_PERCENT) {
                (void)guest_write_u32_locked(
                    addrs->p1_popularity, (uint32_t)POPULARITY_100_PERCENT, false);
            }
        }
    }

    /* Bit 2: Freeze Free Build ON (prevents match-init reset of FREE_BUILD) */
    if ((mask & FREEZE_FREE_BUILD) != 0) {
        uint32_t raw_fb = 0;
        if (guest_read_u32_locked(addrs->free_build, &raw_fb, false)) {
            if (raw_fb != 1U) {
                (void)guest_write_u32_locked(addrs->free_build, 1U, false);
            }
        }
    }

    /* Bit 3: Freeze / continuously refill Stockpile & Granary/Food every 25ms */
    if ((mask & FREEZE_STOCKPILE) != 0) {
        (void)fill_resource_group_locked(addrs,
                                         kStockpileFoodIds,
                                         ARRAY_LEN(kStockpileFoodIds),
                                         (uint32_t)DEFAULT_RESOURCE_FILL,
                                         true,
                                         false);
    }

    /* Bit 4: Freeze / continuously refill Armory weapons & armor every 25ms */
    if ((mask & FREEZE_ARMORY) != 0) {
        (void)fill_resource_group_locked(addrs,
                                         kArmoryIds,
                                         ARRAY_LEN(kArmoryIds),
                                         (uint32_t)DEFAULT_RESOURCE_FILL,
                                         true,
                                         false);
    }

    pthread_mutex_unlock(&g_maps_mutex);
}

static void *freeze_worker_main(void *unused) {
    (void)unused;
    (void)pthread_setname_np(pthread_self(), "albakry_cheat");

    for (;;) {
        bool should_run = atomic_load_explicit(&g_thread_should_run, memory_order_acquire);
        int mask        = atomic_load_explicit(&g_freeze_mask, memory_order_acquire);
        if (!should_run || mask == 0) {
            break;
        }

        apply_freeze_tick(mask);

        pthread_mutex_lock(&g_sleep_mutex);
        if (atomic_load_explicit(&g_thread_should_run, memory_order_acquire) &&
            atomic_load_explicit(&g_freeze_mask, memory_order_acquire) != 0) {
            struct timespec wake_ts;
            if (clock_gettime(CLOCK_MONOTONIC, &wake_ts) == 0) {
                wake_ts.tv_nsec += FREEZE_TICK_NS;
                if (wake_ts.tv_nsec >= 1000000000L) {
                    wake_ts.tv_sec += 1;
                    wake_ts.tv_nsec -= 1000000000L;
                }
                (void)pthread_cond_timedwait(&g_sleep_cond, &g_sleep_mutex, &wake_ts);
            }
        }
        pthread_mutex_unlock(&g_sleep_mutex);
    }

    return NULL;
}

static int set_freeze_mask_internal(int raw_mask) {
    pthread_once(&g_sync_once, init_sync_primitives);
    int clean_mask = raw_mask & FREEZE_ALL;

    if (clean_mask != 0) {
        pthread_mutex_lock(&g_maps_mutex);
        refresh_maps_locked();
        int variant = g_cached_variant;
        pthread_mutex_unlock(&g_maps_mutex);

        if (variant == VARIANT_NONE) {
            return ERR_NO_GAME;
        }
        if (variant == VARIANT_STRONGHOLD_1) {
            return ERR_UNSUPPORTED_VARIANT;
        }
    }

    pthread_mutex_lock(&g_lifecycle_mutex);

    if (clean_mask == 0) {
        pthread_mutex_lock(&g_sleep_mutex);
        atomic_store_explicit(&g_freeze_mask, 0, memory_order_release);
        atomic_store_explicit(&g_thread_should_run, false, memory_order_release);
        pthread_cond_broadcast(&g_sleep_cond);
        pthread_mutex_unlock(&g_sleep_mutex);

        if (g_thread_joined_state) {
            (void)pthread_join(g_freeze_thread, NULL);
            g_thread_joined_state = false;
        }
        pthread_mutex_unlock(&g_lifecycle_mutex);
        return 0;
    }

    /* Non-zero freeze mask: update mask and either wake existing worker or spawn one */
    pthread_mutex_lock(&g_sleep_mutex);
    atomic_store_explicit(&g_freeze_mask, clean_mask, memory_order_release);
    atomic_store_explicit(&g_thread_should_run, true, memory_order_release);
    pthread_cond_broadcast(&g_sleep_cond);
    pthread_mutex_unlock(&g_sleep_mutex);

    if (!g_thread_joined_state) {
        int rc = pthread_create(&g_freeze_thread, NULL, freeze_worker_main, NULL);
        if (rc != 0) {
            atomic_store_explicit(&g_freeze_mask, 0, memory_order_release);
            atomic_store_explicit(&g_thread_should_run, false, memory_order_release);
            pthread_mutex_unlock(&g_lifecycle_mutex);
            LOGW("Failed to create freeze worker thread (rc=%d)", rc);
            return ERR_THREAD_FAIL;
        }
        g_thread_joined_state = true;
    }

    pthread_mutex_unlock(&g_lifecycle_mutex);
    return clean_mask;
}

static void stop_all_internal(void) {
    (void)set_freeze_mask_internal(0);
}

__attribute__((destructor))
static void albakry_cheat_library_dtor(void) {
    stop_all_internal();
}

/* ============================================================================
 * 4. Action Dispatcher Helper Functions
 * ============================================================================ */

static int add_gold_locked(const VariantAddresses *addrs, int delta) {
    uint32_t raw_cur = 0;
    if (!guest_read_u32_locked(addrs->p1_gold, &raw_cur, true)) {
        return ERR_MEM_UNMAPPED;
    }
    int64_t cur = (int32_t)raw_cur;
    if (cur < 0) {
        cur = 0;
    }
    int64_t next = cur + (int64_t)delta;
    if (next < 0) {
        next = 0;
    }
    if (next > MAX_SAFE_GOLD) {
        next = MAX_SAFE_GOLD;
    }
    if (!guest_write_u32_locked(addrs->p1_gold, (uint32_t)next, false)) {
        return ERR_MEM_UNMAPPED;
    }
    return (int)next;
}

/* ============================================================================
 * 5. JNI Lifecycle & Exported API (org.stronghold.port.AlbakryCheat)
 * ============================================================================ */

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    pthread_once(&g_sync_once, init_sync_primitives);
    LOGI("libalbakry_cheat.so loaded (16KB page-aligned arm64-v8a sandbox engine)");
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    stop_all_internal();
    LOGI("libalbakry_cheat.so unloaded; background freeze engine stopped");
}

JNIEXPORT jint JNICALL
Java_org_stronghold_port_AlbakryCheat_nativeDetectVariant(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;

    pthread_mutex_lock(&g_maps_mutex);
    refresh_maps_locked();
    int variant = g_cached_variant;
    pthread_mutex_unlock(&g_maps_mutex);

    return (jint)variant;
}

JNIEXPORT jint JNICALL
Java_org_stronghold_port_AlbakryCheat_nativeCheatAction(JNIEnv *env,
                                                        jclass clazz,
                                                        jint action,
                                                        jint arg) {
    (void)env;
    (void)clazz;

    /* Actions that do not require an active RW guest memory mapping */
    if (action == ACTION_GET_FREEZE_MASK) {
        return (jint)atomic_load_explicit(&g_freeze_mask, memory_order_acquire);
    }

    pthread_mutex_lock(&g_maps_mutex);
    /* Force fresh maps check for state-readiness queries or if variant is unknown */
    ensure_maps_fresh_locked(action == ACTION_IS_READY);

    int variant = g_cached_variant;
    if (action == ACTION_IS_READY) {
        const VariantAddresses *addrs = get_addrs_for_variant(variant);
        bool ready = false;
        if (addrs != NULL) {
            uint32_t dummy = 0;
            ready = guest_read_u32_locked(addrs->p1_gold, &dummy, false) &&
                    guest_read_u32_locked(addrs->free_build, &dummy, false) &&
                    guest_read_u32_locked(addrs->game_mode, &dummy, false);
        }
        pthread_mutex_unlock(&g_maps_mutex);
        return ready ? 1 : 0;
    }

    if (variant == VARIANT_NONE) {
        refresh_maps_locked();
        variant = g_cached_variant;
        if (variant == VARIANT_NONE) {
            pthread_mutex_unlock(&g_maps_mutex);
            return ERR_NO_GAME;
        }
    }

    const VariantAddresses *addrs = get_addrs_for_variant(variant);
    if (addrs == NULL) {
        pthread_mutex_unlock(&g_maps_mutex);
        return ERR_UNSUPPORTED_VARIANT;
    }

    int result = ERR_INVALID_ACTION;
    bool activate_full_freeze_after = false;

    switch (action) {
        case ACTION_ADD_GOLD_10K:
            result = add_gold_locked(addrs, 10000);
            break;

        case ACTION_ADD_GOLD_50K:
            result = add_gold_locked(addrs, 50000);
            break;

        case ACTION_ADD_GOLD_100K:
            result = add_gold_locked(addrs, 100000);
            break;

        case ACTION_ADD_GOLD:
            result = add_gold_locked(addrs, (int)arg);
            break;

        case ACTION_SET_GOLD: {
            int target = clamp_int((int)arg, 0, MAX_SAFE_GOLD);
            if (!guest_write_u32_locked(addrs->p1_gold, (uint32_t)target, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = target;
            }
            break;
        }

        case ACTION_MAX_POPULARITY: {
            int target = (arg > 0) ? clamp_int((int)arg, 0, POPULARITY_100_PERCENT)
                                   : POPULARITY_100_PERCENT;
            if (!guest_write_u32_locked(addrs->p1_popularity, (uint32_t)target, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = target;
            }
            break;
        }

        case ACTION_SET_FREE_BUILD: {
            uint32_t flag = (arg != 0) ? 1U : 0U;
            if (!guest_write_u32_locked(addrs->free_build, flag, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = (int)flag;
            }
            break;
        }

        case ACTION_TOGGLE_FREE_BUILD: {
            uint32_t cur = 0;
            if (!guest_read_u32_locked(addrs->free_build, &cur, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                uint32_t next = (cur == 0U) ? 1U : 0U;
                if (!guest_write_u32_locked(addrs->free_build, next, false)) {
                    result = ERR_MEM_UNMAPPED;
                } else {
                    result = (int)next;
                }
            }
            break;
        }

        case ACTION_UNLOCK_MISSIONS: {
            uint32_t flag = (arg == -1) ? 0U : 1U;
            if (!guest_write_u32_locked(addrs->unlock_missions, flag, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = (int)flag;
            }
            break;
        }

        case ACTION_FILL_STOCKPILE: {
            int target = (arg > 0) ? clamp_int((int)arg, 1, MAX_SAFE_RESOURCE)
                                   : DEFAULT_RESOURCE_FILL;
            result = fill_resource_group_locked(addrs,
                                                kStockpileFoodIds,
                                                ARRAY_LEN(kStockpileFoodIds),
                                                (uint32_t)target,
                                                arg <= 0,
                                                true);
            break;
        }

        case ACTION_FILL_ARMORY: {
            int target = (arg > 0) ? clamp_int((int)arg, 1, MAX_SAFE_RESOURCE)
                                   : DEFAULT_RESOURCE_FILL;
            result = fill_resource_group_locked(addrs,
                                                kArmoryIds,
                                                ARRAY_LEN(kArmoryIds),
                                                (uint32_t)target,
                                                arg <= 0,
                                                true);
            break;
        }

        case ACTION_ROYAL_SANDBOX: {
            uint32_t raw_gold = 0;
            if (!guest_read_u32_locked(addrs->p1_gold, &raw_gold, true)) {
                result = ERR_MEM_UNMAPPED;
                break;
            }
            int32_t cur_gold = (int32_t)raw_gold;
            uint32_t next_gold = (cur_gold < ROYAL_MIN_GOLD) ? (uint32_t)ROYAL_MIN_GOLD
                                 : (cur_gold > MAX_SAFE_GOLD) ? (uint32_t)MAX_SAFE_GOLD
                                                              : (uint32_t)cur_gold;

            if (!guest_write_u32_locked(addrs->p1_gold, next_gold, false) ||
                !guest_write_u32_locked(
                    addrs->p1_popularity, (uint32_t)POPULARITY_100_PERCENT, false) ||
                !guest_write_u32_locked(addrs->free_build, 1U, false) ||
                !guest_write_u32_locked(addrs->unlock_missions, 1U, false)) {
                result = ERR_MEM_UNMAPPED;
                break;
            }

            if (fill_resource_group_locked(addrs,
                                           kStockpileFoodIds,
                                           ARRAY_LEN(kStockpileFoodIds),
                                           (uint32_t)DEFAULT_RESOURCE_FILL,
                                           true,
                                           false) < 0 ||
                fill_resource_group_locked(addrs,
                                           kArmoryIds,
                                           ARRAY_LEN(kArmoryIds),
                                           (uint32_t)DEFAULT_RESOURCE_FILL,
                                           true,
                                           false) < 0) {
                result = ERR_MEM_UNMAPPED;
                break;
            }

            result = 1;
            if (arg == 1) {
                activate_full_freeze_after = true;
            }
            break;
        }

        case ACTION_GET_GOLD: {
            uint32_t raw_gold = 0;
            if (!guest_read_u32_locked(addrs->p1_gold, &raw_gold, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = clamp_int((int32_t)raw_gold, 0, MAX_SAFE_GOLD);
            }
            break;
        }

        case ACTION_GET_POPULARITY: {
            uint32_t raw_pop = 0;
            if (!guest_read_u32_locked(addrs->p1_popularity, &raw_pop, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = clamp_int((int32_t)raw_pop, 0, POPULARITY_100_PERCENT);
            }
            break;
        }

        case ACTION_GET_FREE_BUILD: {
            uint32_t raw_fb = 0;
            if (!guest_read_u32_locked(addrs->free_build, &raw_fb, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = (raw_fb != 0U) ? 1 : 0;
            }
            break;
        }

        case ACTION_GET_GAME_MODE: {
            uint32_t raw_mode = 0;
            if (!guest_read_u32_locked(addrs->game_mode, &raw_mode, true)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = (raw_mode > 0x7FFFFFFFU) ? 0 : (int)raw_mode;
            }
            break;
        }

        case ACTION_SET_SINGLE_RESOURCE: {
            int res_id = ((int)((uint32_t)arg >> 16)) & 0xFF;
            int amount = clamp_int((int)((uint32_t)arg & 0xFFFFU), 0, MAX_SAFE_RESOURCE);
            if (!is_valid_documented_resource_id(res_id)) {
                result = ERR_INVALID_ACTION;
                break;
            }
            uint32_t res_base = 0;
            if (!resolve_resource_base_locked(addrs, &res_base, true)) {
                result = ERR_MEM_UNMAPPED;
                break;
            }
            if (!guest_write_u32_locked(
                    res_base + ((uint32_t)res_id * 4U), (uint32_t)amount, false)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = amount;
            }
            break;
        }

        case ACTION_GET_SINGLE_RESOURCE: {
            int res_id = (int)arg;
            if (!is_valid_documented_resource_id(res_id)) {
                result = ERR_INVALID_ACTION;
                break;
            }
            uint32_t res_base = 0;
            if (!resolve_resource_base_locked(addrs, &res_base, true)) {
                result = ERR_MEM_UNMAPPED;
                break;
            }
            uint32_t val = 0;
            if (!guest_read_u32_locked(res_base + ((uint32_t)res_id * 4U), &val, false)) {
                result = ERR_MEM_UNMAPPED;
            } else {
                result = clamp_int((int32_t)val, 0, MAX_SAFE_RESOURCE);
            }
            break;
        }

        default:
            result = ERR_INVALID_ACTION;
            break;
    }

    pthread_mutex_unlock(&g_maps_mutex);

    if (activate_full_freeze_after && result > 0) {
        int f_rc = set_freeze_mask_internal(FREEZE_ALL);
        if (f_rc < 0) {
            return (jint)f_rc;
        }
    }

    return (jint)result;
}

JNIEXPORT jint JNICALL
Java_org_stronghold_port_AlbakryCheat_nativeSetFreezeMask(JNIEnv *env,
                                                          jclass clazz,
                                                          jint mask) {
    (void)env;
    (void)clazz;
    return (jint)set_freeze_mask_internal((int)mask);
}

JNIEXPORT jint JNICALL
Java_org_stronghold_port_AlbakryCheat_nativeGetFreezeMask(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jint)atomic_load_explicit(&g_freeze_mask, memory_order_acquire);
}

JNIEXPORT void JNICALL
Java_org_stronghold_port_AlbakryCheat_nativeStopAll(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    stop_all_internal();
}
