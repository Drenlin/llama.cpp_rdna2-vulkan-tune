#include "llama-moe-cache.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#    include <immintrin.h>
#    include <intrin.h>
#    define LLAMA_MOE_EVICT_CAN_AVX2  1
#    define LLAMA_MOE_EVICT_AVX2_ATTR __declspec(noinline)
#elif defined(__x86_64__) || defined(__i386__)
#    include <immintrin.h>
#    define LLAMA_MOE_EVICT_CAN_AVX2  1
#    define LLAMA_MOE_EVICT_AVX2_ATTR __attribute__((target("avx2,fma"), noinline))
#else
#    define LLAMA_MOE_EVICT_CAN_AVX2 0
#endif

namespace {

static bool moe_cache_cpu_has_avx2() {
#if LLAMA_MOE_EVICT_CAN_AVX2
#    if defined(_MSC_VER)
    int info[4] = { 0, 0, 0, 0 };
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    const bool fma     = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#    else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#    endif
#else
    return false;
#endif
}

// SPEC-10 Stage B: context-aware per-layer EMA(h_L) future-reuse predictor (MQEW v2, lin_i8)
struct moe_cache_evict {
    struct mqew_header {
        char     magic[4];
        uint32_t version;
        uint32_t arch_code;
        uint32_t n_layers;
        uint32_t n_embd;
        uint32_t d_hid;
        uint32_t n_experts;
        uint32_t scan_w;
        uint32_t stride_r;
        float    beta;
        float    alpha;
    };
    static_assert(sizeof(mqew_header) == 44, "MQEW v2 header must be 44 bytes");

    bool    enabled             = false;
    bool    use_avx2            = false;
    bool    profile             = false;
    bool    ema_any_active      = false;
    bool    warned_no_h_in      = false;
    int32_t n_layers            = 0;
    int32_t n_embd              = 0;
    int32_t n_experts           = 0;
    int32_t scan_w              = 0;
    int32_t refresh_every       = 4;
    int32_t first_tracked_layer = -1;
    float   beta                = 0.90f;
    float   alpha               = 64.0f;

    // 32-byte aligned weight_i8[n_layers * n_experts * n_embd]
    std::vector<uint8_t> weight_storage;
    int8_t *             weight_i8 = nullptr;
    std::vector<float>   scale_f32; // [n_layers * n_experts]
    std::vector<float>   bias_f32;  // [n_layers * n_experts]

    // per-layer EMA state
    std::vector<float>    ema_h;           // [n_layers * n_embd]
    std::vector<uint8_t>  ema_initialized; // [n_layers]
    std::vector<int64_t>  ema_last_clock;  // [n_layers]
    std::vector<uint64_t> layer_step;      // [n_layers]

    // precomputed 1 / (1 + alpha * p_ctx) for all model layers (layers >= n_layers stay 1.0f)
    std::vector<float> inv_p_ctx; // [model_n_layers * n_experts]

    // scratch buffers for last-token readback and quantized input
    std::vector<float>   h_last_f32; // [n_embd]
    std::vector<uint8_t> x_i16_storage;
    int16_t *            x_i16 = nullptr; // 32-byte aligned [n_embd]

    // counters and optional high-resolution wall timers
    uint64_t n_matvec     = 0;
    uint64_t n_victim     = 0;
    uint64_t n_decode_tok = 0;
    uint64_t n_ema_resets = 0;
    uint64_t matvec_ns    = 0;
    uint64_t victim_ns    = 0;

    static void * align32(uint8_t * p) {
        const uintptr_t addr = (uintptr_t) p;
        return (void *) ((addr + 31u) & ~(uintptr_t) 31u);
    }

    bool load(const char * path, int32_t model_n_layers, int32_t model_n_embd, int32_t model_n_experts) {
        enabled = false;
        if (path == nullptr || *path == '\0') {
            return false;
        }
        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_EVICT_WEIGHTS failed to open '%s', falling back to stock ClassLRU\n",
                           path);
            return false;
        }
        mqew_header hdr = {};
        if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
            LLAMA_LOG_WARN("llama_moe_cache: MQEW header read failed for '%s', falling back to stock ClassLRU\n", path);
            fclose(f);
            return false;
        }
        if (std::memcmp(hdr.magic, "MQEW", 4) != 0 || hdr.version != 2 || hdr.arch_code != 1) {
            LLAMA_LOG_WARN("llama_moe_cache: unsupported MQEW file '%s' (version=%u arch=%u), falling back to stock ClassLRU\n",
                           path, hdr.version, hdr.arch_code);
            fclose(f);
            return false;
        }
        if (hdr.n_layers == 0 || (int32_t) hdr.n_layers > model_n_layers ||
            (int32_t) hdr.n_embd != model_n_embd || (int32_t) hdr.n_experts != model_n_experts) {
            LLAMA_LOG_WARN("llama_moe_cache: MQEW shape mismatch for '%s' (got L=%u D=%u E=%u, model L=%d D=%d E=%d), falling back to stock ClassLRU\n",
                           path, hdr.n_layers, hdr.n_embd, hdr.n_experts, model_n_layers, model_n_embd, model_n_experts);
            fclose(f);
            return false;
        }

        const size_t   w_layer_bytes = (size_t) hdr.n_experts * (size_t) hdr.n_embd;
        const size_t   sb_bytes      = (size_t) hdr.n_experts * sizeof(uint16_t);
        const uint64_t expected_size = (uint64_t) sizeof(mqew_header) +
                                       (uint64_t) hdr.n_layers * ((uint64_t) w_layer_bytes + 2ull * (uint64_t) sb_bytes);
#ifdef _WIN32
        _fseeki64(f, 0, SEEK_END);
        const int64_t actual_size = _ftelli64(f);
        _fseeki64(f, (int64_t) sizeof(mqew_header), SEEK_SET);
#else
        fseeko(f, 0, SEEK_END);
        const int64_t actual_size = (int64_t) ftello(f);
        fseeko(f, (off_t) sizeof(mqew_header), SEEK_SET);
#endif
        if (actual_size < 0 || (uint64_t) actual_size != expected_size) {
            LLAMA_LOG_WARN("llama_moe_cache: MQEW size mismatch for '%s' (got %lld B, expected %llu B), falling back to stock ClassLRU\n",
                           path, (long long) actual_size, (unsigned long long) expected_size);
            fclose(f);
            return false;
        }

        n_layers      = (int32_t) hdr.n_layers;
        n_embd        = (int32_t) hdr.n_embd;
        n_experts     = (int32_t) hdr.n_experts;
        scan_w        = (int32_t) hdr.scan_w;
        refresh_every = std::clamp((int32_t) hdr.stride_r, 1, 32);
        beta          = std::clamp(hdr.beta, 0.0f, 0.9999f);
        alpha         = std::max(0.0f, hdr.alpha);

        if (const char * env = std::getenv("LLAMA_MOE_CACHE_EVICT_ALPHA"); env != nullptr && *env != '\0') {
            alpha = std::max(0.0f, std::strtof(env, nullptr));
        }
        if (const char * env = std::getenv("LLAMA_MOE_CACHE_EVICT_SCAN"); env != nullptr && *env != '\0') {
            scan_w = std::max(0, std::atoi(env));
        }
        if (const char * env = std::getenv("LLAMA_MOE_CACHE_EVICT_REFRESH"); env != nullptr && *env != '\0') {
            refresh_every = std::clamp(std::atoi(env), 1, 32);
        }
        if (const char * env = std::getenv("LLAMA_MOE_CACHE_EVICT_PROFILE"); env != nullptr && *env != '\0') {
            profile = std::atoi(env) != 0;
        }

        const size_t total_w = (size_t) n_layers * w_layer_bytes;
        weight_storage.resize(total_w + 32);
        weight_i8 = (int8_t *) align32(weight_storage.data());
        scale_f32.resize((size_t) n_layers * (size_t) n_experts);
        bias_f32.resize((size_t) n_layers * (size_t) n_experts);

        std::vector<uint16_t> tmp_f16((size_t) n_experts);
        const auto * f16_traits = ggml_get_type_traits(GGML_TYPE_F16);
        for (int32_t il = 0; il < n_layers; ++il) {
            int8_t * dst_w = weight_i8 + (size_t) il * w_layer_bytes;
            float *  dst_s = scale_f32.data() + (size_t) il * (size_t) n_experts;
            float *  dst_b = bias_f32.data() + (size_t) il * (size_t) n_experts;
            if (fread(dst_w, 1, w_layer_bytes, f) != w_layer_bytes ||
                fread(tmp_f16.data(), sizeof(uint16_t), (size_t) n_experts, f) != (size_t) n_experts) {
                LLAMA_LOG_WARN("llama_moe_cache: MQEW payload read failed at layer %d, falling back to stock ClassLRU\n", il);
                fclose(f);
                weight_storage.clear();
                weight_i8 = nullptr;
                return false;
            }
            f16_traits->to_float(tmp_f16.data(), dst_s, n_experts);
            if (fread(tmp_f16.data(), sizeof(uint16_t), (size_t) n_experts, f) != (size_t) n_experts) {
                LLAMA_LOG_WARN("llama_moe_cache: MQEW bias read failed at layer %d, falling back to stock ClassLRU\n", il);
                fclose(f);
                weight_storage.clear();
                weight_i8 = nullptr;
                return false;
            }
            f16_traits->to_float(tmp_f16.data(), dst_b, n_experts);
        }
        fclose(f);

        ema_h.assign((size_t) n_layers * (size_t) n_embd, 0.0f);
        ema_initialized.assign((size_t) n_layers, 0);
        ema_last_clock.assign((size_t) n_layers, 0);
        layer_step.assign((size_t) n_layers, 0);
        inv_p_ctx.assign((size_t) model_n_layers * (size_t) n_experts, 1.0f);
        h_last_f32.assign((size_t) n_embd, 0.0f);
        x_i16_storage.resize((size_t) n_embd * sizeof(int16_t) + 32);
        x_i16 = (int16_t *) align32(x_i16_storage.data());

        use_avx2 = moe_cache_cpu_has_avx2() && (n_embd % 32 == 0) && (n_experts % 4 == 0);
        enabled  = true;

        LLAMA_LOG_INFO("llama_moe_cache: loaded SPEC-10 MQEW v2 (lin_i8) from %s (%.2f MiB, L=%d, D=%d, E=%d, beta=%.2f, alpha=%.1f, W=%d, R=%d, avx2=%d, profile=%d)\n",
                       path, actual_size / 1024.0 / 1024.0, n_layers, n_embd, n_experts, beta, alpha, scan_w,
                       refresh_every, use_avx2 ? 1 : 0, profile ? 1 : 0);
        return true;
    }

    bool should_refresh(int32_t il) const {
        if (!enabled || il < 0 || il >= n_layers) {
            return false;
        }
        return ema_initialized[il] == 0 || ((layer_step[il] + (uint64_t) il) % (uint64_t) refresh_every == 0);
    }

    void reset_ema() {
        if (!enabled || !ema_any_active) {
            return;
        }
        std::fill(ema_initialized.begin(), ema_initialized.end(), 0);
        std::fill(ema_last_clock.begin(), ema_last_clock.end(), 0);
        std::fill(inv_p_ctx.begin(), inv_p_ctx.end(), 1.0f);
        ema_any_active = false;
        n_ema_resets++;
    }

#if LLAMA_MOE_EVICT_CAN_AVX2
    static LLAMA_MOE_EVICT_AVX2_ATTR float ema_update_and_amax_avx2(float * ema, const float * h_last, int32_t n_embd,
                                                                    bool init, float beta_eff) {
        const __m256 v_sign = _mm256_set1_ps(-0.0f);
        __m256       v_amax = _mm256_setzero_ps();
        if (init) {
            for (int32_t d = 0; d < n_embd; d += 8) {
                const __m256 vh = _mm256_loadu_ps(h_last + d);
                _mm256_storeu_ps(ema + d, vh);
                v_amax = _mm256_max_ps(v_amax, _mm256_andnot_ps(v_sign, vh));
            }
        } else {
            const __m256 v_beta = _mm256_set1_ps(beta_eff);
            const __m256 v_om_b = _mm256_set1_ps(1.0f - beta_eff);
            for (int32_t d = 0; d < n_embd; d += 8) {
                const __m256 ve  = _mm256_loadu_ps(ema + d);
                const __m256 vh  = _mm256_loadu_ps(h_last + d);
                const __m256 res = _mm256_fmadd_ps(v_beta, ve, _mm256_mul_ps(v_om_b, vh));
                _mm256_storeu_ps(ema + d, res);
                v_amax = _mm256_max_ps(v_amax, _mm256_andnot_ps(v_sign, res));
            }
        }
        const __m128 hi = _mm256_extractf128_ps(v_amax, 1);
        const __m128 lo = _mm256_castps256_ps128(v_amax);
        __m128       m  = _mm_max_ps(lo, hi);
        m               = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m               = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        return _mm_cvtss_f32(m);
    }

    static LLAMA_MOE_EVICT_AVX2_ATTR void quantize_x_i16_avx2(const float * ema, int16_t * dst, int32_t n_embd,
                                                              float inv_scale) {
        const __m256  v_inv = _mm256_set1_ps(inv_scale);
        const __m256i v_min = _mm256_set1_epi16(-127);
        const __m256i v_max = _mm256_set1_epi16(127);
        for (int32_t d = 0; d < n_embd; d += 16) {
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ema + d), v_inv));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ema + d + 8), v_inv));
            __m256i       p  = _mm256_packs_epi32(q0, q1);
            p                = _mm256_permute4x64_epi64(p, 0xD8);
            p                = _mm256_max_epi16(v_min, _mm256_min_epi16(v_max, p));
            _mm256_store_si256((__m256i *) (dst + d), p);
        }
    }

    static LLAMA_MOE_EVICT_AVX2_ATTR void gemv_lin_i8_avx2(const int8_t * w, const int16_t * x, const float * w_scale,
                                                           const float * bias, float x_scale, float alpha,
                                                           int32_t n_experts, int32_t n_embd, float * inv_p_out) {
        auto hsum_epi32 = [](__m256i v) -> int32_t {
            const __m128i lo = _mm256_castsi256_si128(v);
            const __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i       s  = _mm_add_epi32(lo, hi);
            s                = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s                = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };

        for (int32_t e = 0; e < n_experts; e += 4) {
            const int8_t * w0 = w + (size_t) (e + 0) * (size_t) n_embd;
            const int8_t * w1 = w + (size_t) (e + 1) * (size_t) n_embd;
            const int8_t * w2 = w + (size_t) (e + 2) * (size_t) n_embd;
            const int8_t * w3 = w + (size_t) (e + 3) * (size_t) n_embd;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();

            for (int32_t k = 0; k < n_embd; k += 16) {
                const __m256i vx = _mm256_load_si256((const __m256i *) (x + k));

                const __m256i vw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (w0 + k)));
                acc0              = _mm256_add_epi32(acc0, _mm256_madd_epi16(vw0, vx));

                const __m256i vw1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (w1 + k)));
                acc1              = _mm256_add_epi32(acc1, _mm256_madd_epi16(vw1, vx));

                const __m256i vw2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (w2 + k)));
                acc2              = _mm256_add_epi32(acc2, _mm256_madd_epi16(vw2, vx));

                const __m256i vw3 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (w3 + k)));
                acc3              = _mm256_add_epi32(acc3, _mm256_madd_epi16(vw3, vx));
            }

            const int32_t dots[4] = { hsum_epi32(acc0), hsum_epi32(acc1), hsum_epi32(acc2), hsum_epi32(acc3) };
            for (int r = 0; r < 4; ++r) {
                const int32_t idx   = e + r;
                const float   logit = (float) dots[r] * (w_scale[idx] * x_scale) + bias[idx];
                const float   p_ctx = 1.0f / (1.0f + std::exp(-logit));
                inv_p_out[idx]      = alpha > 0.0f ? (1.0f / (1.0f + alpha * p_ctx)) : 1.0f;
            }
        }
    }
#endif

    void update_layer(int32_t il, const float * h_last, int64_t cur_clock) {
        using steady_clock = std::chrono::steady_clock;
        steady_clock::time_point t0;
        if (profile) {
            t0 = steady_clock::now();
        }

        float *    ema     = ema_h.data() + (size_t) il * (size_t) n_embd;
        const bool is_init = ema_initialized[il] == 0;
        float      beta_eff = beta;
        if (!is_init) {
            const int64_t dt = std::max<int64_t>(1, cur_clock - ema_last_clock[il]);
            beta_eff         = std::pow(beta, (float) dt);
        }
        ema_initialized[il] = 1;
        ema_last_clock[il]  = cur_clock;
        ema_any_active      = true;

        float amax = 0.0f;
#if LLAMA_MOE_EVICT_CAN_AVX2
        if (use_avx2) {
            amax = ema_update_and_amax_avx2(ema, h_last, n_embd, is_init, beta_eff);
        } else
#endif
        {
            if (is_init) {
                for (int32_t d = 0; d < n_embd; ++d) {
                    ema[d] = h_last[d];
                    amax   = std::max(amax, std::fabs(ema[d]));
                }
            } else {
                const float om_b = 1.0f - beta_eff;
                for (int32_t d = 0; d < n_embd; ++d) {
                    ema[d] = beta_eff * ema[d] + om_b * h_last[d];
                    amax   = std::max(amax, std::fabs(ema[d]));
                }
            }
        }

        float *       inv_p   = inv_p_ctx.data() + (size_t) il * (size_t) n_experts;
        const float * w_scale = scale_f32.data() + (size_t) il * (size_t) n_experts;
        const float * w_bias  = bias_f32.data() + (size_t) il * (size_t) n_experts;

        if (amax <= 0.0f || !std::isfinite(amax)) {
            for (int32_t e = 0; e < n_experts; ++e) {
                const float p_ctx = 1.0f / (1.0f + std::exp(-w_bias[e]));
                inv_p[e]          = alpha > 0.0f ? (1.0f / (1.0f + alpha * p_ctx)) : 1.0f;
            }
        } else {
            const float    x_scale   = amax / 127.0f;
            const float    inv_scale = 127.0f / amax;
            const int8_t * w_lay     = weight_i8 + (size_t) il * (size_t) n_experts * (size_t) n_embd;
#if LLAMA_MOE_EVICT_CAN_AVX2
            if (use_avx2) {
                quantize_x_i16_avx2(ema, x_i16, n_embd, inv_scale);
                gemv_lin_i8_avx2(w_lay, x_i16, w_scale, w_bias, x_scale, alpha, n_experts, n_embd, inv_p);
            } else
#endif
            {
                for (int32_t d = 0; d < n_embd; ++d) {
                    x_i16[d] = (int16_t) std::clamp((int) std::lround(ema[d] * inv_scale), -127, 127);
                }
                for (int32_t e = 0; e < n_experts; ++e) {
                    const int8_t * w_row = w_lay + (size_t) e * (size_t) n_embd;
                    int32_t        dot   = 0;
                    for (int32_t d = 0; d < n_embd; ++d) {
                        dot += (int32_t) w_row[d] * (int32_t) x_i16[d];
                    }
                    const float logit = (float) dot * (w_scale[e] * x_scale) + w_bias[e];
                    const float p_ctx = 1.0f / (1.0f + std::exp(-logit));
                    inv_p[e]          = alpha > 0.0f ? (1.0f / (1.0f + alpha * p_ctx)) : 1.0f;
                }
            }
        }

        n_matvec++;
        if (profile) {
            matvec_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t0).count();
        }
    }
};

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // SPEC-10 Stage B contiguous per-slot metadata for SIMD full-pool and bounded victim scan
    bool                 evict_enabled   = false;
    bool                 evict_avx2      = false;
    int32_t              evict_scan_w    = 0;
    const float *        evict_inv_p     = nullptr;
    uint64_t *           evict_victim_ns = nullptr;
    uint64_t *           evict_n_victim  = nullptr;
    std::vector<int32_t> slot_layer;    // [n_slots]
    std::vector<int32_t> slot_expert;   // [n_slots]
    std::vector<int32_t> slot_last_use; // [n_slots]
    std::vector<float>   slot_scale;    // [n_slots] ldexp(1.0f, -list_of[s]) * inv_p_ctx[key_of[s]]
    std::vector<int32_t> clock_i32;     // [n_layer] scratch for AVX2 gather

    void attach_evict(moe_cache_evict * ev) {
        if (ev == nullptr || !ev->enabled) {
            evict_enabled   = false;
            evict_avx2      = false;
            evict_scan_w    = 0;
            evict_inv_p     = nullptr;
            evict_victim_ns = nullptr;
            evict_n_victim  = nullptr;
            return;
        }
        evict_enabled   = true;
        evict_avx2      = ev->use_avx2;
        evict_scan_w    = ev->scan_w;
        evict_inv_p     = ev->inv_p_ctx.data();
        evict_victim_ns = ev->profile ? &ev->victim_ns : nullptr;
        evict_n_victim  = &ev->n_victim;
        sync_all_slots();
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        clock_i32.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        reset_slots(n_slots);
    }

    // empty all slots, keep the use statistics of the experts
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots) {
        this->n_slots = n_slots;
        this->empty   = n_slots;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
        slot_layer.assign(n_slots, -1);
        slot_expert.assign(n_slots, -1);
        slot_last_use.assign(n_slots, 0);
        slot_scale.assign(n_slots, 0.0f);
    }

    void update_slot_scale(int32_t s) {
        const int32_t key = key_of[s];
        if (key < 0) {
            slot_scale[s] = 0.0f;
        } else {
            slot_scale[s] = std::ldexp(1.0f, -(int) list_of[s]) * (evict_inv_p != nullptr ? evict_inv_p[key] : 1.0f);
        }
    }

    void sync_layer_scales(int32_t il) {
        if (!evict_enabled || il < 0 || il >= (int32_t) slot_map.size()) {
            return;
        }
        const int32_t * slots = slot_map[il];
        if (slots == nullptr) {
            return;
        }
        const float * inv_p = evict_inv_p + (size_t) il * (size_t) n_expert;
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t s = slots[e];
            if (s < n_slots) {
                slot_scale[s] = std::ldexp(1.0f, -(int) list_of[s]) * inv_p[e];
            }
        }
    }

    void sync_all_slots() {
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t key = key_of[s];
            if (key < 0) {
                slot_layer[s]    = -1;
                slot_expert[s]   = -1;
                slot_last_use[s] = 0;
                slot_scale[s]    = 0.0f;
            } else {
                slot_layer[s]    = key_layer(key);
                slot_expert[s]   = key_expert(key);
                slot_last_use[s] = (int32_t) last_use[key];
                update_slot_scale(s);
            }
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

#if LLAMA_MOE_EVICT_CAN_AVX2
    static LLAMA_MOE_EVICT_AVX2_ATTR int32_t victim_full_pool_avx2(int32_t il, int32_t n_slots, const int32_t * clk32,
                                                                   const int32_t * s_layer, const int32_t * s_expert,
                                                                   const int32_t * s_last_use, const float * s_scale,
                                                                   const uint32_t * seen_ptr, uint32_t sgen) {
        __m256        v_best_score = _mm256_set1_ps(-1.0f);
        __m256i       v_best_idx   = _mm256_set1_epi32(-1);
        __m256i       v_idx        = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i v_eight      = _mm256_set1_epi32(8);
        const __m256  v_neg1       = _mm256_set1_ps(-1.0f);
        const __m256i v_il         = _mm256_set1_epi32(il);
        const __m256i v_sgen       = _mm256_set1_epi32((int32_t) sgen);

        int32_t s = 0;
        for (; s + 8 <= n_slots; s += 8) {
            const __m256i v_lay   = _mm256_loadu_si256((const __m256i *) (s_layer + s));
            const __m256i v_lu    = _mm256_loadu_si256((const __m256i *) (s_last_use + s));
            const __m256  v_scale = _mm256_loadu_ps(s_scale + s);
            const __m256i v_clk   = _mm256_i32gather_epi32(clk32, v_lay, 4);
            const __m256  v_age   = _mm256_cvtepi32_ps(_mm256_sub_epi32(v_clk, v_lu));
            __m256        v_score = _mm256_mul_ps(v_age, v_scale);

            const __m256i v_is_il = _mm256_cmpeq_epi32(v_lay, v_il);
            if (_mm256_movemask_epi8(v_is_il) != 0) {
                const __m256i v_exp  = _mm256_loadu_si256((const __m256i *) (s_expert + s));
                const __m256i v_seen = _mm256_i32gather_epi32((const int32_t *) seen_ptr, v_exp, 4);
                const __m256i v_skip = _mm256_and_si256(v_is_il, _mm256_cmpeq_epi32(v_seen, v_sgen));
                v_score              = _mm256_blendv_ps(v_score, v_neg1, _mm256_castsi256_ps(v_skip));
            }

            const __m256 v_gt = _mm256_cmp_ps(v_score, v_best_score, _CMP_GT_OQ);
            v_best_score      = _mm256_blendv_ps(v_best_score, v_score, v_gt);
            v_best_idx        = _mm256_blendv_epi8(v_best_idx, v_idx, _mm256_castps_si256(v_gt));
            v_idx             = _mm256_add_epi32(v_idx, v_eight);
        }

        alignas(32) float   lanes_score[8];
        alignas(32) int32_t lanes_idx[8];
        _mm256_store_ps(lanes_score, v_best_score);
        _mm256_store_si256((__m256i *) lanes_idx, v_best_idx);

        int32_t res       = -1;
        float   res_score = -1.0f;
        for (int i = 0; i < 8; ++i) {
            if (lanes_idx[i] >= 0 && (lanes_score[i] > res_score || (lanes_score[i] == res_score && lanes_idx[i] < res))) {
                res       = lanes_idx[i];
                res_score = lanes_score[i];
            }
        }

        for (; s < n_slots; ++s) {
            if (s_layer[s] == il && seen_ptr[s_expert[s]] == sgen) {
                continue;
            }
            const float score = (float) (clk32[s_layer[s]] - s_last_use[s]) * s_scale[s];
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        return res;
    }
#endif

    int32_t victim_evict(int32_t il) {
        if (n_filled < n_slots && head[0] >= 0 && key_of[head[0]] < 0) {
            return head[0];
        }

        using steady_clock = std::chrono::steady_clock;
        steady_clock::time_point t0;
        if (evict_victim_ns != nullptr) {
            t0 = steady_clock::now();
        }

        int32_t res = -1;
        if (evict_scan_w == 0) {
            for (size_t i = 0; i < clock.size(); ++i) {
                clock_i32[i] = (int32_t) clock[i];
            }
#if LLAMA_MOE_EVICT_CAN_AVX2
            if (evict_avx2) {
                res = victim_full_pool_avx2(il, n_slots, clock_i32.data(), slot_layer.data(), slot_expert.data(),
                                            slot_last_use.data(), slot_scale.data(), seen.data(), seen_gen);
            } else
#endif
            {
                float res_score = -1.0f;
                for (int32_t s = 0; s < n_slots; ++s) {
                    if (slot_layer[s] == il && seen[slot_expert[s]] == seen_gen) {
                        continue;
                    }
                    const float score = (float) (clock_i32[slot_layer[s]] - slot_last_use[s]) * slot_scale[s];
                    if (score > res_score) {
                        res       = s;
                        res_score = score;
                    }
                }
            }
        } else {
            float res_score = -1.0f;
            for (int c = 0; c < n_class; ++c) {
                int32_t scanned = 0;
                for (int32_t s = head[c]; s >= 0 && scanned < evict_scan_w; s = next[s]) {
                    const int32_t key = key_of[s];
                    if (key < 0) {
                        res = s;
                        c   = n_class;
                        break;
                    }
                    if (slot_layer[s] == il && seen[slot_expert[s]] == seen_gen) {
                        continue;
                    }
                    scanned++;
                    const float score = (float) (clock[slot_layer[s]] - last_use[key]) * slot_scale[s];
                    if (score > res_score) {
                        res       = s;
                        res_score = score;
                    }
                }
            }
        }

        if (evict_n_victim != nullptr) {
            (*evict_n_victim)++;
        }
        if (evict_victim_ns != nullptr) {
            *evict_victim_ns +=
                (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t0).count();
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    int32_t victim(int32_t il) {
        if (evict_enabled) {
            return victim_evict(il);
        }
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                const int32_t s = slots[e];
                move(s, class_of(key));
                if (evict_enabled) {
                    slot_last_use[s] = (int32_t) clock[il];
                    update_slot_scale(s);
                }
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            if (evict_enabled) {
                slot_layer[s]    = il;
                slot_expert[s]   = e;
                slot_last_use[s] = (int32_t) clock[il];
                update_slot_scale(s);
            }
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// copy of the graph of t in ctx: the tensors in map are replaced, the host weights are kept, nullptr if the graph has any other leaf
static ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    const auto it = map.find(t);
    if (it != map.end()) {
        return it->second;
    }
    if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
        return llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    }

    // the sources first: the nodes of the copy are allocated in the order of the context
    ggml_tensor * src[GGML_MAX_SRC] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr && (src[j] = llama_moe_cache_copy_graph(ctx, t->src[j], map)) == nullptr) {
            return nullptr;
        }
    }
    ggml_tensor * view_src = nullptr;
    if (t->view_src != nullptr && (view_src = llama_moe_cache_copy_graph(ctx, t->view_src, map)) == nullptr) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    memcpy(res->nb, t->nb, sizeof(t->nb));
    memcpy(res->op_params, t->op_params, sizeof(t->op_params));
    res->op        = t->op;
    res->flags     = t->flags;
    res->view_src  = view_src;
    res->view_offs = t->view_offs;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        res->src[j] = src[j];
    }
    ggml_set_name(res, t->name);
    map[t] = res;
    return res;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    // on XNU, both vm.free_count and vm.external_page_count include vm.speculative_count;
    // subtract it from vm.free_count so speculative pages are only counted once
    const size_t free_pages = vm.free_count > vm.speculative_count ? (size_t) (vm.free_count - vm.speculative_count) : 0;
    const size_t pages = free_pages + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
        size_t          elem_size = 0; // optional single-expert byte stride for Tier-2 RAM lookup
    };

    static constexpr int32_t n_threads        = 8;
    static constexpr size_t  slot_size        = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots          = 4*n_threads;    // per device, so that the reads run ahead of the uploads
    static constexpr int32_t event_group_size = n_threads;      // batch 8 slots (16 MiB) per backend event to cut WDDM/Vulkan submits
    static constexpr int32_t n_event_groups   = n_slots / event_group_size;

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;       // of src in buf
        size_t          n;          // bytes uploaded
        uint8_t         admit_ram;  // 0 = none, 1 = cold-fill only (no eviction), 2 = full LRU admit
        bool            direct_set; // true: worker copies p.buf directly into host-coherent ReBAR VRAM after read_piece
    };

    struct ram_copy {
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          size;
    };

    struct slot {
        uint8_t * data;
    };

    struct event_group {
        ggml_backend_event_t event; // recorded after uploading the group of slots, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        std::array<event_group, n_event_groups> groups = {};
        size_t next = 0; // slot of the next piece (always a multiple of event_group_size)
        bool   needs_sync = false; // true if slots were submitted without a trailing backend event
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // two-stage async prefetch state (begin_upload -> GPU Split A -> finish_upload)
    bool           pending_active     = false;
    bool           pending_direct_set = false;
    ggml_backend_t pending_backend    = nullptr;
    size_t         pending_n_disp     = 0;

    // optional microsecond profiling (LLAMA_MOE_CACHE_PROFILE=1)
    bool     prof_enabled      = false;
    uint64_t prof_ram_copy_ns  = 0;
    uint64_t prof_nvme_wait_ns = 0;
    uint64_t prof_nvme_up_ns   = 0;
    uint64_t prof_pref_calls   = 0;
    uint64_t prof_pref_nvme    = 0;

    struct ram_size_spec {
        size_t elem_bytes;
        size_t host_bytes;
    };

    struct ram_loc {
        int32_t pool;
        int32_t slot;
    };

    struct ram_crf_entry {
        float    crf      = 0.0f;
        uint64_t last_use = 0;
    };

    static constexpr int    ram_n_class      = 8;
    static constexpr size_t ram_chunk_target = 16ull * 1024ull * 1024ull; // 16 MiB exact-fit per-quant slab chunks

    struct ram_pool {
        size_t  slot_bytes      = 0;
        size_t  slots_per_chunk = 0;
        size_t  chunk_bytes     = 0;
        size_t  host_bytes      = 0;
        size_t  cold_max_bytes  = 0;
        int32_t n_slots         = 0;
        int32_t n_filled        = 0;
        size_t  evicts          = 0;

        std::vector<std::unique_ptr<uint8_t[]>> chunks;
        std::vector<int32_t>                    free_slots;

        std::vector<const uint8_t *> key;
        std::vector<size_t>          size;
        std::vector<int8_t>          list_of;
        std::vector<int32_t>         prev;
        std::vector<int32_t>         next;
        std::vector<uint64_t>        last_use;
        std::vector<uint64_t>        last_batch;

        std::array<int32_t, ram_n_class> head;
        std::array<int32_t, ram_n_class> tail;

        ram_pool() {
            head.fill(-1);
            tail.fill(-1);
        }

        size_t allocated_bytes() const {
            return chunks.size() * chunk_bytes;
        }

        uint8_t * ptr(int32_t s) const {
            const size_t ci = (size_t) s / slots_per_chunk;
            const size_t si = (size_t) s % slots_per_chunk;
            return chunks[ci].get() + si * slot_bytes;
        }

        void unlink(int32_t s) {
            const int c = list_of[s];
            if (c < 0) {
                return;
            }
            const int32_t p = prev[s];
            const int32_t n = next[s];
            if (p >= 0) {
                next[p] = n;
            } else if (head[c] == s) {
                head[c] = n;
            }
            if (n >= 0) {
                prev[n] = p;
            } else if (tail[c] == s) {
                tail[c] = p;
            }
            prev[s]    = -1;
            next[s]    = -1;
            list_of[s] = -1;
        }

        void push_tail(int32_t s, int c) {
            prev[s] = tail[c];
            next[s] = -1;
            if (tail[c] >= 0) {
                next[tail[c]] = s;
            } else {
                head[c] = s;
            }
            tail[c]    = s;
            list_of[s] = (int8_t) c;
        }

        void push_head(int32_t s, int c) {
            prev[s] = -1;
            next[s] = head[c];
            if (head[c] >= 0) {
                prev[head[c]] = s;
            } else {
                tail[c] = s;
            }
            head[c]    = s;
            list_of[s] = (int8_t) c;
        }

        void replace_in_list(int32_t old_s, int32_t new_s) {
            const int c = list_of[old_s];
            GGML_ASSERT(c >= 0 && list_of[new_s] < 0 && old_s != new_s);
            const int32_t p = prev[old_s];
            const int32_t n = next[old_s];
            prev[new_s]     = p;
            next[new_s]     = n;
            list_of[new_s]  = (int8_t) c;
            if (p >= 0) {
                next[p] = new_s;
            } else {
                head[c] = new_s;
            }
            if (n >= 0) {
                prev[n] = new_s;
            } else {
                tail[c] = new_s;
            }
            prev[old_s]    = -1;
            next[old_s]    = -1;
            list_of[old_s] = -1;
        }

        int32_t victim(uint64_t cur_clock, uint64_t cur_batch, int32_t max_slot_excl, double & out_score) const {
            int32_t best_s     = -1;
            double  best_score = -1.0;
            for (int c = 0; c < ram_n_class; ++c) {
                for (int32_t s = head[c]; s >= 0; s = next[s]) {
                    if (s >= max_slot_excl || last_batch[s] + 1 >= cur_batch) {
                        continue;
                    }
                    const double age   = cur_clock >= last_use[s] ? (double) (cur_clock - last_use[s]) : 0.0;
                    const double score = std::ldexp(age, -c);
                    if (score > best_score) {
                        best_score = score;
                        best_s     = s;
                    }
                    break;
                }
            }
            out_score = best_score;
            return best_s;
        }

        void append_chunk(std::unique_ptr<uint8_t[]> buf) {
            const int32_t base  = n_slots;
            const int32_t added = (int32_t) slots_per_chunk;
            chunks.push_back(std::move(buf));
            n_slots += added;
            key.resize((size_t) n_slots, nullptr);
            size.resize((size_t) n_slots, 0);
            list_of.resize((size_t) n_slots, -1);
            prev.resize((size_t) n_slots, -1);
            next.resize((size_t) n_slots, -1);
            last_use.resize((size_t) n_slots, 0);
            last_batch.resize((size_t) n_slots, 0);
            free_slots.reserve(free_slots.size() + (size_t) added);
            for (int32_t s = n_slots - 1; s >= base; --s) {
                free_slots.push_back(s);
            }
        }
    };

    // bounded Tier-2 OS-RAM expert ClassLRU with per-quant dynamic slabs (env-gated: LLAMA_MOE_CACHE_RAM_MIB)
    size_t   ram_budget_bytes   = 0;
    size_t   ram_alloc_bytes    = 0;
    size_t   ram_max_slot_bytes = 0;
    bool     ram_capped         = false;
    bool     ram_full_logged    = false;
    uint64_t ram_batch_id       = 1;
    uint64_t ram_clock          = 0;
    double   ram_crf_half_life  = 32768.0;
    size_t   ram_hits           = 0;
    size_t   ram_misses         = 0;
    size_t   ram_hit_bytes      = 0;
    size_t   ram_prefill_hits   = 0;
    size_t   ram_prefill_bytes  = 0;
    size_t   ram_evictions      = 0;
    size_t   ram_rebalances     = 0;
    std::vector<ram_copy>                               ram_copies;
    std::vector<ram_pool>                               ram_pools;
    std::unordered_map<const uint8_t *, ram_loc>        ram_map;
    std::unordered_map<const uint8_t *, ram_crf_entry>  ram_hist;

    bool ram_enabled() const {
        return !ram_pools.empty() && ram_budget_bytes > 0;
    }

    int32_t ram_total_slots() const {
        int32_t tot = 0;
        for (const ram_pool & p : ram_pools) {
            tot += p.n_slots;
        }
        return tot;
    }

    int32_t ram_total_filled() const {
        int32_t tot = 0;
        for (const ram_pool & p : ram_pools) {
            tot += p.n_filled;
        }
        return tot;
    }

    int32_t ram_find_pool(size_t sz) const {
        for (size_t i = 0; i < ram_pools.size(); ++i) {
            if (sz <= ram_pools[i].slot_bytes) {
                return (int32_t) i;
            }
        }
        return -1;
    }

    int ram_touch_crf(const uint8_t * src) {
        ram_clock++;
        ram_crf_entry & h = ram_hist[src];
        const double dec  = h.crf > 0.0f && ram_clock > h.last_use
            ? std::exp2(-(double) (ram_clock - h.last_use) / ram_crf_half_life)
            : 0.0;
        h.crf      = (float) std::fma((double) h.crf, dec, 1.0);
        h.last_use = ram_clock;
        const int c = (int) std::log2(std::max(1.0f, h.crf));
        return std::clamp(c, 0, ram_n_class - 1);
    }

    void ram_touch_slot(ram_pool & pool, int32_t s) {
        const int nc = ram_touch_crf(pool.key[s]);
        if (pool.list_of[s] != nc || s != pool.tail[nc]) {
            pool.unlink(s);
            pool.push_tail(s, nc);
        }
        pool.last_use[s]   = ram_clock;
        pool.last_batch[s] = ram_batch_id;
    }

    bool ram_try_alloc_chunk(ram_pool & pool) {
        if (ram_capped || ram_alloc_bytes + pool.chunk_bytes > ram_budget_bytes) {
            return false;
        }
        bool allow_alloc = true;
#ifdef _WIN32
        MEMORYSTATUSEX mst = {};
        mst.dwLength       = sizeof(mst);
        if (GlobalMemoryStatusEx(&mst)) {
            constexpr size_t min_phys_reserve   = 3072ull * 1024ull * 1024ull; // keep >= 3 GiB physical RAM free for mmproj/prompt-cache/OS
            constexpr size_t min_commit_reserve = 2048ull * 1024ull * 1024ull; // keep >= 2 GiB commit headroom
            if (mst.ullAvailPhys < pool.chunk_bytes + min_phys_reserve) {
                allow_alloc = false;
            } else if (mst.ullAvailPageFile < pool.chunk_bytes + min_commit_reserve) {
                // GlobalMemoryStatusEx reports the currently allocated pagefile, not its maximum size.
                // When ample physical RAM is free, probe commit headroom atomically via VirtualAlloc so
                // Windows can grow a dynamic pagefile while still guaranteeing >= 2 GiB commit headroom.
                void * probe = VirtualAlloc(nullptr, pool.chunk_bytes + min_commit_reserve, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                if (probe != nullptr) {
                    VirtualFree(probe, 0, MEM_RELEASE);
                } else {
                    allow_alloc = false;
                }
            }
            if (!allow_alloc) {
                LLAMA_LOG_INFO(
                    "%s: Tier-2 RAM ClassLRU capped at %d slots (%.2f MiB) to preserve OS headroom "
                    "(avail commit=%.2f GiB, avail phys=%.2f GiB)\n",
                    __func__, ram_total_slots(), ram_alloc_bytes / 1024.0 / 1024.0,
                    mst.ullAvailPageFile / 1024.0 / 1024.0 / 1024.0, mst.ullAvailPhys / 1024.0 / 1024.0 / 1024.0);
                ram_capped       = true;
                ram_budget_bytes = ram_alloc_bytes;
            }
        }
#endif
        if (!allow_alloc) {
            return false;
        }
        try {
            std::unique_ptr<uint8_t[]> buf(new uint8_t[pool.chunk_bytes]);
            pool.append_chunk(std::move(buf));
            ram_alloc_bytes += pool.chunk_bytes;
            return true;
        } catch (const std::bad_alloc &) {
            LLAMA_LOG_WARN("%s: Tier-2 RAM ClassLRU capped at %d slots (%.2f MiB) after allocation failure\n",
                __func__, ram_total_slots(), ram_alloc_bytes / 1024.0 / 1024.0);
            ram_capped       = true;
            ram_budget_bytes = ram_alloc_bytes;
            return false;
        }
    }

    bool ram_shrink_last_chunk(int32_t donor_pi) {
        ram_pool & donor = ram_pools[donor_pi];
        if (donor.chunks.size() < 2) {
            return false;
        }
        const int32_t spc  = (int32_t) donor.slots_per_chunk;
        const int32_t base = donor.n_slots - spc;
        // Never touch a tail chunk containing a slot referenced by the current or previous upload batch.
        for (int32_t s = base; s < donor.n_slots; ++s) {
            if (donor.key[s] != nullptr && donor.last_batch[s] + 1 >= ram_batch_id) {
                return false;
            }
        }
        // Strip any free slots in [base, n_slots) first so free_slots only contains indices < base.
        donor.free_slots.erase(
            std::remove_if(donor.free_slots.begin(), donor.free_slots.end(), [base](int32_t s) { return s >= base; }),
            donor.free_slots.end());

        for (int32_t s = base; s < donor.n_slots; ++s) {
            if (donor.key[s] == nullptr) {
                continue;
            }
            if (!donor.free_slots.empty()) {
                const int32_t v = donor.free_slots.back();
                donor.free_slots.pop_back();
                std::memcpy(donor.ptr(v), donor.ptr(s), donor.slot_bytes);
                donor.key[v]        = donor.key[s];
                donor.size[v]       = donor.size[s];
                donor.last_use[v]   = donor.last_use[s];
                donor.last_batch[v] = donor.last_batch[s];
                donor.replace_in_list(s, v);
                ram_map[donor.key[v]] = { donor_pi, v };
                donor.key[s]          = nullptr;
                donor.size[s]         = 0;
                continue;
            }
            double        v_score = -1.0;
            const int32_t v       = donor.victim(ram_clock, ram_batch_id, base, v_score);
            const double  s_age   = ram_clock >= donor.last_use[s] ? (double) (ram_clock - donor.last_use[s]) : 0.0;
            const double  s_score = std::ldexp(s_age, -(int) donor.list_of[s]);
            if (v < 0 || s_score >= v_score) {
                donor.unlink(s);
                ram_map.erase(donor.key[s]);
                donor.key[s]  = nullptr;
                donor.size[s] = 0;
                donor.n_filled--;
                ram_evictions++;
            } else {
                donor.unlink(v);
                ram_map.erase(donor.key[v]);
                donor.n_filled--;
                ram_evictions++;
                std::memcpy(donor.ptr(v), donor.ptr(s), donor.slot_bytes);
                donor.key[v]        = donor.key[s];
                donor.size[v]       = donor.size[s];
                donor.last_use[v]   = donor.last_use[s];
                donor.last_batch[v] = donor.last_batch[s];
                donor.replace_in_list(s, v);
                ram_map[donor.key[v]] = { donor_pi, v };
                donor.key[s]          = nullptr;
                donor.size[s]         = 0;
            }
        }

        donor.chunks.pop_back();
        donor.n_slots = base;
        donor.key.resize((size_t) base);
        donor.size.resize((size_t) base);
        donor.list_of.resize((size_t) base);
        donor.prev.resize((size_t) base);
        donor.next.resize((size_t) base);
        donor.last_use.resize((size_t) base);
        donor.last_batch.resize((size_t) base);
        ram_alloc_bytes -= donor.chunk_bytes;
        return true;
    }

    bool ram_try_rebalance(int32_t need_pi) {
        if (ram_pools.size() < 2) {
            return false;
        }
        ram_pool &    need       = ram_pools[need_pi];
        double        need_score = -1.0;
        const int32_t need_s     = need.victim(ram_clock, ram_batch_id, need.n_slots, need_score);
        if (need_s < 0) {
            return false;
        }
        int32_t best_pi    = -1;
        double  best_score = -1.0;
        for (size_t i = 0; i < ram_pools.size(); ++i) {
            if ((int32_t) i == need_pi) {
                continue;
            }
            const ram_pool & cand = ram_pools[i];
            if (cand.chunks.size() < 2) {
                continue;
            }
            const bool fits_1 = (ram_alloc_bytes - cand.chunk_bytes + need.chunk_bytes <= ram_budget_bytes);
            const bool fits_2 = !fits_1 && cand.chunks.size() >= 3 &&
                (ram_alloc_bytes - 2 * cand.chunk_bytes + need.chunk_bytes <= ram_budget_bytes);
            if (!fits_1 && !fits_2) {
                continue;
            }
            double        cand_score = -1.0;
            const int32_t cand_s     = cand.victim(ram_clock, ram_batch_id, cand.n_slots, cand_score);
            if (cand_s >= 0 && cand_score > best_score) {
                best_score = cand_score;
                best_pi    = (int32_t) i;
            }
        }
        if (best_pi < 0 || best_score <= need_score * 1.35) {
            return false;
        }
        if (!ram_shrink_last_chunk(best_pi)) {
            return false;
        }
        if (ram_alloc_bytes + need.chunk_bytes > ram_budget_bytes) {
            if (!ram_shrink_last_chunk(best_pi) || ram_alloc_bytes + need.chunk_bytes > ram_budget_bytes) {
                return false;
            }
        }
        try {
            std::unique_ptr<uint8_t[]> buf(new uint8_t[need.chunk_bytes]);
            need.append_chunk(std::move(buf));
            ram_alloc_bytes += need.chunk_bytes;
            ram_rebalances++;
            return true;
        } catch (const std::bad_alloc &) {
            ram_capped       = true;
            ram_budget_bytes = ram_alloc_bytes;
            return false;
        }
    }

    void ram_init(const std::vector<ram_size_spec> & size_specs) {
        const char * env_ram = getenv("LLAMA_MOE_CACHE_RAM_MIB");
        if (env_ram == nullptr || *env_ram == '\0') {
            return;
        }
        const long long mib = std::atoll(env_ram);
        if (mib <= 0) {
            return;
        }
        const size_t budget = (size_t) mib * 1024ull * 1024ull;

        std::map<size_t, size_t> class_host;
        for (const ram_size_spec & sp : size_specs) {
            if (sp.elem_bytes == 0 || sp.elem_bytes > slot_size) {
                continue;
            }
            const size_t unit = std::min(GGML_PAD(sp.elem_bytes, (size_t) 64), slot_size);
            class_host[unit] += std::max<size_t>(sp.host_bytes, unit);
        }
        if (class_host.empty()) {
            class_host[slot_size] = slot_size;
        }

        size_t total_host = 0;
        for (const auto & [unit, hb] : class_host) {
            total_host += hb;
        }

        std::vector<ram_pool> pools;
        size_t                est_slots = 0;
        size_t                max_unit  = 0;
        for (const auto & [unit, hb] : class_host) {
            ram_pool p;
            p.slot_bytes      = unit;
            p.slots_per_chunk = std::max<size_t>(1, ram_chunk_target / unit);
            p.chunk_bytes     = p.slots_per_chunk * unit;
            p.host_bytes      = hb;
            const size_t prop = (size_t) ((double) budget * (double) hb / (double) total_host);
            p.cold_max_bytes  = std::max(p.chunk_bytes, (prop / p.chunk_bytes) * p.chunk_bytes);
            est_slots += prop / unit;
            max_unit = std::max(max_unit, unit);
            pools.push_back(std::move(p));
        }

        if (est_slots < 64) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_RAM_MIB=%lld is too small (~%zu slots), Tier-2 RAM ClassLRU disabled\n",
                __func__, mib, est_slots);
            return;
        }

        ram_budget_bytes   = budget;
        ram_max_slot_bytes = max_unit;
        ram_crf_half_life  = std::max(4096.0, 3.0 * (double) est_slots);
        ram_pools          = std::move(pools);
        ram_map.reserve(est_slots * 2);
        ram_hist.reserve(est_slots * 4);

        // Seed 1 initial slab chunk per size class so every quant class is immediately live.
        for (ram_pool & p : ram_pools) {
            ram_try_alloc_chunk(p);
        }

        std::string desc;
        for (size_t i = 0; i < ram_pools.size(); ++i) {
            char buf[96];
            snprintf(buf, sizeof(buf), "%s%.3f MiB (%zu/slab)", i > 0 ? ", " : "",
                ram_pools[i].slot_bytes / 1024.0 / 1024.0, ram_pools[i].slots_per_chunk);
            desc += buf;
        }
        LLAMA_LOG_INFO("%s: Tier-2 RAM expert ClassLRU enabled: %.2f MiB (~%zu slots, %zu size class%s: %s, hl=%.0f, 16 MiB dynamic slabs)\n",
            __func__, ram_budget_bytes / 1024.0 / 1024.0, est_slots, ram_pools.size(),
            ram_pools.size() == 1 ? "" : "es", desc.c_str(), ram_crf_half_life);
    }

    const uint8_t * ram_lookup(const uint8_t * src, size_t size, bool touch = true) {
        if (!ram_enabled() || size > ram_max_slot_bytes) {
            return nullptr;
        }
        const auto it = ram_map.find(src);
        if (it == ram_map.end()) {
            return nullptr;
        }
        const ram_loc loc  = it->second;
        ram_pool &    pool = ram_pools[loc.pool];
        if (pool.size[loc.slot] != size) {
            return nullptr;
        }
        if (touch) {
            ram_touch_slot(pool, loc.slot);
            ram_hits++;
            ram_hit_bytes += size;
        } else {
            ram_prefill_hits++;
            ram_prefill_bytes += size;
        }
        return pool.ptr(loc.slot);
    }

    void ram_insert(const uint8_t * src, const uint8_t * data, size_t size, bool allow_evict = true) {
        if (!ram_enabled() || size == 0 || size > ram_max_slot_bytes) {
            return;
        }
        const auto it = ram_map.find(src);
        if (it != ram_map.end()) {
            const ram_loc loc  = it->second;
            ram_pool &    pool = ram_pools[loc.pool];
            if (pool.size[loc.slot] == size) {
                if (allow_evict) {
                    ram_touch_slot(pool, loc.slot);
                }
                return;
            }
            if (size <= pool.slot_bytes) {
                std::memcpy(pool.ptr(loc.slot), data, size);
                pool.size[loc.slot] = size;
                if (allow_evict) {
                    ram_touch_slot(pool, loc.slot);
                }
                return;
            }
            pool.unlink(loc.slot);
            pool.key[loc.slot]  = nullptr;
            pool.size[loc.slot] = 0;
            pool.n_filled--;
            pool.free_slots.push_back(loc.slot);
            ram_map.erase(it);
        }

        const int32_t pi = ram_find_pool(size);
        if (pi < 0) {
            return;
        }
        ram_pool & pool = ram_pools[pi];
        int32_t    s    = -1;

        if (!pool.free_slots.empty()) {
            s = pool.free_slots.back();
            pool.free_slots.pop_back();
            pool.n_filled++;
        } else if (allow_evict || pool.allocated_bytes() + pool.chunk_bytes <= pool.cold_max_bytes) {
            if (ram_try_alloc_chunk(pool)) {
                s = pool.free_slots.back();
                pool.free_slots.pop_back();
                pool.n_filled++;
            } else if (!ram_full_logged && ram_alloc_bytes + pool.chunk_bytes > ram_budget_bytes) {
                ram_full_logged = true;
                LLAMA_LOG_INFO("%s: Tier-2 RAM ClassLRU filled (%d slots, %.2f GiB)\n",
                    __func__, ram_total_slots(), ram_alloc_bytes / 1024.0 / 1024.0 / 1024.0);
            }
        }

        if (s < 0) {
            if (!allow_evict) {
                return;
            }
            if ((pool.evicts % 32) == 0 && ram_try_rebalance(pi) && !pool.free_slots.empty()) {
                s = pool.free_slots.back();
                pool.free_slots.pop_back();
                pool.n_filled++;
            }
        }

        if (s < 0) {
            double v_score = -1.0;
            s              = pool.victim(ram_clock, ram_batch_id, pool.n_slots, v_score);
            if (s < 0) {
                return;
            }
            pool.unlink(s);
            if (pool.key[s] != nullptr) {
                ram_map.erase(pool.key[s]);
            }
            pool.evicts++;
            ram_evictions++;
        }

        std::memcpy(pool.ptr(s), data, size);
        pool.key[s]  = src;
        pool.size[s] = size;
        ram_map[src] = { pi, s };
        if (allow_evict) {
            const int nc       = ram_touch_crf(src);
            pool.last_use[s]   = ram_clock;
            pool.last_batch[s] = ram_batch_id;
            pool.push_tail(s, nc);
        } else {
            pool.last_use[s]   = 0;
            pool.last_batch[s] = 0;
            pool.push_head(s, 0);
        }
    }

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ram_size_spec> & ram_specs = {}) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size });
            }
            for (int32_t g = 0; g < n_event_groups; ++g) {
                st.groups[g] = { ggml_backend_event_new(dev), false };
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
        ram_init(ram_specs);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    void abort_pending() {
        if (!pending_active) {
            return;
        }
        if (pending_n_disp > 0) {
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock, [&] {
                for (size_t i = 0; i < pending_n_disp; ++i) {
                    if (state[i] == 0) {
                        return false;
                    }
                }
                return true;
            });
        }
        pending_active  = false;
        pending_backend = nullptr;
        pending_n_disp  = 0;
    }

    ~moe_cache_reader() {
        abort_pending();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (event_group & g : st.groups) {
                if (g.event) {
                    if (g.busy) {
                        ggml_backend_event_synchronize(g.event);
                    }
                    ggml_backend_event_free(g.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
#ifdef _WIN32
    static bool read_piece(const piece & p, HANDLE io_event) {
#else
    static bool read_piece(const piece & p) {
#endif
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            HANDLE ev     = io_event;
            bool   owned  = false;
            if (ev != nullptr) {
                ResetEvent(ev);
            } else {
                ev    = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                owned = true;
                if (ev == nullptr) {
                    return false;
                }
            }
            ov.hEvent = ev;
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            if (owned) {
                CloseHandle(ev);
            }
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
#ifdef _WIN32
        HANDLE io_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                lock.unlock();
#ifdef _WIN32
                if (io_event != nullptr) {
                    CloseHandle(io_event);
                }
#endif
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
#ifdef _WIN32
            const bool res = read_piece(p, io_event);
#else
            const bool res = read_piece(p);
#endif
            if (res && p.direct_set) {
                ggml_backend_tensor_set(p.dst, p.buf + p.skew, p.dst_offs, p.n);
            }
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    void prepare_ranges(const std::vector<range> & ranges, bool admit_ram) {
        ram_batch_id++;
        pieces.clear();
        ram_copies.clear();
        const bool          use_ram = ram_enabled();
        std::vector<size_t> cold_budget(ram_pools.size(), 0);
        if (!admit_ram && use_ram) {
            const size_t global_rem = (!ram_capped && ram_budget_bytes > ram_alloc_bytes) ? (ram_budget_bytes - ram_alloc_bytes) : 0;
            for (size_t pi = 0; pi < ram_pools.size(); ++pi) {
                const ram_pool & p   = ram_pools[pi];
                size_t           cnt = p.free_slots.size();
                const size_t     cur = p.allocated_bytes();
                if (global_rem >= p.chunk_bytes && p.cold_max_bytes > cur) {
                    const size_t add_bytes = std::min(p.cold_max_bytes - cur, global_rem);
                    cnt += (add_bytes / p.chunk_bytes) * p.slots_per_chunk;
                }
                cold_budget[pi] = cnt;
            }
        }

        auto queue_direct = [&](ggml_tensor * dst, size_t dst_offs, const uint8_t * src, size_t sz, uint8_t admit_mode) {
            const file * f = find(src, sz);
            if (f == nullptr) {
                ram_copies.push_back({ dst, dst_offs, src, sz });
                return;
            }
            for (size_t done = 0; done < sz; ) {
                const size_t  offs   = (src - f->addr) + done;
                const size_t  skew   = offs & (f->align - 1);
                const size_t  n      = std::min(sz - done, slot_size - skew);
                const size_t  n_read = GGML_PAD(skew + n, f->align);
                const size_t  start  = offs - skew;
                const uint8_t admit  = (admit_mode != 0 && use_ram && done == 0 && n == sz && sz <= ram_max_slot_bytes) ? admit_mode : 0;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, dst, dst_offs + done, src + done, skew, n, admit, false });
                done += n;
            }
        };

        for (const range & r : ranges) {
            if (use_ram && r.elem_size > 0 && r.elem_size <= ram_max_slot_bytes && r.size >= r.elem_size) {
                const int32_t pi         = ram_find_pool(r.elem_size);
                size_t        miss_start = 0;
                bool          has_miss   = false;
                size_t        off        = 0;
                for (; off + r.elem_size <= r.size; off += r.elem_size) {
                    if (const uint8_t * cached = ram_lookup(r.src + off, r.elem_size, admit_ram)) {
                        if (has_miss) {
                            queue_direct(r.dst, r.offs + miss_start, r.src + miss_start, off - miss_start, 0);
                            has_miss = false;
                        }
                        ram_copies.push_back({ r.dst, r.offs + off, cached, r.elem_size });
                    } else if (admit_ram) {
                        ram_misses++;
                        queue_direct(r.dst, r.offs + off, r.src + off, r.elem_size, 2);
                    } else if (pi >= 0 && cold_budget[pi] > 0) {
                        if (has_miss) {
                            queue_direct(r.dst, r.offs + miss_start, r.src + miss_start, off - miss_start, 0);
                            has_miss = false;
                        }
                        cold_budget[pi]--;
                        queue_direct(r.dst, r.offs + off, r.src + off, r.elem_size, 1);
                    } else if (!has_miss) {
                        miss_start = off;
                        has_miss   = true;
                    }
                }
                const size_t rem = r.size - off;
                if (has_miss) {
                    queue_direct(r.dst, r.offs + miss_start, r.src + miss_start, (off - miss_start) + rem, 0);
                } else if (rem > 0) {
                    queue_direct(r.dst, r.offs + off, r.src + off, rem, 0);
                }
            } else {
                const int32_t pi = (use_ram && r.size <= ram_max_slot_bytes) ? ram_find_pool(r.size) : -1;
                if (pi >= 0) {
                    if (const uint8_t * cached = ram_lookup(r.src, r.size, admit_ram)) {
                        ram_copies.push_back({ r.dst, r.offs, cached, r.size });
                        continue;
                    }
                    if (admit_ram) {
                        ram_misses++;
                    }
                }
                const uint8_t mode = admit_ram ? 2 : (pi >= 0 && cold_budget[pi] > 0 ? 1 : 0);
                if (mode == 1) {
                    cold_budget[pi]--;
                }
                queue_direct(r.dst, r.offs, r.src, r.size, mode);
            }
        }
    }

    size_t dispatch_window(ggml_backend_t backend, stage & st, size_t n_disp, size_t limit) {
        size_t dispatched = 0;
        while (ok && n_disp < limit) {
            const size_t  slot_idx = (st.next + n_disp) % st.slots.size();
            const size_t  grp_idx  = slot_idx / event_group_size;
            event_group & grp      = st.groups[grp_idx];
            if (grp.busy) {
                if (grp.event) {
                    ggml_backend_event_synchronize(grp.event);
                } else {
                    ggml_backend_synchronize(backend);
                }
                grp.busy = false;
            }
            pieces[n_disp].buf = st.slots[slot_idx].data;
            n_disp++;
            dispatched++;
        }
        if (dispatched > 0) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                n_ready = n_disp;
            }
            cv_work.notify_all();
        }
        return n_disp;
    }

    static bool backend_supports_direct_rebar_set(ggml_backend_t backend) {
        const char * name = ggml_backend_name(backend);
        return name != nullptr && std::strncmp(name, "Vulkan", 6) == 0;
    }

    void begin_upload(ggml_backend_t backend, const std::vector<range> & ranges, bool admit_ram, bool backend_synced) {
        abort_pending();
        const bool direct_set = backend_supports_direct_rebar_set(backend);
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            pieces.clear();
            ram_copies.clear();
            for (const range & r : ranges) {
                ram_copies.push_back({ r.dst, r.offs, r.src, r.size });
            }
            pending_active     = true;
            pending_direct_set = direct_set;
            pending_backend    = backend;
            pending_n_disp     = 0;
            return;
        }
        stage & st = it->second;
        if (backend_synced) {
            st.needs_sync = false;
        }
        prepare_ranges(ranges, admit_ram);
        if (direct_set) {
            for (piece & p : pieces) {
                p.direct_set = true;
            }
        }
        pending_active     = true;
        pending_direct_set = direct_set;
        pending_backend    = backend;
        pending_n_disp     = 0;
        if (prof_enabled) {
            prof_pref_calls++;
            if (!pieces.empty()) {
                prof_pref_nvme++;
            }
        }
        if (pieces.empty()) {
            return;
        }
        if (st.needs_sync) {
            ggml_backend_synchronize(backend);
            st.needs_sync = false;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }
        pending_n_disp = dispatch_window(backend, st, 0, std::min(pieces.size(), st.slots.size()));
    }

    void finish_upload(ggml_backend_t backend) {
        if (!pending_active) {
            return;
        }
        GGML_ASSERT(pending_backend == backend);
        using steady_clock = std::chrono::steady_clock;
        const bool direct_set = pending_direct_set;

        if (!ram_copies.empty()) {
            steady_clock::time_point t0;
            if (prof_enabled) {
                t0 = steady_clock::now();
            }
            for (const ram_copy & rc : ram_copies) {
                if (direct_set) {
                    // Direct host-coherent ReBAR write straight to static VRAM banks while Split A runs on compute_queue.
                    ggml_backend_tensor_set(rc.dst, rc.src, rc.dst_offs, rc.size);
                } else {
                    ggml_backend_tensor_set_async(backend, rc.dst, rc.src, rc.dst_offs, rc.size);
                }
            }
            if (prof_enabled) {
                prof_ram_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t0).count();
            }
        }

        if (pieces.empty()) {
            pending_active  = false;
            pending_backend = nullptr;
            pending_n_disp  = 0;
            return;
        }

        const auto it = stages.find(backend);
        GGML_ASSERT(it != stages.end());
        stage & st = it->second;

        size_t     n_disp        = pending_n_disp;
        const bool single_window = pieces.size() <= st.slots.size();
        bool       group_used    = false;
        bool       any_slot_used = false;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (i > 0 && (i % event_group_size) == 0 && !single_window) {
                const size_t disp_limit = std::min(pieces.size(), (i / event_group_size) * event_group_size + st.slots.size());
                n_disp = dispatch_window(backend, st, n_disp, disp_limit);
                group_used = false;
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                steady_clock::time_point tw0;
                if (prof_enabled) {
                    tw0 = steady_clock::now();
                }
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
                if (prof_enabled) {
                    prof_nvme_wait_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - tw0).count();
                }
            }
            steady_clock::time_point tu0;
            if (prof_enabled) {
                tu0 = steady_clock::now();
            }
            if (p.buf != nullptr && state[i] == 1) {
                if (!p.direct_set) {
                    ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                    group_used    = true;
                    any_slot_used = true;
                }
                bytes += p.n;
                if (p.admit_ram == 2) {
                    ram_insert(p.src, p.buf + p.skew, p.n, true);
                } else if (p.admit_ram == 1) {
                    ram_insert(p.src, p.buf + p.skew, p.n, false);
                }
            } else {
                if (direct_set) {
                    ggml_backend_tensor_set(p.dst, p.src, p.dst_offs, p.n);
                } else {
                    ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
                }
            }

            if (!direct_set && !single_window && ((i + 1) % event_group_size == 0 || i + 1 == pieces.size()) && group_used) {
                const size_t  grp_idx = ((st.next + i) % st.slots.size()) / event_group_size;
                event_group & grp     = st.groups[grp_idx];
                if (grp.event) {
                    ggml_backend_event_record(grp.event, backend);
                }
                grp.busy   = true;
                group_used = false;
            }
            if (prof_enabled) {
                prof_nvme_up_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - tu0).count();
            }
        }

        if (!direct_set && single_window && any_slot_used) {
            st.needs_sync = true;
        }
        const size_t used_groups = (n_disp + event_group_size - 1) / event_group_size;
        st.next                  = (st.next + used_groups * event_group_size) % st.slots.size();
        pending_active           = false;
        pending_backend          = nullptr;
        pending_n_disp           = 0;
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges, bool admit_ram = false) {
        abort_pending();
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;
        using steady_clock = std::chrono::steady_clock;

        prepare_ranges(ranges, admit_ram);

        if (pieces.empty()) {
            steady_clock::time_point t0;
            if (prof_enabled && admit_ram) {
                t0 = steady_clock::now();
            }
            for (const ram_copy & rc : ram_copies) {
                ggml_backend_tensor_set_async(backend, rc.dst, rc.src, rc.dst_offs, rc.size);
            }
            if (prof_enabled && admit_ram) {
                prof_ram_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t0).count();
            }
            return;
        }
        if (st.needs_sync) {
            ggml_backend_synchronize(backend);
            st.needs_sync = false;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // pre-dispatch the initial window of direct I/O pieces before uploading Tier-2 RAM hits so NVMe reads overlap with PCIe uploads
        size_t n_disp = dispatch_window(backend, st, 0, std::min(pieces.size(), st.slots.size()));

        if (!ram_copies.empty()) {
            steady_clock::time_point t0;
            if (prof_enabled && admit_ram) {
                t0 = steady_clock::now();
            }
            for (const ram_copy & rc : ram_copies) {
                ggml_backend_tensor_set_async(backend, rc.dst, rc.src, rc.dst_offs, rc.size);
            }
            if (prof_enabled && admit_ram) {
                prof_ram_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t0).count();
            }
        }

        // keep up to n_slots reads in flight; synchronize and record events per 8-slot (16 MiB) quarter-ring group
        bool group_used = false;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (i > 0 && (i % event_group_size) == 0) {
                const size_t disp_limit = std::min(pieces.size(), (i / event_group_size) * event_group_size + st.slots.size());
                n_disp = dispatch_window(backend, st, n_disp, disp_limit);
                group_used = false;
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                steady_clock::time_point tw0;
                if (prof_enabled && admit_ram) {
                    tw0 = steady_clock::now();
                }
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
                if (prof_enabled && admit_ram) {
                    prof_nvme_wait_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - tw0).count();
                }
            }
            steady_clock::time_point tu0;
            if (prof_enabled && admit_ram) {
                tu0 = steady_clock::now();
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                group_used = true;
                bytes += p.n;
                if (p.admit_ram == 2) {
                    ram_insert(p.src, p.buf + p.skew, p.n, true);
                } else if (p.admit_ram == 1) {
                    ram_insert(p.src, p.buf + p.skew, p.n, false);
                }
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }

            if (((i + 1) % event_group_size == 0 || i + 1 == pieces.size()) && group_used) {
                const size_t grp_idx = ((st.next + i) % st.slots.size()) / event_group_size;
                event_group & grp    = st.groups[grp_idx];
                if (grp.event) {
                    ggml_backend_event_record(grp.event, backend);
                }
                grp.busy   = true;
                group_used = false;
            }
            if (prof_enabled && admit_ram) {
                prof_nvme_up_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - tu0).count();
            }
        }

        const size_t used_groups = (n_disp + event_group_size - 1) / event_group_size;
        st.next = (st.next + used_groups * event_group_size) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // the group that a device caches in its compute buffer
    struct borrowed {
        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t buf      = nullptr;
        const void *          data     = nullptr;
        size_t                buf_size = 0;
        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t   n_bytes = 0;
        uint64_t buf_gen = UINT64_MAX;
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    enum layer_map_kind : uint8_t {
        MAP_SLOT     = 0,
        MAP_PREFETCH = 1,
        MAP_COMMIT   = 2,
    };

    struct layer_map_entry {
        int32_t il;
        bool    has_cpu;
        uint8_t kind;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        ggml_tensor * slot_map_dev   = nullptr; // I32 [1, n_expert] in device weights buffer (for early-prefetch Split B)
        ggml_tensor * prefetch_token = nullptr; // I32 [1, n_expert] host weight trigger for Split A prefetch
        ggml_tensor * commit_token   = nullptr; // I32 [1, n_expert] host weight trigger for Split B commit
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;
    int32_t n_embd = 0;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, layer_map_entry> layer_of; // slot/prefetch/commit map -> layer

    bool early_prefetch = false;

    struct pending_prefetch_state {
        bool           active      = false;
        int32_t        il          = -1;
        ggml_backend_t backend     = nullptr;
        size_t         n_hit       = 0;
        size_t         n_fills     = 0;
        size_t         n_cpu       = 0;
        size_t         n_ids       = 0;
        size_t         bytes       = 0;
        bool           used_reader = false;
        std::vector<moe_cache_reader::range> direct_uploads;
    } pending_pref;

    struct profile_stats {
        bool     enabled      = false;
        uint64_t calls_normal = 0;
        uint64_t calls_stage1 = 0;
        uint64_t calls_stage2 = 0;
        uint64_t sync_ns      = 0;
        uint64_t plan_ns      = 0;
        uint64_t upload_ns    = 0;
        uint64_t stage1_ns    = 0;
        uint64_t stage2_ns    = 0;
        uint64_t slot_map_ns  = 0;
    } prof;

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // the CPU share of the lookups within the graph: the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;
        };

        bool    ok = false;
        int32_t id = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        size_t    size       = 0;
        size_t    off_result = 0;

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
    } hp;

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // LLAMA_MOE_CACHE_HTRACE: selected experts + symmetric int8 pre-MoE hidden states (MCH1)
    FILE *                htrace = nullptr;
    std::vector<float>    htrace_h_f32;
    std::vector<uint16_t> htrace_ids_u16;
    std::vector<uint16_t> htrace_scales_f16;
    std::vector<int8_t>   htrace_h_i8;
    size_t                htrace_records = 0;
    size_t                htrace_tokens  = 0;
    bool                  htrace_warned  = false;

    // SPEC-10 Stage B: context-aware EMA(h_L) eviction head
    moe_cache_evict evict;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<llama_moe_cache_scales> scale_banks;
        };

        borrow_input(impl * cache, ggml_backend_sched_t sched, bool reserve_only) :
            cache(cache),
            sched(sched),
            reserve_only(reserve_only),
            devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // the borrowed groups do not change after the first llama_context::sched_reserve
        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        ggml_backend_sched_t      sched        = nullptr;
        bool                      reserve_only = false;
        std::vector<device_banks> devs;
    };

    bool warmup_done = false; // set once, so re-reserves do not refill the cache

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches

    int32_t n_layer_main = 0;                     // without the nextn layers

    impl(const llama_model &                             model,
         bool                                            no_alloc,
         const std::vector<ggml_backend_t> &             backends,
         const std::vector<ggml_backend_buffer_type_t> & bufts,
         size_t                                          size,
         float                                           cpu_share) :
        n_expert_used(model.hparams.n_expert_used_max()),
        n_embd((int32_t) model.hparams.n_embd),
        layers(model.layers.size()),
        cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
        n_layer_main((int32_t) model.hparams.n_layer()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // the largest ubatch that no device offloads from the host experts
        borrow_n_tokens = (uint32_t) max_batch;
        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
        struct physical_owner {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            std::vector<llama_moe_cache_scales> scales;
        };
        std::unordered_map<const ggml_tensor *, std::vector<physical_owner>> phys_owners;

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }

            auto & owners = phys_owners[experts[0]];
            const auto it_owner = std::find_if(owners.begin(), owners.end(), [&](const physical_owner & owner) {
                return owner.id == id && owner.experts == experts && owner.scales == scales;
            });
            if (it_owner != owners.end()) {
                layers[il].phys_il = it_owner->il;
                continue;
            }

            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }

            layers[il].phys_il = (int32_t) il;
            owners.push_back({ (int32_t) il, id, experts, scales });
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) +
                    (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
                it->host_bytes += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        // the CPU share reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, the CPU share of the misses is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_HTRACE"); path != nullptr && *path != '\0') {
            htrace = fopen(path, "wb");
            if (htrace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache hidden-state trace ") + path);
            }
            write_htrace_header(split_sum);
            LLAMA_LOG_INFO("%s: recording MCH1 int8 hidden-state + routing trace to %s (n_embd=%d)\n", __func__, path,
                           n_embd);
        }
        if (const char * path = getenv("LLAMA_MOE_CACHE_EVICT_WEIGHTS"); path != nullptr && *path != '\0') {
            evict.load(path, (int32_t) model.layers.size(), n_embd, (int32_t) model.hparams.n_expert);
        }
        early_prefetch = llama_moe_cache::early_prefetch_enabled();
        if (const char * env_prof = getenv("LLAMA_MOE_CACHE_PROFILE"); env_prof != nullptr && *env_prof != '\0') {
            prof.enabled = atoi(env_prof) != 0;
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with Hadamard-folded experts,
        // and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        bool in_graph = trace == nullptr && htrace == nullptr && !evict.enabled && model.hdmd.rot.empty() &&
                        (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            g.lru.attach_evict(&evict);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (early_prefetch ? g.layers.size() : 0);
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 3 : 1) + (early_prefetch ? 2 : 0)); // slot maps, CPU map, and early-prefetch triggers
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false, MAP_SLOT };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (early_prefetch) {
                    l.slot_map_dev = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_dev, "moe_cache.slot_map_dev-%d", il);
                    const size_t dev_align = ggml_backend_buft_get_alignment(devices[g.id].buft);
                    devices[g.id].buf_size += GGML_PAD(ggml_nbytes(l.slot_map_dev), dev_align);

                    l.prefetch_token = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.prefetch_token, "moe_cache.prefetch-%d", il);
                    layer_of[l.prefetch_token] = { il, false, MAP_PREFETCH };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.prefetch_token), alignment_host);

                    l.commit_token = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.commit_token, "moe_cache.commit-%d", il);
                    layer_of[l.commit_token] = { il, false, MAP_COMMIT };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.commit_token), alignment_host);
                }
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true, MAP_SLOT };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (const group & g : groups) {
                set_unit_input_scales(g);
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // with a CPU share, the device leaves misses to the host part
        if (in_graph && n_zero > 0) {
            in_graph = init_host_part(no_alloc);
        }

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
                layers[il].ig             = layers[pil].ig;
                layers[il].slot_map       = layers[pil].slot_map;
                layers[il].slot_map_cpu   = layers[pil].slot_map_cpu;
                layers[il].cpu_map        = layers[pil].cpu_map;
                layers[il].slot_map_dev   = layers[pil].slot_map_dev;
                layers[il].prefetch_token = layers[pil].prefetch_token;
                layers[il].commit_token   = layers[pil].commit_token;
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0 || !g.host) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    std::vector<moe_cache_reader::ram_size_spec> ram_specs;
                    for (const group & g : groups) {
                        if (g.n_slots == 0) {
                            continue;
                        }
                        const size_t n_exp_total = g.layers.size() * (size_t) g.ref[0]->ne[2];
                        for (const ggml_tensor * t : g.ref) {
                            ram_specs.push_back({ (size_t) t->nb[2], n_exp_total * (size_t) t->nb[2] });
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends, ram_specs);
                    if (reader->stages.empty()) {
                        reader.reset();
                    } else {
                        reader->prof_enabled = prof.enabled;
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // the fill within the graph reads the data of the host experts
            if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            init_dev((int32_t) ig, no_alloc);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    // MCH1 hidden-state + routing trace format (little endian):
    //   "MCH1", u32 n_layer, u32 n_expert_used, u32 n_embd, u32 n_group,
    //   group descriptors (identical to MCT1),
    //   then per lookup record:
    //     i32 il, i32 n_tokens, i32 n_used, i32 n_embd,
    //     u16 ids[n_tokens * n_used], u16 scales_f16[n_tokens], i8 hidden_i8[n_tokens * n_embd]
    void write_htrace_header(double split_sum) {
        auto u32 = [&](uint32_t v) {
            fwrite(&v, sizeof(v), 1, htrace);
        };
        auto u64 = [&](uint64_t v) {
            fwrite(&v, sizeof(v), 1, htrace);
        };
        auto f64 = [&](double v) {
            fwrite(&v, sizeof(v), 1, htrace);
        };
        fwrite("MCH1", 1, 4, htrace);
        u32((uint32_t) layers.size());
        u32((uint32_t) n_expert_used);
        u32((uint32_t) n_embd);
        u32((uint32_t) groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32((uint32_t) g.id);
            u32((uint32_t) g.ref[0]->ne[2]);
            u32((uint32_t) g.layers.size());
            for (int32_t il : g.layers) {
                u32((uint32_t) il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32((uint32_t) g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    // locate pre-MoE hidden input tensor h_L ([n_embd, 1, n_tokens] F32) consumed by the first MUL_MAT_ID using lookup
    const ggml_tensor * find_moe_hidden_input(ggml_backend_t      backend,
                                              const ggml_tensor * lookup,
                                              ggml_cgraph *       graph,
                                              int64_t             n_tokens) const {
        if (n_embd <= 0 || n_tokens <= 0) {
            return nullptr;
        }
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op != GGML_OP_MUL_MAT_ID || node->src[1] == nullptr || node->src[2] == nullptr) {
                continue;
            }
            const ggml_tensor * id_src = node->src[2];
            while (id_src->view_src != nullptr) {
                id_src = id_src->view_src;
            }
            if (id_src != lookup) {
                continue;
            }
            const ggml_tensor * h_in = node->src[1];
            if (h_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(h_in) || h_in->ne[0] != n_embd ||
                ggml_nelements(h_in) != n_tokens * n_embd || h_in->buffer == nullptr ||
                !ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(h_in->buffer))) {
                return nullptr;
            }
            // ensure the underlying data was produced before this split (skip models with in-split weight_before_ffn)
            for (const ggml_tensor * t = h_in; t != nullptr; t = t->view_src) {
                if (t->view_src != nullptr) {
                    continue;
                }
                for (int j = 0; j < n_nodes; ++j) {
                    if (ggml_graph_node(graph, j) == t) {
                        return nullptr;
                    }
                }
            }
            return h_in;
        }
        return nullptr;
    }

    void write_htrace(int32_t il, int64_t n_tokens, int32_t n_used) {
        const size_t n_ids = ids.size();
        htrace_ids_u16.resize(n_ids);
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] <= 65535);
            htrace_ids_u16[i] = (uint16_t) ids[i];
        }

        htrace_scales_f16.resize((size_t) n_tokens);
        htrace_h_i8.resize((size_t) n_tokens * (size_t) n_embd);

        const auto * f16_traits = ggml_get_type_traits(GGML_TYPE_F16);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * row  = htrace_h_f32.data() + t * n_embd;
            float         amax = 0.0f;
            for (int32_t d = 0; d < n_embd; ++d) {
                const float a = std::fabs(row[d]);
                if (a > amax) {
                    amax = a;
                }
            }
            int8_t * qrow = htrace_h_i8.data() + t * n_embd;
            if (amax == 0.0f || !std::isfinite(amax)) {
                htrace_scales_f16[t] = 0;
                std::memset(qrow, 0, (size_t) n_embd);
                continue;
            }
            const float raw_scale = amax / 127.0f;
            uint16_t    scale_u16 = 0;
            f16_traits->from_float_ref(&raw_scale, &scale_u16, 1);
            float q_scale = 0.0f;
            f16_traits->to_float(&scale_u16, &q_scale, 1);
            if (q_scale <= 0.0f) {
                htrace_scales_f16[t] = 0;
                std::memset(qrow, 0, (size_t) n_embd);
                continue;
            }
            htrace_scales_f16[t]  = scale_u16;
            const float inv_scale = 1.0f / q_scale;
            for (int32_t d = 0; d < n_embd; ++d) {
                const float v = std::lround(row[d] * inv_scale);
                qrow[d]       = (int8_t) std::clamp(v, -127.0f, 127.0f);
            }
        }

        const int32_t rec[4] = { il, (int32_t) n_tokens, n_used, n_embd };
        fwrite(rec, sizeof(int32_t), 4, htrace);
        fwrite(htrace_ids_u16.data(), sizeof(uint16_t), n_ids, htrace);
        fwrite(htrace_scales_f16.data(), sizeof(uint16_t), (size_t) n_tokens, htrace);
        fwrite(htrace_h_i8.data(), sizeof(int8_t), (size_t) n_tokens * (size_t) n_embd, htrace);
        htrace_records++;
        if (il == groups[0].layers.front()) {
            htrace_tokens += (size_t) n_tokens;
        }
    }

    ~impl() {
        if (reader) {
            reader->abort_pending();
        }
        // the device is done after the downloads, also with the calls of serve()
        for (group & g : groups) {
            download(g);
        }
        hp.backend.reset();
        if (hp.threadpool != nullptr) {
            hp.threadpool_free(hp.threadpool);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
        if (htrace != nullptr) {
            LLAMA_LOG_INFO("llama_moe_cache: htrace: wrote %zu records (%zu first-layer tokens)\n", htrace_records,
                           htrace_tokens);
            fclose(htrace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // share: once the cache is full, the device leaves the CPU share of the misses to the host as moe_cache_lru::plan does: they get zero slots,
    //        are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay, g.dev.carry };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, share ? 8 : 7, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        if (share) {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
        }
        return res;
    }

    // the device copies the misses left to the host, the selected experts and the input of the experts to the host memory, then calls serve() for p
    // the result is the number of experts of host_ids, a node that takes it follows the return of serve()
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, const host_part::part * p) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        return res;
    }

    // experts plus the rows of the experts of host_ids that serve() left in the host memory, in place
    // the other arguments of the call are passed along, so that they are not overwritten before serve() has them
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    // the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
    bool init_host_part(bool no_alloc) {
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            if (id >= 0 && g.id != id) {
                return false;
            }
            id = g.id;
        }
        if (id < 0) {
            return false;
        }
        ggml_backend_t backend = devices[id].backend;
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (buft_host == nullptr || cpu_reg == nullptr) {
            return false;
        }
        hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
        hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
        hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
        hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
        if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
            return false;
        }

        int64_t n_in  = 0;
        int64_t n_out = 0;
        for (const layer & l : layers) {
            if (l.ig >= 0) {
                n_in  = std::max(n_in,  l.experts.front()->ne[0]);
                n_out = std::max(n_out, l.experts.back()->ne[1]);
            }
        }

        // the count, then from byte 64 on the misses left to the host, the selected experts and the input of a layer, then the result
        const size_t size_ids = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
        hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64);
        hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

        if (!no_alloc) {
            hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
            hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
            if (!hp.buf || !hp.backend) {
                hp.buf.reset();
                hp.backend.reset();
                return false;
            }
            hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
            memset(hp.base, 0, hp.size);
            hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
        }

        // the device must run the two ops with this host memory
        ggml_init_params params = {
            /*.mem_size   =*/ 8*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
        ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
        ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
        ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr) : nullptr;
        if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input))) {
            hp.buf_cpu.reset();
            hp.buf.reset();
            hp.backend.reset();
            hp.base = nullptr;
            return false;
        }

        hp.parts.resize(layers.size()*max_in_graph);
        hp.scratch.resize(max_in_graph);
        hp.id = id;
        hp.ok = true;
        return true;
    }

    // the threads of the context for a graph of n_tokens tokens, as llama_context::graph_compute picks them
    static int32_t host_threads(const llama_cparams & cparams, int64_t n_tokens) {
        return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
    }

    // true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
    // with all the CPUs in use by the threads of the context, that thread would slow them down a lot
    static bool host_threads_spare(const llama_cparams & cparams, int64_t n_tokens) {
        return host_threads(cparams, n_tokens) + 2 <= (int32_t) std::thread::hardware_concurrency();
    }

    // the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
    // its inputs are the arguments of the call in the host memory, and its result is where the device reads it
    // nullptr if the chain reads a tensor that is not in host memory
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            llama_moe_cache_build_experts_t build, void * user_data) {
        const int64_t n_tokens = selected->ne[1];
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
        auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
        if (res) {
            return res->graph != nullptr ? res.get() : nullptr;
        }
        res = std::make_unique<host_part::part>();

        // placeholders for the arguments, in the order of build_host_call
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_sel   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_input = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
        ggml_tensor * t_res   = build(t_input, t_sel, t_ids, false, user_data);

        // the nodes of the chain
        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_res };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t == nullptr || !seen.insert(t).second) {
                continue;
            }
            stack.push_back(t->view_src);
            stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
        }
        const size_t n_nodes = seen.size() + 4;

        ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx = ctx_ptr.get();
        if (ctx == nullptr) {
            return nullptr;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
        size_t offset = 64;
        for (ggml_tensor * t : { t_ids, t_sel, t_input }) {
            ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
            if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            offset += GGML_PAD(ggml_nbytes(arg), 64);
            map[t] = arg;
        }

        ggml_tensor * out = llama_moe_cache_copy_graph(ctx, t_res, map);
        if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) || ggml_nrows(out) != ggml_nelements(selected) ||
                hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(graph, out);

        // the other nodes share the scratch memory of the parts for this number of tokens
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data == nullptr && t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
        ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
        if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
            ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
            own.reset(ggml_backend_buft_alloc_buffer(buft, size));
            buf = own.get();
            if (buf == nullptr) {
                return nullptr;
            }
        }
        size_t used = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data != nullptr) {
                continue;
            }
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
            } else {
                if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                used += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }

        res->cache    = this;
        res->ctx      = std::move(ctx_ptr);
        res->n_ids    = ggml_nelements(selected);
        res->n_result = ggml_nelements(out);
        res->graph    = graph;
        return res.get();
    }

    // called by the device backend for a build_host_call
    static void serve_fn(void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->serve(*p);
    }

    void serve(const host_part::part & p) {
        int32_t count;
        memcpy(&count, hp.base, sizeof(count));
        if (count == 0) {
            return;
        }

        // the misses, each counts once
        const int32_t * host_ids = (const int32_t *) (hp.base + 64);
        size_t n_miss = 0;
        for (int64_t i = 0; i < p.n_ids; ++i) {
            n_miss += host_ids[i] >= 0 && std::find(host_ids, host_ids + i, host_ids[i]) == host_ids + i;
        }
        hp.n_cpu.fetch_add(n_miss);

        const int32_t n_threads = hp.n_threads_next.load();
        if (n_threads != hp.n_threads) {
            if (n_threads > hp.n_threads_tp) {
                ggml_threadpool_t old = hp.threadpool;
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
                hp.threadpool   = hp.threadpool_new(&tpp);
                hp.n_threads_tp = n_threads;
                hp.set_threadpool(hp.backend.get(), hp.threadpool);
                if (old != nullptr) {
                    hp.threadpool_free(old);
                }
            }
            hp.set_n_threads(hp.backend.get(), n_threads);
            hp.n_threads = n_threads;
        }

        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
            // the device adds the result in any case
            if (!hp.failed.exchange(true)) {
                LLAMA_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
            }
            float * result = (float *) (hp.base + hp.off_result);
            std::fill(result, result + p.n_result, NAN);
        }
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors) {
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr res(ggml_init(params));
        if (!res) {
            throw std::runtime_error("failed to create the MoE cache context");
        }
        return res;
    }

    // the state of group ig on the device, if the device can look up and fill the group within the graph
    void init_dev(int32_t ig, bool no_alloc) {
        group & g = groups[ig];
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_layer  = layers.size();
        const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
        ggml_context * ctx = (g.dev.ctx = init_ctx(7)).get();
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
        for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
            ggml_format_name(t, "moe_cache.%d.%s", ig, name);
        }
        if (hp.ok) {
            g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer);
            ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
        }
        if (!supports_in_graph(g)) {
            g.dev = {};
            return;
        }
        device & d = devices[g.id];
        g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
        g.dev.ok  = true;
        if (no_alloc) {
            d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
        } else {
            ggml_backend_buffer_clear(g.dev.buf.get(), 0);
            d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
            const std::vector<float> tables = moe_cache_lru::device_tables();
            ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
        }
        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
        int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(max_in_graph, borrow_n_tokens) : max_in_graph;
        if (g.n_slots < n_expert) {
            n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
        }
        LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s\n", __func__, g.layers.size(), (int) n_max,
            g.dev.carry != nullptr ? ", the CPU computes its share of the misses while the graph runs if the threads leave 2 CPUs free" : "");
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 5;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                // experts either sit in a pinned host buffer, or in mmap'd memory pinned here at load
                if ((ggml_backend_buffer_get_type(w->buffer) != buft_host && !pins.has(w)) ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
            if (g.dev.carry != nullptr) {
                std::vector<int32_t> carry(layers.size(), 0);
                for (int32_t il : g.layers) {
                    carry[il] = (int32_t) layers[il].cpu_acc;
                }
                ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            }

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;
        if (lru.evict_enabled) {
            lru.sync_all_slots();
        }

        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(layers.size());
            ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            for (int32_t il : g.layers) {
                layers[il].cpu_acc = (uint32_t) carry[il];
            }
        }

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;

        // the device counts the misses that it copied, the host part the others
        const size_t n_cpu = hp.n_cpu.exchange(0);
        stats_small.misses += n_cpu;
        stats_small.cpu    += n_cpu;

        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool spare = false; // host_threads_spare when the graph was built
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) &&
            (grp.dev.carry == nullptr || host_threads_spare(g.cparams, n_tokens));
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        if (offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    int64_t cached_run_len(ggml_backend_t backend, const ggml_tensor * w, int64_t e, int64_t last) const {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group &   g = groups[layers[b.il].ig];
        if (is_borrowed(layers[b.il].ig)) {
            return 0;
        }
        if (g.dev.dev_newer) {
            return 0;
        }

        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }
        return n;
    }

    void reset_evict_ema() {
        if (!evict.enabled || !evict.ema_any_active) {
            return;
        }
        evict.reset_ema();
        for (group & g : groups) {
            g.lru.sync_all_slots();
        }
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        if (evict.ema_any_active) {
            reset_evict_ema();
        }
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];
        // the large ubatches overwrite the borrowed banks
        if (is_borrowed(layers[b.il].ig)) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        using steady_clock = std::chrono::steady_clock;
        const int32_t il      = it->second.il;
        const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
        const bool    has_cpu = it->second.has_cpu;
        const uint8_t kind    = it->second.kind;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // Stage 2 of early-router prefetch: runs while Split A (attention/GDP + shared FFN) executes on GPU.
        // Only writes to static weights buffer d.buf (banks + slot_map_dev), never touching compute-buffer dst.
        if (kind == MAP_COMMIT) {
            steady_clock::time_point t_s2;
            if (prof.enabled) {
                t_s2 = steady_clock::now();
                prof.calls_stage2++;
            }
            GGML_ASSERT(pending_pref.active && pending_pref.il == il && pending_pref.backend == backend);
            const bool direct_set = moe_cache_reader::backend_supports_direct_rebar_set(backend);
            if (pending_pref.used_reader && reader) {
                reader->finish_upload(backend);
            } else {
                for (const auto & r : pending_pref.direct_uploads) {
                    if (direct_set) {
                        ggml_backend_tensor_set(r.dst, r.src, r.offs, r.size);
                    } else {
                        ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                    }
                }
                pending_pref.direct_uploads.clear();
            }
            steady_clock::time_point t_sm;
            if (prof.enabled) {
                t_sm = steady_clock::now();
            }
            GGML_ASSERT(l.slot_map_dev != nullptr);
            if (direct_set) {
                ggml_backend_tensor_set(l.slot_map_dev, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            } else {
                ggml_backend_tensor_set_async(backend, l.slot_map_dev, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            }
            if (prof.enabled) {
                const auto now = steady_clock::now();
                prof.slot_map_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_sm).count();
                prof.stage2_ns   += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_s2).count();
            }

            stats & st = pending_pref.n_ids <= (size_t) 8*n_expert_used ? stats_small : stats_large;
            st.hits   += pending_pref.n_hit;
            st.misses += pending_pref.n_fills + pending_pref.n_cpu;
            st.cpu    += pending_pref.n_cpu;
            st.bytes  += pending_pref.bytes;

            pending_pref.active = false;
            return true;
        }

        // Clean up any abandoned prefetch before starting a new lookup/prefetch.
        if (pending_pref.active) {
            if (reader) {
                reader->abort_pending();
            }
            pending_pref.direct_uploads.clear();
            pending_pref.active = false;
        }

        steady_clock::time_point t_start;
        if (prof.enabled) {
            t_start = steady_clock::now();
            if (kind == MAP_PREFETCH) {
                prof.calls_stage1++;
            } else {
                prof.calls_normal++;
            }
        }

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));

        const bool          do_evict_refresh = kind == MAP_SLOT && evict.enabled && n_tokens <= max_in_graph && evict.should_refresh(il);
        const ggml_tensor * h_in             = nullptr;
        if (kind == MAP_SLOT && (htrace != nullptr || do_evict_refresh)) {
            h_in = find_moe_hidden_input(backend, lookup, graph, n_tokens);
            if (htrace != nullptr) {
                if (h_in != nullptr) {
                    htrace_h_f32.resize((size_t) n_tokens * (size_t) n_embd);
                    ggml_backend_tensor_get_async(backend, h_in, htrace_h_f32.data(), 0,
                                                  htrace_h_f32.size() * sizeof(float));
                } else if (!htrace_warned) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_HTRACE could not locate pre-MoE hidden input for layer %d\n",
                                   __func__, il);
                    htrace_warned = true;
                }
            } else if (do_evict_refresh) {
                if (h_in != nullptr) {
                    const size_t last_offs = (size_t) (n_tokens - 1) * (size_t) n_embd * sizeof(float);
                    ggml_backend_tensor_get_async(backend, h_in, evict.h_last_f32.data(), last_offs,
                                                  (size_t) n_embd * sizeof(float));
                } else if (!evict.warned_no_h_in) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_EVICT could not locate pre-MoE hidden input for layer %d\n",
                                   __func__, il);
                    evict.warned_no_h_in = true;
                }
            }
        }

        ggml_backend_synchronize(backend);
        steady_clock::time_point t_after_sync;
        if (prof.enabled) {
            t_after_sync = steady_clock::now();
            prof.sync_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_after_sync - t_start).count();
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }
        if (kind == MAP_SLOT && htrace != nullptr && h_in != nullptr) {
            write_htrace(il, n_tokens, n_used);
        }
        if (kind == MAP_SLOT && evict.enabled && n_tokens <= max_in_graph && il < evict.n_layers) {
            if (do_evict_refresh && h_in != nullptr) {
                const float * h_last = htrace != nullptr
                    ? (htrace_h_f32.data() + (size_t) (n_tokens - 1) * (size_t) n_embd)
                    : evict.h_last_f32.data();
                evict.update_layer(il, h_last, g.lru.clock[il] + n_tokens);
                g.lru.sync_layer_scales(il);
            }
            evict.layer_step[il]++;
            if (evict.first_tracked_layer < 0) {
                evict.first_tracked_layer = il;
            }
            if (il == evict.first_tracked_layer) {
                evict.n_decode_tok += (uint64_t) n_tokens;
            }
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }
        steady_clock::time_point t_after_plan;
        if (prof.enabled) {
            t_after_plan = steady_clock::now();
            prof.plan_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_after_plan - t_after_sync).count();
        }

        // Stage 1 of early-router prefetch: dispatch NVMe Direct I/O worker threads non-blocking and return immediately
        // so Split A (attention/GDP + shared FFN) starts executing on Vulkan0 while NVMe reads proceed in parallel.
        if (kind == MAP_PREFETCH) {
            size_t bytes = 0;
            uploads.clear();
            pending_pref.direct_uploads.clear();
            bool used_reader = false;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w           = l.experts[ip];
                ggml_tensor *       bank        = g.banks[ip];
                const size_t        expert_size = w->nb[2];
                const bool          use_reader  = reader && !pins.has(w);
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    const uint8_t * src_ptr = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src_ptr, n*expert_size, expert_size });
                        used_reader = true;
                    } else {
                        pending_pref.direct_uploads.push_back({ bank, fills[i].slot*expert_size, src_ptr, n*expert_size, expert_size });
                    }
                    bytes += n*expert_size;
                    i += n;
                }
            }
            if (used_reader && reader) {
                reader->begin_upload(backend, uploads, true, /*backend_synced=*/true);
                uploads.clear();
            } else if (reader) {
                // Keep reader slot sync flag accurate even when this layer had 0 fills
                const auto it_st = reader->stages.find(backend);
                if (it_st != reader->stages.end()) {
                    it_st->second.needs_sync = false;
                }
            }

            pending_pref.active      = true;
            pending_pref.il          = il;
            pending_pref.backend     = backend;
            pending_pref.n_hit       = n_hit;
            pending_pref.n_fills     = fills.size();
            pending_pref.n_cpu       = cpu.size();
            pending_pref.n_ids       = ids.size();
            pending_pref.bytes       = bytes;
            pending_pref.used_reader = used_reader;

            if (prof.enabled) {
                prof.stage1_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t_after_plan).count();
            }
            return true;
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size, expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads, true);
            uploads.clear();
        }
        steady_clock::time_point t_after_up;
        if (prof.enabled) {
            t_after_up = steady_clock::now();
            prof.upload_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_after_up - t_after_plan).count();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        if (prof.enabled) {
            prof.slot_map_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now() - t_after_up).count();
        }

        return true;
    }

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    // the devices that cache host experts, if their compute buffer has no size limit
    // with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
                continue;
            }
            if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
                if (!llama_moe_cache::borrow_vk_enabled()) {
                    LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n",
                                   __func__, ggml_backend_buft_name(devices[id].buft));
                    continue;
                }
                LLAMA_LOG_INFO(
                    "%s: %s: enabling compute-buffer borrowing via LLAMA_MOE_CACHE_BORROW_VK=1 (max_size = %.2f MiB)\n",
                    __func__, ggml_backend_buft_name(devices[id].buft),
                    ggml_backend_buft_get_max_size(devices[id].buft) / 1024.0 / 1024.0);
            }
            res.push_back(devices[id].backend);
        }
        return res;
    }

    // zero and unfilled slots keep a unit input scale: activations are divided by it
    static void set_unit_input_scales(const group & g) {
        for (const auto & banks : g.scale_banks) {
            if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
            }
        }
    }

    // point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
    void reset_layers(group & g, const std::vector<int32_t> & ils) {
        for (int32_t il : ils) {
            layer & l = layers[il];
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
            g.lru.slot_map[il] = slots;
            if (l.cpu_map != nullptr) {
                int32_t * cpu_map = (int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    cpu_map[e] = -1;
                }
            }
            l.cpu_experts.clear();
            l.cpu_acc = 0;
        }
    }

    // empty the slots of group g
    void reset_group(group & g) {
        g.lru.reset_slots(g.n_slots);
        reset_layers(g, g.layers);
    }

    // move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
    // as many layers move as keep the share of cached experts of both groups about the same
    // plan_only: only the size of the experts that would move is set
    void borrow_create(int32_t id, size_t size, bool plan_only) {
        const char * name = ggml_backend_buft_name(devices[id].buft);
        const size_t max_size = ggml_backend_buft_get_max_size(devices[id].buft);
        if (max_size != SIZE_MAX && size > max_size) {
            size = max_size;
        }
        // layers that share their experts (inkling2_loop, metis16) cannot be split
        auto shared = [&](const group & g) {
            return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
            });
        };
        // experts outside host memory need the regular cache for every ubatch
        int32_t igs = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }
        if (igs < 0) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
            return;
        }
        group & gs = groups[igs];

        // the main graph does not use the nextn layers
        const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
        const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

        // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
        size_t slot_bytes = 0;
        for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
            slot_bytes += gs.ref[ip]->nb[2] + (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
        }
        const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
        if (n_layers - n_keep < 1) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
            return;
        }
        const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
        const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
        // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
        const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
        if (n_fit < n_min || n_move < 1) {
            // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
            const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                    size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
            return;
        }
        const int32_t n_slots = std::min(n_fit, n_move*n_expert);
        devices[id].borrow.n_bytes = n_slots*slot_bytes;
        if (plan_only) {
            return;
        }

        group gb;
        gb.id         = id;
        gb.ref        = gs.ref;
        gb.scale_rows = gs.scale_rows;
        gb.n_slots    = n_slots;
        // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
        for (auto it = gs.layers.rbegin(); it != gs.layers.rend() && (int32_t) gb.layers.size() < n_move; ++it) {
            if (*it < n_layer_main) {
                gb.layers.insert(gb.layers.begin(), *it);
            }
        }
        gs.layers.erase(std::remove_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) {
            return std::find(gb.layers.begin(), gb.layers.end(), il) != gb.layers.end();
        }), gs.layers.end());
        // nothing is cached yet, else an eviction in the source could write the slot map of a moved layer (see plan)
        GGML_ASSERT(gs.lru.n_filled == 0 && !gs.dev.dev_newer);
        gb.lru.init(layers.size(), n_expert, gb.n_slots);
        gb.lru.attach_evict(&evict);

        const int32_t ib = (int32_t) groups.size();
        groups.push_back(std::move(gb));
        // the moved layers keep their bindings, get_experts gives them the banks of each graph
        for (int32_t il : groups[ib].layers) {
            layers[il].ig = ib;
        }
        // looped layers follow the layer that owns their experts
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
                layers[il].ig = ib;
            }
        }
        reset_layers(groups[ib], groups[ib].layers);
        devices[id].borrow.ig = ib;
        LLAMA_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
            name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
        // like the source, the moved layers are looked up within the graph, with their own state on the device
        // the device memory estimate (-fit) does not borrow, so without room for that state they are looked up on the host
        if (groups[igs].dev.ok) {
            try {
                init_dev(ib, false);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: %s: %s, the moved layers are looked up on the host\n", __func__, name, e.what());
                groups[ib].dev = {};
            }
        }
    }

    // once per context, before any graph is computed: the context does not create its scheduler again (see llama_context::sched_new)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only) {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it == devices.end()) {
            return;
        }
        const int32_t id = (int32_t) (it - devices.begin());
        GGML_ASSERT(devices[id].borrow.ig < 0);
        borrow_create(id, size, plan_only);
    }

    size_t borrow_size(ggml_backend_dev_t dev) const {
        size_t res = 0;
        for (const device & d : devices) {
            if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
                res += d.borrow.n_bytes;
            }
        }
        return res;
    }

    bool borrow_active() const {
        return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
    }

    // the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
    // as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
    void build_borrow(const llm_graph_context & g, bool decoder, bool reserve_only = false) {
        if (!reserve_only) {
            borrow_build = nullptr;
        }
        if (!borrow_active()) {
            return;
        }
        auto       inp   = std::make_unique<borrow_input>(this, g.sched, reserve_only);
        const bool small = decoder && !g.cparams.training && g.ubatch.n_tokens > 0 && g.ubatch.n_tokens <= borrow_n_tokens;
        for (size_t id = 0; id < devices.size() && small; ++id) {
            const int32_t ig = devices[id].borrow.ig;
            if (ig < 0) {
                continue;
            }
            const group & gb = groups[ig];
            ggml_backend_t backend = devices[id].backend;
            if (reserve_only) {
                ggml_backend_dev_t target_dev = ggml_backend_get_device(backend);
                backend                       = nullptr;
                const int n_backends          = ggml_backend_sched_get_n_backends(g.sched);
                for (int ib = 0; ib < n_backends; ++ib) {
                    ggml_backend_t cand = ggml_backend_sched_get_backend(g.sched, ib);
                    if (ggml_backend_get_device(cand) == target_dev) {
                        backend = cand;
                        break;
                    }
                }
                GGML_ASSERT(backend != nullptr);
            }
            auto add = [&](ggml_tensor * t) {
                ggml_set_output(t);
                ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
                ggml_build_forward_expand(g.gf, t);
                return t;
            };
            const int64_t n_total = gb.n_slots + n_zero + 1;
            for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
                const ggml_tensor * t = gb.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                inp->devs[id].banks.push_back(add(bank));
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const int64_t rows = gb.scale_rows[ip][k];
                    if (rows > 0) {
                        scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                        ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        add(scale_banks[k]);
                    }
                }
                inp->devs[id].scale_banks.push_back(scale_banks);
            }
        }
        const auto * added = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
        if (!reserve_only) {
            borrow_build = added;
        }
    }

    // before each compute: a graph without the banks of a device overwrites them, a graph with them may have to fill them again
    void borrow_prepare(const borrow_input & inp) {
        if (!inp.reserve_only) {
            borrow_build = nullptr;
        }
        const uint64_t gen = inp.sched != nullptr ? ggml_backend_sched_get_buffer_gen(inp.sched) : 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            borrowed & b = devices[id].borrow;
            if (b.ig < 0) {
                continue;
            }
            const auto & db = inp.devs[id];
            if (db.banks.empty()) {
                if (evict.ema_any_active) {
                    reset_evict_ema();
                }
                if (b.buf != nullptr) {
                    // drain any in-flight host-to-device upload into the borrowed banks before a large ubatch overwrites them
                    ggml_backend_synchronize(devices[id].backend);
                    b.buf     = nullptr;
                    b.buf_gen = UINT64_MAX;
                }
                continue;
            }
            group & g = groups[b.ig];
            const ggml_tensor * first = db.banks[0];
            GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

            const size_t buf_size = ggml_backend_buffer_get_size(first->buffer);
            const size_t offset =
                (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);

            if (inp.reserve_only) {
                // sched_child (MTP draft) small ubatch: keep offset 0 reserved without mutating bank state or triggering refills
                if (b.buf != nullptr) {
                    if (gen != b.buf_gen) {
                        ggml_backend_synchronize(devices[id].backend);
                        b.buf     = nullptr;
                        b.buf_gen = UINT64_MAX;
                    } else {
                        GGML_ASSERT(offset == 0);
                        GGML_ASSERT(first->buffer == b.buf && first->data == b.data && buf_size == b.buf_size);
                    }
                }
                continue;
            }

            // copy() uploads the misses to the banks of this graph
            g.banks       = db.banks;
            g.scale_banks = db.scale_banks;
            if (first->buffer == b.buf && first->data == b.data && buf_size == b.buf_size && gen == b.buf_gen) {
                continue;
            }
            // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
            const bool moved = b.buf != nullptr;

            // the previous graph may still be writing there
            ggml_backend_synchronize(devices[id].backend);

            // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
                for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                    if (scale_bank != nullptr) {
                        ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                    }
                }
            }
            set_unit_input_scales(g);
            // the use statistics of the experts stay (see reset_slots), so get those of the device first
            download(g);
            reset_group(g);
            // the next lookup within the graph uploads the empty slots (see upload)
            g.dev.host_newer = true;

            GGML_ASSERT(offset == 0);
            b.buf      = first->buffer;
            b.data     = first->data;
            b.buf_size = buf_size;
            b.buf_gen  = gen;
            devices[id].n_fill++;

            LLAMA_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu (gen=%llu)\n", __func__,
                            ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset,
                            (unsigned long long) gen);
            if (moved && !borrow_warned) {
                LLAMA_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), offset);
                borrow_warned = true;
            }
        }
    }

    // host-side only, with the upload paths of copy(), recording the LRU directly
    size_t warmup_group(int32_t ig) {
        group & g = groups[ig];
        const int32_t id = g.id;
        ggml_backend_t backend = devices[id].backend;
        const int32_t n_expert = g.ref[0]->ne[2];
        size_t group_bytes = 0;
        int32_t slot = 0;
        for (int32_t il : g.layers) {
            if (slot >= g.n_slots) {
                break;
            }
            layer & l = layers[il];
            const int32_t count = std::min<int32_t>(n_expert, g.n_slots - slot);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool use_reader = reader && !pins.has(w);
                if (!g.host) {
                    read_upload(w, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
                } else if (use_reader) {
                    uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w->data, (size_t) count*expert_size });
                    reader->upload(backend, uploads);
                    uploads.clear();
                } else {
                    ggml_backend_tensor_set_async(backend, bank, w->data, (size_t) slot*expert_size, (size_t) count*expert_size);
                }
                group_bytes += (size_t) count*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                        group_bytes += (size_t) count*scale_size;
                    }
                }
            }
            // one use per expert: crf = 1, class 0, without advancing the clocks
            for (int32_t e = 0; e < count; ++e) {
                const int32_t s = slot + e;
                const int32_t key = g.lru.make_key(il, e);
                g.lru.use(il, key);
                g.lru.key_of[s] = key;
                g.lru.slot_map[il][e] = s;
                g.lru.move(s, g.lru.class_of(key));
                g.lru.n_filled++;
            }
            slot += count;
        }
        if (g.lru.evict_enabled) {
            g.lru.sync_all_slots();
        }
        ggml_backend_synchronize(backend);
        g.dev.host_newer = true;
        return group_bytes;
    }

    void warmup() {
        if (warmup_done) {
            return;
        }
        warmup_done = true;
        const char * env_warmup = getenv("LLAMA_MOE_CACHE_WARMUP");
        if (env_warmup != nullptr && *env_warmup != '\0' && atoi(env_warmup) == 0) {
            LLAMA_LOG_INFO("%s: disabled by LLAMA_MOE_CACHE_WARMUP=0\n", __func__);
            return;
        }
        if (groups.empty()) {
            return;
        }
        const int64_t t_all = ggml_time_us();
        size_t total_bytes = 0;
        int32_t n_slots_total = 0;
        int32_t n_slots_populated = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: no slots\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            n_slots_total += g.n_slots;
            if (is_borrowed((int32_t) ig)) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: borrowed, its banks exist only in small-ubatch graphs\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            if (g.lru.n_filled > 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: already filled (%d/%d slots)\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft), g.lru.n_filled, g.n_slots);
                continue;
            }
            total_bytes += warmup_group((int32_t) ig);
            n_slots_populated += g.lru.n_filled;
        }
        if (n_slots_total > 0) {
            LLAMA_LOG_INFO("%s: populated %d/%d MoE cache slots, %.2f GiB in %.2f s\n",
                __func__, n_slots_populated, n_slots_total, total_bytes/1024.0/1024.0/1024.0, (ggml_time_us() - t_all)/1000000.0);
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
            if (reader->ram_enabled()) {
                const size_t total_ram = reader->ram_hits + reader->ram_misses;
                const double hit_pct   = total_ram > 0 ? 100.0 * (double) reader->ram_hits / (double) total_ram : 0.0;
                LLAMA_LOG_INFO("llama_moe_cache: Tier-2 RAM ClassLRU: %d/%d slots filled (%.2f GiB), decode %zu/%zu hits (%.2f%%, %.2f MiB), prefill %zu hits (%.2f MiB), %zu evictions, %zu rebalances\n",
                    reader->ram_total_filled(), reader->ram_total_slots(),
                    reader->ram_alloc_bytes / 1024.0 / 1024.0 / 1024.0,
                    reader->ram_hits, total_ram, hit_pct,
                    reader->ram_hit_bytes / 1024.0 / 1024.0,
                    reader->ram_prefill_hits,
                    reader->ram_prefill_bytes / 1024.0 / 1024.0,
                    reader->ram_evictions,
                    reader->ram_rebalances);
                if (reader->ram_pools.size() > 1) {
                    std::string pdesc;
                    for (size_t i = 0; i < reader->ram_pools.size(); ++i) {
                        const auto & p = reader->ram_pools[i];
                        char         buf[96];
                        snprintf(buf, sizeof(buf), "%s%.3f MiB: %d/%d (%.1f MiB)", i > 0 ? ", " : "",
                            p.slot_bytes / 1024.0 / 1024.0, p.n_filled, p.n_slots,
                            p.allocated_bytes() / 1024.0 / 1024.0);
                        pdesc += buf;
                    }
                    LLAMA_LOG_INFO("llama_moe_cache: Tier-2 RAM slabs: %s\n", pdesc.c_str());
                }
            }
        }
        for (const device & d : devices) {
            if (d.borrow.ig >= 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times\n", ggml_backend_buft_name(d.buft),
                    groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill);
            }
        }
        if (prof.enabled) {
            const uint64_t tot_calls = prof.calls_normal + prof.calls_stage1;
            const double   div       = tot_calls > 0 ? (double) tot_calls / 28.0 : 1.0; // approx tokens (28 MoE layers)
            LLAMA_LOG_INFO(
                "llama_moe_cache: profile (normal=%llu, stage1=%llu, stage2=%llu): "
                "sync=%.2f ms (%.2f/28), plan=%.2f ms (%.2f/28), upload=%.2f ms (%.2f/28), "
                "stage1=%.2f ms (%.2f/28), stage2=%.2f ms (%.2f/28), slot_map=%.2f ms (%.2f/28)\n",
                (unsigned long long) prof.calls_normal, (unsigned long long) prof.calls_stage1, (unsigned long long) prof.calls_stage2,
                prof.sync_ns / 1e6, prof.sync_ns / 1e6 / div,
                prof.plan_ns / 1e6, prof.plan_ns / 1e6 / div,
                prof.upload_ns / 1e6, prof.upload_ns / 1e6 / div,
                prof.stage1_ns / 1e6, prof.stage1_ns / 1e6 / div,
                prof.stage2_ns / 1e6, prof.stage2_ns / 1e6 / div,
                prof.slot_map_ns / 1e6, prof.slot_map_ns / 1e6 / div);
            if (reader) {
                LLAMA_LOG_INFO(
                    "llama_moe_cache: reader profile (pref_calls=%llu, pref_nvme=%llu): "
                    "ram_copy=%.2f ms (%.2f/28), nvme_wait=%.2f ms (%.2f/28), nvme_up=%.2f ms (%.2f/28)\n",
                    (unsigned long long) reader->prof_pref_calls, (unsigned long long) reader->prof_pref_nvme,
                    reader->prof_ram_copy_ns / 1e6, reader->prof_ram_copy_ns / 1e6 / div,
                    reader->prof_nvme_wait_ns / 1e6, reader->prof_nvme_wait_ns / 1e6 / div,
                    reader->prof_nvme_up_ns / 1e6, reader->prof_nvme_up_ns / 1e6 / div);
            }
        }
        if (evict.enabled) {
            LLAMA_LOG_INFO("llama_moe_cache: evict (lin_i8): R=%d, W=%d, alpha=%.1f, beta=%.2f, avx2=%d, refreshes=%llu, victims=%llu, ema_resets=%llu\n",
                evict.refresh_every, evict.scan_w, evict.alpha, evict.beta, evict.use_avx2 ? 1 : 0,
                (unsigned long long) evict.n_matvec, (unsigned long long) evict.n_victim,
                (unsigned long long) evict.n_ema_resets);
            if (evict.profile && evict.n_decode_tok > 0) {
                const double toks          = (double) evict.n_decode_tok;
                const double matvec_us_tok = (double) evict.matvec_ns / 1000.0 / toks;
                const double victim_us_tok = (double) evict.victim_ns / 1000.0 / toks;
                const double matvec_us_c   = evict.n_matvec > 0 ? (double) evict.matvec_ns / 1000.0 / (double) evict.n_matvec : 0.0;
                const double victim_us_m   = evict.n_victim > 0 ? (double) evict.victim_ns / 1000.0 / (double) evict.n_victim : 0.0;
                LLAMA_LOG_INFO("llama_moe_cache: evict profile (%llu decode toks): matvec = %.2f us/tok (%.2f us/call), victim = %.2f us/tok (%.2f us/miss), total = %.2f us/tok\n",
                    (unsigned long long) evict.n_decode_tok, matvec_us_tok, matvec_us_c, victim_us_tok, victim_us_m,
                    matvec_us_tok + victim_us_tok);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

bool llama_moe_cache::build_prefetch(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    if (!pimpl->early_prefetch || pimpl->htrace != nullptr || pimpl->evict.enabled || pimpl->n_zero > 0) {
        return false;
    }
    const int32_t il = layer.il;
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || pimpl->is_borrowed(ig) || pimpl->lookup_in_graph(g, ig)) {
        return false;
    }
    const auto & grp = pimpl->groups[ig];
    const auto & l   = pimpl->layers[il];
    if (!grp.host || l.prefetch_token == nullptr || l.commit_token == nullptr || l.slot_map_dev == nullptr) {
        return false;
    }
    if (std::any_of(grp.scale_rows.begin(), grp.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
        return false;
    }
    if (pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], false) == nullptr) {
        return false;
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        if (pimpl->get_experts(w, il) == nullptr) {
            return false;
        }
    }

    ggml_context * ctx0 = g.ctx0;
    ggml_tensor *  ids  = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    ggml_tensor * pref = ggml_get_rows(ctx0, l.prefetch_token, ids);
    if (!ggml_backend_supports_op(pimpl->backend(il), pref)) {
        return false;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, pref, pimpl->backend(il));
    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
    ggml_build_forward_expand(g.gf, pref);
    return true;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts, bool prefetched) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->spare = impl::host_threads_spare(g.cparams, g.ubatch.n_tokens);
        g.res->add_input(std::move(input));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the layers that can have a CPU part leave the CPU share of their misses to the host, as with a slot map
        const bool share = cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr;
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.ubatch.n_tokens));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }
        if (share) {
            res.host_ids = plane(assign, 4);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    ggml_tensor * slots = nullptr;
    if (prefetched && pimpl->layers[il].commit_token != nullptr && pimpl->layers[il].slot_map_dev != nullptr && cpu_map == nullptr) {
        // Split B trigger: host-weight commit_token invokes Stage 2 (uploads banks + slot_map_dev in d.buf),
        // then slots reads static slot_map_dev (disjoint from compute buffer so SDMA never aliases Split A).
        ggml_tensor * commit = ggml_get_rows(ctx0, pimpl->layers[il].commit_token, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), commit)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, commit, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, commit);

        slots = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_dev, ids); // [1, n_expert_used*n_tokens]
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_slots", il);
    } else {
        // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
        // the callback reads the selected experts, uploads the missing ones and updates the slot map
        slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_slots", il);
    }

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket = nullptr;
    ggml_tensor * input  = nullptr;
    ggml_tensor * sel    = nullptr;
    if (lookup.host_ids != nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);

        // no part for a graph that is only measured
        const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, build, user_data) : nullptr;
        if (part != nullptr || pimpl->hp.base == nullptr) {
            ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, part);
            ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
            g.cb(ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, ticket);
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (ticket != nullptr) {
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

int64_t llama_moe_cache::cached_run_len(ggml_backend_t backend, const ggml_tensor * w, int64_t e, int64_t last) const {
    return pimpl->cached_run_len(backend, w, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size, (size_t) w->nb[2] });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

void llama_moe_cache::warmup() {
    pimpl->warmup();
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::max_batch;
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    return n_tokens;
}

bool llama_moe_cache::borrow_vk_enabled() {
    const char * env = std::getenv("LLAMA_MOE_CACHE_BORROW_VK");
    return env != nullptr && std::atoi(env) != 0;
}

bool llama_moe_cache::early_prefetch_enabled() {
    const char * env = std::getenv("LLAMA_MOE_CACHE_EARLY_PREFETCH");
    return env != nullptr && std::atoi(env) != 0;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void llama_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    pimpl->borrow(backend, size, plan_only);
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool llama_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

void llama_moe_cache::borrow_invalidate() {
    pimpl->reset_evict_ema();
    for (auto & d : pimpl->devices) {
        d.borrow.buf     = nullptr;
        d.borrow.buf_gen = UINT64_MAX;
    }
}

void llama_moe_cache::build_borrow(const llm_graph_context & g, bool decoder, bool reserve_only) const {
    pimpl->build_borrow(g, decoder, reserve_only);
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    llama_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}
