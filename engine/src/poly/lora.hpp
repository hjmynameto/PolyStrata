// src/poly/lora.hpp - Zero-dependency GGUF v3 LoRA sidecar loader & hot-swap descriptors.
//
// Reads standard llama.cpp `convert_lora_to_gguf.py` F16 / BF16 / F32 LoRA adapters via
// `strata::GgufFile` (general.type == "adapter", adapter.type == "lora", adapter.lora.alpha)
// and binds pairs (`<tensor>.lora_a` [n_in, r], `<tensor>.lora_b` [r, n_out]) onto VRAM-resident
// `Dev` weights in `Engine::upload()`.
//
// Hot-swap safety: each loaded adapter's runtime multiplier lives in device-resident
// `d_lora_scales_[adapter_idx]`, allowing request-boundary adapter switching (1.0 <-> 0.0) via a
// 4-byte H2D copy with zero CUDA graph recapture.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

/// Parse `--lora PATH[:SCALE]` (handles Windows drive letters like `C:\path\adapter.gguf:0.8`).
inline LoraSpec parse_lora_spec(const std::string& raw) {
    if (raw.empty()) throw std::invalid_argument("--lora: empty path");
    LoraSpec spec{raw, 1.0f};
    const size_t colon = raw.rfind(':');
    // Ignore drive-letter colon at index 1 (e.g. `C:\...`) or trailing colon with no scale.
    if (colon != std::string::npos && colon > 1 && colon + 1 < raw.size()) {
        const std::string tail = raw.substr(colon + 1);
        char* end = nullptr;
        const float v = std::strtof(tail.c_str(), &end);
        if (end != tail.c_str() && *end == '\0' && std::isfinite(v)) {
            spec.path = raw.substr(0, colon);
            spec.scale = v;
        }
    }
    if (spec.path.empty()) throw std::invalid_argument("--lora: empty path before scale");
    return spec;
}

namespace lora_detail {

constexpr uint64_t kMaxLoraDim = 1ull << 20;   // 1M elements per axis ceiling
constexpr uint64_t kMaxLoraRank = 4096ull;
constexpr uint64_t kMaxLoraTensorBytes = 1ull << 30;  // 1 GiB per single LoRA tensor safety cap

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const std::string& ctx) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        throw std::runtime_error("LoRA integer overflow in " + ctx);
    return a * b;
}

inline std::vector<uint16_t> to_bf16(const strata::GgufFile& gg, const strata::TensorInfo& t) {
    if (t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
        t.shape[0] > kMaxLoraDim || t.shape[1] > kMaxLoraDim) {
        throw std::runtime_error("LoRA tensor " + t.name + " has invalid 2D shape");
    }
    uint64_t elem_bytes = 0;
    if (t.type == 30u /* BF16 */ || t.type == 1u /* F16 */) elem_bytes = 2;
    else if (t.type == 0u /* F32 */) elem_bytes = 4;
    else {
        throw std::runtime_error("LoRA tensor " + t.name + " has unsupported type " +
                                 std::string(t.type_name()) + " (expected F16, BF16, or F32)");
    }

    const uint64_t elems = checked_mul_u64(t.shape[0], t.shape[1], t.name + " elements");
    const uint64_t bytes = checked_mul_u64(elems, elem_bytes, t.name + " bytes");
    if (bytes > kMaxLoraTensorBytes)
        throw std::runtime_error("LoRA tensor " + t.name + " exceeds 1 GiB safety cap");
    if (gg.data_start() > gg.file_size())
        throw std::runtime_error("LoRA GGUF data_start exceeds file_size");
    if (gg.alignment() == 0 || (t.offset % gg.alignment()) != 0)
        throw std::runtime_error("LoRA tensor " + t.name + " offset is not aligned to general.alignment");
    const uint64_t payload_avail = gg.file_size() - gg.data_start();
    if (t.offset > payload_avail || bytes > payload_avail - t.offset) {
        throw std::runtime_error("LoRA tensor " + t.name + " payload out of mapped file bounds");
    }

    const size_t n = static_cast<size_t>(elems);
    std::vector<uint16_t> out(n);
    const uint8_t* raw = gg.tensor_data(t);
    if (t.type == 30u /* BF16 */) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + i * 2, 2);
            if (!std::isfinite(bf16_to_f32(b)))
                throw std::runtime_error("LoRA tensor " + t.name + " contains non-finite BF16 weight");
            out[i] = b;
        }
    } else if (t.type == 1u /* F16 */) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + i * 2, 2);
            const float f = f16_to_f32(h);
            if (!std::isfinite(f))
                throw std::runtime_error("LoRA tensor " + t.name + " contains non-finite F16 weight");
            const uint16_t b = f32_to_bf16(f);
            if (!std::isfinite(bf16_to_f32(b)))
                throw std::runtime_error("LoRA tensor " + t.name + " overflowed BF16 range");
            out[i] = b;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw + i * 4, 4);
            if (!std::isfinite(f))
                throw std::runtime_error("LoRA tensor " + t.name + " contains non-finite F32 weight");
            const uint16_t b = f32_to_bf16(f);
            if (!std::isfinite(bf16_to_f32(b)))
                throw std::runtime_error("LoRA tensor " + t.name + " overflowed BF16 range");
            out[i] = b;
        }
    }
    return out;
}

inline bool ends_with(const std::string& s, const char* suf) {
    const size_t sl = std::strlen(suf);
    return s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0;
}

inline float meta_as_float(const strata::MetaValue& mv, const char* key) {
    switch (mv.type) {
    case strata::MetaType::F32:
    case strata::MetaType::F64:
        return static_cast<float>(mv.f);
    case strata::MetaType::I8:
    case strata::MetaType::I16:
    case strata::MetaType::I32:
    case strata::MetaType::I64:
        return static_cast<float>(static_cast<int64_t>(mv.u));
    case strata::MetaType::U8:
    case strata::MetaType::U16:
    case strata::MetaType::U32:
    case strata::MetaType::U64:
        return static_cast<float>(mv.u);
    default:
        throw std::runtime_error(std::string("LoRA metadata ") + key + " is not numeric");
    }
}

}  // namespace lora_detail

/// One matched LoRA (A, B) weight pair for a single base weight tensor (host BF16, row-major).
/// GGUF `ne[0]`-contiguous layout matches PolyStrata `Dev{n_in, n_out}` row-major:
///   - `a_bf16`: `[rank, n_in]`  -> `h = x @ A^T`   (`Dev{n_in=n_in, n_out=rank}`)
///   - `b_bf16`: `[n_out, rank]` -> `dy = h @ B^T`  (`Dev{n_in=rank, n_out=n_out}`)
struct LoraPairHost {
    std::string base_name;   ///< canonical GGUF base tensor name, e.g. "blk.0.attn_q.weight"
    int n_in = 0;
    int n_out = 0;
    int rank = 0;
    float alpha_over_r = 1.0f;
    std::vector<uint16_t> a_bf16;
    std::vector<uint16_t> b_bf16;
    bool bound = false;      ///< set true once bound to a base tensor on this card
};

struct LoraAdapterHost {
    std::string path;
    std::string architecture;
    float alpha = 0.0f;
    float initial_scale = 1.0f;
    int max_rank = 0;
    int max_out = 0;
    std::map<std::string, LoraPairHost> pairs;  ///< keyed by canonical GGUF base tensor name
};

/// Load and validate a standard GGUF v3 LoRA adapter file (`convert_lora_to_gguf.py` format).
inline LoraAdapterHost load_gguf_lora(const LoraSpec& spec, const std::string& expected_arch = {}) {
    strata::GgufFile gg(spec.path);

    if (const auto* amv = gg.get("general.alignment")) {
        const bool is_int = amv->type == strata::MetaType::U8 || amv->type == strata::MetaType::I8 ||
                            amv->type == strata::MetaType::U16 || amv->type == strata::MetaType::I16 ||
                            amv->type == strata::MetaType::U32 || amv->type == strata::MetaType::I32 ||
                            amv->type == strata::MetaType::U64 || amv->type == strata::MetaType::I64;
        if (!is_int || amv->u == 0 || (amv->u & (amv->u - 1)) != 0 || amv->u > (1ull << 20))
            throw std::runtime_error("LoRA file " + spec.path + ": invalid general.alignment");
    }
    const uint64_t align = gg.alignment();
    if (align == 0 || (align & (align - 1)) != 0 || align > (1ull << 20) ||
        gg.data_start() > gg.file_size() || (gg.data_start() % align) != 0) {
        throw std::runtime_error("LoRA file " + spec.path + ": invalid general.alignment or data_start");
    }

    if (const auto* gtype = gg.get("general.type")) {
        if (gtype->type != strata::MetaType::STRING || gtype->s != "adapter")
            throw std::runtime_error("LoRA file " + spec.path + ": general.type='" + gtype->s + "', expected 'adapter'");
    }
    const auto* atype = gg.get("adapter.type");
    if (!atype || atype->type != strata::MetaType::STRING || atype->s != "lora")
        throw std::runtime_error("LoRA file " + spec.path + ": missing or non-'lora' adapter.type");

    const auto* alpha_mv = gg.get("adapter.lora.alpha");
    if (!alpha_mv)
        throw std::runtime_error("LoRA file " + spec.path + ": missing adapter.lora.alpha metadata");
    const float alpha = lora_detail::meta_as_float(*alpha_mv, "adapter.lora.alpha");
    if (!std::isfinite(alpha) || alpha <= 0.0f)
        throw std::runtime_error("LoRA file " + spec.path + ": invalid adapter.lora.alpha");

    LoraAdapterHost out;
    out.path = spec.path;
    out.alpha = alpha;
    out.initial_scale = spec.scale;

    if (const auto* arch = gg.get("general.architecture"); arch && arch->type == strata::MetaType::STRING) {
        out.architecture = arch->s;
        if (!expected_arch.empty() && !out.architecture.empty() && out.architecture != expected_arch) {
            throw std::runtime_error("LoRA file " + spec.path + ": architecture '" + out.architecture +
                                     "' does not match base model '" + expected_arch + "'");
        }
    }

    std::map<std::string, const strata::TensorInfo*> a_map, b_map;
    for (const auto& t : gg.tensors()) {
        if (lora_detail::ends_with(t.name, ".lora_a")) {
            a_map[t.name.substr(0, t.name.size() - 7)] = &t;
        } else if (lora_detail::ends_with(t.name, ".lora_b")) {
            b_map[t.name.substr(0, t.name.size() - 7)] = &t;
        } else {
            throw std::runtime_error("LoRA file " + spec.path + ": unexpected non-LoRA tensor '" + t.name + "'");
        }
    }

    if (a_map.empty() || a_map.size() != b_map.size()) {
        throw std::runtime_error("LoRA file " + spec.path + ": empty or unpaired lora_a/lora_b tensors (" +
                                 std::to_string(a_map.size()) + " vs " + std::to_string(b_map.size()) + ")");
    }

    for (const auto& [base_name, ta] : a_map) {
        auto bit = b_map.find(base_name);
        if (bit == b_map.end())
            throw std::runtime_error("LoRA file " + spec.path + ": missing .lora_b for " + base_name);
        const strata::TensorInfo* tb = bit->second;
        if (ta->shape.size() != 2 || tb->shape.size() != 2)
            throw std::runtime_error("LoRA file " + spec.path + ": expected 2D tensors for " + base_name);

        const uint64_t n_in_u = ta->shape[0];
        const uint64_t r_a_u = ta->shape[1];
        const uint64_t r_b_u = tb->shape[0];
        const uint64_t n_out_u = tb->shape[1];
        if (n_in_u == 0 || n_out_u == 0 || r_a_u == 0 || r_a_u != r_b_u ||
            n_in_u > lora_detail::kMaxLoraDim || n_out_u > lora_detail::kMaxLoraDim ||
            r_a_u > lora_detail::kMaxLoraRank) {
            throw std::runtime_error("LoRA file " + spec.path + ": invalid/mismatched rank or shape on " + base_name +
                                     " (A=[" + std::to_string(n_in_u) + "," + std::to_string(r_a_u) + "], B=[" +
                                     std::to_string(r_b_u) + "," + std::to_string(n_out_u) + "])");
        }

        LoraPairHost pair;
        pair.base_name = base_name;
        pair.n_in = static_cast<int>(n_in_u);
        pair.n_out = static_cast<int>(n_out_u);
        pair.rank = static_cast<int>(r_a_u);
        pair.alpha_over_r = alpha / static_cast<float>(pair.rank);
        pair.a_bf16 = lora_detail::to_bf16(gg, *ta);
        pair.b_bf16 = lora_detail::to_bf16(gg, *tb);

        out.max_rank = std::max(out.max_rank, pair.rank);
        out.max_out = std::max(out.max_out, pair.n_out);
        out.pairs.emplace(base_name, std::move(pair));
    }

    return out;
}

/// CPU reference application matching GPU `Engine::apply_lora` (supports sliced `n_out_slice <= p.n_out`).
inline void apply_lora_host_bf16(const LoraPairHost& p, float scale, const float* x, float* y, int n_rows,
                                 int n_out_slice = 0) {
    if (scale == 0.0f || n_rows <= 0) return;
    const int out_dim = (n_out_slice > 0) ? n_out_slice : p.n_out;
    if (out_dim <= 0 || out_dim > p.n_out)
        throw std::invalid_argument("apply_lora_host_bf16: invalid n_out_slice");
    std::vector<float> h(static_cast<size_t>(p.rank), 0.0f);
    const float mult = p.alpha_over_r * scale;
    for (int row = 0; row < n_rows; ++row) {
        const float* xr = x + static_cast<size_t>(row) * p.n_in;
        float* yr = y + static_cast<size_t>(row) * out_dim;
        for (int r = 0; r < p.rank; ++r) {
            float acc = 0.0f;
            const uint16_t* a_row = p.a_bf16.data() + static_cast<size_t>(r) * p.n_in;
            for (int k = 0; k < p.n_in; ++k) acc += lora_detail::bf16_to_f32(a_row[k]) * xr[k];
            h[static_cast<size_t>(r)] = acc;
        }
        for (int o = 0; o < out_dim; ++o) {
            float acc = 0.0f;
            const uint16_t* b_row = p.b_bf16.data() + static_cast<size_t>(o) * p.rank;
            for (int r = 0; r < p.rank; ++r) acc += lora_detail::bf16_to_f32(b_row[r]) * h[static_cast<size_t>(r)];
            yr[o] += acc * mult;
        }
    }
}

}  // namespace strata::poly
