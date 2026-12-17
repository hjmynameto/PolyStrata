// src/poly/lora_test.cpp - Unit & numerical parity tests for GGUF v3 LoRA loader & hot-swap math.
#include "lora.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = int32_t((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    uint32_t hm = (mant + 0x1000u) >> 13;
    if (hm >= 0x0400u) {
        hm = 0;
        ++exp;
        if (exp >= 31) return uint16_t(sign | 0x7c00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | hm);
}

struct TestTensor {
    std::string name;
    uint32_t type = 1u;  // F16
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
    bool custom_offset = false;
    uint64_t offset_override = 0;
};

struct TestKvI32 {
    std::string key;
    int32_t val = 0;
};

void write_u32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_i32(std::ofstream& out, int32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& out, float v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ofstream& out, const std::string& s) {
    write_u64(out, s.size());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_gguf_v3(const std::filesystem::path& path,
                   const std::vector<std::pair<std::string, std::string>>& kv_str,
                   const std::vector<std::pair<std::string, float>>& kv_f32,
                   const std::vector<TestTensor>& tensors,
                   const std::vector<TestKvI32>& kv_i32 = {}) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write("GGUF", 4);
    write_u32(out, 3u);  // GGUF v3
    write_u64(out, tensors.size());
    write_u64(out, kv_str.size() + kv_f32.size() + kv_i32.size());

    for (const auto& [k, v] : kv_str) {
        write_str(out, k);
        write_u32(out, 8u);  // STRING
        write_str(out, v);
    }
    for (const auto& [k, v] : kv_f32) {
        write_str(out, k);
        write_u32(out, 6u);  // FLOAT32
        write_f32(out, v);
    }
    for (const auto& kv : kv_i32) {
        write_str(out, kv.key);
        write_u32(out, 5u);  // INT32
        write_i32(out, kv.val);
    }

    constexpr uint64_t kAlign = 32;
    uint64_t rel_off = 0;
    for (const auto& t : tensors) {
        write_str(out, t.name);
        write_u32(out, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) write_u64(out, d);
        write_u32(out, t.type);
        write_u64(out, t.custom_offset ? t.offset_override : rel_off);
        rel_off += ((t.bytes.size() + kAlign - 1) / kAlign) * kAlign;
    }

    const uint64_t pos = static_cast<uint64_t>(out.tellp());
    const uint64_t pad0 = ((pos + kAlign - 1) / kAlign) * kAlign - pos;
    for (uint64_t i = 0; i < pad0; ++i) out.put(0);

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& b = tensors[i].bytes;
        out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        const uint64_t pad = ((b.size() + kAlign - 1) / kAlign) * kAlign - b.size();
        for (uint64_t k = 0; k < pad; ++k) out.put(0);
    }
}

TestTensor make_f32_tensor(const std::string& name, int ne0, int ne1, const std::vector<float>& vals) {
    TestTensor t;
    t.name = name;
    t.type = 0u;  // F32
    t.shape = {static_cast<uint64_t>(ne0), static_cast<uint64_t>(ne1)};
    t.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

TestTensor make_f16_tensor(const std::string& name, int ne0, int ne1, const std::vector<float>& vals) {
    TestTensor t;
    t.name = name;
    t.type = 1u;  // F16
    t.shape = {static_cast<uint64_t>(ne0), static_cast<uint64_t>(ne1)};
    t.bytes.resize(vals.size() * sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(t.bytes.data());
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_f16(vals[i]);
    return t;
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_parse_spec() {
    auto s1 = parse_lora_spec("/tmp/voice.gguf");
    check(s1.path == "/tmp/voice.gguf" && std::fabs(s1.scale - 1.0f) < 1e-6f, "default scale 1.0");
    auto s2 = parse_lora_spec("/tmp/voice.gguf:0.75");
    check(s2.path == "/tmp/voice.gguf" && std::fabs(s2.scale - 0.75f) < 1e-6f, "explicit scale 0.75");
    auto s3 = parse_lora_spec(R"(C:\models\voice.gguf)");
    check(s3.path == R"(C:\models\voice.gguf)" && std::fabs(s3.scale - 1.0f) < 1e-6f, "Windows path default scale");
    auto s4 = parse_lora_spec(R"(C:\models\voice.gguf:0.5)");
    check(s4.path == R"(C:\models\voice.gguf)" && std::fabs(s4.scale - 0.5f) < 1e-6f, "Windows path with scale");
}

void test_gguf_load_parity_and_hotswap(const std::filesystem::path& tmp) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const int n_in = 64, n_out = 96, rank = 16;
    const float alpha = 32.0f;  // alpha/r = 2.0

    std::vector<float> a_vals(size_t(rank) * n_in), b_vals(size_t(n_out) * rank);
    std::vector<float> a2_vals(size_t(rank) * n_in), b2_vals(size_t(n_out) * rank);
    for (float& v : a_vals) v = dist(rng);
    for (float& v : b_vals) v = dist(rng);
    for (float& v : a2_vals) v = dist(rng);
    for (float& v : b2_vals) v = dist(rng);

    const auto p1 = tmp / "qwen4_voice.lora.gguf";
    const auto p2 = tmp / "qwen4_skill.lora.gguf";
    write_gguf_v3(
        p1,
        {{"general.type", "adapter"}, {"general.architecture", "qwen4exp"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", alpha}},
        {
            make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals),
            make_f16_tensor("blk.1.ssm_out.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.1.ssm_out.weight.lora_b", rank, n_out, b_vals),
            make_f16_tensor("blk.0.ffn_down_shexp.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.0.ffn_down_shexp.weight.lora_b", rank, n_out, b_vals),
        });
    write_gguf_v3(
        p2,
        {{"general.type", "adapter"}, {"general.architecture", "qwen4exp"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {
            make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a2_vals),
            make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b2_vals),
        });

    LoraAdapterHost ad1 = load_gguf_lora(parse_lora_spec(p1.string() + ":1.0"), "qwen4exp");
    LoraAdapterHost ad2 = load_gguf_lora(parse_lora_spec(p2.string() + ":0.5"), "qwen4exp");
    check(ad1.pairs.size() == 3 && ad1.max_rank == rank && ad1.max_out == n_out, "loaded all 3 Qwen4 tensor pairs");
    check(ad1.pairs.count("blk.0.attn_q.weight") == 1 && ad1.pairs.count("blk.1.ssm_out.weight") == 1 &&
              ad1.pairs.count("blk.0.ffn_down_shexp.weight") == 1,
          "canonical Qwen4 base names matched");

    // Verify FP64 numerical parity for n=1 decode, n=8 verify, and n=32 prefill + hot-swap + stacking + sliced head
    const auto& pair1 = ad1.pairs.at("blk.0.attn_q.weight");
    const auto& pair2 = ad2.pairs.at("blk.0.attn_q.weight");
    for (int n_rows : {1, 8, 32}) {
        std::vector<float> x(size_t(n_rows) * n_in), y_base(size_t(n_rows) * n_out);
        for (float& v : x) v = dist(rng);
        for (float& v : y_base) v = dist(rng);

        // 1. Scale = 1.0 parity vs FP64 reference (NaN-safe per-element check)
        std::vector<float> y_got = y_base;
        apply_lora_host_bf16(pair1, 1.0f, x.data(), y_got.data(), n_rows);
        for (int row = 0; row < n_rows; ++row) {
            std::vector<double> h(rank, 0.0);
            for (int r = 0; r < rank; ++r)
                for (int k = 0; k < n_in; ++k)
                    h[r] += double(a_vals[size_t(r) * n_in + k]) * double(x[size_t(row) * n_in + k]);
            for (int o = 0; o < n_out; ++o) {
                double d = 0.0;
                for (int r = 0; r < rank; ++r) d += double(b_vals[size_t(o) * rank + r]) * h[r];
                const double ref = double(y_base[size_t(row) * n_out + o]) + (double(alpha) / rank) * d;
                const double got = double(y_got[size_t(row) * n_out + o]);
                const double diff = std::fabs(ref - got);
                check(std::isfinite(got) && std::isfinite(diff) && diff < 5e-3, "BF16 LoRA parity vs FP64 < 5e-3");
            }
        }

        // 2. Sliced output head parity (matches Engine::draft_rows_of() head.n_out = draft_rows())
        const int n_slice = 32;
        std::vector<float> y_slice_base(size_t(n_rows) * n_slice);
        for (int row = 0; row < n_rows; ++row)
            for (int o = 0; o < n_slice; ++o) y_slice_base[size_t(row) * n_slice + o] = y_base[size_t(row) * n_out + o];
        std::vector<float> y_slice_got = y_slice_base;
        apply_lora_host_bf16(pair1, 1.0f, x.data(), y_slice_got.data(), n_rows, n_slice);
        for (int row = 0; row < n_rows; ++row) {
            for (int o = 0; o < n_slice; ++o) {
                const float full_val = y_got[size_t(row) * n_out + o];
                const float slice_val = y_slice_got[size_t(row) * n_slice + o];
                check(std::isfinite(slice_val) && slice_val == full_val,
                      "row-sliced draft head LoRA matches first n_slice rows bit-for-bit");
            }
        }

        // 3. Hot-swap toggle scale -> 0.0 recovers exact base output
        std::vector<float> y_zero = y_base;
        apply_lora_host_bf16(pair1, 0.0f, x.data(), y_zero.data(), n_rows);
        check(y_zero == y_base, "hot-swap scale=0.0 is bit-identical to base");

        // 4. Multi-adapter stacking (ad1 @ 0.5 + ad2 @ 0.5)
        std::vector<float> y_stack = y_base;
        apply_lora_host_bf16(pair1, 0.5f, x.data(), y_stack.data(), n_rows);
        apply_lora_host_bf16(pair2, 0.5f, x.data(), y_stack.data(), n_rows);
        for (int row = 0; row < n_rows; ++row) {
            std::vector<double> h1(rank, 0.0), h2(rank, 0.0);
            for (int r = 0; r < rank; ++r) {
                for (int k = 0; k < n_in; ++k) {
                    const double xv = double(x[size_t(row) * n_in + k]);
                    h1[r] += double(a_vals[size_t(r) * n_in + k]) * xv;
                    h2[r] += double(a2_vals[size_t(r) * n_in + k]) * xv;
                }
            }
            for (int o = 0; o < n_out; ++o) {
                double d1 = 0.0, d2 = 0.0;
                for (int r = 0; r < rank; ++r) {
                    d1 += double(b_vals[size_t(o) * rank + r]) * h1[r];
                    d2 += double(b2_vals[size_t(o) * rank + r]) * h2[r];
                }
                const double ref = double(y_base[size_t(row) * n_out + o]) +
                                   0.5 * (double(alpha) / rank) * d1 +
                                   0.5 * (16.0 / rank) * d2;
                const double got = double(y_stack[size_t(row) * n_out + o]);
                const double diff = std::fabs(ref - got);
                check(std::isfinite(got) && std::isfinite(diff) && diff < 5e-3, "multi-adapter stacked BF16 parity < 5e-3");
            }
        }
    }

    // 5. Fail-closed validation guards (arch, unpaired, negative I32 alpha, OOB offset, unaligned offset, bad align, NaN/Inf)
    bool threw_arch = false;
    try { (void) load_gguf_lora(parse_lora_spec(p1.string()), "qwen35moe"); } catch (const std::exception&) { threw_arch = true; }
    check(threw_arch, "rejects architecture mismatch");

    const auto p_bad = tmp / "bad_unpaired.gguf";
    write_gguf_v3(
        p_bad,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals)});
    bool threw_unpaired = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_bad.string())); } catch (const std::exception&) { threw_unpaired = true; }
    check(threw_unpaired, "rejects unpaired lora_a without lora_b");

    const auto p_neg_alpha = tmp / "bad_neg_alpha.gguf";
    write_gguf_v3(
        p_neg_alpha,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {},
        {
            make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals),
        },
        {{"adapter.lora.alpha", -16}});
    bool threw_neg_alpha = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_neg_alpha.string())); } catch (const std::exception&) { threw_neg_alpha = true; }
    check(threw_neg_alpha, "rejects negative signed I32 adapter.lora.alpha");

    const auto p_oob = tmp / "bad_oob_offset.gguf";
    TestTensor ta_oob = make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals);
    ta_oob.custom_offset = true;
    ta_oob.offset_override = 1ull << 30;
    write_gguf_v3(
        p_oob,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {ta_oob, make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals)});
    bool threw_oob = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_oob.string())); } catch (const std::exception&) { threw_oob = true; }
    check(threw_oob, "rejects out-of-bounds tensor offset before dereference");

    const auto p_unaligned = tmp / "bad_unaligned_offset.gguf";
    TestTensor ta_unaligned = make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals);
    ta_unaligned.custom_offset = true;
    ta_unaligned.offset_override = 16;
    write_gguf_v3(
        p_unaligned,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {ta_unaligned, make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals)});
    bool threw_unaligned = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_unaligned.string())); } catch (const std::exception&) { threw_unaligned = true; }
    check(threw_unaligned, "rejects unaligned tensor offset");

    const auto p_bad_align = tmp / "bad_alignment.gguf";
    write_gguf_v3(
        p_bad_align,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {
            make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals),
        },
        {{"general.alignment", 48}});
    bool threw_bad_align = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_bad_align.string())); } catch (const std::exception&) { threw_bad_align = true; }
    check(threw_bad_align, "rejects non-power-of-two general.alignment");

    const auto p_zero_align = tmp / "bad_zero_alignment.gguf";
    write_gguf_v3(
        p_zero_align,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {
            make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals),
            make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals),
        },
        {{"general.alignment", 0}});
    bool threw_zero_align = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_zero_align.string())); } catch (const std::exception&) { threw_zero_align = true; }
    check(threw_zero_align, "rejects explicit zero general.alignment");

    const auto p_nan = tmp / "bad_nan_f16.gguf";
    TestTensor ta_nan = make_f16_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_vals);
    const uint16_t f16_nan = 0x7e00u;
    std::memcpy(ta_nan.bytes.data(), &f16_nan, sizeof(f16_nan));
    write_gguf_v3(
        p_nan,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {ta_nan, make_f16_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals)});
    bool threw_nan = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_nan.string())); } catch (const std::exception&) { threw_nan = true; }
    check(threw_nan, "rejects NaN F16 weight");

    const auto p_ovf = tmp / "bad_f32_bf16_overflow.gguf";
    std::vector<float> a_ovf = a_vals;
    a_ovf[0] = std::numeric_limits<float>::max();  // rounds to +Inf in BF16
    write_gguf_v3(
        p_ovf,
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 16.0f}},
        {
            make_f32_tensor("blk.0.attn_q.weight.lora_a", n_in, rank, a_ovf),
            make_f32_tensor("blk.0.attn_q.weight.lora_b", rank, n_out, b_vals),
        });
    bool threw_ovf = false;
    try { (void) load_gguf_lora(parse_lora_spec(p_ovf.string())); } catch (const std::exception&) { threw_ovf = true; }
    check(threw_ovf, "rejects F32 weight that overflows BF16 to +Inf");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "polystrata_lora_test";
    fs::create_directories(tmp);
    try {
        test_parse_spec();
        test_gguf_load_parity_and_hotswap(tmp);
    } catch (...) {
        fs::remove_all(tmp);
        throw;
    }
    fs::remove_all(tmp);
    std::printf("PASS poly_lora_test (spec parser, GGUF v3 F16/F32->BF16 loader, NaN-safe FP64 parity n=1/8/32, sliced head, hot-swap scale=0, multi-adapter stacking, bounds/alignment/alpha/NaN/overflow guards)\n");
    return 0;
}
