// Bounded real-adapter slice GEMM; build against the installed CANN public SDK.
// Reads synthetic input/factor slices pre-packed as exact FP16 bits by a pinned
// extractor. Never a full model, no runtime CPU offload, no multimedia outputs.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_mm.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void checked(int status, const char* label) {
    if (status != 0) throw std::runtime_error(std::string(label) + " status=" + std::to_string(status));
}

struct Root {
    Root() { checked(aclInit(nullptr), "aclInit"); }
    ~Root() { aclFinalize(); }
};
struct Stream {
    aclrtStream stream = nullptr;
    Stream() { checked(aclrtCreateStream(&stream), "aclrtCreateStream"); }
    ~Stream() { if (stream) aclrtDestroyStream(stream); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};
struct Memory {
    void* p = nullptr;
    explicit Memory(std::size_t bytes) {
        if (bytes) checked(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    }
    ~Memory() { if (p) aclrtFree(p); }
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
};
struct Tensor {
    aclTensor* p = nullptr;
    Tensor(std::int64_t a, std::int64_t b, void* memory) {
        const std::array<std::int64_t, 2> dims{{a, b}}, strides{{b, 1}};
        p = aclCreateTensor(dims.data(), 2, ACL_FLOAT16, strides.data(), 0,
                            ACL_FORMAT_ND, dims.data(), 2, memory);
        if (!p) throw std::runtime_error("aclCreateTensor failed");
    }
    ~Tensor() { if (p) aclDestroyTensor(p); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
};

std::uint32_t read_u32(std::ifstream& f) {
    unsigned char a[4];
    if (!f.read(reinterpret_cast<char*>(a), sizeof(a))) throw std::runtime_error("short input header");
    return std::uint32_t(a[0]) | std::uint32_t(a[1]) << 8 | std::uint32_t(a[2]) << 16 | std::uint32_t(a[3]) << 24;
}
std::vector<std::uint16_t> read_bits(std::ifstream& f, std::size_t n) {
    std::vector<std::uint16_t> v(n);
    if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 2))) {
        throw std::runtime_error("short input payload");
    }
    return v;
}
float decode_half(std::uint16_t word) {
    const int exp = (word >> 10) & 31;
    const auto frac = word & 1023;
    if (exp == 31) return std::numeric_limits<float>::quiet_NaN();
    const float v = exp ? std::ldexp(1.0f + frac / 1024.0f, exp - 15) : std::ldexp(float(frac), -24);
    return word & 32768 ? -v : v;
}
void copy_h2d(const std::vector<std::uint16_t>& v, void* p) {
    checked(aclrtMemcpy(p, v.size() * 2, v.data(), v.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "ACL H2D");
}
void mm(const Tensor& x, const Tensor& y, const Tensor& out, const Stream& ctx) {
    std::uint64_t space = 0;
    aclOpExecutor* executor = nullptr;
    // Cube mode 0 = KEEP_DTYPE. Inputs and output are explicitly ACL_FLOAT16.
    checked(aclnnMmGetWorkspaceSize(x.p, y.p, out.p, 0, &space, &executor), "aclnnMmGetWorkspaceSize");
    if (space > 16 * 1024 * 1024) throw std::runtime_error("unexpected workspace for tiny smoke test");
    Memory scratch(space);
    checked(aclnnMm(scratch.p, space, executor, ctx.stream), "aclnnMm");
    checked(aclrtSynchronizeStream(ctx.stream), "ACL stream synchronize");
    // aclnnMm owns the executor once invoked; no reuse of this handle.
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("give one verified private H3FP16 fixture");
        std::ifstream f(argv[1], std::ios::binary);
        char magic[8];
        if (!f.read(magic, sizeof(magic)) || std::memcmp(magic, "H3FP16v1", 8) != 0) {
            throw std::runtime_error("bad fixture magic");
        }
        const auto rows = read_u32(f), input = read_u32(f), rank = read_u32(f), output = read_u32(f);
        if (rows != 32 || input != 64 || output != 64 || (rank != 16 && rank != 128)) {
            throw std::runtime_error("invalid bounded fixture geometry");
        }
        const auto x = read_bits(f, rows * input), at = read_bits(f, input * rank), bt = read_bits(f, rank * output);
        const auto expected = read_bits(f, rows * output);
        if (f.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("unexpected trailing data");
        Root root;
        std::uint32_t count = 0;
        checked(aclrtGetDeviceCount(&count), "aclrtGetDeviceCount");
        if (count != 1) throw std::runtime_error("set exactly one visible device");
        checked(aclrtSetDevice(0), "aclrtSetDevice");
        Stream stream;
        Memory dx(x.size() * 2), da(at.size() * 2), db(bt.size() * 2), hidden(rows * rank * 2), dy(expected.size() * 2);
        Tensor tx(rows, input, dx.p), ta(input, rank, da.p), tb(rank, output, db.p), th(rows, rank, hidden.p), ty(rows, output, dy.p);
        copy_h2d(x, dx.p); copy_h2d(at, da.p); copy_h2d(bt, db.p);
        const auto start = std::chrono::steady_clock::now();
        mm(tx, ta, th, stream);
        mm(th, tb, ty, stream);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        std::vector<std::uint16_t> got(expected.size());
        checked(aclrtMemcpy(got.data(), got.size() * 2, dy.p, got.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "ACL D2H");
        float max_abs = 0;
        std::size_t words_different = 0;
        bool nonzero = false;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const auto value = decode_half(got[i]), reference = decode_half(expected[i]);
            if (!std::isfinite(value) || !std::isfinite(reference)) throw std::runtime_error("non-finite tensor");
            max_abs = std::fmax(max_abs, std::fabs(value - reference));
            words_different += got[i] != expected[i];
            nonzero = nonzero || value != 0;
        }
        if (!nonzero) throw std::runtime_error("adapter output unexpectedly all zero");
        std::cout << "{\"scope\":\"acl_adapter_slice_not_e2e\",\"dtype\":\"fp16\",\"rank\":" << rank
                  << ",\"num_values\":" << got.size() << ",\"words_different\":" << words_different
                  << ",\"max_abs_vs_fp16_cpu\":" << max_abs << ",\"cold_two_mm_us\":" << us
                  << ",\"full_dit_executed\":false}" << std::endl;
        return 0;  // A numerical delta is disclosed, not treated as acceptance.
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
