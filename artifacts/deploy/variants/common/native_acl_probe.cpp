// Synthetic ACL device round trip + optional HCCL fixed-size collectives.
// Uses the host-provided public headers; no Torch, model, driver change or reset.
#include <acl/acl.h>
#include <hccl/hccl.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr std::size_t kElements = 128;
constexpr std::int32_t kScale = 16;
using Values = std::array<std::int32_t, kElements>;
using Clock = std::chrono::steady_clock;

void require(int status, const char* label) {
    if (status != 0) {
        throw std::runtime_error(std::string(label) + " status=" + std::to_string(status));
    }
}

struct UniqueMemory {
    void* p = nullptr;
    explicit UniqueMemory(std::size_t bytes) {
        require(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    }
    ~UniqueMemory() { if (p) aclrtFree(p); }
    UniqueMemory(const UniqueMemory&) = delete;
    UniqueMemory& operator=(const UniqueMemory&) = delete;
};

struct Stream {
    aclrtStream p = nullptr;
    Stream() { require(aclrtCreateStream(&p), "aclrtCreateStream"); }
    ~Stream() { if (p) aclrtDestroyStream(p); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Session {
    Session() { require(aclInit(nullptr), "aclInit"); }
    ~Session() { aclFinalize(); }
};

struct Communicators {
    std::vector<HcclComm> values;
    explicit Communicators(std::size_t size) : values(size, nullptr) {}
    ~Communicators() {
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (values[i]) {
                aclrtSetDevice(static_cast<std::int32_t>(i));
                HcclCommDestroy(values[i]);
            }
        }
    }
};

struct Outcome {
    std::string error;
    std::int64_t reduce_us = 0;
    bool copied = false;
    bool reduced = false;
    bool gathered = false;
};

void run_rank(std::int32_t rank, std::int32_t world, HcclComm comm, Outcome& result) {
    try {
        require(aclrtSetDevice(rank), "aclrtSetDevice");
        const std::size_t bytes = sizeof(Values);
        const std::size_t gather_bytes = bytes * static_cast<std::size_t>(world);
        Values values{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = kScale * (rank + 1) + static_cast<std::int32_t>(i);
        }
        Stream stream;
        UniqueMemory buffer(bytes);
        require(aclrtMemcpy(buffer.p, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "ACL H2D");
        Values copied{};
        require(aclrtMemcpy(copied.data(), bytes, buffer.p, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "ACL D2H");
        if (copied != values) throw std::runtime_error("ACL memory round trip differs");
        result.copied = true;
        if (!comm) return;

        UniqueMemory sum(bytes);
        UniqueMemory gathered(gather_bytes);
        const auto start = Clock::now();
        require(HcclAllReduce(buffer.p, sum.p, kElements, HCCL_DATA_TYPE_INT32,
                              HCCL_REDUCE_SUM, comm, stream.p), "HcclAllReduce(INT32)");
        require(aclrtSynchronizeStream(stream.p), "sync all-reduce");
        result.reduce_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        require(aclrtMemcpy(copied.data(), bytes, sum.p, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "sum D2H");
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto want = kScale * world * (world + 1) / 2 + world * static_cast<std::int32_t>(i);
            if (copied[i] != want) throw std::runtime_error("HCCL sum incorrect");
        }
        result.reduced = true;
        require(HcclAllGather(buffer.p, gathered.p, kElements, HCCL_DATA_TYPE_INT32,
                              comm, stream.p), "HcclAllGather(INT32)");
        require(aclrtSynchronizeStream(stream.p), "sync all-gather");
        std::vector<std::int32_t> result_vec(static_cast<std::size_t>(world) * kElements);
        require(aclrtMemcpy(result_vec.data(), gather_bytes, gathered.p, gather_bytes,
                            ACL_MEMCPY_DEVICE_TO_HOST), "gather D2H");
        for (std::int32_t peer = 0; peer < world; ++peer) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (result_vec[static_cast<std::size_t>(peer) * kElements + i]
                    != kScale * (peer + 1) + static_cast<std::int32_t>(i)) {
                    throw std::runtime_error("HCCL rank order or values incorrect");
                }
            }
        }
        result.gathered = true;
    } catch (const std::exception& exc) {
        result.error = exc.what();
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected exact world size 1, 4, or 8");
        const std::string input = argv[1];
        if (input != "1" && input != "4" && input != "8") throw std::runtime_error("invalid world size");
        const auto world = static_cast<std::uint32_t>(std::stoi(input));
        Session session;
        std::uint32_t count = 0;
        require(aclrtGetDeviceCount(&count), "aclrtGetDeviceCount");
        if (count != world) throw std::runtime_error("visible device count differs from requested group");
        std::vector<std::int32_t> devices(world);
        for (std::uint32_t i = 0; i < world; ++i) devices[i] = static_cast<std::int32_t>(i);
        Communicators comms(world);
        if (world > 1) {
            // HCCL calls rtGetDevice on the *calling thread* even though the
            // device list is explicit; without a primary context it returns 15.
            require(aclrtSetDevice(0), "init calling-thread device");
            require(HcclCommInitAll(world, devices.data(), comms.values.data()), "HcclCommInitAll");
        }
        std::vector<Outcome> outcomes(world);
        std::vector<std::thread> threads;
        threads.reserve(world);
        try {
            for (std::uint32_t i = 0; i < world; ++i) {
                threads.emplace_back(run_rank, devices[i], static_cast<std::int32_t>(world),
                                     comms.values[i], std::ref(outcomes[i]));
            }
        } catch (...) {
            for (auto& thread : threads) thread.join();
            throw;
        }
        for (auto& thread : threads) thread.join();
        bool good = true;
        for (std::uint32_t i = 0; i < world; ++i) {
            const auto& row = outcomes[i];
            good = good && row.error.empty() && row.copied && (world == 1 || (row.reduced && row.gathered));
            if (!row.error.empty()) std::cerr << "rank " << i << ": " << row.error << '\n';
            std::cout << std::boolalpha << "{\"scope\":\"synthetic_acl_no_model\",\"rank\":" << i
                      << ",\"world\":" << world << ",\"acl_int32_copy_exact\":" << row.copied
                      << ",\"hccl_int32_all_reduce_exact\":" << row.reduced
                      << ",\"hccl_int32_all_gather_exact\":" << row.gathered
                      << ",\"hccl_first_all_reduce_us\":" << row.reduce_us << "}\n";
        }
        return good ? 0 : 1;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
