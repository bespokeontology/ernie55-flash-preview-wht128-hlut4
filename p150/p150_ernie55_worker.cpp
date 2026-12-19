// SPDX-License-Identifier: Apache-2.0
// Pure C++20 Tenstorrent Blackhole P150A On-Device Tensix Worker for baidu/ERNIE-5.5-Flash (ernie5_5_moe)
// 100% uniform WHT128-HLUT4 (4.125 bpw, 8,448 B/superblock) + Native Blackhole SFPU SiTU-GLU(beta=4, lin=25).
// Zero host CPU expert math, zero Python anywhere!
// Dynamic topology support (zero code edits):
//   - 192G ("tp2"): 2x Blackhole P150A FABRIC_1D TP2 (I_shard=1024, 128 sb/proj, 110 cores/card, 33 L1 hot shards/card)
//   - 224G ("tp3"): 3x Blackhole P150A FABRIC_1D TP3 (I_shard=768,   96 sb/proj, 96 active/110 cores/card = 288 cores, 44 L1 hot shards/card = 42/42L)
//   - 224G/240G ("ep3"): 3x Blackhole P150A independent EP cards (I=2048, 256 sb/proj, 110 cores/card, 0 AllReduce)
// Wave-17 Cut W17.1: ERNIE55_P150_HOT_SHARDS overrides the hot-pin count (TP2 default 33) and the
// prefill/decode activation, accumulator and control tensors are L1-resident with a GDDR6 fallback.

#include "ernie55_p150_shm.hpp"
#include "ernie55_p150_spec.hpp"
#include "../src/ernie55_hlut4_pack.hpp"
// Stage 2 (Turn 2): static L1 CB0..CB6 planner + entrywise-COO Strassen-49 engine
// and the MXINT8 PCIe ring codec. Both are classic-include-guarded, zero-heap and
// define no `main` unless their SELFTEST macro is set.
#include "../tools/stage15/stage2_p150a_strassen49_cb_schedule.cpp"
#include "../tools/stage15/pcie_moe_mxint8_ring_codec.cpp"

#include <ttnn/device.hpp>
#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/ccl/broadcast/broadcast.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include <immintrin.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ernie55 {
namespace {

using namespace tt::tt_metal;

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

// Wave-12 Cut P12.4a: 64 -> 128 slots halves the prefill dispatch count per layer
// (bar 43.3 -> ~22). Verified safe against the 1,499,136 B L1 limit: kBatchSlots sizes
// ONLY GDDR6 DRAM tensors (x_tilized_, gate/up_partials_, z_rot_bf16_), while the Tensix
// circular-buffer geometry is fixed inside p150/kernels/ and does not scale with it.
// Wave-13 Cut W13.4a: default 128 -> 256 so a layer with <= 256 scheduled tiles collapses
// from two full 5-kernel passes (10 dispatches + 10 barriers) into a single pass. In L1,
// compact-gather CB 0 scales to 38,912 B (38.0 KiB: 256*128 B meta + 6 KiB scratch) and
// compact-scatter CBs scale to 155,648 B (152.0 KiB: cb5=69,632 B, cb6=40,960 B, cb7=16,384 B,
// plus 28 KiB tile CBs), strictly inside the 200 KiB kP150Fabric1DCbGuardPerCore budget.
// The per-core local_eids[] arrays in p150/kernels/ are sized 256 to match. Overridable at
// runtime via ERNIE55_P150_BATCH_SLOTS=32..256 for A/B testing.
static const uint32_t kBatchSlots = []() -> uint32_t {
    if (const char* ev = std::getenv("ERNIE55_P150_BATCH_SLOTS")) {
        const int v = std::atoi(ev);
        if (v >= 32 && v <= 256) return uint32_t(v);
    }
    return 256u;
}();
static constexpr uint32_t kMaxCompactSlots   = 640u;
static constexpr uint32_t kSlotIdsBytes      = 1344u;  // [0..1279]=640 uint16_t slot_ids, [1280..1343]=64 B ldesc
static constexpr uint32_t kL1SmallSizeBytes  = 0u;
static constexpr uint32_t kPrefillMaxRows    = 2048u;  // Wave-9 Pass 4: Single-pass 2048-row prefill (2x less GDDR6 weight streaming!)
static constexpr uint32_t kPageBytesHlut4    = 8448u;

// Wave-17 Cut W17.1: runtime-configurable Tensix L1 hot-expert pin count.
// TP2 default is 33 shards/card (102.09 MiB/card) instead of 41 (126.84 MiB/card), which frees
// 24.75 MiB/card for the L1-resident activation/accumulator/control tensors and the slot-serial
// K-split L1 ring. ERNIE55_P150_HOT_SHARDS=2..41 overrides it at runtime; the pin loop still
// degrades gracefully if the L1 allocator refuses the requested count.
static const uint32_t kHotShardsTp2 = p150_hot_shards_from_env(kP150DefaultHotL1Tp2, kP150MaxHotL1Tp2);
static const uint32_t kHotShardsTp3 = p150_hot_shards_from_env(kP150DefaultHotL1Tp3, kP150MaxHotL1Tp3);
static const uint32_t kHotShardsEp  = p150_hot_shards_from_env(kP150DefaultHotL1Ep,  kP150MaxHotL1Ep);

// Stage 17 Cut 17.1: Dynamic sysfs PCIe/ETH topology discovery per UMD chip_id
// (replaces hardcoded 2-card chip_id 0=x4 / chip_id 1=x16 assumption).
struct P150ChipSysfsInfo {
    int chip_id = -1;
    int dev_node = -1;
    std::string bdf = "unknown";
    std::string link_speed = "unknown";
    int link_width = 0;
    std::vector<int> eth_neighbors;
};

static std::string read_sysfs_line_trimmed(const std::string& p) {
    std::ifstream ifs(p);
    std::string s;
    if (!ifs || !std::getline(ifs, s)) return {};
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) ++b;
    return s.substr(b);
}

static std::map<int, P150ChipSysfsInfo> discover_p150_sysfs_topology() {
    std::map<int, P150ChipSysfsInfo> info;
    std::map<int, std::set<int>> eth_adj;
    try {
        const std::string desc_path = ttnn::cluster::serialize_cluster_descriptor();
        std::ifstream ifs(desc_path);
        std::string line;
        enum class Sec { None, Mmio, Eth };
        Sec sec = Sec::None;
        int pending_eth_chip = -1;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line[0] != ' ' && line[0] != '\t' && line[0] != '-') {
                if (line.rfind("chips_with_mmio:", 0) == 0) sec = Sec::Mmio;
                else if (line.rfind("ethernet_connections:", 0) == 0) { sec = Sec::Eth; pending_eth_chip = -1; }
                else sec = Sec::None;
                continue;
            }
            if (sec == Sec::Mmio) {
                const size_t dash = line.find('-');
                const size_t col = line.find(':', dash == std::string::npos ? 0u : dash + 1u);
                if (col != std::string::npos) {
                    const size_t a0 = (dash == std::string::npos) ? 0u : (dash + 1u);
                    const std::string s_chip = line.substr(a0, col - a0);
                    const std::string s_dev  = line.substr(col + 1u);
                    char* e1 = nullptr; char* e2 = nullptr;
                    const long cid = std::strtol(s_chip.c_str(), &e1, 10);
                    const long dev = std::strtol(s_dev.c_str(),  &e2, 10);
                    if (e1 != s_chip.c_str() && e2 != s_dev.c_str() && cid >= 0 && dev >= 0) {
                        auto& entry = info[int(cid)];
                        entry.chip_id = int(cid);
                        entry.dev_node = int(dev);
                    }
                }
            } else if (sec == Sec::Eth) {
                size_t pos = 0u;
                while ((pos = line.find("chip:", pos)) != std::string::npos) {
                    pos += 5u;
                    char* ep = nullptr;
                    const long cid = std::strtol(line.c_str() + pos, &ep, 10);
                    if (ep != line.c_str() + pos && cid >= 0) {
                        if (pending_eth_chip < 0) {
                            pending_eth_chip = int(cid);
                        } else {
                            if (pending_eth_chip != int(cid)) {
                                eth_adj[pending_eth_chip].insert(int(cid));
                                eth_adj[int(cid)].insert(pending_eth_chip);
                            }
                            pending_eth_chip = -1;
                        }
                    }
                }
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[P150-ERNIE55] Warning: cluster descriptor discovery failed (%s); falling back to sysfs scan\n", ex.what());
    }

    // Fallback if serialize_cluster_descriptor returned no MMIO entries
    if (info.empty()) {
        namespace fs = std::filesystem;
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator("/sys/class/tenstorrent", ec)) {
            const std::string nm = ent.path().filename().string();
            const size_t bang = nm.find('!');
            if (bang == std::string::npos) continue;
            const int dev = std::atoi(nm.c_str() + bang + 1u);
            auto& entry = info[dev];
            entry.chip_id = dev;
            entry.dev_node = dev;
        }
    }

    namespace fs = std::filesystem;
    for (auto& [cid, entry] : info) {
        if (entry.dev_node >= 0) {
            std::error_code ec;
            const fs::path dev_link = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(entry.dev_node)) / "device";
            const fs::path canon = fs::canonical(dev_link, ec);
            if (!ec) {
                entry.bdf = canon.filename().string();
                const std::string spd = read_sysfs_line_trimmed((canon / "current_link_speed").string());
                const std::string wid = read_sysfs_line_trimmed((canon / "current_link_width").string());
                if (!spd.empty()) entry.link_speed = spd;
                if (!wid.empty()) entry.link_width = std::atoi(wid.c_str());
            }
        }
        auto it = eth_adj.find(cid);
        if (it != eth_adj.end()) {
            entry.eth_neighbors.assign(it->second.begin(), it->second.end());
        }
        std::string nb_str = "[";
        for (size_t i = 0; i < entry.eth_neighbors.size(); ++i) {
            if (i > 0) nb_str += ",";
            nb_str += std::to_string(entry.eth_neighbors[i]);
        }
        nb_str += "]";
        std::printf("[P150-ERNIE55] Sysfs topology: chip_id=%d dev=/dev/tenstorrent/%d bdf=%s link=%s x%d eth_neighbors=%s\n",
                    entry.chip_id, entry.dev_node, entry.bdf.c_str(),
                    entry.link_speed.c_str(), entry.link_width, nb_str.c_str());
    }
    std::fflush(stdout);
    return info;
}

static uint32_t detect_x16_mesh_col(
    bool is_tp,
    const std::vector<int>& device_ids,
    const std::map<int, P150ChipSysfsInfo>& sysfs_map) noexcept
{
    if (!is_tp || device_ids.size() < 2u) return 0u;
    uint32_t best_col = 0u;
    int best_width = -1;
    int best_deg = -1;
    for (uint32_t col = 0u; col < uint32_t(device_ids.size()); ++col) {
        auto it = sysfs_map.find(device_ids[col]);
        if (it == sysfs_map.end()) continue;
        const int w = it->second.link_width;
        const int deg = int(it->second.eth_neighbors.size());
        // Prefer the widest PCIe link (x16) and break ties by highest ETH degree so
        // 0000:01:00.0 (Gen4 x16 center 800G hub at {0,1}) is chosen for 1-hop broadcast.
        if (w > best_width || (w == best_width && deg > best_deg)) {
            best_width = w;
            best_deg = deg;
            best_col = col;
        }
    }
    return best_col;
}

// Serializes only cold trace captures / untraced generic_op compiles across multi-card EP3 threads;
// hot steady-state replay_mesh_trace runs 100% lock-free in parallel across all 3 Blackhole cards.
static std::mutex g_p150_cold_trace_mu;

inline uint32_t float_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

void check_no_existing_p150_owner() {
    namespace fs = std::filesystem;
    const std::string self_pid = std::to_string(::getpid());
    for (const auto& proc : fs::directory_iterator("/proc")) {
        const auto pid = proc.path().filename().string();
        if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == self_pid) continue;
        std::error_code ec;
        fs::directory_iterator fd_it(proc.path() / "fd", fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : fd_it) {
            const auto link = fs::read_symlink(entry.path(), ec);
            if (ec) { ec.clear(); continue; }
            if (link.string().rfind("/dev/tenstorrent/", 0) == 0) {
                throw std::runtime_error("Blackhole P150A already owned by PID " + pid);
            }
        }
    }
}

// Wave-13 Cut W13.4a: one pinned Tensix L1 hot-expert entry (layer, local slot, hot index).
struct HotPinEntry {
    uint16_t layer;
    uint16_t slot;
    uint16_t hot_index;
};

struct LockedBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    explicit LockedBuffer(size_t nbytes) : size((nbytes + 4095ULL) & ~4095ULL) {
        if (::posix_memalign(&ptr, 4096, size) != 0) throw std::bad_alloc();
        (void)::mlock(ptr, size);
        std::memset(ptr, 0, size);
    }
    ~LockedBuffer() {
        if (ptr) {
            (void)::munlock(ptr, size);
            ::free(ptr);
        }
    }
    LockedBuffer(const LockedBuffer&) = delete;
    LockedBuffer& operator=(const LockedBuffer&) = delete;
};

CoreRangeSet make_core_set(const std::vector<CoreCoord>& coords) {
    std::set<CoreRange> ranges;
    for (const auto& c : coords) ranges.emplace(c, c);
    return CoreRangeSet(ranges);
}

CBDescriptor make_cb(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, {}, {}});
    return cb;
}

std::vector<uint32_t> make_accessor_args(std::initializer_list<const ttnn::Tensor*> tensors, std::vector<uint32_t> prefix = {}) {
    std::vector<uint32_t> out = std::move(prefix);
    for (const auto* t : tensors) {
        const auto a = TensorAccessorArgs(t->buffer()).get_compile_time_args();
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

KernelDescriptor make_kernel(
    const std::string& path,
    const CoreRangeSet& cores,
    KernelDescriptor::ConfigDescriptor config,
    std::vector<uint32_t> ct_args = {})
{
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Missing P150 kernel file: " + path);
    }
    KernelDescriptor kd;
    kd.kernel_source = path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = cores;
    kd.config = std::move(config);
    kd.compile_time_args = std::move(ct_args);
    return kd;
}

ttnn::Tensor run_generic_preserving_topology(
    const std::vector<ttnn::Tensor>& tensors,
    const ProgramDescriptor& program)
{
    if (tensors.empty()) throw std::invalid_argument("run_generic_preserving_topology: empty tensor list");
    const auto topo = tensors.back().tensor_topology();
    auto res = ttnn::generic_op(tensors, program);
    if (res.buffer() != tensors.back().buffer()) {
        throw std::runtime_error("ttnn::generic_op replaced caller-owned output buffer");
    }
    res.update_tensor_topology(topo);
    return res;
}

ttnn::Tensor alloc_l1(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout, bool sharded_axis0) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        sharded_axis0
            ? TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0)
            : TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

ttnn::Tensor alloc_dram_sharded0(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ttnn::Tensor alloc_dram_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

// Wave-17 Cut W17.1: L1-first allocation with a clean GDDR6 fallback.
// `l1_ok` is set to false when the L1 allocator refuses the request, so the caller can keep the
// tensor set DRAM-resident (and the budget model in ernie55_p150_spec.hpp stays exact).
ttnn::Tensor alloc_sharded0_l1_first(
    distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout, bool want_l1, bool& l1_ok)
{
    if (want_l1) {
        try {
            auto t = ttnn::create_device_tensor(
                TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
                &mesh,
                TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
            l1_ok = true;
            return t;
        } catch (...) {
            l1_ok = false;
        }
    }
    return alloc_dram_sharded0(mesh, shape, dtype, layout);
}

ttnn::Tensor alloc_replicated_l1_first(
    distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout, bool want_l1, bool& l1_ok)
{
    if (want_l1) {
        try {
            auto t = ttnn::create_device_tensor(
                TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
                &mesh,
                TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
            l1_ok = true;
            return t;
        } catch (...) {
            l1_ok = false;
        }
    }
    return alloc_dram_replicated(mesh, shape, dtype, layout);
}

void write_sharded_pair_blocking(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* tp0_data, const void* tp1_data) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0_data)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1_data))},
        true);
}

void write_sharded_triple_blocking(
    distributed::MeshDevice& mesh, ttnn::Tensor& dst,
    const void* tp0_data, const void* tp1_data, const void* tp2_data)
{
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0_data)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1_data)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(const_cast<void*>(tp2_data))},
        true);
}

void write_single_shard_blocking(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* data) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(data))},
        true);
}

inline constexpr uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >= 16) ? 2 : 0) + ((c >= 16) ? 1 : 0);
    return uint32_t(face * 256 + (r & 15) * 16 + (c & 15));
}

const std::array<std::array<uint16_t, 32>, 32>& tile_offset_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

inline void f32_row_add_avx2(const float* src_f32, float* dst_f32) noexcept {
    for (int j = 0; j < kLatentDim; j += 8) {
        _mm256_storeu_ps(dst_f32 + j, _mm256_add_ps(_mm256_loadu_ps(dst_f32 + j), _mm256_loadu_ps(src_f32 + j)));
    }
}

inline void f32_row_to_bf16_avx2(const float* src_f32, uint16_t* dst_bf16) noexcept {
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);
    for (int j = 0; j < kLatentDim; j += 16) {
        const __m256i u0 = _mm256_castps_si256(_mm256_loadu_ps(src_f32 + j));
        const __m256i u1 = _mm256_castps_si256(_mm256_loadu_ps(src_f32 + j + 8));
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
        const __m256i pk = _mm256_packus_epi32(r0, r1);
        const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + j), ord);
    }
}

inline void f16_row_to_bf16_avx2(const uint16_t* src_f16, uint16_t* dst_bf16) noexcept {
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);
    for (int j = 0; j < kLatentDim; j += 16) {
        const __m256i u0 = _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + j))));
        const __m256i u1 = _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_f16 + j + 8))));
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
        const __m256i pk = _mm256_packus_epi32(r0, r1);
        const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + j), ord);
    }
}

inline void bf16_row_add_bf16_avx2(const uint16_t* src_bf16, uint16_t* dst_bf16) noexcept {
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);
    for (int j = 0; j < kLatentDim; j += 16) {
        const __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bf16 + j))), 16));
        const __m256 d0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst_bf16 + j))), 16));
        const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bf16 + j + 8))), 16));
        const __m256 d1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst_bf16 + j + 8))), 16));
        const __m256i u0 = _mm256_castps_si256(_mm256_add_ps(s0, d0));
        const __m256i u1 = _mm256_castps_si256(_mm256_add_ps(s1, d1));
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
        const __m256i pk = _mm256_packus_epi32(r0, r1);
        const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + j), ord);
    }
}

inline void bf16_row_to_f32_avx2(const uint16_t* src_bf16, float* dst_f32) noexcept {
    for (int j = 0; j < kLatentDim; j += 8) {
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bf16 + j));
        const __m256i f8 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
        _mm256_storeu_ps(dst_f32 + j, _mm256_castsi256_ps(f8));
    }
}

inline void bf16_row_add_to_f32_avx2(const uint16_t* src_bf16, float* dst_f32) noexcept {
    for (int j = 0; j < kLatentDim; j += 8) {
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bf16 + j));
        const __m256  f8 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16));
        _mm256_storeu_ps(dst_f32 + j, _mm256_add_ps(_mm256_loadu_ps(dst_f32 + j), f8));
    }
}

void build_wht128_block_matrix_local(int blk, const uint64_t* signs_tp, float q_mat[128][128]) {
    constexpr float kInvSqrt128 = 0.08838834764831844655f;
    const uint64_t s0 = signs_tp[size_t(blk) * 2u + 0u];
    const uint64_t s1 = signs_tp[size_t(blk) * 2u + 1u];
    for (int r = 0; r < 128; ++r) {
        const bool neg = (r < 64) ? (((s0 >> r) & 1ULL) != 0ULL) : (((s1 >> (r - 64)) & 1ULL) != 0ULL);
        const float sr = neg ? -kInvSqrt128 : kInvSqrt128;
        for (int c = 0; c < 128; ++c) {
            const int pop = __builtin_popcount(unsigned(r & c));
            q_mat[r][c] = (pop & 1) ? -sr : sr;
        }
    }
}

void build_wht_tiles_bf16(const uint64_t* signs_blk, int num_blocks, std::vector<uint16_t>& out_tiles) {
    const auto& t_lut = tile_offset_lut();
    out_tiles.assign(size_t(num_blocks) * 16u * 1024u, 0u);
    float q_mat[128][128];
    for (int blk = 0; blk < num_blocks; ++blk) {
        build_wht128_block_matrix_local(blk, signs_blk, q_mat);
        for (int rt = 0; rt < 4; ++rt) {
            for (int ct = 0; ct < 4; ++ct) {
                uint16_t* dst = out_tiles.data() + (size_t(blk) * 16u + size_t(rt * 4 + ct)) * 1024u;
                for (int r = 0; r < 32; ++r)
                    for (int c = 0; c < 32; ++c)
                        dst[t_lut[size_t(r)][size_t(c)]] = f32_to_bf16_rne(q_mat[rt * 32 + r][ct * 32 + c]);
            }
        }
    }
}

uint32_t choose_decode_slot_bucket(uint32_t active) {
    // Wave-11 Turn-8 Pillar III + Wave-17 Cut W17.1: exact 1:1 pre-captured buckets for active <= 24
    // eliminate 100% of dummy padded decode slots across M=1..8 (DSpark M=6 and tree M=8).
    if (active <= 24u) return std::max<uint32_t>(1u, active);
    static constexpr uint32_t kBuckets[] = {28u, 32u, 40u, 48u, 64u};
    for (uint32_t b : kBuckets) if (active <= b) return b;
    return std::min<uint32_t>(((active + kBatchSlots - 1u) / kBatchSlots) * kBatchSlots, kMaxCompactSlots);
}

uint32_t choose_compact_slot_bucket(uint32_t active) {
    // Wave-11 Turn-8 Pillar I: uniform 16-slot buckets halve wasted prefill padding slots.
    constexpr uint32_t step = 16u;
    const uint32_t rounded = ((active + step - 1u) / step) * step;
    return std::min<uint32_t>(std::max<uint32_t>(16u, rounded), kMaxCompactSlots);
}

// ============================================================================
// Universal WHT128-HLUT4 Superblock Swizzlers (canonical Hlut4Tile32x32 [64x64] -> Tensix 8,448 B face pages)
// ============================================================================
void swizzle_hlut4_superblock_4x4(const Hlut4Tile32x32* tp16[4][4], uint8_t* pg) noexcept {
    const auto& t_lut = tile_offset_lut();
    uint32_t* w_nib0 = reinterpret_cast<uint32_t*>(pg + 0u);
    uint32_t* w_nib1 = reinterpret_cast<uint32_t*>(pg + 4096u);
    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(pg + 8192u);
    for (int ks = 0; ks < 4; ++ks)
        for (int ns = 0; ns < 4; ++ns)
            std::memcpy(sc_dst + (ks * 4 + ns) * 8, tp16[ks][ns]->scales_f16, 16u);

    for (int rk = 0; rk < 32; ++rk) {
        const auto& roff = t_lut[size_t(rk)];
        const int wi_k = rk >> 3;
        const int sh_k = 4 * (rk & 7);
        for (int cn = 0; cn < 32; ++cn) {
            const int w_idx = cn * 4 + wi_k;
            uint32_t nib0 = 0u, nib1 = 0u;
            for (int ks = 0; ks < 2; ++ks) {
                for (int ns = 0; ns < 4; ++ns) {
                    const uint32_t nb0 = (tp16[ks][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    const uint32_t nb1 = (tp16[ks + 2][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    nib0 |= (nb0 << (4u * uint32_t(ks * 4 + ns)));
                    nib1 |= (nb1 << (4u * uint32_t(ks * 4 + ns)));
                }
            }
            const uint32_t tidx = roff[size_t(cn)];
            w_nib0[tidx] = nib0;
            w_nib1[tidx] = nib1;
        }
    }
}

void pack_hlut4_expert_tp2(const Hlut4Tile32x32* tiles, bool is_down, uint8_t* tp0_dst, uint8_t* tp1_dst) noexcept {
    constexpr int kt_full = 64;
    const int nt4 = is_down ? 16 : 8;
    const int kt4 = is_down ? 8  : 16;
    for (int tp = 0; tp < 2; ++tp) {
        uint8_t* dst = (tp == 0) ? tp0_dst : tp1_dst;
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                const int nt_base = (is_down ? nb4 : (tp * 8 + nb4)) * 4;
                const int kt_base = (is_down ? (tp * 8 + kb4) : kb4) * 4;
                const Hlut4Tile32x32* tp16[4][4];
                for (int ks = 0; ks < 4; ++ks)
                    for (int ns = 0; ns < 4; ++ns)
                        tp16[ks][ns] = &tiles[size_t(nt_base + ns) * size_t(kt_full) + size_t(kt_base + ks)];
                swizzle_hlut4_superblock_4x4(tp16, dst + size_t(nb4 * kt4 + kb4) * kPageBytesHlut4);
            }
        }
    }
}

// Stage 18 Cut 18.1: Exact zero-padded [6, 5, 5] -> [6, 6, 6] WHT128 superblock sharding across 3 TP3 cards
// (I_shard = 768, 96 superblocks/proj/card, padded superblock 5 on cards 1 & 2 has q_nib4=0 and scales_f16=0x0000).
void pack_hlut4_expert_tp3(
    const Hlut4Tile32x32* tiles, bool is_down,
    uint8_t* tp0_dst, uint8_t* tp1_dst, uint8_t* tp2_dst) noexcept
{
    constexpr int kt_full = 64;
    constexpr int kBaseBlk[3]   = {0, 6, 11};
    constexpr int kActiveBlk[3] = {6, 5, 5};
    uint8_t* dsts[3] = {tp0_dst, tp1_dst, tp2_dst};
    const int nt4 = is_down ? 16 : 6;
    const int kt4 = is_down ? 6  : 16;
    for (int tp = 0; tp < 3; ++tp) {
        uint8_t* dst = dsts[tp];
        const int base_blk = kBaseBlk[tp];
        const int act_blk  = kActiveBlk[tp];
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                uint8_t* pg = dst + size_t(nb4 * kt4 + kb4) * kPageBytesHlut4;
                const int sh_blk = is_down ? kb4 : nb4;
                if (sh_blk >= act_blk) {
                    std::memset(pg, 0, kPageBytesHlut4);
                    continue;
                }
                const int nt_base = (is_down ? nb4 : (base_blk + nb4)) * 4;
                const int kt_base = (is_down ? (base_blk + kb4) : kb4) * 4;
                const Hlut4Tile32x32* tp16[4][4];
                for (int ks = 0; ks < 4; ++ks)
                    for (int ns = 0; ns < 4; ++ns)
                        tp16[ks][ns] = &tiles[size_t(nt_base + ns) * size_t(kt_full) + size_t(kt_base + ks)];
                swizzle_hlut4_superblock_4x4(tp16, pg);
            }
        }
    }
}

void pack_hlut4_expert_ep(const Hlut4Tile32x32* tiles, uint8_t* dst) noexcept {
    constexpr int kt_full = 64;
    for (int nb4 = 0; nb4 < 16; ++nb4) {
        for (int kb4 = 0; kb4 < 16; ++kb4) {
            const int nt_base = nb4 * 4;
            const int kt_base = kb4 * 4;
            const Hlut4Tile32x32* tp16[4][4];
            for (int ks = 0; ks < 4; ++ks)
                for (int ns = 0; ns < 4; ++ns)
                    tp16[ks][ns] = &tiles[size_t(nt_base + ns) * size_t(kt_full) + size_t(kt_base + ks)];
            swizzle_hlut4_superblock_4x4(tp16, dst + size_t(nb4 * 16 + kb4) * kPageBytesHlut4);
        }
    }
}

struct WorkerConfig {
    std::string weight_root     = "./checkpoints/active";
    std::string topology_path   = "./config/topology_192g.json";
    std::string config_path     = "./meta/bf16/config.json";
    std::string kernels_dir     = "./p150/kernels";
    std::string shm_name        = "/ernie55_p150_ipc";
    int group_id                = 0;
    bool enable_trace           = true;
    bool x16_relay              = true;
    bool self_test              = false;
    bool synthetic_self_test    = false;
    int max_layers_load         = kNumMoeTotalWithDspark; // 45 (L01..L42 backbone + L43..L45 3L DSpark)
    float situ_beta             = kSituBeta;
    float situ_linear_beta      = kSituLinearBeta;
};

struct ResidentLayerBank {
    uint32_t layer = 0;
    uint32_t n_experts = 0;
    ttnn::Tensor gate_pages;
    ttnn::Tensor up_pages;
    ttnn::Tensor down_pages;
    ttnn::Tensor wht_q_i;
    std::array<uint16_t, 256> hot_slot_for_eid = []() {
        std::array<uint16_t, 256> a{};
        a.fill(0xFFFFu);
        return a;
    }();
};

struct TraceSlot {
    std::optional<tt::tt_metal::distributed::MeshTraceId> id;
    bool warmed  = false;
    bool skipped = false;
};

// ============================================================================
// Unified Blackhole P150A Engine Instance
//   mode_ == TP2 : 1x2 MeshDevice (FABRIC_1D TP2, 2 cards, I_shard=1024, 128 sb/proj)
//   mode_ == TP3 : 1x3 MeshDevice (FABRIC_1D TP3, 3 cards, I_shard=768,   96 sb/proj, 288 active cores)
//   mode_ == EP  : 1x1 MeshDevice (single independent EP card, I=2048,   256 sb/proj, 0 AllReduce)
// ============================================================================
class P150Ernie55Mesh {
public:
    P150Ernie55Mesh(
        const WorkerConfig& cfg,
        Ernie55P150Mode mode,
        std::vector<int> device_ids,
        int group_expert_begin,
        int group_expert_end,
        uint32_t trace_mib,
        uint32_t card_rank = 0u,
        uint32_t card_stride = 1u,
        std::shared_ptr<distributed::MeshDevice> preopened_mesh = nullptr,
        const std::map<int, P150ChipSysfsInfo>* sysfs_map = nullptr)
        : cfg_(cfg),
          mode_(mode),
          device_ids_(std::move(device_ids)),
          group_expert_begin_(group_expert_begin),
          group_expert_end_(group_expert_end),
          card_rank_(card_rank),
          card_stride_(std::max<uint32_t>(1u, card_stride)),
          n_experts_([&]() -> uint32_t {
              const int tot = std::max(0, group_expert_end - group_expert_begin);
              const uint32_t st = std::max<uint32_t>(1u, card_stride);
              if (int(card_rank) >= tot) return 0u;
              return uint32_t((tot - int(card_rank) + int(st) - 1) / int(st));
          }()),
          sb_per_proj_(mode == ERNIE55_P150_MODE_TP3 ? kP150Tp3SbPerProj : (mode == ERNIE55_P150_MODE_TP2 ? kP150Tp2SbPerProj : kP150EpSbPerProj)),
          inter_tiles_(mode == ERNIE55_P150_MODE_TP3 ? kP150Tp3InterTiles : (mode == ERNIE55_P150_MODE_TP2 ? kP150Tp2InterTiles : kP150EpInterTiles)),
          nt4_gu_(mode == ERNIE55_P150_MODE_TP3 ? 6u : (mode == ERNIE55_P150_MODE_TP2 ? 8u : 16u)),
          kt4_dn_(mode == ERNIE55_P150_MODE_TP3 ? 6u : (mode == ERNIE55_P150_MODE_TP2 ? 8u : 16u)),
          // Stage 18 Hybrid TP3: Decode lights up 96 cores/card (288 active Tensix cores across 3 cards,
          // k_splits_gu=16, k_splits_dn=6, num_sb_core=1) to halve per-core HLUT4 work on M=1..32,
          // while Prefill uses 48 cores/card (k_splits_gu=8, k_splits_dn=3, num_sb_core=2) to halve
          // GDDR6 partial R/W traffic on M=2048. Both share exact 1:1 down_partials_ == gate_partials_ alias!
          k_splits_gu_dec_([&]() -> uint32_t {
              if (mode == ERNIE55_P150_MODE_TP3) {
                  const char* ev = std::getenv("ERNIE55_P150_TP3_DEC48");
                  return (ev && ev[0] == '1') ? 8u : 16u;
              }
              return (mode == ERNIE55_P150_MODE_TP2) ? 8u : 4u;
          }()),
          k_splits_dn_dec_([&]() -> uint32_t {
              if (mode == ERNIE55_P150_MODE_TP3) {
                  const char* ev = std::getenv("ERNIE55_P150_TP3_DEC48");
                  return (ev && ev[0] == '1') ? 3u : 6u;
              }
              return 4u;
          }()),
          num_sb_core_dec_([&]() -> uint32_t {
              if (mode == ERNIE55_P150_MODE_TP3) {
                  const char* ev = std::getenv("ERNIE55_P150_TP3_DEC48");
                  return (ev && ev[0] == '1') ? 2u : 1u;
              }
              return (mode == ERNIE55_P150_MODE_TP2) ? 2u : 4u;
          }()),
          k_splits_gu_pf_(mode == ERNIE55_P150_MODE_TP3 ? 8u : (mode == ERNIE55_P150_MODE_TP2 ? 8u : 4u)),
          k_splits_dn_pf_(mode == ERNIE55_P150_MODE_TP3 ? 3u : 4u),
          num_sb_core_pf_(mode == ERNIE55_P150_MODE_TP3 ? 2u : (mode == ERNIE55_P150_MODE_TP2 ? 2u : 4u)),
          beta_bits_(float_bits(cfg.situ_beta)),
          beta_recip_bits_(float_bits(1.0f / cfg.situ_beta)),
          lin_bits_(float_bits(cfg.situ_linear_beta)),
          lin_recip_bits_(float_bits(1.0f / cfg.situ_linear_beta)),
          x16_coord_(0, 0)
    {
        trace_region_bytes_ = cfg_.enable_trace ? (trace_mib << 20) : 0u;
        if (preopened_mesh) {
            mesh_ = std::move(preopened_mesh);
        } else {
            const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
            const ttnn::MeshShape mshape = (mode_ == ERNIE55_P150_MODE_TP3)
                ? ttnn::MeshShape{1, 3}
                : ((mode_ == ERNIE55_P150_MODE_TP2) ? ttnn::MeshShape{1, 2} : ttnn::MeshShape{1, 1});
            // For 1x3 TP3, let SystemMesh map the physical linear ETH order from the mesh graph descriptor
            // (passing empty physical_device_ids avoids forcing non-adjacent endpoints together).
            const std::vector<int> open_ids = (mode_ == ERNIE55_P150_MODE_TP3) ? std::vector<int>{} : device_ids_;
            mesh_ = ttnn::distributed::open_mesh_device(
                mshape, kL1SmallSizeBytes, trace_region_bytes_, 1, dispatch, std::nullopt, open_ids);
        }

        // Resolve actual physical chip_id at each mesh column so x16_coord_ is strictly pinned to an x16 link
        // (never the x4 center chip 41:00.0 on the 1x3 linear mesh!).
        const uint32_t mesh_cols = uint32_t(mesh_->shape()[1]);
        std::vector<int> actual_col_ids;
        actual_col_ids.reserve(mesh_cols);
        for (uint32_t col = 0u; col < mesh_cols; ++col) {
            const int cid = int(mesh_->get_device(0u, col)->id());
            actual_col_ids.push_back(cid);
            if (sysfs_map) {
                auto it = sysfs_map->find(cid);
                if (it != sysfs_map->end()) {
                    std::printf("[P150-ERNIE55] Mesh coord {0,%u} -> chip_id=%d bdf=%s link=%s x%d\n",
                                col, cid, it->second.bdf.c_str(), it->second.link_speed.c_str(), it->second.link_width);
                }
            }
        }
        device_ids_ = actual_col_ids;
        const uint32_t best_x16_col = sysfs_map
            ? detect_x16_mesh_col(is_tp(), device_ids_, *sysfs_map)
            : (is_tp() ? (mesh_cols > 1u ? 1u : 0u) : 0u);
        x16_coord_ = distributed::MeshCoordinate{0, best_x16_col};

        grid_ = mesh_->compute_with_storage_grid_size();
        total_cores_ = uint32_t(grid_.x * grid_.y);
        const uint32_t min_cores_req = (mode_ == ERNIE55_P150_MODE_TP3) ? 96u : 64u;
        if (total_cores_ < min_cores_req) {
            throw std::runtime_error("Blackhole P150A grid too small for ERNIE-5.5 (" +
                                     std::to_string(total_cores_) + " < " + std::to_string(min_cores_req) + ")");
        }

        const uint32_t inter_dim = inter_tiles_ * 32u;
        // Wave-17 Cut W17.1 / Stage 18 Cut 18.1: activation/accumulator/control tensors are L1-first.
        const uint32_t hot_shards_req = (mode_ == ERNIE55_P150_MODE_TP3)
            ? kHotShardsTp3 : ((mode_ == ERNIE55_P150_MODE_TP2) ? kHotShardsTp2 : kHotShardsEp);
        const bool want_xrm_l1 = []() -> bool {
            if (const char* ev = std::getenv("ERNIE55_P150_XRM_L1")) return ev[0] != '0';
            return true;
        }();
        l1_activations_ = is_tp() && p150_l1_fits(hot_shards_req, sb_per_proj_, true);
        l1_xrm_         = l1_activations_ && want_xrm_l1;
        l1_control_     = p150_l1_fits(hot_shards_req, sb_per_proj_, false);
        bool l1_ok_a = false, l1_ok_c = false, l1_ok_r = false;
        x_tilized_           = alloc_dram_replicated(*mesh_, Shape({1, kBatchSlots, 32u, kP150LatentK}), DataType::BFLOAT16, Layout::TILE);
        x_decode_src_        = alloc_dram_replicated(*mesh_, Shape({1, 1u, 32u, kP150LatentK}), DataType::BFLOAT16, Layout::TILE);
        slot_ids_src_        = alloc_dram_replicated(*mesh_, Shape({1, 1, 1, kSlotIdsBytes / 2u}), DataType::UINT16, Layout::ROW_MAJOR);
        weights_decode64_src_= alloc_dram_replicated(*mesh_, Shape({1, 64u, 32u, 32u}), DataType::FLOAT32, Layout::TILE);
        weights_tiled_src_   = alloc_dram_replicated(*mesh_, Shape({1, kMaxCompactSlots, 32u, 32u}), DataType::FLOAT32, Layout::TILE);
        weights_tiled_       = weights_tiled_src_;
        const uint32_t k_splits_gu_alloc = std::max(k_splits_gu_dec_, k_splits_gu_pf_);
        gate_partials_       = alloc_dram_sharded0(*mesh_, Shape({1, k_splits_gu_alloc, kBatchSlots * 32u, inter_dim}), DataType::FLOAT32, Layout::TILE);
        up_partials_         = alloc_dram_sharded0(*mesh_, Shape({1, k_splits_gu_alloc, kBatchSlots * 32u, inter_dim}), DataType::FLOAT32, Layout::TILE);
        z_rot_bf16_          = alloc_dram_sharded0(*mesh_, Shape({1, 1, kBatchSlots * 32u, inter_dim}), DataType::BFLOAT16, Layout::TILE);
        down_partials_       = gate_partials_;  // Exact 1:1 alias in TP2 (8*32==4*64), TP3 dec (16*24==6*64) & pf (8*24==3*64), AND EP!
        combined_f32_        = alloc_sharded0_l1_first(*mesh_, Shape({1, 1, 32u, kP150LatentK}), DataType::FLOAT32, Layout::TILE, l1_control_, l1_ok_c);
        x_rm_src_            = alloc_dram_replicated(*mesh_, Shape({1, 1, kPrefillMaxRows, kP150LatentK}), DataType::BFLOAT16, Layout::TILE);
        slot_meta_src_       = alloc_dram_replicated(*mesh_, Shape({1, 1, kMaxCompactSlots, 64u}), DataType::UINT32, Layout::ROW_MAJOR);
        y_accum_f32_         = alloc_sharded0_l1_first(*mesh_, Shape({1, 1, kPrefillMaxRows, kP150LatentK}), DataType::FLOAT32, Layout::TILE, l1_activations_, l1_ok_a);
        l1_lut_              = alloc_replicated_l1_first(*mesh_, Shape({1, uint32_t(kTotalLayersWithEcho), 256u}), DataType::UINT16, Layout::ROW_MAJOR, l1_control_, l1_ok_c);
        dummy_hot_           = alloc_sharded0_l1_first(*mesh_, Shape({1, 1u, kPageBytesHlut4 / 4u}), DataType::UINT32, Layout::ROW_MAJOR, l1_control_ && l1_ok_c, l1_ok_r);
        if (is_tp()) {
            bool l1_ok_sm = false, l1_ok_xd = false, l1_ok_si = false, l1_ok_wd = false, l1_ok_xm = false;
            slot_meta_dst_    = alloc_replicated_l1_first(*mesh_, Shape({1, 1, kMaxCompactSlots, 64u}), DataType::UINT32, Layout::ROW_MAJOR, l1_control_ && l1_ok_c, l1_ok_sm);
            x_decode_         = alloc_replicated_l1_first(*mesh_, Shape({1, 1u, 32u, kP150LatentK}), DataType::BFLOAT16, Layout::TILE, l1_control_ && l1_ok_c, l1_ok_xd);
            slot_ids_         = alloc_replicated_l1_first(*mesh_, Shape({1, 1, 1, kSlotIdsBytes / 2u}), DataType::UINT16, Layout::ROW_MAJOR, l1_control_ && l1_ok_c, l1_ok_si);
            weights_decode64_ = alloc_replicated_l1_first(*mesh_, Shape({1, 64u, 32u, 32u}), DataType::FLOAT32, Layout::TILE, l1_control_ && l1_ok_c, l1_ok_wd);
            if (l1_xrm_ && l1_ok_a) {
                x_rm_dst_ = alloc_replicated_l1_first(*mesh_, Shape({1, 1, kPrefillMaxRows, kP150LatentK}), DataType::BFLOAT16, Layout::TILE, true, l1_ok_xm);
                l1_xrm_ = l1_ok_xm;
            }
            l1_ok_c = l1_ok_c && l1_ok_sm && l1_ok_xd && l1_ok_si && l1_ok_wd;
        }
        l1_activations_ = l1_activations_ && l1_ok_a;
        l1_xrm_         = l1_xrm_ && l1_activations_;
        l1_control_     = l1_control_ && l1_ok_c;

        if (!is_tp()) {
            x_decode_         = x_decode_src_;
            slot_ids_         = slot_ids_src_;
            weights_decode64_ = weights_decode64_src_;
            weights_tiled_    = weights_tiled_src_;
            slot_meta_dst_    = slot_meta_src_;
            x_rm_dst_         = x_rm_src_;
        }

        // Pin ultra-hot WHT128-HLUT4 experts into on-die Tensix L1 SRAM while guaranteeing the
        // CB guard AND simultaneous headroom for L1 activation/control tensors on Bank 0.
        const uint32_t max_l1_cap = (mode_ == ERNIE55_P150_MODE_TP3)
            ? kP150MaxHotL1Tp3 : ((mode_ == ERNIE55_P150_MODE_TP2) ? kP150MaxHotL1Tp2 : kP150MaxHotL1Ep);
        const uint32_t max_try = std::min<uint32_t>(hot_shards_req, max_l1_cap);
        const uint32_t cb_guard_per_core = is_tp() ? kP150Fabric1DCbGuardPerCore : kP150EpCbGuardPerCore;
        const uint32_t guard_pages = (total_cores_ * cb_guard_per_core) / 4096u;
        for (uint32_t k_try = max_try; k_try >= 2u; --k_try) {
            try {
                auto hg = alloc_l1(*mesh_, Shape({1, k_try * sb_per_proj_, kPageBytesHlut4 / 4u}), DataType::UINT32, Layout::ROW_MAJOR, true);
                auto hu = alloc_l1(*mesh_, Shape({1, k_try * sb_per_proj_, kPageBytesHlut4 / 4u}), DataType::UINT32, Layout::ROW_MAJOR, true);
                auto hd = alloc_l1(*mesh_, Shape({1, k_try * sb_per_proj_, kPageBytesHlut4 / 4u}), DataType::UINT32, Layout::ROW_MAJOR, true);
                // x_rm_dst_, y_accum_f32_, and all L1 control tensors are ALREADY allocated above,
                // so holding cb_guard simultaneously here proves exact Bank-0 fit for all 110 cores!
                auto cb_guard = alloc_l1(*mesh_, Shape({1, guard_pages, 1024u}), DataType::UINT32, Layout::ROW_MAJOR, true);
                (void)cb_guard;
                hot_gate_l1_ = std::move(hg);
                hot_up_l1_   = std::move(hu);
                hot_down_l1_ = std::move(hd);
                num_hot_shards_ = k_try;
                pinned_hot_l1_bytes_per_card_ = hot_gate_l1_->buffer()->size() + hot_up_l1_->buffer()->size() + hot_down_l1_->buffer()->size();
                break;
            } catch (...) {
                hot_gate_l1_.reset();
                hot_up_l1_.reset();
                hot_down_l1_.reset();
            }
        }
        // The achieved pin count can be lower than requested; re-check the activation budget so a
        // degraded pin set never leaves the L1 over-subscribed.
        if (num_hot_shards_ < hot_shards_req) {
            l1_activations_ = l1_activations_ && p150_l1_fits(num_hot_shards_, sb_per_proj_, true);
            l1_control_     = l1_control_ && p150_l1_fits(num_hot_shards_, sb_per_proj_, false);
        }

        std::memset(host_slot_lut_.ptr, 0xFF, host_slot_lut_.size);
        const distributed::MeshCoordinateRange all_devs(mesh_->shape());
        auto& cq = mesh_->mesh_command_queue();
        cq.enqueue_write_shard_to_sub_grid(l1_lut_->mesh_buffer(), host_slot_lut_.ptr, all_devs, false, BufferRegion(0, l1_lut_->buffer()->size()));

        if (is_tp() && !l1_xrm_) {
            run_bcast_prefill_untraced();
        }
        run_reduce_decode_untraced();
        run_reduce_prefill_untraced();
        cq.finish();

        const char* mode_desc = (mode_ == ERNIE55_P150_MODE_TP3)
            ? "1x3 TP3 FABRIC_1D_RING"
            : ((mode_ == ERNIE55_P150_MODE_TP2) ? "1x2 TP2 FABRIC_1D" : "1x1 EP");
        std::printf("[P150-ERNIE55] Opened %s Blackhole mesh (dev0=%d rank=%u/%u grid=%ux%u=%u cores, active_dec=%u/card active_pf=%u/card, group=[%d..%d) local=%u/L, "
                    "sb/proj=%u, hot_L1=%u shards/card [%.2f MiB total], SiTU(%.1f,%.1f), max_rows=%u, x16_coord={0,%u}, trace=%d, "
                    "L1_act=%d, L1_ctrl=%d, L1_per_core=%llu B/%u B)\n",
                    mode_desc,
                    device_ids_.empty() ? -1 : device_ids_[0], card_rank_, card_stride_,
                    unsigned(grid_.x), unsigned(grid_.y), total_cores_,
                    nt4_gu_ * k_splits_gu_dec_, nt4_gu_ * k_splits_gu_pf_,
                    group_expert_begin_, group_expert_end_, n_experts_, sb_per_proj_,
                    num_hot_shards_, double(pinned_hot_l1_bytes_per_card_ * uint64_t(tp_cards())) / 1048576.0,
                    cfg_.situ_beta, cfg_.situ_linear_beta, kPrefillMaxRows, unsigned(x16_coord_[1]), int(cfg_.enable_trace),
                    int(l1_activations_), int(l1_control_),
                    (unsigned long long)p150_l1_per_core_bytes(num_hot_shards_, sb_per_proj_, l1_activations_),
                    unsigned(kP150Fabric1DBankBytes));
        std::fflush(stdout);
    }

    ~P150Ernie55Mesh() {
        if (mesh_) {
            mesh_->mesh_command_queue().finish();
            for (auto& [k, tr] : op_traces_) { if (tr.id) mesh_->release_mesh_trace(*tr.id); }
            for (auto& tr : reduce_traces_)  { if (tr.id) mesh_->release_mesh_trace(*tr.id); }
            for (auto& tr : bcast_traces_)   { if (tr.id) mesh_->release_mesh_trace(*tr.id); }
            hot_down_l1_.reset();
            hot_up_l1_.reset();
            hot_gate_l1_.reset();
            dummy_hot_.reset();
            l1_lut_.reset();
            y_accum_f32_.reset();
            slot_meta_dst_.reset();
            slot_meta_src_.reset();
            x_rm_dst_.reset();
            x_rm_src_.reset();
            for (auto& t : finish_decode_) t = ttnn::Tensor();
            for (auto& t : finish_prefill_) t = ttnn::Tensor();
            combined_f32_ = ttnn::Tensor();
            down_partials_ = ttnn::Tensor();
            z_rot_bf16_ = ttnn::Tensor();
            up_partials_ = ttnn::Tensor();
            gate_partials_ = ttnn::Tensor();
            weights_tiled_ = ttnn::Tensor();
            weights_decode64_ = ttnn::Tensor();
            slot_ids_ = ttnn::Tensor();
            x_decode_ = ttnn::Tensor();
            weights_tiled_src_ = ttnn::Tensor();
            weights_decode64_src_ = ttnn::Tensor();
            slot_ids_src_ = ttnn::Tensor();
            x_decode_src_ = ttnn::Tensor();
            x_tilized_ = ttnn::Tensor();
            for (auto& l : layers_) l.reset();
            mesh_->mesh_command_queue().finish();
            ttnn::distributed::close_mesh_device(mesh_);
        }
    }

    bool is_tp() const noexcept { return mode_ != ERNIE55_P150_MODE_EP; }
    bool is_tp3() const noexcept { return mode_ == ERNIE55_P150_MODE_TP3; }
    uint32_t tp_cards() const noexcept {
        return (mode_ == ERNIE55_P150_MODE_TP3) ? 3u : ((mode_ == ERNIE55_P150_MODE_TP2) ? 2u : 1u);
    }
    uint32_t n_experts() const noexcept { return n_experts_; }
    uint32_t num_hot_shards() const noexcept { return num_hot_shards_; }
    uint64_t pinned_l1_bytes_total() const noexcept { return pinned_hot_l1_bytes_per_card_ * uint64_t(tp_cards()); }
    uint64_t gddr6_bytes_per_card() const noexcept { return gddr6_bytes_per_card_; }
    uint64_t stat_total_slots() const noexcept { return stat_total_slots_; }
    uint64_t stat_l1_hits() const noexcept { return stat_l1_hits_; }
    uint64_t cold194_hash64() const noexcept { return vslot_plan_.cold194_hash64; }
    uint32_t vslot_to_disk_slot(int layer_idx, uint32_t vslot) const noexcept {
        if (layer_idx >= 0 && layer_idx < kTotalLayersWithEcho && vslot < uint32_t(kNumRoutedExperts)) {
            return uint32_t(vslot_plan_.vslot_to_disk_slot[size_t(layer_idx)][size_t(vslot)]);
        }
        return vslot;
    }
    // ---- Stage 2 (Turn 2): L1 CB plan + MXINT8 ring counters ----
    uint64_t stat_mxint8_prefill_calls() const noexcept { return stat_mxint8_prefill_calls_; }
    uint64_t stat_strassen49_l1_bytes_m64() const noexcept { return l1_plan_m64_.total_cb_bytes; }
    uint64_t stat_strassen49_l1_bytes_m256() const noexcept { return l1_plan_m256_.total_cb_bytes; }
    bool l1_plan_locked() const noexcept { return l1_plan_locked_; }

    void load_synthetic_layer1(const std::vector<Hlut4Tile32x32>& all_exp_tiles,
                               const std::vector<uint64_t>& signs_inter) {
        const size_t exp_card_b = size_t(sb_per_proj_) * kPageBytesHlut4;
        const size_t bank_b = size_t(n_experts_) * exp_card_b;
        std::vector<uint8_t> g0(bank_b), g1(is_tp() ? bank_b : 0u), g2(is_tp3() ? bank_b : 0u);
        std::vector<uint8_t> u0(bank_b), u1(is_tp() ? bank_b : 0u), u2(is_tp3() ? bank_b : 0u);
        std::vector<uint8_t> d0(bank_b), d1(is_tp() ? bank_b : 0u), d2(is_tp3() ? bank_b : 0u);
        constexpr size_t kExpTiles3 = 3u * kExpProjTiles;

        #pragma omp parallel for schedule(static)
        for (uint32_t slot = 0u; slot < n_experts_; ++slot) {
            const Hlut4Tile32x32* base = all_exp_tiles.data() + size_t(slot) * kExpTiles3;
            const size_t off = size_t(slot) * exp_card_b;
            if (is_tp3()) {
                pack_hlut4_expert_tp3(base + 0u * kExpProjTiles, false, g0.data() + off, g1.data() + off, g2.data() + off);
                pack_hlut4_expert_tp3(base + 1u * kExpProjTiles, false, u0.data() + off, u1.data() + off, u2.data() + off);
                pack_hlut4_expert_tp3(base + 2u * kExpProjTiles, true,  d0.data() + off, d1.data() + off, d2.data() + off);
            } else if (is_tp()) {
                pack_hlut4_expert_tp2(base + 0u * kExpProjTiles, false, g0.data() + off, g1.data() + off);
                pack_hlut4_expert_tp2(base + 1u * kExpProjTiles, false, u0.data() + off, u1.data() + off);
                pack_hlut4_expert_tp2(base + 2u * kExpProjTiles, true,  d0.data() + off, d1.data() + off);
            } else {
                pack_hlut4_expert_ep(base + 0u * kExpProjTiles, g0.data() + off);
                pack_hlut4_expert_ep(base + 1u * kExpProjTiles, u0.data() + off);
                pack_hlut4_expert_ep(base + 2u * kExpProjTiles, d0.data() + off);
            }
        }
        upload_layer_bank(1, g0, g1, g2, u0, u1, u2, d0, d1, d2, signs_inter.data());
        pin_hot_from_layer1(g0, g1, g2, u0, u1, u2, d0, d1, d2);
        prewarm_and_capture_traces(*layers_[1]);
    }

    void load_layers(int first_layer, int last_layer) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!emp_attempted_) { emp_attempted_ = true; load_empirical_ranking(); }
        const size_t exp_card_b = size_t(sb_per_proj_) * kPageBytesHlut4;
        const size_t arena_b = size_t(num_hot_shards_) * exp_card_b;
        std::vector<uint8_t> hg0(arena_b, 0u), hg1(is_tp() ? arena_b : 0u, 0u), hg2(is_tp3() ? arena_b : 0u, 0u);
        std::vector<uint8_t> hu0(arena_b, 0u), hu1(is_tp() ? arena_b : 0u, 0u), hu2(is_tp3() ? arena_b : 0u, 0u);
        std::vector<uint8_t> hd0(arena_b, 0u), hd1(is_tp() ? arena_b : 0u, 0u), hd2(is_tp3() ? arena_b : 0u, 0u);
        std::vector<HotPinEntry> hot_list;
        hot_list.reserve(num_hot_shards_);

        const int total_layers = last_layer - first_layer + 1;
        uint32_t loaded = 0u;
        for (int l = first_layer; l <= last_layer && !g_stop; ++l) {
            load_one_layer_file(l, hg0, hg1, hg2, hu0, hu1, hu2, hd0, hd1, hd2, hot_list, total_layers);
            ++loaded;
            if (loaded == 1u || loaded == uint32_t(total_layers) || (loaded % 7u) == 0u) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("[P150-ERNIE55] Uploaded %u/%d layers (%.2f GiB/card GDDR6) in %.1fs\n",
                            loaded, total_layers, double(gddr6_bytes_per_card_) / 1073741824.0, sec);
                std::fflush(stdout);
            }
        }

        if (num_hot_shards_ > 0u && !hot_list.empty() && hot_gate_l1_.has_value()) {
            if (is_tp3()) {
                write_sharded_triple_blocking(*mesh_, *hot_gate_l1_, hg0.data(), hg1.data(), hg2.data());
                write_sharded_triple_blocking(*mesh_, *hot_up_l1_,   hu0.data(), hu1.data(), hu2.data());
                write_sharded_triple_blocking(*mesh_, *hot_down_l1_, hd0.data(), hd1.data(), hd2.data());
            } else if (is_tp()) {
                write_sharded_pair_blocking(*mesh_, *hot_gate_l1_, hg0.data(), hg1.data());
                write_sharded_pair_blocking(*mesh_, *hot_up_l1_,   hu0.data(), hu1.data());
                write_sharded_pair_blocking(*mesh_, *hot_down_l1_, hd0.data(), hd1.data());
            } else {
                write_single_shard_blocking(*mesh_, *hot_gate_l1_, hg0.data());
                write_single_shard_blocking(*mesh_, *hot_up_l1_,   hu0.data());
                write_single_shard_blocking(*mesh_, *hot_down_l1_, hd0.data());
            }
            auto* lut_u16 = static_cast<uint16_t*>(host_slot_lut_.ptr);
            std::memset(lut_u16, 0xFF, uint32_t(kTotalLayersWithEcho) * 256u * sizeof(uint16_t));
            std::array<uint8_t, 43> lcov{};
            uint32_t layers_covered = 0u;
            for (size_t k = 0; k < hot_list.size(); ++k) {
                lut_u16[size_t(hot_list[k].layer) * 256u + size_t(hot_list[k].slot)] = uint16_t(k);
                if (layers_[hot_list[k].layer].has_value()) {
                    layers_[hot_list[k].layer]->hot_slot_for_eid[hot_list[k].slot] = uint16_t(k);
                }
                if (hot_list[k].layer >= 1u && hot_list[k].layer <= 42u && lcov[hot_list[k].layer] == 0u) {
                    lcov[hot_list[k].layer] = 1u;
                    ++layers_covered;
                }
            }
            const distributed::MeshCoordinateRange all_devs(mesh_->shape());
            mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                l1_lut_->mesh_buffer(), lut_u16, all_devs, true, BufferRegion(0, l1_lut_->buffer()->size()));
            std::printf("[P150-ERNIE55] Pinned %zu/%u hot WHT128-HLUT4 shards in Tensix L1 SRAM (layers_covered=%u/42, %.2f MiB total)\n",
                        hot_list.size(), num_hot_shards_, layers_covered,
                        double(hot_list.size() * exp_card_b * 3ULL * uint64_t(tp_cards())) / 1048576.0);
            std::fflush(stdout);
        }

        if (loaded > 0u && layers_[size_t(first_layer)].has_value()) {
            prewarm_and_capture_traces(*layers_[size_t(first_layer)]);
        }
    }

    // 100% On-Device Blackhole Tensix Forward Pass (x_rot is ALREADY WHT128-rotated [rows, 2048])
    void forward_layer(
        int layer_idx,
        uint32_t rows,
        uint32_t top_k,
        const int32_t row_slots[][ERNIE55_P150_MAX_TOPK],
        const float row_weights[][ERNIE55_P150_MAX_TOPK],
        const float* x_rot_f32,
        float* y_out_f32,
        bool accumulate_into_y = false,
        const uint16_t* x_rot_f16 = nullptr,
        uint16_t* y_out_bf16 = nullptr,
        const uint16_t* x_rot_bf16 = nullptr,
        const std::uint8_t* x_rot_mxint8 = nullptr,
        std::uint8_t* y_out_mxint8 = nullptr)
    {
        if (layer_idx < 1 || layer_idx >= kTotalLayersWithEcho || !layers_[size_t(layer_idx)].has_value()) {
            throw std::runtime_error("P150Ernie55Mesh: layer not loaded: " + std::to_string(layer_idx));
        }
        if (rows == 0u || n_experts_ == 0u) {
            if (!accumulate_into_y && rows > 0u) {
                if (y_out_bf16) std::memset(y_out_bf16, 0, size_t(rows) * kLatentDim * sizeof(uint16_t));
                else            std::memset(y_out_f32,  0, size_t(rows) * kLatentDim * sizeof(float));
            }
            return;
        }

        const auto& bank = *layers_[size_t(layer_idx)];
        if (rows <= 32u) {
            if (!accumulate_into_y) std::memset(y_out_f32, 0, size_t(rows) * kLatentDim * sizeof(float));
            const uint16_t* x_b16_in = x_rot_bf16;
            if (!x_b16_in) {
                x_bf16_scratch_.resize(size_t(rows) * kLatentDim);
                for (uint32_t r = 0u; r < rows; ++r) {
                    if (x_rot_f16) f16_row_to_bf16_avx2(x_rot_f16 + size_t(r) * kLatentDim, x_bf16_scratch_.data() + size_t(r) * kLatentDim);
                    else           f32_row_to_bf16_avx2(x_rot_f32 + size_t(r) * kLatentDim, x_bf16_scratch_.data() + size_t(r) * kLatentDim);
                }
                x_b16_in = x_bf16_scratch_.data();
            }
            run_decode_small(bank, rows, top_k, row_slots, row_weights, x_b16_in, y_out_f32);
            if (y_out_bf16) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    f32_row_to_bf16_avx2(y_out_f32 + size_t(r) * kLatentDim, y_out_bf16 + size_t(r) * kLatentDim);
                }
            }
        } else {
            // Wave-10 C1: Zero-copy native BF16 DMA directly from 4K-aligned SHM when FLAG_X_BF16 is set (cv=0.00 ms!)
            void* x_dma_ptr = host_x_rm_.ptr;
            // Stage 2 (Turn 2): MXINT8 PCIe ring is honoured ONLY for prefill chunks with
            // routed_count >= 256; every decode step (M = 1..5, and all M <= 8) keeps the
            // 100% lossless BF16/FP32 path.
            const bool use_mxint8 = (x_rot_mxint8 != nullptr) &&
                                    pcie_mxint8::should_use_mxint8_ring(rows);
            if (x_rot_bf16) {
                x_dma_ptr = const_cast<uint16_t*>(x_rot_bf16);
            } else {
                const auto t_cv0 = std::chrono::steady_clock::now();
                auto* x_rm_bf16 = static_cast<uint16_t*>(host_x_rm_.ptr);
                if (use_mxint8) {
                    // Unpack 33 B/group MXINT8 -> BF16 rows straight into the DMA staging slab.
                    #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
                    for (uint32_t r = 0u; r < rows; ++r) {
                        pcie_mxint8::mxint8_to_bf16_row(
                            x_rot_mxint8 + size_t(r) * pcie_mxint8::kRowBytes,
                            kLatentDim, x_rm_bf16 + size_t(r) * kLatentDim);
                    }
                } else if (x_rot_f16) {
                    #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
                    for (uint32_t r = 0u; r < rows; ++r) {
                        f16_row_to_bf16_avx2(x_rot_f16 + size_t(r) * kLatentDim, x_rm_bf16 + size_t(r) * kLatentDim);
                    }
                } else {
                    #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
                    for (uint32_t r = 0u; r < rows; ++r) {
                        f32_row_to_bf16_avx2(x_rot_f32 + size_t(r) * kLatentDim, x_rm_bf16 + size_t(r) * kLatentDim);
                    }
                }
                prof_cv_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cv0).count();
            }
            run_compact_prefill(bank, rows, top_k, row_slots, row_weights, y_out_f32, accumulate_into_y, y_out_bf16, x_dma_ptr);
            if (use_mxint8 && y_out_mxint8 != nullptr) {
                // Pack the expert latent output back into the 33 B/group MXINT8 ring.
                if (y_out_bf16 != nullptr) {
                    #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
                    for (uint32_t r = 0u; r < rows; ++r) {
                        pcie_mxint8::bf16_to_mxint8_row(
                            y_out_bf16 + size_t(r) * kLatentDim, kLatentDim,
                            y_out_mxint8 + size_t(r) * pcie_mxint8::kRowBytes);
                    }
                } else {
                    #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
                    for (uint32_t r = 0u; r < rows; ++r) {
                        pcie_mxint8::f32_to_mxint8_row(
                            y_out_f32 + size_t(r) * kLatentDim, kLatentDim,
                            y_out_mxint8 + size_t(r) * pcie_mxint8::kRowBytes);
                    }
                }
                ++stat_mxint8_prefill_calls_;
            }
        }
    }

private:
    CoreCoord core_at(uint32_t idx) const noexcept {
        return CoreCoord(idx % uint32_t(grid_.x), idx / uint32_t(grid_.x));
    }

    void upload_layer_bank(
        int layer_idx,
        const std::vector<uint8_t>& g0, const std::vector<uint8_t>& g1, const std::vector<uint8_t>& g2,
        const std::vector<uint8_t>& u0, const std::vector<uint8_t>& u1, const std::vector<uint8_t>& u2,
        const std::vector<uint8_t>& d0, const std::vector<uint8_t>& d1, const std::vector<uint8_t>& d2,
        const uint64_t* signs_inter)
    {
        ResidentLayerBank bank;
        bank.layer = uint32_t(layer_idx);
        bank.n_experts = n_experts_;
        const Shape pshape({1, n_experts_ * sb_per_proj_, kPageBytesHlut4 / 4u});
        bank.gate_pages = alloc_dram_sharded0(*mesh_, pshape, DataType::UINT32, Layout::ROW_MAJOR);
        bank.up_pages   = alloc_dram_sharded0(*mesh_, pshape, DataType::UINT32, Layout::ROW_MAJOR);
        bank.down_pages = alloc_dram_sharded0(*mesh_, pshape, DataType::UINT32, Layout::ROW_MAJOR);

        const uint32_t wht_blks = is_tp3() ? 6u : (is_tp() ? 8u : 16u);
        bank.wht_q_i = alloc_dram_sharded0(*mesh_, Shape({1, wht_blks, 128u, 128u}), DataType::BFLOAT16, Layout::TILE);

        if (is_tp3()) {
            write_sharded_triple_blocking(*mesh_, bank.gate_pages, g0.data(), g1.data(), g2.data());
            write_sharded_triple_blocking(*mesh_, bank.up_pages,   u0.data(), u1.data(), u2.data());
            write_sharded_triple_blocking(*mesh_, bank.down_pages, d0.data(), d1.data(), d2.data());
            std::vector<uint16_t> q0, q1, q2;
            build_wht_tiles_bf16(signs_inter +  0u, 6, q0);
            build_wht_tiles_bf16(signs_inter + 12u, 5, q1);
            build_wht_tiles_bf16(signs_inter + 22u, 5, q2);
            // Superblock 5 on TP3 columns 1 & 2 is zero-padded (+0.0f) matching scales_f16=0x0000.
            q1.resize(6u * 16u * 1024u, 0u);
            q2.resize(6u * 16u * 1024u, 0u);
            write_sharded_triple_blocking(*mesh_, bank.wht_q_i, q0.data(), q1.data(), q2.data());
        } else if (is_tp()) {
            write_sharded_pair_blocking(*mesh_, bank.gate_pages, g0.data(), g1.data());
            write_sharded_pair_blocking(*mesh_, bank.up_pages,   u0.data(), u1.data());
            write_sharded_pair_blocking(*mesh_, bank.down_pages, d0.data(), d1.data());
            std::vector<uint16_t> q0, q1;
            build_wht_tiles_bf16(signs_inter + 0u,  8, q0);
            build_wht_tiles_bf16(signs_inter + 16u, 8, q1);
            write_sharded_pair_blocking(*mesh_, bank.wht_q_i, q0.data(), q1.data());
        } else {
            write_single_shard_blocking(*mesh_, bank.gate_pages, g0.data());
            write_single_shard_blocking(*mesh_, bank.up_pages,   u0.data());
            write_single_shard_blocking(*mesh_, bank.down_pages, d0.data());
            std::vector<uint16_t> q0;
            build_wht_tiles_bf16(signs_inter, 16, q0);
            write_single_shard_blocking(*mesh_, bank.wht_q_i, q0.data());
        }

        gddr6_bytes_per_card_ += uint64_t(g0.size() + u0.size() + d0.size()) + uint64_t(wht_blks) * 16u * 2048u;
        layers_[size_t(layer_idx)] = std::move(bank);
    }

    void pin_hot_from_layer1(
        const std::vector<uint8_t>& g0, const std::vector<uint8_t>& g1, const std::vector<uint8_t>& g2,
        const std::vector<uint8_t>& u0, const std::vector<uint8_t>& u1, const std::vector<uint8_t>& u2,
        const std::vector<uint8_t>& d0, const std::vector<uint8_t>& d1, const std::vector<uint8_t>& d2)
    {
        if (num_hot_shards_ == 0u || !hot_gate_l1_.has_value()) return;
        const size_t exp_card_b = size_t(sb_per_proj_) * kPageBytesHlut4;
        const uint32_t pin_n = std::min<uint32_t>(num_hot_shards_, n_experts_);
        const size_t arena_b = size_t(num_hot_shards_) * exp_card_b;
        std::vector<uint8_t> hg0(arena_b, 0u), hg1(is_tp() ? arena_b : 0u, 0u), hg2(is_tp3() ? arena_b : 0u, 0u);
        std::vector<uint8_t> hu0(arena_b, 0u), hu1(is_tp() ? arena_b : 0u, 0u), hu2(is_tp3() ? arena_b : 0u, 0u);
        std::vector<uint8_t> hd0(arena_b, 0u), hd1(is_tp() ? arena_b : 0u, 0u), hd2(is_tp3() ? arena_b : 0u, 0u);
        std::memcpy(hg0.data(), g0.data(), size_t(pin_n) * exp_card_b);
        std::memcpy(hu0.data(), u0.data(), size_t(pin_n) * exp_card_b);
        std::memcpy(hd0.data(), d0.data(), size_t(pin_n) * exp_card_b);
        if (is_tp3()) {
            std::memcpy(hg1.data(), g1.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hu1.data(), u1.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hd1.data(), d1.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hg2.data(), g2.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hu2.data(), u2.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hd2.data(), d2.data(), size_t(pin_n) * exp_card_b);
            write_sharded_triple_blocking(*mesh_, *hot_gate_l1_, hg0.data(), hg1.data(), hg2.data());
            write_sharded_triple_blocking(*mesh_, *hot_up_l1_,   hu0.data(), hu1.data(), hu2.data());
            write_sharded_triple_blocking(*mesh_, *hot_down_l1_, hd0.data(), hd1.data(), hd2.data());
        } else if (is_tp()) {
            std::memcpy(hg1.data(), g1.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hu1.data(), u1.data(), size_t(pin_n) * exp_card_b);
            std::memcpy(hd1.data(), d1.data(), size_t(pin_n) * exp_card_b);
            write_sharded_pair_blocking(*mesh_, *hot_gate_l1_, hg0.data(), hg1.data());
            write_sharded_pair_blocking(*mesh_, *hot_up_l1_,   hu0.data(), hu1.data());
            write_sharded_pair_blocking(*mesh_, *hot_down_l1_, hd0.data(), hd1.data());
        } else {
            write_single_shard_blocking(*mesh_, *hot_gate_l1_, hg0.data());
            write_single_shard_blocking(*mesh_, *hot_up_l1_,   hu0.data());
            write_single_shard_blocking(*mesh_, *hot_down_l1_, hd0.data());
        }
        auto* lut_u16 = static_cast<uint16_t*>(host_slot_lut_.ptr);
        std::memset(lut_u16, 0xFF, uint32_t(kTotalLayersWithEcho) * 256u * sizeof(uint16_t));
        // Wave-13 Cut W13.4a: the caller (load_synthetic_layer1) populates the per-layer LUT
        // rows from hot_list, so the pinned arena is no longer bound to static slot 0 on every
        // layer. Only the layer-1 row is seeded here, matching the previous contract.
        for (uint32_t i = 0u; i < pin_n; ++i) {
            lut_u16[1u * 256u + i] = uint16_t(i);
            if (layers_[1]) layers_[1]->hot_slot_for_eid[i] = uint16_t(i);
        }
        const distributed::MeshCoordinateRange all_devs(mesh_->shape());
        mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
            l1_lut_->mesh_buffer(), lut_u16, all_devs, true, BufferRegion(0, l1_lut_->buffer()->size()));
    }

    uint32_t local_slot_to_vslot(uint32_t local_slot) const noexcept {
        return uint32_t(group_expert_begin_) + card_rank_ + card_stride_ * local_slot;
    }

    // Wave-13 Cut W13.4a / Stage 17 Cut 17.2 Bug Fix A:
    // Load the empirical C++/agent + legacy router histograms and derive:
    //   1) Shared deterministic blended virtual-slot plan (identical across MI50 & all P150A cards)
    //   2) Global MI50 shadow set across [group_expert_begin_ + 1 .. 512), mapped strictly into
    //      this card's strided rank-modulo-card_stride_ local slot range [0 .. n_experts_) (0 OOB!)
    //   3) Global 42-layer optimal non-shadowed L1 hot-expert picks across L01..L42 for this card.
    void load_empirical_ranking()
    {
        emp_ready_ = false;
        emp_rank_.assign(size_t(kTotalLayersWithEcho), {});
        emp_shadow_.assign(size_t(kTotalLayersWithEcho), {});
        emp_l1_picks_.assign(size_t(kTotalLayersWithEcho), {});
        const std::string base = cfg_.weight_root;

        std::array<std::array<uint16_t, kNumRoutedExperts>, kTotalLayersWithEcho> orig_slot_to_raw{};
        bool has_perm = false;
        {
            const std::string pp = base + "/router_perm.bin";
            std::ifstream pfs(pp, std::ios::binary);
            uint32_t magic = 0u, nl = 0u;
            pfs.read(reinterpret_cast<char*>(&magic), 4);
            pfs.read(reinterpret_cast<char*>(&nl), 4);
            if (magic == 0x50524D35u && nl == uint32_t(kTotalLayersWithEcho)) {
                pfs.read(reinterpret_cast<char*>(orig_slot_to_raw.data()), std::streamsize(sizeof(orig_slot_to_raw)));
                has_perm = pfs.good();
            }
        }
        if (!has_perm) {
            for (int l = 0; l < kTotalLayersWithEcho; ++l) {
                for (int s = 0; s < kNumRoutedExperts; ++s) orig_slot_to_raw[size_t(l)][size_t(s)] = uint16_t(s);
            }
        }

        // Stage 16E Cut 16E.1 / Stage 17 Cut 17.3 / Stage 18 Cut 18.3: Derive identical blended virtual-slot plan BEFORE GDDR6 load!
        vslot_plan_ = build_blended_vslot_plan(base, orig_slot_to_raw, has_perm, group_expert_begin_, int(mode_));
        if (card_rank_ == 0u) {
            std::printf("[P150-ERNIE55] Stage 18 blended_vslot=%d mode=%u p150_beg=%d w=(%.2f,%.2f,%.2f) gpu4_shadow=%d vslot_hash64=0x%016llx\n",
                        int(vslot_plan_.blended_active), uint32_t(mode_), group_expert_begin_,
                        vslot_plan_.w_agent, vslot_plan_.w_legacy, vslot_plan_.w_min,
                        vslot_plan_.gpu4_shadow_slots,
                        (unsigned long long)vslot_plan_.cold194_hash64);
            std::fflush(stdout);
        }

        auto load_one_hist = [&](const char* nm, std::vector<std::vector<double>>& out) -> bool {
            std::ifstream hfs(base + "/" + nm);
            if (!hfs) return false;
            std::vector<std::vector<double>> rows(42u);
            uint32_t seen_layers = 0u;
            int hl = -1;
            std::array<double, kNumRoutedExperts> row{};
            bool ok = true;
            while (ok && (hfs >> hl)) {
                double tot = 0.0;
                for (int i = 0; i < kNumRoutedExperts; ++i) {
                    if (!(hfs >> row[size_t(i)])) { ok = false; break; }
                    tot += row[size_t(i)];
                }
                if (!ok) break;
                if (hl >= 1 && hl <= 42 && tot > 0.0) {
                    std::vector<double> f(size_t(kNumRoutedExperts), 0.0);
                    for (int i = 0; i < kNumRoutedExperts; ++i) f[size_t(i)] = row[size_t(i)] / tot;
                    if (rows[size_t(hl - 1)].empty()) ++seen_layers;
                    rows[size_t(hl - 1)] = std::move(f);
                }
            }
            if (seen_layers == 42u) { out = std::move(rows); return true; }
            return false;
        };

        std::vector<std::vector<double>> hist_agent, hist_legacy;
        const bool have_agent  = load_one_hist("router_hist_ernie55_agent.txt", hist_agent);
        const bool have_legacy = load_one_hist("router_hist_ernie55.txt", hist_legacy);
        if (!have_agent && !have_legacy) return;
        const auto& hist_shadow = have_agent ? hist_agent : hist_legacy;

        struct L1Cand { uint16_t layer; uint16_t local_slot; double score; };
        std::vector<L1Cand> global_l1_cands;
        global_l1_cands.reserve(size_t(42u) * size_t(n_experts_));

        const uint32_t max_shadow_skip = uint32_t(7 + std::max(0, vslot_plan_.gpu4_shadow_slots));
        for (int l = 1; l <= 42; ++l) {
            std::vector<double> sf_shadow(size_t(kNumRoutedExperts), 0.0);
            std::vector<double> sf_l1(size_t(kNumRoutedExperts), 0.0);
            for (int slot = 0; slot < kNumRoutedExperts; ++slot) {
                const int raw = int(vslot_plan_.slot_to_raw[size_t(l)][size_t(slot)]);
                sf_shadow[size_t(slot)] = hist_shadow[size_t(l - 1)][size_t(raw)];
                if (!is_tp() && have_agent && have_legacy) {
                    sf_l1[size_t(slot)] = vslot_plan_.w_agent * hist_agent[size_t(l - 1)][size_t(raw)]
                                        + vslot_plan_.w_legacy * hist_legacy[size_t(l - 1)][size_t(raw)];
                } else {
                    sf_l1[size_t(slot)] = sf_shadow[size_t(slot)];
                }
            }

            // Bug Fix A: compute the global MI50 shadow set across [group_expert_begin_ + 1 .. 512)
            // matching assign_moe_layer_descending, then project strictly into this card's local slots.
            std::vector<uint8_t> shadow(size_t(n_experts_), 0u);
            std::vector<uint32_t> cand;
            for (int vslot = group_expert_begin_ + 1; vslot < group_expert_end_ && vslot < kNumRoutedExperts; ++vslot) {
                cand.push_back(uint32_t(vslot));
            }
            std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
                if (sf_shadow[size_t(a)] != sf_shadow[size_t(b)]) return sf_shadow[size_t(a)] > sf_shadow[size_t(b)];
                return a < b;
            });
            uint32_t picked = 0u;
            for (uint32_t vslot : cand) {
                if (picked >= max_shadow_skip) break;
                ++picked;
                const uint32_t gslot = vslot - uint32_t(group_expert_begin_);
                if ((gslot % card_stride_) == card_rank_) {
                    const uint32_t li = gslot / card_stride_;
                    if (li < n_experts_) shadow[size_t(li)] = 1u;
                }
            }
            emp_shadow_[size_t(l)] = std::move(shadow);

            std::vector<uint32_t> ord;
            ord.reserve(n_experts_);
            for (uint32_t li = 0u; li < n_experts_; ++li) {
                const uint32_t vslot = local_slot_to_vslot(li);
                if (vslot >= uint32_t(kNumRoutedExperts)) continue;
                ord.push_back(li);
                if (emp_shadow_[size_t(l)][size_t(li)] == 0u) {
                    global_l1_cands.push_back(L1Cand{uint16_t(l), uint16_t(li), sf_l1[size_t(vslot)]});
                }
            }
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                const double fa = sf_l1[size_t(local_slot_to_vslot(a))];
                const double fb = sf_l1[size_t(local_slot_to_vslot(b))];
                if (fa != fb) return fa > fb;
                return a < b;
            });
            emp_rank_[size_t(l)] = std::move(ord);
        }

        // Global 42-layer optimal L1 hot-expert selection (strictly non-shadowed):
        // Stage 18 Cut 18.1: When running unified TP (TP3/TP2) with num_hot_shards_ >= 42,
        // guarantee 42/42-layer coverage by pinning local_slot=0 (vslot = group_expert_begin_,
        // the #1 hottest unshadowed P150A expert) on EVERY backbone MoE layer L01..L42 first,
        // then assign remaining (num_hot_shards_ - 42) L1 slots to the highest-mass remaining
        // unshadowed (layer, local_slot != 0) pairs across all 42 layers!
        std::sort(global_l1_cands.begin(), global_l1_cands.end(), [](const L1Cand& a, const L1Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.local_slot < b.local_slot;
        });
        size_t n_pick = 0u;
        if (is_tp() && num_hot_shards_ >= uint32_t(kNumMoeBackboneLayers) && n_experts_ > 0u) {
            for (int l = 1; l <= kNumMoeBackboneLayers; ++l) {
                emp_l1_picks_[size_t(l)].push_back(0u);
                ++n_pick;
            }
            for (const auto& c : global_l1_cands) {
                if (n_pick >= size_t(num_hot_shards_)) break;
                if (c.local_slot == 0u) continue;
                emp_l1_picks_[size_t(c.layer)].push_back(c.local_slot);
                ++n_pick;
            }
        } else {
            n_pick = std::min<size_t>(size_t(num_hot_shards_), global_l1_cands.size());
            for (size_t i = 0; i < n_pick; ++i) {
                emp_l1_picks_[size_t(global_l1_cands[i].layer)].push_back(global_l1_cands[i].local_slot);
            }
        }
        uint32_t cov_layers = 0u;
        for (int l = 1; l <= kNumMoeBackboneLayers; ++l) {
            if (!emp_l1_picks_[size_t(l)].empty()) ++cov_layers;
        }

        emp_ready_ = true;
        std::printf("[P150-ERNIE55] Rank %u/%u empirical plan ready (42L, %u local experts, shadow_skip=%u, global_L1_picks=%zu/%u, layers_covered=%u/42)\n",
                    card_rank_, card_stride_, n_experts_, max_shadow_skip, n_pick, num_hot_shards_, cov_layers);
        std::fflush(stdout);
    }

    void load_one_layer_file(
        int layer_idx,
        std::vector<uint8_t>& hg0, std::vector<uint8_t>& hg1, std::vector<uint8_t>& hg2,
        std::vector<uint8_t>& hu0, std::vector<uint8_t>& hu1, std::vector<uint8_t>& hu2,
        std::vector<uint8_t>& hd0, std::vector<uint8_t>& hd1, std::vector<uint8_t>& hd2,
        std::vector<HotPinEntry>& hot_list,
        int total_layers)
    {
        char fname[512];
        std::snprintf(fname, sizeof(fname), "%s/experts_hlut4/hlut4_layer_%02d.safetensors", cfg_.weight_root.c_str(), layer_idx);
        int fd = ::open(fname, O_RDONLY);
        if (fd < 0) {
            std::snprintf(fname, sizeof(fname), "%s/experts_hlut4/hlut4_layer_%02d.bin", cfg_.weight_root.c_str(), layer_idx);
            fd = ::open(fname, O_RDONLY);
        }
        if (fd < 0) throw std::runtime_error(std::string("Cannot open HLUT4 shard: ") + fname);

        uint8_t probe8[8]{};
        Ernie55Hlut4LayerHeader hdr{};
        if (::pread(fd, probe8, 8, 0) != 8) {
            ::close(fd);
            throw std::runtime_error(std::string("Short HLUT4 probe: ") + fname);
        }
        const uint64_t hdr_off = detect_hlut4_header_offset(probe8);
        if (hdr_off == UINT64_MAX ||
            ::pread(fd, &hdr, sizeof(hdr), off_t(hdr_off)) != ssize_t(sizeof(hdr)) ||
            hdr.magic != kErnie55Hlut4ShardMagic || hdr.version != kErnie55Hlut4ShardVersion) {
            ::close(fd);
            throw std::runtime_error(std::string("Invalid HLUT4 shard header: ") + fname);
        }

        if (!emp_attempted_) { emp_attempted_ = true; load_empirical_ranking(); }
        const size_t exp_bytes_disk = kHlut4ExpertBytes;
        std::vector<Hlut4Tile32x32> raw(size_t(n_experts_) * 3u * kExpProjTiles);
        for (uint32_t slot = 0u; slot < n_experts_; ++slot) {
            const uint32_t vslot = local_slot_to_vslot(slot);
            const uint32_t disk_slot = vslot_to_disk_slot(layer_idx, vslot);
            const off_t eoff = off_t(hdr_off + sizeof(hdr)) + off_t(disk_slot) * off_t(exp_bytes_disk);
            uint8_t* dst = reinterpret_cast<uint8_t*>(raw.data() + size_t(slot) * (3u * kExpProjTiles));
            size_t got = 0;
            while (got < exp_bytes_disk) {
                const ssize_t r = ::pread(fd, dst + got, exp_bytes_disk - got, eoff + off_t(got));
                if (r <= 0) { ::close(fd); throw std::runtime_error(std::string("Short read in ") + fname); }
                got += size_t(r);
            }
        }
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);

        const size_t exp_card_b = size_t(sb_per_proj_) * kPageBytesHlut4;
        const size_t bank_b = size_t(n_experts_) * exp_card_b;
        std::vector<uint8_t> g0(bank_b), g1(is_tp() ? bank_b : 0u), g2(is_tp3() ? bank_b : 0u);
        std::vector<uint8_t> u0(bank_b), u1(is_tp() ? bank_b : 0u), u2(is_tp3() ? bank_b : 0u);
        std::vector<uint8_t> d0(bank_b), d1(is_tp() ? bank_b : 0u), d2(is_tp3() ? bank_b : 0u);

        #pragma omp parallel for schedule(static)
        for (uint32_t slot = 0u; slot < n_experts_; ++slot) {
            const Hlut4Tile32x32* base = raw.data() + size_t(slot) * (3u * kExpProjTiles);
            const size_t off = size_t(slot) * exp_card_b;
            if (is_tp3()) {
                pack_hlut4_expert_tp3(base + 0u * kExpProjTiles, false, g0.data() + off, g1.data() + off, g2.data() + off);
                pack_hlut4_expert_tp3(base + 1u * kExpProjTiles, false, u0.data() + off, u1.data() + off, u2.data() + off);
                pack_hlut4_expert_tp3(base + 2u * kExpProjTiles, true,  d0.data() + off, d1.data() + off, d2.data() + off);
            } else if (is_tp()) {
                pack_hlut4_expert_tp2(base + 0u * kExpProjTiles, false, g0.data() + off, g1.data() + off);
                pack_hlut4_expert_tp2(base + 1u * kExpProjTiles, false, u0.data() + off, u1.data() + off);
                pack_hlut4_expert_tp2(base + 2u * kExpProjTiles, true,  d0.data() + off, d1.data() + off);
            } else {
                pack_hlut4_expert_ep(base + 0u * kExpProjTiles, g0.data() + off);
                pack_hlut4_expert_ep(base + 1u * kExpProjTiles, u0.data() + off);
                pack_hlut4_expert_ep(base + 2u * kExpProjTiles, d0.data() + off);
            }
        }

        upload_layer_bank(layer_idx, g0, g1, g2, u0, u1, u2, d0, d1, d2, hdr.signs_inter);

        // Pin hottest non-MI50-shadowed experts into Tensix L1 SRAM:
        //   - Full 42L model load: uses global 42-layer optimal picks (emp_l1_picks_[l]) across ALL L01..L42!
        //   - Partial/single-layer (--self-test): pins top per_l non-shadowed experts on loaded layers.
        if (hot_list.size() < num_hot_shards_ && n_experts_ > 0u && layer_idx <= kNumMoeBackboneLayers) {
            if (!emp_attempted_) { emp_attempted_ = true; load_empirical_ranking(); }
            auto place_hot_slot = [&](uint32_t s) {
                const size_t hidx = hot_list.size();
                std::memcpy(hg0.data() + hidx * exp_card_b, g0.data() + s * exp_card_b, exp_card_b);
                std::memcpy(hu0.data() + hidx * exp_card_b, u0.data() + s * exp_card_b, exp_card_b);
                std::memcpy(hd0.data() + hidx * exp_card_b, d0.data() + s * exp_card_b, exp_card_b);
                if (is_tp()) {
                    std::memcpy(hg1.data() + hidx * exp_card_b, g1.data() + s * exp_card_b, exp_card_b);
                    std::memcpy(hu1.data() + hidx * exp_card_b, u1.data() + s * exp_card_b, exp_card_b);
                    std::memcpy(hd1.data() + hidx * exp_card_b, d1.data() + s * exp_card_b, exp_card_b);
                }
                if (is_tp3()) {
                    std::memcpy(hg2.data() + hidx * exp_card_b, g2.data() + s * exp_card_b, exp_card_b);
                    std::memcpy(hu2.data() + hidx * exp_card_b, u2.data() + s * exp_card_b, exp_card_b);
                    std::memcpy(hd2.data() + hidx * exp_card_b, d2.data() + s * exp_card_b, exp_card_b);
                }
                hot_list.emplace_back(uint16_t(layer_idx), uint16_t(s), uint16_t(hidx));
            };
            if (emp_ready_ && total_layers >= kNumMoeBackboneLayers &&
                layer_idx >= 1 && layer_idx < int(emp_l1_picks_.size())) {
                for (uint32_t li : emp_l1_picks_[size_t(layer_idx)]) {
                    if (hot_list.size() >= num_hot_shards_) break;
                    if (li < n_experts_) place_hot_slot(li);
                }
            } else {
                const uint32_t per_l = std::max<uint32_t>(1u, num_hot_shards_ / uint32_t(std::max(1, std::min(total_layers, kNumMoeBackboneLayers))));
                uint32_t picked = 0u;
                if (emp_ready_ && layer_idx >= 0 && layer_idx < int(emp_rank_.size()) &&
                    !emp_rank_[size_t(layer_idx)].empty()) {
                    const auto& shadow = emp_shadow_[size_t(layer_idx)];
                    for (uint32_t li : emp_rank_[size_t(layer_idx)]) {
                        if (picked >= per_l || hot_list.size() >= num_hot_shards_) break;
                        if (li < shadow.size() && shadow[size_t(li)] != 0u) continue;
                        place_hot_slot(li);
                        ++picked;
                    }
                } else {
                    for (uint32_t s = 0u; s < per_l && s < n_experts_ && hot_list.size() < num_hot_shards_; ++s) {
                        place_hot_slot(s);
                    }
                }
            }
        }
    }

    void write_layer_desc(const ResidentLayerBank& bank) noexcept {
        auto* ldesc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(host_slot_ids_.ptr) + (kSlotIdsBytes - 64u));
        const bool use_l1 = hot_gate_l1_.has_value();
        ldesc[0] = bank.gate_pages.buffer()->address();
        ldesc[1] = bank.up_pages.buffer()->address();
        ldesc[2] = bank.down_pages.buffer()->address();
        ldesc[3] = 0u;
        ldesc[4] = bank.wht_q_i.buffer()->address();
        ldesc[5] = use_l1 ? hot_gate_l1_->buffer()->address() : dummy_hot_->buffer()->address();
        ldesc[6] = use_l1 ? hot_up_l1_->buffer()->address()   : dummy_hot_->buffer()->address();
        ldesc[7] = use_l1 ? hot_down_l1_->buffer()->address() : dummy_hot_->buffer()->address();
        ldesc[8] = l1_lut_->buffer()->address();
        ldesc[9] = bank.layer;
        for (uint32_t k = 10u; k < 16u; ++k) ldesc[k] = 0u;
    }

    // Wave-17 Cut W17.1: split control (l1_control_) vs 8 MiB activation (l1_activations_)
    // broadcast memory configs so ERNIE55_P150_HOT_SHARDS=41 never forces x_rm_dst_ into L1.
    // On untraced L1 broadcasts, release the prior L1 destination before re-allocating to prevent
    // 2x 8 MiB simultaneous L1 OOM on repeated untraced prefill calls.
    ttnn::MemoryConfig bcast_ctrl_mem() const noexcept {
        return l1_control_ ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
    }
    ttnn::MemoryConfig bcast_act_mem() const noexcept {
        return l1_activations_ ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
    }

    tt::tt_fabric::Topology ccl_topology() const noexcept {
        return (mode_ == ERNIE55_P150_MODE_TP3)
            ? tt::tt_fabric::Topology::Ring
            : tt::tt_fabric::Topology::Linear;
    }

    void run_bcast_decode64_untraced() {
        const auto ctrl_mem = bcast_ctrl_mem();
        if (l1_control_) {
            x_decode_ = ttnn::Tensor(); slot_ids_ = ttnn::Tensor(); weights_decode64_ = ttnn::Tensor();
            mesh_->mesh_command_queue().finish();
        }
        const auto topo = ccl_topology();
        x_decode_ = ttnn::broadcast(x_decode_src_, x16_coord_, std::nullopt,
                                    ctrl_mem, topo, 1);
        slot_ids_ = ttnn::broadcast(slot_ids_src_, x16_coord_, 1,
                                    ctrl_mem, topo, 1);
        weights_decode64_ = ttnn::broadcast(weights_decode64_src_, x16_coord_, std::nullopt,
                                            ctrl_mem, topo, 1);
    }

    void run_bcast_prefill_untraced() {
        // Note: TT-Metalium 0.80.0rc6 ttnn::broadcast(DRAM -> L1) corrupts output tiles, so the
        // x16-relay broadcast path always targets DRAM_MEMORY_CONFIG; when l1_xrm_ is true,
        // x_rm_dst_ is pre-allocated directly in L1_MEMORY_CONFIG and written straight to all_devs!
        auto k2 = x_rm_dst_;
        (void)k2;
        x_rm_dst_ = ttnn::broadcast(*x_rm_src_, x16_coord_, std::nullopt,
                                    ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
    }

    void run_reduce_decode_untraced() {
        auto k = finish_decode_; (void)k;
        finish_decode_[0] = combined_f32_;
        if (is_tp()) {
            finish_decode_[1] = ttnn::all_reduce(
                combined_f32_, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ccl_topology());
            finish_decode_[2] = ttnn::untilize(finish_decode_[1], ttnn::DRAM_MEMORY_CONFIG);
        } else {
            finish_decode_[1] = combined_f32_;
            finish_decode_[2] = ttnn::untilize(combined_f32_, ttnn::DRAM_MEMORY_CONFIG);
        }
    }

    void run_reduce_prefill_untraced() {
        auto k = finish_prefill_; (void)k;
        // Wave-9 Pass 5: On-device F32->BF16 typecast before FABRIC_1D_RING/FABRIC_1D all_reduce & PCIe readback (2.0x less bandwidth!)
        finish_prefill_[0] = ttnn::typecast(*y_accum_f32_, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
        if (is_tp()) {
            finish_prefill_[1] = ttnn::all_reduce(
                finish_prefill_[0], 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ccl_topology());
        } else {
            finish_prefill_[1] = finish_prefill_[0];
        }
    }

    void enqueue_projection(
        const ResidentLayerBank& bank,
        const ttnn::Tensor& act_l1,
        const ttnn::Tensor& pages_dram,
        ttnn::Tensor& partials_l1,
        uint32_t slot_start,
        uint32_t batch_cnt,
        uint32_t act_slot_stride,
        uint32_t proj_idx,
        bool is_decode)
    {
        const bool is_down     = (proj_idx == 2u);
        const bool is_fused_gu = (proj_idx == 3u);
        const uint32_t num_proj = is_fused_gu ? 2u : 1u;
        const uint32_t keep_act = (act_slot_stride == 0u) ? 1u : 0u;
        const uint32_t nt4      = is_down ? 16u : nt4_gu_;
        const uint32_t kt4      = is_down ? kt4_dn_ : 16u;
        const uint32_t k_splits = is_down
            ? (is_decode ? k_splits_dn_dec_ : k_splits_dn_pf_)
            : (is_decode ? k_splits_gu_dec_ : k_splits_gu_pf_);
        const uint32_t num_sb_core = is_decode ? num_sb_core_dec_ : num_sb_core_pf_;
        const uint32_t nt_total = nt4 * 4u;
        const uint32_t kt_total = kt4 * 4u;
        const uint32_t kt_core  = num_sb_core * 4u;

        const bool use_l1 = hot_gate_l1_.has_value();
        const ttnn::Tensor& hot_t = use_l1 ? (is_down ? *hot_down_l1_ : *hot_gate_l1_) : *dummy_hot_;
        const ttnn::Tensor& partials0 = is_fused_gu ? gate_partials_ : partials_l1;

        std::vector<CoreCoord> all_coords;
        all_coords.reserve(nt4 * k_splits);
        uint32_t ci = 0u;
        for (uint32_t nb4 = 0u; nb4 < nt4; ++nb4)
            for (uint32_t ks = 0u; ks < k_splits; ++ks)
                all_coords.push_back(core_at(ci++));
        const CoreRangeSet all_cores = make_core_set(all_coords);

        auto reader = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_reader_a.cpp",
            all_cores, ReaderConfigDescriptor{}, make_accessor_args({&act_l1}));
        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_writer_b.cpp",
            all_cores, WriterConfigDescriptor{},
            make_accessor_args({&pages_dram, &slot_ids_, &partials0, &hot_t, &*l1_lut_}, {sb_per_proj_}));

        ComputeConfigDescriptor cfg;
        // Wave-9 Pass 7: Both CB 0 (act) & CB 1 (unpacked HLUT4 weights) are Float16_b (BF16, 7-bit mantissa) ->
        // HiFi2 is mathematically bit-identical to HiFi4 for BF16xBF16->FP32 while doubling Tensix FPU throughput!
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = true;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(cfg_.kernels_dir + "/ernie55_p150_compute.cpp", all_cores, cfg);

        ci = 0u;
        for (uint32_t nb4 = 0u; nb4 < nt4; ++nb4) {
            for (uint32_t ks = 0u; ks < k_splits; ++ks) {
                const uint32_t kb4_start = ks * num_sb_core;
                const CoreCoord& c = all_coords[ci++];
                reader.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{act_l1.buffer()->address(), kt_total, kb4_start * 4u, kt_core,
                                             batch_cnt, act_slot_stride, slot_start, num_proj});
                writer.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{slot_ids_.buffer()->address(), partials0.buffer()->address(),
                                             slot_start, proj_idx, nb4, kt4, kb4_start, num_sb_core, ks,
                                             nt_total, kBatchSlots, kSlotIdsBytes, batch_cnt,
                                             partials_l1.buffer()->address()});
                compute.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{num_sb_core, batch_cnt, num_proj, keep_act, slot_start});
            }
        }

        const uint32_t cb0_pages = (keep_act != 0u || is_down) ? kt_core : (2u * kt_core);
        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  cb0_pages,           2048u, tt::DataFormat::Float16_b, all_cores),
            make_cb(1,  num_sb_core * 16u,   2048u, tt::DataFormat::Float16_b, all_cores),
            make_cb(4,  4u * num_sb_core,    4096u, tt::DataFormat::UInt32,    all_cores),
            make_cb(5,  4u * num_sb_core,    4096u, tt::DataFormat::UInt32,    all_cores),
            make_cb(6,  1u,                  4608u, tt::DataFormat::UInt32,    all_cores),
            make_cb(16, 8u,                  4096u, tt::DataFormat::Float32,   all_cores),
        };

        if (is_fused_gu) {
            const ttnn::Tensor& hot_up = use_l1 ? *hot_up_l1_ : *dummy_hot_;
            run_generic_preserving_topology(
                {act_l1, slot_ids_, pages_dram, bank.up_pages, hot_t, hot_up, *l1_lut_, gate_partials_, partials_l1}, prog);
        } else {
            run_generic_preserving_topology(
                {act_l1, slot_ids_, pages_dram, hot_t, *l1_lut_, partials_l1}, prog);
        }
    }

    void enqueue_situ_wht128(const ResidentLayerBank& bank, uint32_t batch_cnt, bool is_decode) {
        const uint32_t k_splits_gu = is_decode ? k_splits_gu_dec_ : k_splits_gu_pf_;
        const uint32_t max_groups = total_cores_ / nt4_gu_;
        const uint32_t m_per_grp  = (batch_cnt + max_groups - 1u) / max_groups;
        const uint32_t ngroups    = (batch_cnt + m_per_grp - 1u) / m_per_grp;
        const uint32_t ncores     = nt4_gu_ * ngroups;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0u; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_situ_wht128_reader.cpp",
            cores, ReaderConfigDescriptor{},
            make_accessor_args({&gate_partials_, &up_partials_, &bank.wht_q_i, &slot_ids_}));
        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_situ_wht128_writer.cpp",
            cores, WriterConfigDescriptor{},
            make_accessor_args({&z_rot_bf16_}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(cfg_.kernels_dir + "/ernie55_p150_situ_wht128_compute.cpp", cores, cfg);

        for (uint32_t g = 0u; g < ngroups; ++g) {
            const uint32_t m_start = g * m_per_grp;
            const uint32_t m_cnt   = std::min<uint32_t>(m_per_grp, batch_cnt - m_start);
            for (uint32_t nb4 = 0u; nb4 < nt4_gu_; ++nb4) {
                const CoreCoord& c = coords[g * nt4_gu_ + nb4];
                reader.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{gate_partials_.buffer()->address(), up_partials_.buffer()->address(),
                                             slot_ids_.buffer()->address(), nb4, k_splits_gu, kBatchSlots,
                                             m_start, m_cnt, kSlotIdsBytes, inter_tiles_});
                writer.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{z_rot_bf16_.buffer()->address(), nb4, m_start, m_cnt, inter_tiles_});
                compute.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{k_splits_gu, m_cnt, beta_bits_, beta_recip_bits_, lin_bits_, lin_recip_bits_});
            }
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  k_splits_gu, 4096u, tt::DataFormat::Float32,   cores),
            make_cb(1,  k_splits_gu, 4096u, tt::DataFormat::Float32,   cores),
            make_cb(2,  16u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(24, 4u,  2048u, tt::DataFormat::Float16_b, cores),
            make_cb(16, 8u,  2048u, tt::DataFormat::Float16_b, cores),
        };
        run_generic_preserving_topology({gate_partials_, up_partials_, bank.wht_q_i, slot_ids_, z_rot_bf16_}, prog);
    }

    void enqueue_ksplit_combine_decode(uint32_t slot_start, uint32_t batch_cnt, bool use_weights64) {
        constexpr uint32_t ncores = 32u;  // 64 tiles / 32 cores = 2 tiles/core
        const uint32_t acc_prev = (slot_start > 0u) ? 1u : 0u;
        const ttnn::Tensor& w_tensor = use_weights64 ? weights_decode64_ : weights_tiled_;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0u; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_ksplit_combine_reader.cpp",
            cores, ReaderConfigDescriptor{},
            make_accessor_args({&down_partials_, &w_tensor, &combined_f32_}));
        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_ksplit_combine_writer.cpp",
            cores, WriterConfigDescriptor{},
            make_accessor_args({&combined_f32_}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[2] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(cfg_.kernels_dir + "/ernie55_p150_ksplit_combine_compute.cpp", cores, cfg);

        for (uint32_t i = 0u; i < ncores; ++i) {
            reader.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{down_partials_.buffer()->address(), w_tensor.buffer()->address(),
                                                 combined_f32_.buffer()->address(), slot_start, k_splits_dn_dec_,
                                                 kBatchSlots, 2u * i, 2u, acc_prev, batch_cnt});
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{combined_f32_.buffer()->address(), 2u * i, 2u});
            compute.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{k_splits_dn_dec_, 2u, acc_prev, batch_cnt});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  k_splits_dn_dec_, 4096u, tt::DataFormat::Float32, cores),
            make_cb(1,  2u,           4096u, tt::DataFormat::Float32, cores),
            make_cb(2,  2u,           4096u, tt::DataFormat::Float32, cores),
            make_cb(16, 2u,           4096u, tt::DataFormat::Float32, cores),
        };
        run_generic_preserving_topology({down_partials_, w_tensor, combined_f32_}, prog);
    }

    void enqueue_zero_y_accum(uint32_t rows) {
        const uint32_t total_pages = rows * 2u;  // 2 exact 4096 B pages/row at H_lat=2048
        const uint32_t ncores = std::min<uint32_t>(total_cores_, total_pages);
        const uint32_t per_c = (total_pages + ncores - 1u) / ncores;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0u; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_zero_pages_writer.cpp",
            cores, WriterConfigDescriptor{}, make_accessor_args({&*y_accum_f32_}));
        for (uint32_t i = 0u; i < ncores; ++i) {
            const uint32_t p0 = i * per_c;
            const uint32_t cnt = (p0 < total_pages) ? std::min<uint32_t>(per_c, total_pages - p0) : 0u;
            writer.runtime_args.emplace_back(coords[i], std::vector<uint32_t>{y_accum_f32_->buffer()->address(), p0, cnt});
        }
        ProgramDescriptor prog;
        prog.kernels = {std::move(writer)};
        prog.cbs = {make_cb(0, 1u, 4096u, tt::DataFormat::UInt32, cores)};
        run_generic_preserving_topology({slot_ids_, *y_accum_f32_}, prog);
    }

    void enqueue_compact_gather_tilize(uint32_t slot_start, uint32_t batch_cnt) {
        constexpr uint32_t ncores = 64u;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0u; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_compact_gather_tilize.cpp",
            cores, WriterConfigDescriptor{},
            make_accessor_args({&*x_rm_dst_, &*slot_meta_dst_, &x_tilized_}));
        for (uint32_t i = 0u; i < ncores; ++i) {
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{x_rm_dst_->buffer()->address(), slot_meta_dst_->buffer()->address(),
                                                 x_tilized_.buffer()->address(), slot_start, i, batch_cnt});
        }
        ProgramDescriptor prog;
        prog.kernels = {std::move(writer)};
        prog.cbs = {make_cb(0, 1u, 38912u, tt::DataFormat::UInt32, cores)};
        run_generic_preserving_topology({*x_rm_dst_, *slot_meta_dst_, x_tilized_}, prog);
    }

    void enqueue_compact_scatter_accum(uint32_t slot_start, uint32_t batch_cnt) {
        constexpr uint32_t ncores = 64u;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0u; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_compact_scatter_reader.cpp",
            cores, ReaderConfigDescriptor{},
            make_accessor_args({&down_partials_, &*y_accum_f32_, &*slot_meta_dst_}));
        auto writer = make_kernel(
            cfg_.kernels_dir + "/ernie55_p150_compact_scatter_writer.cpp",
            cores, WriterConfigDescriptor{},
            make_accessor_args({&*y_accum_f32_, &*slot_meta_dst_}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[2] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(cfg_.kernels_dir + "/ernie55_p150_ksplit_combine_compute.cpp", cores, cfg);

        for (uint32_t i = 0u; i < ncores; ++i) {
            reader.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{down_partials_.buffer()->address(),
                                                 y_accum_f32_->buffer()->address(), slot_meta_dst_->buffer()->address(),
                                                 slot_start, k_splits_dn_pf_, i, kBatchSlots, batch_cnt});
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{y_accum_f32_->buffer()->address(), slot_meta_dst_->buffer()->address(),
                                                 slot_start, i, batch_cnt});
            compute.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{k_splits_dn_pf_, batch_cnt, 1u, 1u});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  k_splits_dn_pf_, 4096u, tt::DataFormat::Float32, cores),
            make_cb(1,  1u,           4096u, tt::DataFormat::Float32, cores),
            make_cb(2,  1u,           4096u, tt::DataFormat::Float32, cores),
            make_cb(5,  1u,           69632u, tt::DataFormat::UInt32,  cores),
            make_cb(6,  1u,           40960u, tt::DataFormat::UInt32,  cores),
            make_cb(7,  kBatchSlots,  64u,   tt::DataFormat::UInt32,  cores),
            make_cb(16, 1u,           4096u, tt::DataFormat::Float32, cores),
        };
        run_generic_preserving_topology({down_partials_, *slot_meta_dst_, *y_accum_f32_}, prog);
    }

    void prewarm_and_capture_traces(const ResidentLayerBank& bank) {
        if (programs_prewarmed_) return;
        programs_prewarmed_ = true;

        // ---- Stage 2 (Turn 2): seal the static L1 CB0..CB6 geometry STRICTLY BEFORE
        // the first begin_mesh_trace() (allocator.cpp:140 compliance: zero dynamic
        // circular-buffer creation / binding during an active mesh trace).
        //   256 KiB firmware reserve + 174.0 KiB (M=64) / 585.0 KiB (M=256) <= 1,536 KiB
        //   L1 ceiling, every FIFO page 64 B NOC aligned.
        l1_plan_m64_  = stage2_p150a::plan_p150a_strassen49_l1(64u, 128u);
        l1_plan_m256_ = stage2_p150a::plan_p150a_strassen49_l1(256u, 128u);
        if ((l1_plan_m64_.valid && l1_plan_m256_.valid) == false) {
            throw std::runtime_error(
                "P150A Stage2 static L1 CB plan exceeds 1,536 KiB SRAM (M=64: " +
                std::to_string(l1_plan_m64_.total_cb_bytes) + " B, M=256: " +
                std::to_string(l1_plan_m256_.total_cb_bytes) + " B)");
        }
        for (uint32_t cb = 0u; cb < uint32_t(stage2_p150a::CbId::kNumCbs); ++cb) {
            const auto& d64 = l1_plan_m64_.cbs[cb];
            const auto& d256 = l1_plan_m256_.cbs[cb];
            if ((d64.l1_offset % stage2_p150a::kNocAlign) != 0u ||
                (d256.l1_offset % stage2_p150a::kNocAlign) != 0u ||
                (d64.page_bytes % stage2_p150a::kNocAlign) != 0u ||
                (d256.page_bytes % stage2_p150a::kNocAlign) != 0u) {
                throw std::runtime_error("P150A Stage2 CB" + std::to_string(cb) +
                                         " is not 64 B NOC aligned");
            }
        }
        l1_plan_locked_ = true;
        std::printf("[P150-ERNIE55] Stage2 L1 CB0..CB6 sealed pre-trace: M=64 %.1f KiB, M=256 %.1f KiB "
                    "(reserve %u B, ceiling %u B, 64 B NOC aligned)\n",
                    double(l1_plan_m64_.total_cb_bytes) / 1024.0,
                    double(l1_plan_m256_.total_cb_bytes) / 1024.0,
                    stage2_p150a::kP150aReservedL1, stage2_p150a::kP150aL1Bytes);
        std::fflush(stdout);

        auto* slot_u16 = static_cast<uint16_t*>(host_slot_ids_.ptr);
        for (uint32_t i = 0u; i < kMaxCompactSlots; ++i) slot_u16[i] = 0xFFFFu;
        slot_u16[0] = 0u;
        dirty_slot_u16_ = 1u;
        std::memset(host_x_tilized_.ptr, 0, host_x_tilized_.size);
        std::memset(host_slot_meta_.ptr, 0, host_slot_meta_.size);
        std::memset(host_weights_.ptr, 0, host_weights_.size);
        write_layer_desc(bank);

        auto& cq = mesh_->mesh_command_queue();
        const distributed::MeshCoordinateRange all_devs(mesh_->shape());
        cq.enqueue_write_shard_to_sub_grid(x_decode_.mesh_buffer(), host_x_tilized_.ptr, all_devs, false, BufferRegion(0, x_decode_.buffer()->size()));
        cq.enqueue_write_shard_to_sub_grid(slot_ids_.mesh_buffer(), host_slot_ids_.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
        cq.enqueue_write_shard_to_sub_grid(weights_decode64_.mesh_buffer(), host_weights_.ptr, all_devs, false, BufferRegion(0, weights_decode64_.buffer()->size()));
        cq.enqueue_write_shard_to_sub_grid(slot_meta_dst_->mesh_buffer(), host_slot_meta_.ptr, all_devs, false, BufferRegion(0, slot_meta_dst_->buffer()->size()));
        cq.finish();

        // Prewarm decode + compact kernels once so TRISC binaries are cached before trace capture
        enqueue_projection(bank, x_decode_, bank.gate_pages, up_partials_, 0u, 2u, 0u, 3u, true);
        enqueue_situ_wht128(bank, 2u, true);
        enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, 0u, 2u, inter_tiles_, 2u, true);
        enqueue_ksplit_combine_decode(0u, 2u, true);
        run_reduce_decode_untraced();
        enqueue_zero_y_accum(64u);
        enqueue_compact_gather_tilize(0u, 2u);
        enqueue_projection(bank, x_tilized_, bank.gate_pages, up_partials_, 0u, 2u, kP150LatentTiles, 3u, false);
        enqueue_situ_wht128(bank, 2u, false);
        enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, 0u, 2u, inter_tiles_, 2u, false);
        enqueue_compact_scatter_accum(0u, 2u);
        run_reduce_prefill_untraced();
        cq.finish();

        if (!cfg_.enable_trace) return;
        TraceStorageContextGuard guard;
        if (is_tp() && !l1_xrm_) {
            {
                x_rm_dst_ = std::nullopt;
                cq.finish();
                const auto tid = mesh_->begin_mesh_trace(cq);
                x_rm_dst_ = ttnn::broadcast(*x_rm_src_, x16_coord_, std::nullopt,
                                            ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
                mesh_->end_mesh_trace(cq, tid);
                bcast_traces_[1].id = tid; bcast_traces_[1].warmed = true;
            }
        }
        {
            for (auto& t : finish_decode_) t = ttnn::Tensor();
            cq.finish();
            const auto tid = mesh_->begin_mesh_trace(cq);
            finish_decode_[0] = combined_f32_;
            if (is_tp()) {
                finish_decode_[1] = ttnn::all_reduce(
                    combined_f32_, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ccl_topology());
                finish_decode_[2] = ttnn::untilize(finish_decode_[1], ttnn::DRAM_MEMORY_CONFIG);
            } else {
                finish_decode_[1] = combined_f32_;
                finish_decode_[2] = ttnn::untilize(combined_f32_, ttnn::DRAM_MEMORY_CONFIG);
            }
            mesh_->end_mesh_trace(cq, tid);
            reduce_traces_[0].id = tid; reduce_traces_[0].warmed = true;
        }
        {
            for (auto& t : finish_prefill_) t = ttnn::Tensor();
            cq.finish();
            const auto tid = mesh_->begin_mesh_trace(cq);
            finish_prefill_[0] = ttnn::typecast(*y_accum_f32_, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            if (is_tp()) {
                finish_prefill_[1] = ttnn::all_reduce(
                    finish_prefill_[0], 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ccl_topology());
            } else {
                finish_prefill_[1] = finish_prefill_[0];
            }
            mesh_->end_mesh_trace(cq, tid);
            reduce_traces_[1].id = tid; reduce_traces_[1].warmed = true;
        }
        // Wave-9 Build #4: Pre-capture ALL decode slot buckets at startup BEFORE any prefill trace can consume trace DRAM!
        // Wave-17 Cut W17.1: exact 1:1 buckets for every active-slot count 1..24 (DSpark M = 6 and
        // tree M = 8 land on their own trace, so no padded dummy slot is ever replayed), then the
        // coarse buckets for larger batches.
        static constexpr uint32_t kDecBuckets[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u,
                                                   13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u,
                                                   28u, 32u, 40u, 48u, 64u};
        uint32_t dec_captured = 0u;
        for (uint32_t bkt : kDecBuckets) {
            const uint64_t est_b = uint64_t((bkt + kBatchSlots - 1u) / kBatchSlots) * 131072ULL + (2ULL << 20);
            if (uint64_t(mesh_->get_trace_buffers_size()) + est_b + (8ULL << 20) > uint64_t(trace_region_bytes_)) break;
            auto run_bkt = [&]() {
                for (uint32_t s = 0u; s < bkt; s += kBatchSlots) {
                    const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, bkt - s);
                    enqueue_projection(bank, x_decode_, bank.gate_pages, up_partials_, s, bcnt, 0u, 3u, true);
                    enqueue_situ_wht128(bank, bcnt, true);
                    enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, s, bcnt, inter_tiles_, 2u, true);
                    enqueue_ksplit_combine_decode(s, bcnt, true);
                }
            };
            run_bkt();
            cq.finish();
            const auto tid = mesh_->begin_mesh_trace(cq);
            run_bkt();
            mesh_->end_mesh_trace(cq, tid);
            auto& slot = op_traces_[std::make_pair(0u, bkt)];
            slot.warmed = true;
            slot.id = tid;
            ++dec_captured;
        }
        cq.finish();
        std::printf("[P150-ERNIE55] Pre-captured %u/%u decode traces (trace_used=%.1f/%.1f MiB)\n",
                    dec_captured, unsigned(sizeof(kDecBuckets) / sizeof(kDecBuckets[0])),
                    double(mesh_->get_trace_buffers_size()) / 1048576.0,
                    double(trace_region_bytes_) / 1048576.0);
        // Stage 16 Cut P3 / Stage 17 Cut 17.2: Pre-capture ALL common EP3 + TP2 prefill compact-slot
        // buckets at startup (512 MiB trace/card covers 32..352 so live :3081 prefill hits 100% traced!).
        static constexpr uint32_t kPrefillBuckets[] = {
            32u, 48u, 64u, 80u, 96u, 112u, 128u, 144u, 160u, 176u, 192u, 208u, 224u, 240u, 256u, 288u, 320u, 352u};
        uint32_t pf_captured = 0u;
        for (uint32_t bkt : kPrefillBuckets) {
            if (bkt > kMaxCompactSlots) break;
            const uint64_t est_b = uint64_t((bkt + kBatchSlots - 1u) / kBatchSlots) * 262144ULL + (4ULL << 20);
            if (uint64_t(mesh_->get_trace_buffers_size()) + est_b + (16ULL << 20) > uint64_t(trace_region_bytes_)) break;
            auto run_pf_bkt = [&]() {
                enqueue_zero_y_accum(kPrefillMaxRows);
                for (uint32_t s = 0u; s < bkt; s += kBatchSlots) {
                    const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, bkt - s);
                    enqueue_compact_gather_tilize(s, bcnt);
                    enqueue_projection(bank, x_tilized_, bank.gate_pages, up_partials_, s, bcnt, kP150LatentTiles, 3u, false);
                    enqueue_situ_wht128(bank, bcnt, false);
                    enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, s, bcnt, inter_tiles_, 2u, false);
                    enqueue_compact_scatter_accum(s, bcnt);
                }
            };
            run_pf_bkt();
            cq.finish();
            const auto tid = mesh_->begin_mesh_trace(cq);
            run_pf_bkt();
            mesh_->end_mesh_trace(cq, tid);
            auto& slot = op_traces_[std::make_pair(1u, bkt)];
            slot.warmed = true;
            slot.id = tid;
            ++pf_captured;
        }
        cq.finish();
        std::printf("[P150-ERNIE55] Pre-captured %u/%u prefill traces (trace_used=%.1f/%.1f MiB)\n",
                    pf_captured, unsigned(sizeof(kPrefillBuckets) / sizeof(kPrefillBuckets[0])),
                    double(mesh_->get_trace_buffers_size()) / 1048576.0,
                    double(trace_region_bytes_) / 1048576.0);
        std::fflush(stdout);
    }

    template <typename ExecFn, typename RedFn>
    void run_traced(uint32_t path_id, uint32_t scheduled_slots, uint64_t est_bytes, ExecFn&& exec_fn, RedFn&& red_fn) {
        auto& cq = mesh_->mesh_command_queue();
        TraceSlot* op_tr = nullptr;
        if (cfg_.enable_trace) {
            auto key = std::make_pair(path_id, scheduled_slots);
            auto it = op_traces_.find(key);
            if (it != op_traces_.end()) op_tr = &it->second;
            else if (op_traces_.size() < 128u) op_tr = &op_traces_[key];
        }
        // Hot lock-free fast path when both op_tr and reduce_tr are pre-captured (99.9%+ of calls in EP3!).
        TraceSlot& red_tr = reduce_traces_[path_id];
        if (op_tr && op_tr->id.has_value() && cfg_.enable_trace && red_tr.id.has_value()) {
            mesh_->replay_mesh_trace(cq, *op_tr->id, false);
            mesh_->replay_mesh_trace(cq, *red_tr.id, false);
            return;
        }
        // Cold capture / untraced fallback serialized cleanly across EP3 worker threads.
        std::lock_guard<std::mutex> cold_lk(g_p150_cold_trace_mu);
        TraceStorageContextGuard guard;
        if (op_tr && op_tr->warmed && !op_tr->skipped) {
            if (!op_tr->id) {
                if (uint64_t(mesh_->get_trace_buffers_size()) + est_bytes + (8ULL << 20) <= uint64_t(trace_region_bytes_)) {
                    cq.finish();
                    const auto tid = mesh_->begin_mesh_trace(cq);
                    exec_fn();
                    mesh_->end_mesh_trace(cq, tid);
                    op_tr->id = tid;
                } else {
                    op_tr->skipped = true;
                }
            }
            if (op_tr->id) mesh_->replay_mesh_trace(cq, *op_tr->id, false);
            else exec_fn();
        } else {
            exec_fn();
            if (op_tr) op_tr->warmed = true;
        }
        if (cfg_.enable_trace && red_tr.id.has_value()) mesh_->replay_mesh_trace(cq, *red_tr.id, false);
        else red_fn();
    }

    void run_decode_small(
        const ResidentLayerBank& bank,
        uint32_t rows,
        uint32_t top_k,
        const int32_t row_slots[][ERNIE55_P150_MAX_TOPK],
        const float row_weights[][ERNIE55_P150_MAX_TOPK],
        const uint16_t* x_rot_bf16,
        float* y_out_f32)
    {
        struct SmallPair { uint16_t row; float weight; };
        std::array<std::array<SmallPair, 32>, 256> exp_pairs{};
        std::array<uint8_t, 256> exp_cnt{};
        std::vector<uint16_t> active_experts;
        active_experts.reserve(64);

        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t eid = row_slots[r][s];
                const float w = row_weights[r][s];
                if (eid >= 0 && uint32_t(eid) < bank.n_experts && w != 0.0f) {
                    uint8_t& c = exp_cnt[uint32_t(eid)];
                    if (c == 0u) active_experts.push_back(uint16_t(eid));
                    if (c < 32u) exp_pairs[uint32_t(eid)][c++] = SmallPair{uint16_t(r), w};
                }
            }
        }
        if (active_experts.empty()) return;
        // Canonical ascending expert order guarantees 100% bit-exact row invariance between M=1 and M=K+1!
        std::sort(active_experts.begin(), active_experts.end());

        const uint32_t n_act = uint32_t(active_experts.size());
        stat_total_slots_ += n_act;
        for (uint16_t eid : active_experts) {
            if (bank.hot_slot_for_eid[eid] != 0xFFFFu) ++stat_l1_hits_;
        }

        auto* x_tiles = static_cast<uint16_t*>(host_x_tilized_.ptr);
        const auto& t_lut = tile_offset_lut();
        for (uint32_t r = rows; r < dirty_mt0_; ++r) {
            const auto& row_off = t_lut[r];
            for (uint32_t kt = 0u; kt < kP150LatentTiles; ++kt) {
                uint16_t* dst_t = x_tiles + kt * 1024u;
                for (int c = 0; c < 32; ++c) dst_t[row_off[size_t(c)]] = 0u;
            }
        }
        dirty_mt0_ = rows;

        for (uint32_t r = 0u; r < rows; ++r) {
            const uint16_t* src_row = x_rot_bf16 + size_t(r) * kLatentDim;
            const auto& row_off = t_lut[r];
            const uint32_t off0 = row_off[0], off16 = row_off[16];
            for (uint32_t kt = 0u; kt < kP150LatentTiles; ++kt) {
                uint16_t* dst_t = x_tiles + kt * 1024u;
                const uint16_t* sb = src_row + kt * 32u;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_t + off0),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_t + off16), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16)));
            }
        }

        const uint32_t scheduled_slots = choose_decode_slot_bucket(n_act);
        auto* slot_u16 = static_cast<uint16_t*>(host_slot_ids_.ptr);
        // Stage 16E Cut 16E.2: high-water slot_u16 reset (only clears dirty tail instead of all kMaxCompactSlots).
        const uint32_t clear_end = std::min<uint32_t>(kMaxCompactSlots, std::max<uint32_t>(scheduled_slots, dirty_slot_u16_));
        for (uint32_t i = n_act; i < clear_end; ++i) slot_u16[i] = 0xFFFFu;
        for (uint32_t i = 0u; i < n_act; ++i) slot_u16[i] = active_experts[i];
        dirty_slot_u16_ = n_act;
        write_layer_desc(bank);

        const size_t weights_bytes = size_t(scheduled_slots) * 4096ULL;
        auto* w_f32 = static_cast<float*>(host_weights_.ptr);
        std::memset(w_f32, 0, weights_bytes);
        // Stage 16E Cut 16E.2: AVX2 vectorized w_f32 tile scatter (4x8 FP32 = 32 cols, bit-exact to scalar).
        for (uint32_t i = 0u; i < n_act; ++i) {
            const uint16_t eid = active_experts[i];
            const uint8_t cnt = exp_cnt[eid];
            float* dst_t = w_f32 + size_t(i) * 1024u;
            for (uint8_t k = 0u; k < cnt; ++k) {
                const auto& row_off = t_lut[exp_pairs[eid][k].row];
                const uint32_t o0  = row_off[0];
                const uint32_t o16 = row_off[16];
                const __m256 vw = _mm256_set1_ps(exp_pairs[eid][k].weight);
                _mm256_storeu_ps(dst_t + o0,       _mm256_add_ps(_mm256_loadu_ps(dst_t + o0),       vw));
                _mm256_storeu_ps(dst_t + o0 + 8u,  _mm256_add_ps(_mm256_loadu_ps(dst_t + o0 + 8u),  vw));
                _mm256_storeu_ps(dst_t + o16,      _mm256_add_ps(_mm256_loadu_ps(dst_t + o16),      vw));
                _mm256_storeu_ps(dst_t + o16 + 8u, _mm256_add_ps(_mm256_loadu_ps(dst_t + o16 + 8u), vw));
            }
        }

        const auto t_dp0 = std::chrono::steady_clock::now();
        const bool use_weights64 = (scheduled_slots <= 64u);
        auto& cq = mesh_->mesh_command_queue();
        {
            const distributed::MeshCoordinateRange all_devs(mesh_->shape());
            cq.enqueue_write_shard_to_sub_grid(x_decode_.mesh_buffer(), host_x_tilized_.ptr, all_devs, false, BufferRegion(0, kP150LatentTiles * 2048u));
            cq.enqueue_write_shard_to_sub_grid(slot_ids_.mesh_buffer(), host_slot_ids_.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
            auto& wt = use_weights64 ? weights_decode64_ : weights_tiled_;
            cq.enqueue_write_shard_to_sub_grid(wt.mesh_buffer(), host_weights_.ptr, all_devs, false, BufferRegion(0, weights_bytes));
        }
        const auto t_dh1 = std::chrono::steady_clock::now();
        auto dtr_it = op_traces_.find(std::make_pair(0u, scheduled_slots));
        const uint32_t dec_was_traced = (dtr_it != op_traces_.end() && dtr_it->second.id.has_value()) ? 1u : 0u;

        run_traced(
            0u, scheduled_slots,
            uint64_t((scheduled_slots + kBatchSlots - 1u) / kBatchSlots) * 131072ULL + (2ULL << 20),
            [&]() {
                for (uint32_t s = 0u; s < scheduled_slots; s += kBatchSlots) {
                    const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, scheduled_slots - s);
                    enqueue_projection(bank, x_decode_, bank.gate_pages, up_partials_, s, bcnt, 0u, 3u, true);
                    enqueue_situ_wht128(bank, bcnt, true);
                    enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, s, bcnt, inter_tiles_, 2u, true);
                    enqueue_ksplit_combine_decode(s, bcnt, use_weights64);
                }
            },
            [&]() { run_reduce_decode_untraced(); });

        const size_t out_bytes = size_t(rows) * kLatentDim * sizeof(float);
        const auto& out_rm = finish_decode_[2];
        auto borrowed = std::shared_ptr<distributed::MeshBuffer>(const_cast<distributed::MeshBuffer*>(&out_rm.mesh_buffer()), [](auto*) {});
        cq.enqueue_read_shards(
            {distributed::ShardDataTransfer{x16_coord_}.host_data(host_out_f32_.ptr).region(BufferRegion(0, out_bytes))},
            borrowed, true);
        const auto t_dr1 = std::chrono::steady_clock::now();

        const auto* out_f32 = static_cast<const float*>(host_out_f32_.ptr);
        for (uint32_t r = 0u; r < rows; ++r) {
            f32_row_add_avx2(out_f32 + size_t(r) * kLatentDim, y_out_f32 + size_t(r) * kLatentDim);
        }
        ++dprof_calls_;
        dprof_slots_ += n_act;
        dprof_sched_ += scheduled_slots;
        dprof_traced_ += dec_was_traced;
        dprof_h2d_ms_ += std::chrono::duration<double, std::milli>(t_dh1 - t_dp0).count();
        dprof_dev_ms_ += std::chrono::duration<double, std::milli>(t_dr1 - t_dh1).count();
        if (dprof_calls_ >= 42u) {
            const double inv = 1.0 / double(dprof_calls_);
            std::printf("[P150-DECODE-XRAY] %u calls (rows=%u) | avg ms/L: h2d=%.2f dev+red+d2h=%.2f (tot=%.2f) | slots=%.1f/%.1f traced=%u/%u trace_mib=%.1f\n",
                        dprof_calls_, rows, dprof_h2d_ms_ * inv, dprof_dev_ms_ * inv, (dprof_h2d_ms_ + dprof_dev_ms_) * inv,
                        double(dprof_slots_) * inv, double(dprof_sched_) * inv, dprof_traced_, dprof_calls_,
                        double(mesh_->get_trace_buffers_size()) / 1048576.0);
            std::fflush(stdout);
            dprof_calls_ = 0u; dprof_slots_ = 0u; dprof_sched_ = 0u; dprof_traced_ = 0u;
            dprof_h2d_ms_ = 0.0; dprof_dev_ms_ = 0.0;
        }
    }

    void run_compact_prefill(
        const ResidentLayerBank& bank,
        uint32_t rows,
        uint32_t top_k,
        const int32_t row_slots[][ERNIE55_P150_MAX_TOPK],
        const float row_weights[][ERNIE55_P150_MAX_TOPK],
        float* y_out_f32,
        bool accumulate_into_y,
        uint16_t* y_out_bf16 = nullptr,
        void* x_dma_ptr = nullptr)
    {
        if (!x_dma_ptr) x_dma_ptr = host_x_rm_.ptr;
        const auto t_pk0 = std::chrono::steady_clock::now();
        for (uint32_t e = 0u; e < bank.n_experts; ++e) per_exp_[e].clear();
        uint32_t total_pairs = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t eid = row_slots[r][s];
                const float w = row_weights[r][s];
                if (eid >= 0 && uint32_t(eid) < bank.n_experts && w != 0.0f) {
                    per_exp_[uint32_t(eid)].push_back({uint16_t(r), w});
                    ++total_pairs;
                }
            }
        }
        if (total_pairs == 0u) {
            if (!accumulate_into_y) {
                if (y_out_bf16) std::memset(y_out_bf16, 0, size_t(rows) * kLatentDim * sizeof(uint16_t));
                else            std::memset(y_out_f32,  0, size_t(rows) * kLatentDim * sizeof(float));
            }
            return;
        }

        uint32_t call_waves = 0u;
        // Wave-13 Cut W13.4a: greedy descending-size minimum-coloring wave packing.
        // Experts are visited in strictly descending tile count (ties broken by ascending
        // eid) and each expert is placed, with ALL of its tiles kept contiguous inside one
        // wave, into the LOWEST-index wave that shares no token row with any tile already
        // placed there. This is greedy graph colouring with waves as colours, so the colour
        // count (and therefore the compact_scatter_accum DRAM barrier count) collapses from
        // the ~33-deep ascending-eid chain to the chromatic number of the row-conflict
        // graph, typically 6-9 per layer. Per-expert tile contiguity is preserved, so GDDR6
        // weight reuse (runs) is unchanged. The accumulation order becomes colour order
        // rather than eid order, which is why the parity bar against the MI50 FP32
        // atomicAdd reference is cosine >= 0.999999 rather than bit-exactness.
        struct PlacedTile { uint16_t eid; uint16_t off; uint16_t cnt; };
        std::vector<std::vector<PlacedTile>> waves;
        waves.reserve(16u);
        std::vector<std::vector<uint32_t>> wave_rows;
        size_t total_tiles = 0u;
        std::vector<uint32_t> eorder;
        eorder.reserve(bank.n_experts);
        for (uint32_t e = 0u; e < bank.n_experts; ++e) {
            if (!per_exp_[e].empty()) eorder.push_back(e);
        }
        std::sort(eorder.begin(), eorder.end(), [&](uint32_t a, uint32_t b) {
            const size_t na = per_exp_[a].size();
            const size_t nb = per_exp_[b].size();
            if (na != nb) return na > nb;
            return a < b;
        });
        for (uint32_t e : eorder) {
            const auto& vec = per_exp_[e];
            const size_t tot_n = vec.size();
            size_t w = 0u;
            for (; w < waves.size(); ++w) {
                bool conflict = false;
                for (size_t k = 0u; k < tot_n; ++k) {
                    if (wave_rows[w][vec[k].row] != 0u) { conflict = true; break; }
                }
                if (!conflict) break;
            }
            if (w >= waves.size()) {
                waves.emplace_back();
                wave_rows.emplace_back(size_t(kPrefillMaxRows), 0u);
            }
            for (size_t off = 0u; off < tot_n; off += 32u) {
                const uint16_t cnt = uint16_t(std::min<size_t>(32u, tot_n - off));
                waves[w].push_back(PlacedTile{uint16_t(e), uint16_t(off), cnt});
                ++total_tiles;
            }
            for (size_t k = 0u; k < tot_n; ++k) wave_rows[w][vec[k].row] = 1u;
        }
        std::vector<PlacedTile> placed;
        placed.reserve(total_tiles);
        for (const auto& wv : waves) {
            for (const auto& pt : wv) placed.push_back(pt);
        }
        // Tiles of wave 0 form the strict prefix of `placed`; their y_acc rows are
        // guaranteed zero in GDDR6, so the scatter reader skips the y_acc reads entirely.
        const size_t wave0_tiles = waves.empty() ? 0u : waves[0].size();
        const size_t n_waves_used = waves.size();
        call_waves += n_waves_used;

        const size_t x_bytes = size_t(rows) * kLatentDim * sizeof(uint16_t);
        const size_t out_bf16_bytes = size_t(rows) * kLatentDim * sizeof(uint16_t);
        auto& cq = mesh_->mesh_command_queue();
        const distributed::MeshCoordinateRange all_devs(mesh_->shape());
        const distributed::MeshCoordinateRange card_x16(x16_coord_, x16_coord_);

        std::array<uint32_t, kPrefillMaxRows> row_seen_gen{};
        uint32_t cur_gen = 0u;
        uint32_t call_barriers = 0u, call_runs = 0u, call_slots = 0u, call_sched = 0u, call_traced = 0u;
        for (size_t s0 = 0; s0 < placed.size(); s0 += kMaxCompactSlots) {
            const uint32_t chunk_n = uint32_t(std::min<size_t>(kMaxCompactSlots, placed.size() - s0));
            const uint32_t scheduled = choose_compact_slot_bucket(chunk_n);
            stat_total_slots_ += chunk_n;
            call_slots += chunk_n;
            call_sched += scheduled;

            auto* slot_u16 = static_cast<uint16_t*>(host_slot_ids_.ptr);
            for (uint32_t i = 0u; i < kMaxCompactSlots; ++i) slot_u16[i] = 0xFFFFu;
            dirty_slot_u16_ = std::min<uint32_t>(kMaxCompactSlots, chunk_n);
            auto* meta_u32 = static_cast<uint32_t*>(host_slot_meta_.ptr);
            std::memset(meta_u32, 0, size_t(scheduled) * 256u);

            uint16_t prev_e = 0xFFFFu;
            for (uint32_t i = 0u; i < chunk_n; ++i) {
                const auto& pt = placed[s0 + i];
                const auto& vec = per_exp_[pt.eid];
                slot_u16[i] = pt.eid;
                if ((i % kBatchSlots) == 0u || pt.eid != prev_e) ++call_runs;
                prev_e = pt.eid;
                if (bank.hot_slot_for_eid[pt.eid] != 0xFFFFu) ++stat_l1_hits_;
                uint32_t* m = meta_u32 + size_t(i) * 64u;
                m[0] = pt.cnt;
                uint32_t need_barrier = 0u;
                const bool is_first_wave = (s0 == 0u && i < wave0_tiles);
                if ((i % kBatchSlots) == 0u) {
                    ++cur_gen;
                } else {
                    for (uint32_t r = 0u; r < pt.cnt; ++r) {
                        if (row_seen_gen[vec[pt.off + r].row] == cur_gen) { need_barrier = 1u; break; }
                    }
                    if (need_barrier != 0u) { ++cur_gen; ++call_barriers; }
                }
                // bit 0 = need_barrier (unchanged), bit 1 = is_first_wave (Wave-13 W13.4a).
                m[1] = need_barrier | (is_first_wave ? 2u : 0u);
                auto* ridx = reinterpret_cast<uint16_t*>(m + 2);
                auto* mw   = reinterpret_cast<float*>(m + 32);
                for (uint32_t r = 0u; r < pt.cnt; ++r) {
                    const uint16_t rr = vec[pt.off + r].row;
                    ridx[r] = rr;
                    mw[r]   = vec[pt.off + r].weight;
                    row_seen_gen[rr] = cur_gen;
                }
            }
            write_layer_desc(bank);
            const auto t_hd0 = std::chrono::steady_clock::now();
            prof_pack_ms_ += std::chrono::duration<double, std::milli>(t_hd0 - t_pk0).count();

            if (is_tp() && cfg_.x16_relay && !l1_xrm_) {
                // Option A: x16-relay DRAM broadcast for 8 MiB x_rm_dst_ + direct L1 H2D for control metadata!
                TraceStorageContextGuard guard;
                cq.enqueue_write_shard_to_sub_grid(x_rm_src_->mesh_buffer(), x_dma_ptr, card_x16, false, BufferRegion(0, x_bytes));
                cq.enqueue_write_shard_to_sub_grid(slot_meta_dst_->mesh_buffer(), host_slot_meta_.ptr, all_devs, false, BufferRegion(0, size_t(scheduled) * 256u));
                cq.enqueue_write_shard_to_sub_grid(slot_ids_.mesh_buffer(), host_slot_ids_.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
                if (bcast_traces_[1].id.has_value()) mesh_->replay_mesh_trace(cq, *bcast_traces_[1].id, false);
                else run_bcast_prefill_untraced();
            } else {
                // Option B (l1_xrm_=true): Direct zero-broadcast H2D straight into L1-resident x_rm_dst_, slot_meta_dst_, slot_ids_!
                cq.enqueue_write_shard_to_sub_grid(x_rm_dst_->mesh_buffer(), x_dma_ptr, all_devs, false, BufferRegion(0, x_bytes));
                cq.enqueue_write_shard_to_sub_grid(slot_ids_.mesh_buffer(), host_slot_ids_.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
                cq.enqueue_write_shard_to_sub_grid(slot_meta_dst_->mesh_buffer(), host_slot_meta_.ptr, all_devs, false, BufferRegion(0, size_t(scheduled) * 256u));
            }
            const auto t_ex0 = std::chrono::steady_clock::now();
            prof_h2d_ms_ += std::chrono::duration<double, std::milli>(t_ex0 - t_hd0).count();

            auto tr_it = op_traces_.find(std::make_pair(1u, scheduled));
            if (tr_it != op_traces_.end() && tr_it->second.id.has_value()) call_traced = 1u;

            run_traced(
                1u, scheduled,
                uint64_t((scheduled + kBatchSlots - 1u) / kBatchSlots) * 262144ULL + (4ULL << 20),
                [&]() {
                    enqueue_zero_y_accum(kPrefillMaxRows);
                    for (uint32_t s = 0u; s < scheduled; s += kBatchSlots) {
                        const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, scheduled - s);
                        enqueue_compact_gather_tilize(s, bcnt);
                        enqueue_projection(bank, x_tilized_, bank.gate_pages, up_partials_, s, bcnt, kP150LatentTiles, 3u, false);
                        enqueue_situ_wht128(bank, bcnt, false);
                        enqueue_projection(bank, z_rot_bf16_, bank.down_pages, down_partials_, s, bcnt, inter_tiles_, 2u, false);
                        enqueue_compact_scatter_accum(s, bcnt);
                    }
                },
                [&]() { run_reduce_prefill_untraced(); });

            const bool overwrite_y = (s0 == 0u && !accumulate_into_y);
            const bool direct_bf16_read = (overwrite_y && y_out_bf16 != nullptr);
            void* rd_dst = direct_bf16_read ? static_cast<void*>(y_out_bf16) : host_out_bf16_.ptr;
            const auto& out_t = finish_prefill_[1];
            auto borrowed = std::shared_ptr<distributed::MeshBuffer>(const_cast<distributed::MeshBuffer*>(&out_t.mesh_buffer()), [](auto*) {});
            cq.enqueue_read_shards(
                {distributed::ShardDataTransfer{x16_coord_}.host_data(rd_dst).region(BufferRegion(0, out_bf16_bytes))},
                borrowed, true);
            const auto t_rd1 = std::chrono::steady_clock::now();
            prof_dev_ms_ += std::chrono::duration<double, std::milli>(t_rd1 - t_ex0).count();

            if (!direct_bf16_read) {
                const auto* out_bf16 = static_cast<const uint16_t*>(host_out_bf16_.ptr);
                if (y_out_bf16 != nullptr) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        bf16_row_add_bf16_avx2(out_bf16 + size_t(r) * kLatentDim, y_out_bf16 + size_t(r) * kLatentDim);
                    }
                } else if (overwrite_y) {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        bf16_row_to_f32_avx2(out_bf16 + size_t(r) * kLatentDim, y_out_f32 + size_t(r) * kLatentDim);
                    }
                } else {
                    for (uint32_t r = 0u; r < rows; ++r) {
                        bf16_row_add_to_f32_avx2(out_bf16 + size_t(r) * kLatentDim, y_out_f32 + size_t(r) * kLatentDim);
                    }
                }
            }
            prof_fin_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rd1).count();
        }
        ++prof_calls_;
        prof_slots_    += call_slots;
        prof_sched_    += call_sched;
        prof_runs_     += call_runs;
        prof_barriers_ += call_barriers;
        prof_waves_    += call_waves;
        prof_traced_   += call_traced;
        if (prof_calls_ >= 42u) {
            const double inv = 1.0 / double(prof_calls_);
            std::printf("[P150-PREFILL-XRAY] %u calls (rows=%u) | avg ms/L: cv=%.2f pack=%.2f h2d=%.2f dev+red+d2h=%.2f fin=%.2f (tot=%.2f) | slots=%.1f/%.1f runs=%.1f waves=%.1f bar=%.1f traced=%u/%u\n",
                        prof_calls_, rows,
                        prof_cv_ms_ * inv, prof_pack_ms_ * inv, prof_h2d_ms_ * inv, prof_dev_ms_ * inv, prof_fin_ms_ * inv,
                        (prof_cv_ms_ + prof_pack_ms_ + prof_h2d_ms_ + prof_dev_ms_ + prof_fin_ms_) * inv,
                        double(prof_slots_) * inv, double(prof_sched_) * inv, double(prof_runs_) * inv,
                        double(prof_waves_) * inv, double(prof_barriers_) * inv, prof_traced_, prof_calls_);
            std::fflush(stdout);
            prof_calls_ = 0u; prof_slots_ = 0u; prof_sched_ = 0u; prof_runs_ = 0u; prof_barriers_ = 0u; prof_waves_ = 0u; prof_traced_ = 0u;
            prof_cv_ms_ = prof_pack_ms_ = prof_h2d_ms_ = prof_dev_ms_ = prof_fin_ms_ = 0.0;
        }
    }

    WorkerConfig cfg_;
    Ernie55P150Mode mode_ = ERNIE55_P150_MODE_TP2;
    std::vector<int> device_ids_;
    int group_expert_begin_ = 0;
    int group_expert_end_ = 0;
    uint32_t card_rank_ = 0;
    uint32_t card_stride_ = 1;
    uint32_t n_experts_ = 0;
    uint32_t sb_per_proj_ = 128;
    uint32_t inter_tiles_ = 32;
    uint32_t nt4_gu_ = 8;
    uint32_t kt4_dn_ = 8;
    uint32_t k_splits_gu_dec_ = 8;
    uint32_t k_splits_dn_dec_ = 4;
    uint32_t num_sb_core_dec_ = 2;
    uint32_t k_splits_gu_pf_  = 8;
    uint32_t k_splits_dn_pf_  = 4;
    uint32_t num_sb_core_pf_  = 2;
    uint32_t beta_bits_ = 0;
    uint32_t beta_recip_bits_ = 0;
    uint32_t lin_bits_ = 0;
    uint32_t lin_recip_bits_ = 0;
    distributed::MeshCoordinate x16_coord_{0, 0};

    std::shared_ptr<distributed::MeshDevice> mesh_;
    CoreCoord grid_{0, 0};
    uint32_t total_cores_ = 0;
    uint32_t trace_region_bytes_ = 0;

    ttnn::Tensor x_tilized_, x_decode_src_, slot_ids_src_, weights_decode64_src_, weights_tiled_src_;
    ttnn::Tensor x_decode_, slot_ids_, weights_decode64_, weights_tiled_;
    ttnn::Tensor gate_partials_, up_partials_, z_rot_bf16_, down_partials_, combined_f32_;
    std::array<ttnn::Tensor, 3> finish_decode_;
    std::array<ttnn::Tensor, 2> finish_prefill_;

    std::optional<ttnn::Tensor> x_rm_src_, x_rm_dst_, slot_meta_src_, slot_meta_dst_, y_accum_f32_;
    std::optional<ttnn::Tensor> l1_lut_, dummy_hot_, hot_gate_l1_, hot_up_l1_, hot_down_l1_;
    // Wave-17 Cut W17.1: L1 residency flags (activations / x_rm / control tensors).
    bool l1_activations_ = false;
    bool l1_xrm_         = false;
    bool l1_control_     = false;
    std::array<std::optional<ResidentLayerBank>, kTotalLayersWithEcho> layers_;

    uint32_t num_hot_shards_ = 0;
    // Wave-13 Cut W13.4a: per-layer empirical descending local-expert order + MI50 shadow marks.
    // Stage 16E Cut 16E.1: shared deterministic blended virtual-slot plan.
    Ernie55BlendedVSlotPlan vslot_plan_{};
    bool emp_attempted_ = false;
    bool emp_ready_ = false;
    std::vector<std::vector<uint32_t>> emp_rank_;
    std::vector<std::vector<uint8_t>>  emp_shadow_;
    std::vector<std::vector<uint32_t>> emp_l1_picks_;
    uint64_t pinned_hot_l1_bytes_per_card_ = 0;
    uint64_t gddr6_bytes_per_card_ = 0;
    uint64_t stat_total_slots_ = 0;
    uint64_t stat_l1_hits_ = 0;
    // ---- Stage 2 (Turn 2): sealed static L1 CB0..CB6 geometry + MXINT8 counter ----
    stage2_p150a::P150aTensixL1Schedule l1_plan_m64_{};
    stage2_p150a::P150aTensixL1Schedule l1_plan_m256_{};
    bool l1_plan_locked_ = false;
    uint64_t stat_mxint8_prefill_calls_ = 0;
    uint32_t dirty_mt0_ = 0;
    uint32_t dirty_slot_u16_ = kMaxCompactSlots;
    bool programs_prewarmed_ = false;

    std::map<std::pair<uint32_t, uint32_t>, TraceSlot> op_traces_;
    std::array<TraceSlot, 2> bcast_traces_{};
    std::array<TraceSlot, 2> reduce_traces_{};

    LockedBuffer host_x_tilized_{size_t(kP150LatentTiles) * 2048u};
    LockedBuffer host_x_rm_{size_t(kPrefillMaxRows) * kLatentDim * sizeof(uint16_t)};
    LockedBuffer host_slot_ids_{kSlotIdsBytes};
    LockedBuffer host_slot_meta_{size_t(kMaxCompactSlots) * 256u};
    LockedBuffer host_weights_{size_t(kMaxCompactSlots) * 4096u};
    LockedBuffer host_out_f32_{size_t(32u) * kLatentDim * sizeof(float)};
    LockedBuffer host_out_bf16_{size_t(kPrefillMaxRows) * kLatentDim * sizeof(uint16_t)};
    LockedBuffer host_slot_lut_{size_t(kTotalLayersWithEcho) * 256u * sizeof(uint16_t)};
    std::vector<uint16_t> x_bf16_scratch_;
    struct TokenItem { uint16_t row; float weight; };
    std::array<std::vector<TokenItem>, 256> per_exp_;
    uint32_t prof_calls_ = 0u, prof_slots_ = 0u, prof_sched_ = 0u, prof_runs_ = 0u, prof_barriers_ = 0u, prof_traced_ = 0u;
    uint32_t prof_waves_ = 0u;
    double prof_cv_ms_ = 0.0, prof_pack_ms_ = 0.0, prof_h2d_ms_ = 0.0, prof_dev_ms_ = 0.0, prof_fin_ms_ = 0.0;
    uint32_t dprof_calls_ = 0u, dprof_slots_ = 0u, dprof_sched_ = 0u, dprof_traced_ = 0u;
    double dprof_h2d_ms_ = 0.0, dprof_dev_ms_ = 0.0;
};

// ============================================================================
// Dynamic Multi-Card Coordinator (handles BOTH 192G TP2 AND 224G/240G EP3!)
// Stage 17 Cut 17.1 & 17.2:
//   - Dynamic sysfs PCIe/ETH topology discovery per UMD chip_id
//   - Atomic multi-card 1x1 submesh init via MeshDevice::create_unit_meshes()
//   - Rank-modulo-N strided expert partitioning (card = gslot % N, local = gslot / N)
//   - Zero-alloc persistent spin-barrier worker pool + per-card active-row prefill compaction
//   - Parallel multi-card AVX2 reduction into y_out_f32, y_out_bf16, and y_out_mxint8
// ============================================================================
class P150Ernie55Coordinator {
public:
    P150Ernie55Coordinator(const WorkerConfig& cfg, const P150GroupSpec& gspec)
        : cfg_(cfg),
          gspec_(gspec),
          mode_(gspec.mode == "tp3" ? ERNIE55_P150_MODE_TP3
                : (gspec.mode == "tp2" ? ERNIE55_P150_MODE_TP2 : ERNIE55_P150_MODE_EP))
    {
        check_no_existing_p150_owner();
        ttnn::CONFIG.set<"throw_exception_on_fallback">(true);
        sysfs_map_ = discover_p150_sysfs_topology();

        if (mode_ == ERNIE55_P150_MODE_TP3) {
            // Stage 19: Unified 1x3 Ring FABRIC_1D_RING TP3 across all 3 Blackhole P150As
            // (4x400G = 1.6 Tbps/edge full K3 triangle = 4.8 Tbps aggregate, 1-hop Topology::Ring all_reduce,
            //  I_shard = 768 zero-padded [6, 5, 5], 288 active decode / 144 prefill Tensix cores, 42/42L L1 hot pinning).
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
            meshes_.push_back(std::make_unique<P150Ernie55Mesh>(
                cfg_, ERNIE55_P150_MODE_TP3, std::vector<int>{0, 1, 2}, gspec_.expert_begin, gspec_.expert_end,
                uint32_t(gspec_.trace_region_mib), 0u, 1u, nullptr, &sysfs_map_));
        } else if (mode_ == ERNIE55_P150_MODE_TP2) {
            // Wave-9 Build #4: Restore default FABRIC_1D packet config (eliminates 8192 B suboptimal warning on 4096 B FP32 decode pages -> 36+ tok/s!)
            tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
            meshes_.push_back(std::make_unique<P150Ernie55Mesh>(
                cfg_, ERNIE55_P150_MODE_TP2, std::vector<int>{0, 1}, gspec_.expert_begin, gspec_.expert_end,
                uint32_t(gspec_.trace_region_mib), 0u, 1u, nullptr, &sysfs_map_));
        } else {
            // Stage 17 Cut 17.2: Independent EP cards (3x Blackhole P150A in 224G — zero AllReduce!)
            // Open all unit meshes atomically via MeshDevice::create_unit_meshes().
            const int ncards = std::max(1, gspec_.num_cards);
            std::vector<int> dev_ids;
            dev_ids.reserve(size_t(ncards));
            for (int c = 0; c < ncards; ++c) dev_ids.push_back(c);

            const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
            const size_t trace_bytes = cfg_.enable_trace ? (size_t(gspec_.trace_region_mib) << 20) : 0u;
            auto unit_meshes = distributed::MeshDevice::create_unit_meshes(
                dev_ids, kL1SmallSizeBytes, trace_bytes, 1, dispatch);

            for (int c = 0; c < ncards; ++c) {
                auto it = unit_meshes.find(c);
                if (it == unit_meshes.end() || !it->second) {
                    throw std::runtime_error("create_unit_meshes missing Blackhole device_id " + std::to_string(c));
                }
                meshes_.push_back(std::make_unique<P150Ernie55Mesh>(
                    cfg_, ERNIE55_P150_MODE_EP, std::vector<int>{c}, gspec_.expert_begin, gspec_.expert_end,
                    uint32_t(gspec_.trace_region_mib), uint32_t(c), uint32_t(ncards),
                    std::move(it->second), &sysfs_map_));
            }
            init_ep_pool(parse_cpu_cores(gspec_.cpu_cores));
        }
    }

    ~P150Ernie55Coordinator() {
        stop_ep_pool();
    }

    P150Ernie55Coordinator(const P150Ernie55Coordinator&) = delete;
    P150Ernie55Coordinator& operator=(const P150Ernie55Coordinator&) = delete;

    Ernie55P150Mode mode() const noexcept { return mode_; }
    bool is_tp() const noexcept { return mode_ != ERNIE55_P150_MODE_EP; }
    bool is_tp2() const noexcept { return mode_ == ERNIE55_P150_MODE_TP2; }
    bool is_tp3() const noexcept { return mode_ == ERNIE55_P150_MODE_TP3; }
    uint32_t num_cards() const noexcept { return uint32_t(gspec_.num_cards); }
    uint32_t n_experts_total() const noexcept { return uint32_t(gspec_.count()); }
    uint32_t expert_begin() const noexcept { return uint32_t(gspec_.expert_begin); }
    uint32_t expert_end() const noexcept { return uint32_t(gspec_.expert_end); }

    uint32_t num_hot_shards() const noexcept {
        uint32_t s = 0;
        for (const auto& m : meshes_) s += m->num_hot_shards();
        return s;
    }
    uint64_t pinned_l1_bytes_total() const noexcept {
        uint64_t s = 0;
        for (const auto& m : meshes_) s += m->pinned_l1_bytes_total();
        return s;
    }
    uint64_t gddr6_bytes_per_card() const noexcept { return meshes_.empty() ? 0ULL : meshes_[0]->gddr6_bytes_per_card(); }
    uint64_t stat_total_slots() const noexcept {
        uint64_t s = 0;
        for (const auto& m : meshes_) s += m->stat_total_slots();
        return s;
    }
    uint64_t stat_l1_hits() const noexcept {
        uint64_t s = 0;
        for (const auto& m : meshes_) s += m->stat_l1_hits();
        return s;
    }
    // ---- Stage 2 (Turn 2) / Stage 17: L1 CB plan + MXINT8 ring counters ----
    uint64_t stat_mxint8_prefill_calls() const noexcept {
        uint64_t s = ep_mxint8_prefill_calls_.load(std::memory_order_relaxed);
        for (const auto& m : meshes_) s += m->stat_mxint8_prefill_calls();
        return s;
    }
    uint64_t stat_strassen49_l1_bytes_m64() const noexcept {
        return meshes_.empty() ? 0ULL : meshes_[0]->stat_strassen49_l1_bytes_m64();
    }
    uint64_t stat_strassen49_l1_bytes_m256() const noexcept {
        return meshes_.empty() ? 0ULL : meshes_[0]->stat_strassen49_l1_bytes_m256();
    }
    bool l1_plan_locked() const noexcept {
        return meshes_.empty() ? false : meshes_[0]->l1_plan_locked();
    }
    uint64_t cold194_hash64() const noexcept {
        return meshes_.empty() ? 0ULL : meshes_[0]->cold194_hash64();
    }
    uint32_t vslot_to_disk_slot(int layer_idx, uint32_t vslot) const noexcept {
        return meshes_.empty() ? vslot : meshes_[0]->vslot_to_disk_slot(layer_idx, vslot);
    }

    void load_layers(int first_layer, int last_layer) {
        for (auto& m : meshes_) m->load_layers(first_layer, last_layer);
    }

    void load_synthetic_layer1(const std::vector<Hlut4Tile32x32>& all_exp_tiles, const std::vector<uint64_t>& signs_inter) {
        const size_t ncards = meshes_.size();
        constexpr size_t kExpTiles3 = 3u * kExpProjTiles;
        const size_t total_exp = all_exp_tiles.size() / kExpTiles3;
        if (ncards == 1u) {
            meshes_[0]->load_synthetic_layer1(all_exp_tiles, signs_inter);
            return;
        }
        // Rank-modulo-ncards strided distribution matching forward_layer(gslot % ncards, gslot / ncards).
        for (size_t c = 0; c < ncards; ++c) {
            const size_t ne = meshes_[c]->n_experts();
            std::vector<Hlut4Tile32x32> slice(ne * kExpTiles3);
            for (size_t li = 0; li < ne; ++li) {
                const size_t gslot = c + ncards * li;
                if (gslot < total_exp) {
                    std::memcpy(slice.data() + li * kExpTiles3,
                                all_exp_tiles.data() + gslot * kExpTiles3,
                                kExpTiles3 * sizeof(Hlut4Tile32x32));
                }
            }
            meshes_[c]->load_synthetic_layer1(slice, signs_inter);
        }
    }

    void forward_layer(
        int layer_idx, uint32_t rows, uint32_t top_k,
        const int32_t row_slots[][ERNIE55_P150_MAX_TOPK],
        const float row_weights[][ERNIE55_P150_MAX_TOPK],
        const float* x_rot_f32, float* y_out_f32,
        const uint16_t* x_rot_f16 = nullptr, uint16_t* y_out_bf16 = nullptr,
        const uint16_t* x_rot_bf16 = nullptr,
        const std::uint8_t* x_rot_mxint8 = nullptr,
        std::uint8_t* y_out_mxint8 = nullptr)
    {
        if (meshes_.size() == 1u) {
            meshes_[0]->forward_layer(layer_idx, rows, top_k, row_slots, row_weights, x_rot_f32, y_out_f32,
                                      false, x_rot_f16, y_out_bf16, x_rot_bf16,
                                      x_rot_mxint8, y_out_mxint8);
            return;
        }

        const size_t ncards = meshes_.size();
        const bool is_decode = (rows <= 32u);
        const bool use_mxint8_in = (!is_decode) && (x_rot_mxint8 != nullptr) &&
                                   pcie_mxint8::should_use_mxint8_ring(rows);
        const bool use_mxint8_out = (!is_decode) && (y_out_mxint8 != nullptr) &&
                                    pcie_mxint8::should_use_mxint8_ring(rows);

        // Publish shared call descriptor for persistent worker threads.
        call_.layer_idx    = layer_idx;
        call_.rows         = rows;
        call_.top_k        = top_k;
        call_.is_decode    = is_decode;
        call_.use_mxint8   = use_mxint8_in;
        call_.row_slots    = row_slots;
        call_.row_weights  = row_weights;
        call_.x_rot_f32    = x_rot_f32;
        call_.x_rot_f16    = x_rot_f16;
        call_.x_rot_bf16   = x_rot_bf16;
        call_.x_rot_mxint8 = x_rot_mxint8;

        if (is_decode) {
            // Fast single-pass decode partition on IPC thread (<0.5 us for M<=32);
            // skip waking any card c with 0 routed slots on this layer!
            for (size_t c = 0; c < ncards; ++c) {
                cards_[c]->rows_c = 0u;
                cards_[c]->active = false;
                cards_[c]->err    = nullptr;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                uint32_t hit_mask = 0u;
                uint32_t cr_for_c[8]{};
                for (uint32_t s = 0u; s < top_k; ++s) {
                    const int32_t gslot = row_slots[r][s];
                    const float wt = row_weights[r][s];
                    if (gslot >= 0 && wt != 0.0f) {
                        const size_t c = size_t(gslot) % ncards;
                        const int32_t li = int32_t(size_t(gslot) / ncards);
                        auto& cw = *cards_[c];
                        if ((hit_mask & (1u << c)) == 0u) {
                            const uint32_t cr = cw.rows_c++;
                            cr_for_c[c] = cr;
                            cw.row_map[cr] = uint16_t(r);
                            cw.local_slots[cr].fill(-1);
                            cw.local_wts[cr].fill(0.0f);
                            cw.active = true;
                            hit_mask |= (1u << c);
                        }
                        const uint32_t cr = cr_for_c[c];
                        cw.local_slots[cr][s] = li;
                        cw.local_wts[cr][s]   = wt;
                    }
                }
            }
            const uint64_t g = ++pool_gen_;
            for (size_t c = 1; c < ncards; ++c) {
                if (cards_[c]->active) {
                    cards_[c]->gen_req.store(g, std::memory_order_release);
                }
            }
            if (cards_[0]->active) run_card_task(0u);
            for (size_t c = 1; c < ncards; ++c) {
                if (cards_[c]->active) {
                    while (cards_[c]->gen_done.load(std::memory_order_acquire) < g) p150_cpu_relax();
                }
            }
        } else {
            // Prefill (rows > 32): all cards scan, compact active rows (cutting x4 PCIe H2D+D2H >2.2x),
            // and execute on Blackhole in parallel via persistent spin-barrier threads!
            const uint64_t g = ++pool_gen_;
            for (size_t c = 0; c < ncards; ++c) {
                cards_[c]->err = nullptr;
            }
            for (size_t c = 1; c < ncards; ++c) {
                cards_[c]->gen_req.store(g, std::memory_order_release);
            }
            run_card_task(0u);
            for (size_t c = 1; c < ncards; ++c) {
                while (cards_[c]->gen_done.load(std::memory_order_acquire) < g) p150_cpu_relax();
            }
        }

        // Propagate any worker exception fail-closed.
        for (size_t c = 0; c < ncards; ++c) {
            if (cards_[c]->err) std::rethrow_exception(cards_[c]->err);
        }

        // Parallel / AVX2 multi-card reduction into y_out_f32, y_out_bf16, and y_out_mxint8 (Bug Fix C!).
        if (is_decode) {
            std::memset(y_out_f32, 0, size_t(rows) * kLatentDim * sizeof(float));
            for (size_t c = 0; c < ncards; ++c) {
                const auto& cw = *cards_[c];
                if (!cw.active) continue;
                for (uint32_t cr = 0u; cr < cw.rows_c; ++cr) {
                    const uint32_t gr = cw.row_map[cr];
                    f32_row_add_avx2(cw.partial_f32.data() + size_t(cr) * kLatentDim,
                                     y_out_f32 + size_t(gr) * kLatentDim);
                }
            }
            if (y_out_bf16) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    f32_row_to_bf16_avx2(y_out_f32 + size_t(r) * kLatentDim,
                                         y_out_bf16 + size_t(r) * kLatentDim);
                }
            }
        } else {
            #pragma omp parallel for schedule(static) num_threads(16) if (rows >= 128u)
            for (uint32_t r = 0u; r < rows; ++r) {
                float* yf = y_out_f32 + size_t(r) * kLatentDim;
                bool first = true;
                for (size_t c = 0; c < ncards; ++c) {
                    const auto& cw = *cards_[c];
                    const int32_t cr = cw.active ? cw.inv_row[r] : -1;
                    if (cr < 0) continue;
                    const uint16_t* src_b16 = static_cast<const uint16_t*>(cw.partial_bf16.ptr) + size_t(cr) * kLatentDim;
                    if (first) {
                        bf16_row_to_f32_avx2(src_b16, yf);
                        first = false;
                    } else {
                        bf16_row_add_to_f32_avx2(src_b16, yf);
                    }
                }
                if (first) std::memset(yf, 0, size_t(kLatentDim) * sizeof(float));
                if (y_out_bf16) {
                    f32_row_to_bf16_avx2(yf, y_out_bf16 + size_t(r) * kLatentDim);
                }
                if (use_mxint8_out) {
                    if (y_out_bf16) {
                        pcie_mxint8::bf16_to_mxint8_row(
                            y_out_bf16 + size_t(r) * kLatentDim, kLatentDim,
                            y_out_mxint8 + size_t(r) * pcie_mxint8::kRowBytes);
                    } else {
                        pcie_mxint8::f32_to_mxint8_row(
                            yf, kLatentDim,
                            y_out_mxint8 + size_t(r) * pcie_mxint8::kRowBytes);
                    }
                }
            }
            if (use_mxint8_out) {
                ep_mxint8_prefill_calls_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }

private:
    struct alignas(64) EpCardWork {
        LockedBuffer x_compact_bf16{size_t(ERNIE55_P150_MAX_ROWS) * kLatentDim * sizeof(uint16_t)};
        LockedBuffer partial_bf16{size_t(ERNIE55_P150_MAX_ROWS) * kLatentDim * sizeof(uint16_t)};
        std::vector<float> partial_f32;
        std::vector<std::array<int32_t, ERNIE55_P150_MAX_TOPK>> local_slots;
        std::vector<std::array<float, ERNIE55_P150_MAX_TOPK>>   local_wts;
        std::vector<uint16_t> row_map;
        std::vector<int32_t>  inv_row;
        uint32_t rows_c = 0u;
        bool active = false;
        alignas(64) std::atomic<uint64_t> gen_req{0};
        alignas(64) std::atomic<uint64_t> gen_done{0};
        std::exception_ptr err;

        EpCardWork()
            : partial_f32(size_t(ERNIE55_P150_MAX_ROWS) * kLatentDim, 0.0f),
              local_slots(ERNIE55_P150_MAX_ROWS),
              local_wts(ERNIE55_P150_MAX_ROWS),
              row_map(ERNIE55_P150_MAX_ROWS, 0u),
              inv_row(ERNIE55_P150_MAX_ROWS, -1) {}
    };

    struct SharedCallDesc {
        int layer_idx = 0;
        uint32_t rows = 0;
        uint32_t top_k = 0;
        bool is_decode = false;
        bool use_mxint8 = false;
        const int32_t (*row_slots)[ERNIE55_P150_MAX_TOPK] = nullptr;
        const float   (*row_weights)[ERNIE55_P150_MAX_TOPK] = nullptr;
        const float* x_rot_f32 = nullptr;
        const uint16_t* x_rot_f16 = nullptr;
        const uint16_t* x_rot_bf16 = nullptr;
        const std::uint8_t* x_rot_mxint8 = nullptr;
    };

    static std::vector<int> parse_cpu_cores(const std::string& s) {
        std::vector<int> out;
        size_t pos = 0;
        while (pos < s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : (comma - pos));
            if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
        return out;
    }

    void init_ep_pool(const std::vector<int>& cpu_cores) {
        const size_t ncards = meshes_.size();
        cards_.clear();
        cards_.reserve(ncards);
        for (size_t c = 0; c < ncards; ++c) {
            cards_.push_back(std::make_unique<EpCardWork>());
        }
        if (ncards <= 1u) return;
        pool_stop_.store(false, std::memory_order_relaxed);
        pool_threads_.reserve(ncards - 1u);
        for (size_t c = 1; c < ncards; ++c) {
            const int pin_core = (c < cpu_cores.size()) ? cpu_cores[c] : -1;
            pool_threads_.emplace_back([this, c, pin_core]() {
                if (pin_core >= 0) {
                    cpu_set_t cpuset;
                    CPU_ZERO(&cpuset);
                    CPU_SET(pin_core, &cpuset);
                    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
                }
                uint64_t last_g = 0;
                uint32_t idle = 0u;
                auto& cw = *cards_[c];
                while (true) {
                    const uint64_t g = cw.gen_req.load(std::memory_order_acquire);
                    if (g == last_g) {
                        p150_cpu_relax();
                        if (++idle > 50000u) {
                            struct timespec ts{0, 100000};
                            ::nanosleep(&ts, nullptr);
                            idle = 0u;
                        }
                        continue;
                    }
                    idle = 0u;
                    last_g = g;
                    if (pool_stop_.load(std::memory_order_acquire)) {
                        cw.gen_done.store(g, std::memory_order_release);
                        break;
                    }
                    run_card_task(c);
                    cw.gen_done.store(g, std::memory_order_release);
                }
            });
        }
    }

    void stop_ep_pool() {
        if (pool_threads_.empty()) return;
        pool_stop_.store(true, std::memory_order_release);
        const uint64_t g = ++pool_gen_;
        for (size_t c = 1; c < cards_.size(); ++c) {
            cards_[c]->gen_req.store(g, std::memory_order_release);
        }
        for (auto& t : pool_threads_) {
            if (t.joinable()) t.join();
        }
        pool_threads_.clear();
    }

    void compact_x_rows_to_bf16(EpCardWork& cw) const noexcept {
        auto* dst_b16 = static_cast<uint16_t*>(cw.x_compact_bf16.ptr);
        const uint32_t rc = cw.rows_c;
        if (call_.x_rot_bf16) {
            for (uint32_t cr = 0u; cr < rc; ++cr) {
                std::memcpy(dst_b16 + size_t(cr) * kLatentDim,
                            call_.x_rot_bf16 + size_t(cw.row_map[cr]) * kLatentDim,
                            size_t(kLatentDim) * sizeof(uint16_t));
            }
        } else if (call_.use_mxint8 && call_.x_rot_mxint8) {
            for (uint32_t cr = 0u; cr < rc; ++cr) {
                pcie_mxint8::mxint8_to_bf16_row(
                    call_.x_rot_mxint8 + size_t(cw.row_map[cr]) * pcie_mxint8::kRowBytes,
                    kLatentDim, dst_b16 + size_t(cr) * kLatentDim);
            }
        } else if (call_.x_rot_f16) {
            for (uint32_t cr = 0u; cr < rc; ++cr) {
                f16_row_to_bf16_avx2(call_.x_rot_f16 + size_t(cw.row_map[cr]) * kLatentDim,
                                     dst_b16 + size_t(cr) * kLatentDim);
            }
        } else if (call_.x_rot_f32) {
            for (uint32_t cr = 0u; cr < rc; ++cr) {
                f32_row_to_bf16_avx2(call_.x_rot_f32 + size_t(cw.row_map[cr]) * kLatentDim,
                                     dst_b16 + size_t(cr) * kLatentDim);
            }
        }
    }

    void run_card_task(size_t c) noexcept {
        auto& cw = *cards_[c];
        try {
            const size_t ncards = meshes_.size();
            const uint32_t rows = call_.rows;
            const uint32_t top_k = call_.top_k;
            if (!call_.is_decode) {
                // Parallel per-card strided mod-ncards scan + active-row compaction!
                uint32_t rc = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    bool hit = false;
                    for (uint32_t s = 0u; s < top_k; ++s) {
                        const int32_t gslot = call_.row_slots[r][s];
                        const float wt = call_.row_weights[r][s];
                        if (gslot >= 0 && wt != 0.0f && (size_t(gslot) % ncards) == c) {
                            if (!hit) {
                                cw.local_slots[rc].fill(-1);
                                cw.local_wts[rc].fill(0.0f);
                                hit = true;
                            }
                            cw.local_slots[rc][s] = int32_t(size_t(gslot) / ncards);
                            cw.local_wts[rc][s]   = wt;
                        }
                    }
                    if (hit) {
                        cw.row_map[rc] = uint16_t(r);
                        cw.inv_row[r]  = int32_t(rc);
                        ++rc;
                    } else {
                        cw.inv_row[r] = -1;
                    }
                }
                cw.rows_c = rc;
                cw.active = (rc > 0u);
                if (!cw.active) return;
                compact_x_rows_to_bf16(cw);
                auto* x_b16 = static_cast<const uint16_t*>(cw.x_compact_bf16.ptr);
                auto* y_b16 = static_cast<uint16_t*>(cw.partial_bf16.ptr);
                meshes_[c]->forward_layer(
                    call_.layer_idx, cw.rows_c, top_k,
                    reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(cw.local_slots.data()),
                    reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(cw.local_wts.data()),
                    nullptr, cw.partial_f32.data(), false,
                    nullptr, y_b16, x_b16, nullptr, nullptr);
            } else {
                // Decode (rows <= 32): already partitioned on IPC thread; compact active x rows and run FP32 decode!
                if (!cw.active || cw.rows_c == 0u) return;
                compact_x_rows_to_bf16(cw);
                auto* x_b16 = static_cast<const uint16_t*>(cw.x_compact_bf16.ptr);
                meshes_[c]->forward_layer(
                    call_.layer_idx, cw.rows_c, top_k,
                    reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(cw.local_slots.data()),
                    reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(cw.local_wts.data()),
                    nullptr, cw.partial_f32.data(), false,
                    nullptr, nullptr, x_b16, nullptr, nullptr);
            }
        } catch (...) {
            cw.err = std::current_exception();
        }
    }

    WorkerConfig cfg_;
    P150GroupSpec gspec_;
    Ernie55P150Mode mode_ = ERNIE55_P150_MODE_TP2;
    std::map<int, P150ChipSysfsInfo> sysfs_map_;
    std::vector<std::unique_ptr<P150Ernie55Mesh>> meshes_;
    std::vector<std::unique_ptr<EpCardWork>> cards_;
    std::vector<std::thread> pool_threads_;
    std::atomic<bool> pool_stop_{false};
    uint64_t pool_gen_ = 0;
    SharedCallDesc call_{};
    std::atomic<uint64_t> ep_mxint8_prefill_calls_{0};
};

// Exact FP64 CPU reference for self-test (WHT128-HLUT4 + exact SiTU-GLU + WHT128)
void ref_hlut4_situ_fp64_rows(
    const std::vector<Hlut4Tile32x32>& exp_tiles,
    const std::vector<uint64_t>& signs_inter,
    uint32_t rows,
    const int32_t row_slots[][ERNIE55_P150_MAX_TOPK],
    const float row_weights[][ERNIE55_P150_MAX_TOPK],
    const float* x_rot_f32,
    float situ_beta, float situ_linear_beta,
    const std::vector<uint32_t>& eval_rows,
    std::vector<double>& y_ref)
{
    y_ref.assign(size_t(rows) * kLatentDim, 0.0);
    const auto lv = hlut4_levels_f32();
    constexpr size_t kExpTiles3 = 3u * kExpProjTiles;

    auto unpack_proj = [&](const Hlut4Tile32x32* tbase, std::vector<double>& out) {
        out.assign(size_t(kLatentDim) * kLatentDim, 0.0);
        for (int nt = 0; nt < 64; ++nt) {
            for (int kt = 0; kt < 64; ++kt) {
                const auto& t = tbase[size_t(nt) * 64u + size_t(kt)];
                for (int r = 0; r < 32; ++r) {
                    const double sig = double(fp16_to_f32(t.scales_f16[r >> 2]));
                    for (int c = 0; c < 32; ++c) {
                        const uint32_t nib = (t.q_nib4[r * 4 + (c >> 3)] >> ((c & 7) * 4)) & 0xFu;
                        const double v = double(lv[nib & 7u]) * sig;
                        out[size_t(nt * 32 + r) * kLatentDim + size_t(kt * 32 + c)] = (nib & 8u) ? -v : v;
                    }
                }
            }
        }
    };

    std::map<int, std::array<std::vector<double>, 3>> cache;
    for (uint32_t r : eval_rows) {
        if (r >= rows) continue;
        const float* xr = x_rot_f32 + size_t(r) * kLatentDim;
        for (uint32_t s = 0u; s < ERNIE55_P150_MAX_TOPK; ++s) {
            const int e = row_slots[r][s];
            const double wt = double(row_weights[r][s]);
            if (e < 0 || wt == 0.0) continue;
            if (!cache.count(e)) {
                const Hlut4Tile32x32* base = exp_tiles.data() + size_t(e) * kExpTiles3;
                unpack_proj(base + 0u * kExpProjTiles, cache[e][0]);
                unpack_proj(base + 1u * kExpProjTiles, cache[e][1]);
                unpack_proj(base + 2u * kExpProjTiles, cache[e][2]);
            }
            const auto& wg = cache[e][0];
            const auto& wu = cache[e][1];
            const auto& wd = cache[e][2];
            std::vector<float> z(kLatentDim);
            for (int i = 0; i < kLatentDim; ++i) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < kLatentDim; ++k) {
                    g += wg[size_t(i) * kLatentDim + size_t(k)] * double(xr[k]);
                    u += wu[size_t(i) * kLatentDim + size_t(k)] * double(xr[k]);
                }
                z[size_t(i)] = ernie55_situ_glu(float(g), float(u), situ_beta, situ_linear_beta);
            }
            for (int b = 0; b < kLatentDim / 128; ++b) wht128_block(z.data() + b * 128, signs_inter.data() + size_t(b) * 2u);
            for (int d = 0; d < kLatentDim; ++d) {
                double acc = 0.0;
                for (int i = 0; i < kLatentDim; ++i) acc += wd[size_t(d) * kLatentDim + size_t(i)] * double(z[size_t(i)]);
                y_ref[size_t(r) * kLatentDim + size_t(d)] += wt * acc;
            }
        }
    }
}

int run_self_test(P150Ernie55Coordinator& coord, const WorkerConfig& cfg) {
    const uint32_t n_exp = coord.n_experts_total();
    std::vector<Hlut4Tile32x32> exp_tiles;
    std::vector<uint64_t> signs_inter;
    if (cfg.synthetic_self_test) {
        signs_inter = make_ernie55_signs_inter(1);
        const uint32_t test_e = std::min<uint32_t>(n_exp, 4u);
        exp_tiles.resize(size_t(n_exp) * 3u * kExpProjTiles);
        std::memset(exp_tiles.data(), 0, exp_tiles.size() * sizeof(Hlut4Tile32x32));
        std::mt19937 rng(5501);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        std::vector<float> tmp_w(size_t(kLatentDim) * kLatentDim);
        const auto signs_in = make_ernie55_signs_in(1);
        const std::vector<float> no_rup;
        for (uint32_t e = 0u; e < test_e; ++e) {
            for (int p = 0; p < 3; ++p) {
                for (float& v : tmp_w) v = nd(rng);
                auto q = quantize_wht128_hlut4_fast(tmp_w.data(), kLatentDim, kLatentDim,
                                                    (p == 2) ? signs_inter : signs_in, no_rup);
                std::memcpy(exp_tiles.data() + (size_t(e) * 3u + size_t(p)) * kExpProjTiles, q.data(), q.size() * sizeof(Hlut4Tile32x32));
            }
        }
        coord.load_synthetic_layer1(exp_tiles, signs_inter);
    } else {
        coord.load_layers(1, 1);
        char fname[512];
        std::snprintf(fname, sizeof(fname), "%s/experts_hlut4/hlut4_layer_01.safetensors", cfg.weight_root.c_str());
        int fd = ::open(fname, O_RDONLY);
        if (fd < 0) {
            std::snprintf(fname, sizeof(fname), "%s/experts_hlut4/hlut4_layer_01.bin", cfg.weight_root.c_str());
            fd = ::open(fname, O_RDONLY);
        }
        uint8_t probe8[8]{};
        Ernie55Hlut4LayerHeader hdr{};
        const uint64_t hdr_off = (fd >= 0 && ::pread(fd, probe8, 8, 0) == 8) ? detect_hlut4_header_offset(probe8) : UINT64_MAX;
        if (fd < 0 || hdr_off == UINT64_MAX || ::pread(fd, &hdr, sizeof(hdr), off_t(hdr_off)) != ssize_t(sizeof(hdr))) {
            if (fd >= 0) ::close(fd);
            throw std::runtime_error("Cannot read layer 1 shard for self-test");
        }
        signs_inter.assign(hdr.signs_inter, hdr.signs_inter + kMoeInterSize / 64);
        exp_tiles.resize(size_t(n_exp) * 3u * kExpProjTiles);
        for (uint32_t slot = 0u; slot < n_exp; ++slot) {
            const uint32_t disk_slot = coord.vslot_to_disk_slot(1, coord.expert_begin() + slot);
            const off_t off = off_t(hdr_off + sizeof(hdr)) + off_t(disk_slot) * off_t(kHlut4ExpertBytes);
            uint8_t* dst = reinterpret_cast<uint8_t*>(exp_tiles.data() + size_t(slot) * (3u * kExpProjTiles));
            size_t got = 0;
            while (got < kHlut4ExpertBytes) {
                const ssize_t r = ::pread(fd, dst + got, kHlut4ExpertBytes - got, off + off_t(got));
                if (r <= 0) { ::close(fd); throw std::runtime_error("Short read in self-test"); }
                got += size_t(r);
            }
        }
        ::close(fd);
    }

    std::mt19937 rng(5523);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    bool all_ok = true;

    // Wave-17 Cut W17.1 / Stage 17 Cut 17.2: canonical row-0 routing reused by M = 6 / M = 8 rungs,
    // exercising all 3 EP3 cards (gslot 0, 1, 2) simultaneously when n_exp >= 3.
    auto row0_slots = std::array<int32_t, ERNIE55_P150_MAX_TOPK>{};
    auto row0_wts   = std::array<float, ERNIE55_P150_MAX_TOPK>{};
    row0_slots.fill(-1);
    row0_wts.fill(0.0f);
    if (n_exp >= 3u) {
        row0_slots[0] = 0; row0_wts[0] = 0.40f;
        row0_slots[1] = 1; row0_wts[1] = 0.35f;
        row0_slots[2] = 2; row0_wts[2] = 0.25f;
    } else {
        row0_slots[0] = 0; row0_wts[0] = 0.55f;
        if (n_exp > 1u) { row0_slots[1] = 1; row0_wts[1] = 0.45f; }
    }

    std::vector<float> x_row0(static_cast<size_t>(kLatentDim), 0.0f);
    for (float& v : x_row0) v = nd(rng);
    std::vector<float> y_m1;
    double min_cos = 1.0;
    uint32_t invariance_checked = 0u;

    for (uint32_t M : {1u, 6u, 8u, 64u, 256u, 2048u}) {
        std::vector<float> x_rot(size_t(M) * kLatentDim);
        for (float& v : x_rot) v = nd(rng);
        if (M <= 8u) {
            std::memcpy(x_rot.data(), x_row0.data(), size_t(kLatentDim) * sizeof(float));
        }
        std::vector<std::array<int32_t, ERNIE55_P150_MAX_TOPK>> slots(M);
        std::vector<std::array<float, ERNIE55_P150_MAX_TOPK>> wts(M);
        for (uint32_t r = 0u; r < M; ++r) {
            slots[r].fill(-1); wts[r].fill(0.0f);
            if (M <= 8u) {
                // M = 1 keeps the canonical row; M = 6 / M = 8 repeat it on every row so the active
                // expert set (and therefore the scheduled slot bucket) matches M = 1 exactly.
                slots[r] = row0_slots;
                wts[r]   = row0_wts;
            } else if (M <= 64u) {
                slots[r][0] = 0; wts[r][0] = 0.55f;
                if (n_exp > 1u) { slots[r][1] = 1; wts[r][1] = 0.45f; }
            } else {
                // Exercise single-pass batch_cnt > 128 (kBatchSlots=256) + L1 hot + GDDR6 cold
                // (including last slot n_exp-1) + wave-0 zero-read bypass + multi-wave wait_barrier!
                // The distinct-expert count is capped so the FP64 reference cache stays bounded.
                const int e0 = int(r % std::min<uint32_t>(n_exp, 8u));
                const int e1 = int((n_exp - 1u) - (r % std::min<uint32_t>(n_exp, 4u)));
                slots[r][0] = e0; wts[r][0] = 0.40f;
                if (e1 != e0) { slots[r][1] = e1; wts[r][1] = 0.35f; }
            }
        }

        // Wave-17 Cut W17.1: M = 2048 is row-sampled (12 rows) so the FP64 reference stays fast while
        // still covering the prefill path end to end.
        std::vector<uint32_t> eval_rows;
        if (M <= 256u) {
            eval_rows.resize(size_t(M));
            for (uint32_t r = 0u; r < M; ++r) eval_rows[size_t(r)] = r;
        } else {
            for (uint32_t k = 0u; k < 12u; ++k) eval_rows.push_back((k * 173u + 7u) % M);
        }

        std::vector<double> y_ref;
        ref_hlut4_situ_fp64_rows(exp_tiles, signs_inter, M,
                                 reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(slots.data()),
                                 reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(wts.data()),
                                 x_rot.data(), cfg.situ_beta, cfg.situ_linear_beta, eval_rows, y_ref);

        std::vector<float> y_dev(size_t(M) * kLatentDim, 0.0f);
        // Run 3 consecutive passes (untraced warmup + trace capture + steady-state replay)
        // proving zero L1 OOM / fragmentation across repeated calls.
        for (int iter = 0; iter < 2; ++iter) {
            std::fill(y_dev.begin(), y_dev.end(), 0.0f);
            coord.forward_layer(1, M, ERNIE55_P150_MAX_TOPK,
                                reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(slots.data()),
                                reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(wts.data()),
                                x_rot.data(), y_dev.data());
        }
        std::fill(y_dev.begin(), y_dev.end(), 0.0f);
        const auto t0 = std::chrono::steady_clock::now();
        coord.forward_layer(1, M, ERNIE55_P150_MAX_TOPK,
                            reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(slots.data()),
                            reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(wts.data()),
                            x_rot.data(), y_dev.data());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (uint32_t r : eval_rows) {
            for (size_t i = 0; i < size_t(kLatentDim); ++i) {
                const double a = y_ref[size_t(r) * kLatentDim + i];
                const double b = double(y_dev[size_t(r) * kLatentDim + i]);
                dot += a * b;
                n1  += a * a;
                n2  += b * b;
            }
        }
        const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-30);
        min_cos = std::min(min_cos, cos_sim);
        // BF16 activation + WHT128 HiFi2 hardware ceiling vs FP64 reference is ~0.999973; enforce >= 0.9999 (FP32 unit parity enforces >= 0.999999).
        const bool ok = (cos_sim >= 0.9999);
        if (!ok) all_ok = false;

        // Bit-exact row invariance between M = 1 and M = 6 / M = 8 (row 0 is the same routing).
        if (M == 1u) {
            y_m1.assign(y_dev.begin(), y_dev.begin() + ptrdiff_t(kLatentDim));
        } else if (M == 6u || M == 8u) {
            bool row0_exact = (y_m1.size() == size_t(kLatentDim));
            for (size_t i = 0; row0_exact && i < size_t(kLatentDim); ++i) {
                if (float_bits(y_m1[i]) != float_bits(y_dev[i])) row0_exact = false;
            }
            if (!row0_exact) all_ok = false;
            ++invariance_checked;
            std::printf("[P150-ERNIE55-SELFTEST] M=%2u row0_bit_exact_vs_M1=%d\n", M, int(row0_exact));
        }

        std::printf("[P150-ERNIE55-SELFTEST] M=%4u | WHT128-HLUT4+SiTU-GLU cos=%.8f (rows=%zu) | latency=%.3f ms | L1_hits=%llu/%llu | %s\n",
                    M, cos_sim, eval_rows.size(), ms,
                    (unsigned long long)coord.stat_l1_hits(), (unsigned long long)coord.stat_total_slots(),
                    ok ? "PASS" : "FAIL");
        std::fflush(stdout);

        // Stage 17 Cut 17.2 Bug Fix C live verification: multi-card MXINT8 prefill ring (M=256)
        if (M == 256u) {
            std::vector<uint8_t> x_mx(size_t(M) * pcie_mxint8::kRowBytes, 0u);
            std::vector<uint8_t> y_mx(size_t(M) * pcie_mxint8::kRowBytes, 0u);
            std::vector<uint16_t> y_b16(size_t(M) * kLatentDim, 0u);
            std::vector<float> y_f32_mx(size_t(M) * kLatentDim, 0.0f);
            for (uint32_t r = 0u; r < M; ++r) {
                pcie_mxint8::f32_to_mxint8_row(x_rot.data() + size_t(r) * kLatentDim, kLatentDim,
                                               x_mx.data() + size_t(r) * pcie_mxint8::kRowBytes);
            }
            coord.forward_layer(1, M, ERNIE55_P150_MAX_TOPK,
                                reinterpret_cast<const int32_t(*)[ERNIE55_P150_MAX_TOPK]>(slots.data()),
                                reinterpret_cast<const float(*)[ERNIE55_P150_MAX_TOPK]>(wts.data()),
                                x_rot.data(), y_f32_mx.data(), nullptr, y_b16.data(), nullptr,
                                x_mx.data(), y_mx.data());
            std::vector<uint16_t> y_mx_dec(kLatentDim);
            double md = 0.0, mn1 = 0.0, mn2 = 0.0;
            for (uint32_t r = 0u; r < M; ++r) {
                pcie_mxint8::mxint8_to_bf16_row(y_mx.data() + size_t(r) * pcie_mxint8::kRowBytes, kLatentDim, y_mx_dec.data());
                for (size_t i = 0; i < size_t(kLatentDim); ++i) {
                    const uint32_t ub = uint32_t(y_mx_dec[i]) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &ub, 4);
                    const double a = y_ref[size_t(r) * kLatentDim + i];
                    const double b = double(fv);
                    md  += a * b;
                    mn1 += a * a;
                    mn2 += b * b;
                }
            }
            const double mx_cos = md / (std::sqrt(mn1 * mn2) + 1e-30);
            const bool mx_ok = (mx_cos >= 0.999) && (coord.stat_mxint8_prefill_calls() >= 1u);
            if (!mx_ok) all_ok = false;
            std::printf("[P150-ERNIE55-SELFTEST] M= 256 | Multi-Card MXINT8 ring cos=%.8f calls=%llu | %s\n",
                        mx_cos, (unsigned long long)coord.stat_mxint8_prefill_calls(), mx_ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }
    std::printf("[P150-ERNIE55-SELFTEST] min_cos=%.8f invariance_rungs=%u (M=1 vs M=6/M=8) %s\n",
                min_cos, invariance_checked, (all_ok && invariance_checked == 2u) ? "PASS" : "FAIL");
    if (invariance_checked != 2u) all_ok = false;
    return all_ok ? 0 : 1;
}

}  // namespace
}  // namespace ernie55

int main(int argc, char** argv) {
    using namespace ernie55;
    std::signal(SIGINT,  on_sig);
    std::signal(SIGTERM, on_sig);

    WorkerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + f);
            return argv[++i];
        };
        if (a == "--weight-root")            cfg.weight_root = need("--weight-root");
        else if (a == "--topology")          cfg.topology_path = need("--topology");
        else if (a == "--config")            cfg.config_path = need("--config");
        else if (a == "--kernels-dir")       cfg.kernels_dir = need("--kernels-dir");
        else if (a == "--shm")               cfg.shm_name = need("--shm");
        else if (a == "--group-id")          cfg.group_id = std::stoi(need("--group-id"));
        else if (a == "--no-trace")          cfg.enable_trace = false;
        else if (a == "--no-x16-relay")      cfg.x16_relay = false;
        else if (a == "--self-test")         cfg.self_test = true;
        else if (a == "--synthetic-self-test") { cfg.self_test = true; cfg.synthetic_self_test = true; }
        else if (a == "--max-layers")        cfg.max_layers_load = std::stoi(need("--max-layers"));
    }

    try {
        if (std::filesystem::is_regular_file(cfg.config_path)) {
            const auto mc = Ernie55ModelConfig::load_json(cfg.config_path);
            cfg.situ_beta = mc.situ_beta;
            cfg.situ_linear_beta = mc.situ_linear_beta;
        }
        const auto topo = Ernie55TopologyPlan::load_json(cfg.topology_path);
        if (cfg.group_id < 0 || cfg.group_id >= int(topo.p150_groups.size())) {
            throw std::runtime_error("Invalid --group-id for topology " + topo.name);
        }
        const auto& gspec = topo.p150_groups[size_t(cfg.group_id)];
        if (cfg.shm_name == "/ernie55_p150_ipc" && !gspec.shm_name.empty()) cfg.shm_name = gspec.shm_name;

        // Stage 17 Cut 17.1: Auto-bind custom 1x3 Blackhole P150A mesh graph descriptor when num_cards == 3
        // (required by TT-Metalium 0.80.0rc6 for CUSTOM 3-chip P150 clusters) before MetalContext init.
        if (gspec.num_cards == 3 && !std::getenv("TT_MESH_GRAPH_DESC_PATH")) {
            std::filesystem::path desc_p = std::filesystem::path(cfg.topology_path).parent_path() / "p150_x3_mesh_graph_descriptor.textproto";
            if (!std::filesystem::is_regular_file(desc_p)) desc_p = "config/p150_x3_mesh_graph_descriptor.textproto";
            if (std::filesystem::is_regular_file(desc_p)) {
                const std::string abs_desc = std::filesystem::canonical(desc_p).string();
                ::setenv("TT_MESH_GRAPH_DESC_PATH", abs_desc.c_str(), 0);
                std::printf("[P150-ERNIE55] Auto-bound TT_MESH_GRAPH_DESC_PATH=%s (1x3 Blackhole P150A)\n", abs_desc.c_str());
                std::fflush(stdout);
            }
        }

        P150Ernie55Coordinator coord(cfg, gspec);
        if (cfg.self_test) {
            return run_self_test(coord, cfg);
        }

        int last_l = std::min(kNumMoeTotalWithDspark, cfg.max_layers_load);
        while (last_l > kNumMoeBackboneLayers) {
            char sp_st[512], sp_bin[512];
            std::snprintf(sp_st, sizeof(sp_st), "%s/experts_hlut4/hlut4_layer_%02d.safetensors", cfg.weight_root.c_str(), last_l);
            std::snprintf(sp_bin, sizeof(sp_bin), "%s/experts_hlut4/hlut4_layer_%02d.bin", cfg.weight_root.c_str(), last_l);
            if (std::filesystem::is_regular_file(sp_st) || std::filesystem::is_regular_file(sp_bin)) break;
            --last_l;
        }
        coord.load_layers(1, last_l);
        if (g_stop) return 0;

        Ernie55P150ShmMapping shm;
        if (!shm.create_server(cfg.shm_name)) {
            std::fprintf(stderr, "[P150-ERNIE55] Failed to create POSIX SHM %s\n", cfg.shm_name.c_str());
            return 1;
        }
        auto* ch = shm.ptr;
        ch->p150_mode             = uint32_t(coord.mode());
        ch->num_p150_cards        = coord.num_cards();
        ch->n_experts_per_layer   = coord.n_experts_total();
        ch->expert_id_begin       = coord.expert_begin();
        ch->expert_id_end         = coord.expert_end();
        ch->fabric_active         = coord.is_tp() ? 1u : 0u;
        ch->l1_hot_experts        = coord.num_hot_shards();
        ch->l1_pinned_bytes_total = coord.pinned_l1_bytes_total();
        ch->gddr6_bytes_per_card  = coord.gddr6_bytes_per_card();
        ch->cold194_hash64        = coord.cold194_hash64();
        std::atomic_thread_fence(std::memory_order_release);
        ch->ready = 1u;

        const char* ready_mode_lbl = coord.is_tp3() ? "TP3" : (coord.is_tp2() ? "TP2" : "EP3");
        std::printf("[P150-ERNIE55] READY on SHM %s (PID=%d, topo=%s, mode=%s, cards=%u, experts=[%u..%u), L1=%.1f MiB, GDDR6=%.2f GiB/card)\n",
                    cfg.shm_name.c_str(), int(::getpid()), topo.name.c_str(),
                    ready_mode_lbl, coord.num_cards(),
                    coord.expert_begin(), coord.expert_end(),
                    double(coord.pinned_l1_bytes_total()) / 1048576.0,
                    double(coord.gddr6_bytes_per_card()) / 1073741824.0);
        std::fflush(stdout);

        uint32_t last_seq = 0u, idle_spins = 0u;
        while (!g_stop) {
            const uint32_t seq = ch->req_seq.load(std::memory_order_acquire);
            if (seq == last_seq) {
                p150_cpu_relax();
                if (++idle_spins > 50000u) {
                    struct timespec ts{0, 200000};
                    ::nanosleep(&ts, nullptr);
                    idle_spins = 0u;
                }
                continue;
            }
            idle_spins = 0u;
            last_seq = seq;

            const uint32_t op = ch->op;
            if (op == ERNIE55_P150_OP_SHUTDOWN) {
                ch->status = 0;
                ch->resp_seq.store(seq, std::memory_order_release);
                std::printf("[P150-ERNIE55] Received graceful IPC SHUTDOWN — draining Blackhole mesh...\n");
                std::fflush(stdout);
                break;
            } else if (op == ERNIE55_P150_OP_PING) {
                ch->status = 0;
                ch->resp_seq.store(seq, std::memory_order_release);
            } else if (op == ERNIE55_P150_OP_MOE_EXEC) {
                const auto t0 = std::chrono::steady_clock::now();
                try {
                    const uint16_t* x_b16 = (ch->flags & ERNIE55_P150_FLAG_X_BF16) ? ch->x_rot_f16  : nullptr;
                    const uint16_t* x_f16 = (!x_b16 && (ch->flags & ERNIE55_P150_FLAG_X_F16)) ? ch->x_rot_f16 : nullptr;
                    // Stage 16 Cut P3: when Y_MXINT8 is requested on prefill (rows >= 256), route
                    // run_compact_prefill's direct BF16 shard read into ch->y_out_bf16 (0 single-thread
                    // bf16->f32 loop!) before 16-thread AVX2 bf16_to_mxint8_row packs ch->y_out_mxint8.
                    uint16_t*       y_b16 = ((ch->flags & ERNIE55_P150_FLAG_Y_BF16) ||
                                             ((ch->flags & ERNIE55_P150_FLAG_Y_MXINT8) && ch->rows >= 256u))
                                                ? ch->y_out_bf16
                                                : nullptr;
                    // Stage 2 (Turn 2): MXINT8 PCIe ring is prefill-only. The codec predicate
                    // (routed_count >= 256) is evaluated inside forward_layer, so decode
                    // requests (M = 1..5) can never take the lossy path even if a stale flag
                    // is observed.
                    const std::uint8_t* x_mx = (ch->flags & ERNIE55_P150_FLAG_X_MXINT8) ? ch->x_rot_mxint8 : nullptr;
                    std::uint8_t*       y_mx = (ch->flags & ERNIE55_P150_FLAG_Y_MXINT8) ? ch->y_out_mxint8 : nullptr;
                    if (ch->rows < 256u) { x_mx = nullptr; y_mx = nullptr; }
                    coord.forward_layer(int(ch->layer_idx), ch->rows, ch->top_k,
                                        ch->row_slots, ch->row_weights, ch->x_rot_f32, ch->y_out_f32,
                                        x_f16, y_b16, x_b16, x_mx, y_mx);
                    const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - t0).count());
                    ch->last_device_ns = ns;
                    ch->total_device_ns.fetch_add(ns, std::memory_order_relaxed);
                    ch->stat_total_slots.store(coord.stat_total_slots(), std::memory_order_relaxed);
                    ch->stat_l1_hits.store(coord.stat_l1_hits(), std::memory_order_relaxed);
                    // Stage 2 (Turn 2): publish the sealed L1 CB geometry + MXINT8 counter.
                    ch->stat_mxint8_prefill_calls.store(coord.stat_mxint8_prefill_calls(), std::memory_order_relaxed);
                    ch->stat_strassen49_l1_bytes_m64.store(coord.stat_strassen49_l1_bytes_m64(), std::memory_order_relaxed);
                    ch->stat_strassen49_l1_bytes_m256.store(coord.stat_strassen49_l1_bytes_m256(), std::memory_order_relaxed);
                    ch->status = 0;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[P150-ERNIE55] EXEC error layer %u: %s\n", ch->layer_idx, ex.what());
                    ch->status = -1;
                }
                ch->resp_seq.store(seq, std::memory_order_release);
            }
        }
        std::printf("[P150-ERNIE55] Clean shutdown complete.\n");
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[P150-ERNIE55] FATAL: %s\n", ex.what());
        return 1;
    }
}
