// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prof.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};

float env_pcie_frac() {
    const char* s = std::getenv("MISTRAL5_PCIE_FRAC");
    if (!s || !s[0]) return 0.40f;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) return 0.40f;
    return std::clamp(v, 0.0f, 1.0f);
}

int env_pcie_min_miss() {
    const char* s = std::getenv("MISTRAL5_PCIE_MIN_MISS");
    if (!s || !s[0]) return 5;
    return std::max(0, std::atoi(s));
}

int env_pcie_direct() {
    const char* s = std::getenv("MISTRAL5_PCIE_DIRECT");
    if (!s || !s[0]) return 0;
    return std::clamp(std::atoi(s), 0, 2);
}
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int device = 0;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    bool off = false;
    // Zero-copy PCIe 5.0 off-card split: host publishes Host VMM / mapped RAM device aliases via `plan_done`
    // before launching the CPU pool; main stream fetches blobs with a coalesced copy kernel and runs
    // native_expert_grouped concurrently with the CPU pool (zero extra CUDA streams, deadlock-free on WDDM).
    uint8_t* pcie_buf = nullptr;
    void* pcie_scr = nullptr;
    PciePlan* h_plan = nullptr;
    PciePlan* h_plan_dev = nullptr;
    PciePlan* d_plan = nullptr;
    unsigned long long* d_pcie_src = nullptr;
    int32_t* d_pcie_ng = nullptr;
    bk::NativeExpertLayout pcie_layout{};
    size_t pcie_stride = 0;
    size_t pcie_blob_bytes = 0;
    int pcie_cap = 0;
    float pcie_frac = 0.40f;
    int pcie_min_miss = 5;
    int pcie_direct = 0;
    std::string dump_prof_path;
    std::vector<uint64_t> prof_counts;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;
    unsigned long long* h_tab = nullptr;
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    std::vector<const uint8_t*> dev_blob; // [layer * n_expert + e] zero-copy device alias of a pinned RAM expert
    bool tables = false;
    // the windows' choices: device [layer][kMoePairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    int mtp_log_rows = 0;
    std::vector<cudaEvent_t> done_ev;    // [layer] behind the layer's merge
    // mapped: the bell, the experts' inputs [kRows][width], the choices [kMoePairs], the host's rows [kMoePairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [kRows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        if (!dump_prof_path.empty() && !prof_counts.empty()) {
            const uint32_t nl = (uint32_t) n_layers, ne = (uint32_t) n_expert;
            const uint32_t total = nl * ne;
            std::vector<std::pair<uint64_t, uint32_t>> order;
            order.reserve(total);
            for (uint32_t i = 0; i < total; ++i) order.push_back({prof_counts[i], i});
            std::stable_sort(order.begin(), order.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            if (FILE* fp = std::fopen(dump_prof_path.c_str(), "wb")) {
                const uint32_t hdr[5] = {1u, nl, ne, total, total};
                std::fwrite(hdr, sizeof(uint32_t), 5, fp);
                std::vector<uint16_t> pairs((size_t) total * 2);
                for (uint32_t i = 0; i < total; ++i) {
                    pairs[(size_t) i * 2] = (uint16_t) (order[i].second / ne);
                    pairs[(size_t) i * 2 + 1] = (uint16_t) (order[i].second % ne);
                }
                std::fwrite(pairs.data(), sizeof(uint16_t), pairs.size(), fp);
                std::fclose(fp);
                basalt::log::info("basalt mistral5", "wrote expert profile %s (%ux%u)", dump_prof_path.c_str(), nl, ne);
            }
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (pcie_buf) cudaFree(pcie_buf);
        if (pcie_scr) cudaFree(pcie_scr);
        if (d_plan) cudaFree(d_plan);
        if (d_pcie_src) cudaFree(d_pcie_src);
        if (d_pcie_ng) cudaFree(d_pcie_ng);
        if (h_plan) cudaFreeHost(h_plan);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: split the layer's off-card misses between GPU zero-copy PCIe fetch (heaviest
    // multi-row experts) and the CPU pool (remaining experts), publishing `plan_done` immediately so the GPU
    // fetches and computes its share in parallel with the CPU pool.
    void run(int layer, int rows, uint32_t visit) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        std::memset(bell->pcie_mask, 0, sizeof(bell->pcie_mask));
        std::fill(job_of.begin(), job_of.end(), -1);
        struct Miss {
            int e;
            int cnt;
            bool mappable;
            int pairs[kRows];
        };
        Miss misses[kMoePairs];
        int nm = 0, n_map = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            int& idx = job_of[(size_t) e];
            if (idx < 0) {
                idx = nm++;
                misses[idx].e = e;
                misses[idx].cnt = 0;
                misses[idx].mappable = dev_blob[base + e] != nullptr;
                n_map += misses[idx].mappable ? 1 : 0;
            }
            Miss& m = misses[idx];
            if (m.cnt < kRows) m.pairs[m.cnt++] = p;
        }
        if (nm == 0) {
            bell->pcie_ng = 0;
            std::atomic_ref<uint32_t>(bell->plan_done).store(visit, std::memory_order_release);
            return;
        }

        int n_pcie = 0;
        if (pcie_cap > 0 && pcie_frac > 0.f && n_map > 0 && nm > pcie_min_miss) {
            const int excess = nm - pcie_min_miss;
            int want = pcie_frac >= 0.99f ? nm : (int) std::lround((double) excess * (double) pcie_frac);
            if (want == 0 && pcie_frac >= 0.25f) want = 1;
            n_pcie = std::min(want, std::min(n_map, pcie_cap));
        }
        if (n_pcie > 0 && n_pcie < nm) {
            std::nth_element(misses, misses + n_pcie, misses + nm, [](const Miss& a, const Miss& b) {
                if (a.mappable != b.mappable) return a.mappable > b.mappable;
                return a.cnt > b.cnt;
            });
        } else if (n_pcie > 0 && n_pcie == nm && n_map < nm) {
            std::partition(misses, misses + nm, [](const Miss& a) { return a.mappable; });
        }

        const bool pr = prof::on();
        if (n_pcie > 0) {
            int ne = 0;
            for (int g = 0; g < n_pcie; ++g) {
                const Miss& m = misses[g];
                h_plan->ptr[g] = (unsigned long long) dev_blob[base + m.e];
                h_plan->start[g] = ne;
                for (int i = 0; i < m.cnt; ++i) {
                    const int p = m.pairs[i];
                    h_plan->dst[ne] = p;
                    h_plan->tok[ne] = p / k;
                    bell->pcie_mask[p >> 5] |= 1u << (p & 31);
                    ++ne;
                }
            }
            h_plan->start[n_pcie] = ne;
            if (pr) prof::get().pcie_exp.fetch_add(n_pcie, std::memory_order_relaxed);
        }
        bell->pcie_ng = n_pcie;
        std::atomic_ref<uint32_t>(bell->plan_done).store(visit, std::memory_order_release);

        const auto t0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
        const int n_cpu_miss = nm - n_pcie;
        if (n_cpu_miss > 0) {
            bool quant[kRows] = {};
            int nj = 0;
            for (int g = n_pcie; g < nm; ++g) {
                const Miss& m = misses[g];
                const uint8_t* hb = blob[base + m.e];
                for (int i = 0; i < m.cnt; ++i) {
                    if (i % cpu::MAXT == 0) {
                        jobs[(size_t) nj] = cpu::ExpertJobMulti{};
                        jobs[(size_t) nj].blob = hb;
                        ++nj;
                    }
                    const int p = m.pairs[i];
                    const int r = p / k;
                    cpu::ExpertJobMulti& job = jobs[(size_t) (nj - 1)];
                    job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
                    job.out[job.nt++] = out_m + (size_t) p * width;
                    quant[r] = true;
                }
            }
            const cpu::NativeFmt& f = tier->fmt(layer);
            for (int r = 0; r < rows; ++r)
                if (quant[r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }

        if (pr) {
            const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - t0).count();
            auto& c = prof::get();
            if (layer < learn_layers) {
                c.cpu_main_ns.fetch_add(ns, std::memory_order_relaxed);
                c.cpu_main_exp.fetch_add(n_cpu_miss, std::memory_order_relaxed);
                c.cpu_main_calls.fetch_add(1, std::memory_order_relaxed);
            } else {
                c.cpu_mtp_ns.fetch_add(ns, std::memory_order_relaxed);
                c.cpu_mtp_exp.fetch_add(n_cpu_miss, std::memory_order_relaxed);
                c.cpu_mtp_calls.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void serve() {
        cudaSetDevice(device);
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), visit);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err) {
        bool changed = !tables;
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                blob[base + e] = hb;
                dev_blob[base + e] = t != 0 ? nullptr : tier->device_alias(l, e);
            }
        }
        tables = true;
        if (!changed) return true;
        if (const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, (size_t) n_layers * n_expert * sizeof(unsigned long long),
                                                   cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) {
            err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions, after the copies the window before carried
    // landed and the tables took them.
    bool learn(cudaStream_t stream, std::string& err) {
        const bool pr = prof::on();
        const auto t0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
        tier->settle();
        if (!place(stream, err)) return false;
        if (log_rows <= 0 && mtp_log_rows <= 0) {
            if (pr) prof::get().learn_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - t0).count(), std::memory_order_relaxed);
            return true;
        }
        const int n = log_rows * k;
        tier->begin_token(std::max(log_rows, 1));
        int32_t uniq[kMoePairs];
        if (log_rows > 0) {
            for (int l = 0; l < learn_layers; ++l) {
                const int32_t* ids = h_log + (size_t) l * kMoePairs;
                int nu = 0;
                for (int i = 0; i < n; ++i) {
                    const int32_t e = ids[i];
                    if (e < 0 || e >= n_expert) continue;
                    if (!prof_counts.empty()) ++prof_counts[(size_t) l * n_expert + (size_t) e];
                    bool seen = false;
                    for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                    if (!seen) uniq[nu++] = e;
                }
                if (nu == 0) continue;
                core::ExpertTier::Lookup lk;
                if (!tier->lookup(l, uniq, nu, lk, err)) return false;
                tier->promote(l, lk);
            }
        }
        if (mtp_log_rows > 0 && learn_layers < n_layers) {
            const int l = learn_layers;
            const int nm = std::min(mtp_log_rows * k, kMoePairs);
            const int32_t* ids = h_log + (size_t) l * kMoePairs;
            int nu = 0;
            for (int i = 0; i < nm; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= n_expert) continue;
                if (!prof_counts.empty()) ++prof_counts[(size_t) l * n_expert + (size_t) e];
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu > 0) {
                core::ExpertTier::Lookup lk;
                if (!tier->lookup(l, uniq, nu, lk, err)) return false;
                tier->promote(l, lk);
            }
        }
        log_rows = 0;
        mtp_log_rows = 0;
        if (pr) prof::get().learn_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - t0).count(), std::memory_order_relaxed);
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    if (g.n_used * kRows > kMoePairs || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.device = m.device();
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.pcie_frac = env_pcie_frac();
    p.pcie_min_miss = env_pcie_min_miss();
    p.pcie_direct = env_pcie_direct();
    if (const char* dp = std::getenv("MISTRAL5_DUMP_PROF"); dp && dp[0]) {
        p.dump_prof_path = dp;
        p.prof_counts.assign((size_t) n_layers * (size_t) g.n_expert, 0);
    }
    p.pcie_layout = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(p.pcie_layout, g.clamp);
    p.pcie_blob_bytes = p.pcie_layout.bytes;
    p.pcie_stride = (p.pcie_blob_bytes + 255) & ~size_t(255);
    const unsigned pcie_mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (p.pcie_frac > 0.f && cudaHostAlloc((void**) &p.h_plan, sizeof(PciePlan), pcie_mapped) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &p.h_plan_dev, p.h_plan, 0) == cudaSuccess &&
        cudaMalloc(&p.d_plan, sizeof(PciePlan)) == cudaSuccess &&
        cudaMalloc(&p.d_pcie_src, (size_t) kPcieMaxCap * sizeof(unsigned long long)) == cudaSuccess &&
        cudaMalloc(&p.d_pcie_ng, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&p.pcie_scr, bk::native_expert_scratch_bytes(p.pcie_layout, kMoePairs)) == cudaSuccess) {
        for (int cap : {kPcieMaxCap, 8, 4}) {
            if (cudaMalloc(&p.pcie_buf, (size_t) cap * p.pcie_stride) == cudaSuccess) {
                p.pcie_cap = cap;
                break;
            }
            cudaGetLastError();
        }
    } else {
        cudaGetLastError();
    }
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.blob.assign(tab_n, nullptr);
    p.dev_blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) kMoePairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) kRows * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) kRows * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) kMoePairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    p.learn_layers = g.n_moe;
    if (p.off) {
        size_t n_map = 0;
        for (const uint8_t* db : p.dev_blob) n_map += db != nullptr;
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5",
                          "experts: the card's from its tables, the others through the doorbell (%d pool workers, pcie_cap=%d frac=%.2f min_miss=%d direct=%d mappable=%zu)",
                          tier.pool()->workers(), p.pcie_cap, p.pcie_frac, p.pcie_min_miss, p.pcie_direct, n_map);
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    return p.learn(stream, err);
}

bool TierExperts::begin_draft(std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    return true;
}

void TierExperts::end_draft(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off || p.learn_layers >= p.n_layers) return;
    p.mtp_log_rows = rows;
    const size_t off = (size_t) p.learn_layers * kMoePairs;
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log + off, p.d_log + off, (size_t) p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("mtp choice log read-back: ") + cudaGetErrorString(ce));
}

void TierExperts::ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * kMoePairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void TierExperts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) l], stream,
                                                        cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::run_pcie(int l, int rows, const void* exq, float* out, cudaStream_t stream) {
    (void) l;
    Impl& p = *impl_;
    if (p.pcie_cap <= 0 || p.pcie_frac <= 0.f) return;
    moe_pcie_stage(p.bell_dev, p.seq, p.h_plan_dev, p.d_plan, p.d_pcie_src, p.d_pcie_ng, p.pcie_buf, p.pcie_blob_bytes,
                   p.pcie_stride, p.pcie_cap, p.pcie_direct, stream);
    const int pairs = rows * p.k;
    bk::native_expert_grouped(p.pcie_layout, p.d_plan->ptr, p.d_plan->start, p.d_pcie_ng, p.d_plan->dst, p.d_plan->tok,
                              std::min(pairs, p.pcie_cap), pairs, exq, p.pcie_scr, out, stream);
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    for (int l = 0; l < p.learn_layers; ++l) p.tier->issue_after(l, p.done_ev[(size_t) l]);
}

void TierExperts::issue_draft_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    for (int l = p.learn_layers; l < p.n_layers; ++l) p.tier->issue_after(l, p.done_ev[(size_t) l]);
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    return p.learn(stream, err);
}

bool TierExperts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
