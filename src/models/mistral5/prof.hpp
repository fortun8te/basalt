// src/models/mistral5/prof.hpp - opt-in per-stage wall-clock profiler (MISTRAL5_PROF=1).
#pragma once

#include "basalt/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>

namespace basalt::models::mistral5::prof {

inline bool on() {
    static const bool v = [] {
        const char* s = std::getenv("MISTRAL5_PROF");
        return s && s[0] != '\0' && s[0] != '0';
    }();
    return v;
}

using Clock = std::chrono::steady_clock;

struct Counters {
    std::atomic<int64_t> windows{0};
    std::atomic<int64_t> rows{0};
    std::atomic<int64_t> settle_ns{0};
    std::atomic<int64_t> body_ns{0};
    std::atomic<int64_t> mtp_ns{0};
    std::atomic<int64_t> mtp_calls{0};
    std::atomic<int64_t> learn_ns{0};
    std::atomic<int64_t> cpu_main_ns{0};
    std::atomic<int64_t> cpu_main_exp{0};
    std::atomic<int64_t> cpu_main_calls{0};
    std::atomic<int64_t> cpu_mtp_ns{0};
    std::atomic<int64_t> cpu_mtp_exp{0};
    std::atomic<int64_t> cpu_mtp_calls{0};
    std::atomic<int64_t> pcie_exp{0};
};

inline Counters& get() {
    static Counters c;
    return c;
}

inline void maybe_report() {
    if (!on()) return;
    Counters& c = get();
    const int64_t w = c.windows.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((w & 31) != 0) return;
    const int64_t rw = c.rows.exchange(0, std::memory_order_relaxed);
    const double s_ms = (double) c.settle_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const double b_ms = (double) c.body_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const double m_ms = (double) c.mtp_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const int64_t mc = c.mtp_calls.exchange(0, std::memory_order_relaxed);
    const double l_ms = (double) c.learn_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const double cm_ms = (double) c.cpu_main_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const int64_t cm_e = c.cpu_main_exp.exchange(0, std::memory_order_relaxed);
    const int64_t cm_c = c.cpu_main_calls.exchange(0, std::memory_order_relaxed);
    const double cd_ms = (double) c.cpu_mtp_ns.exchange(0, std::memory_order_relaxed) / 1e6;
    const int64_t cd_e = c.cpu_mtp_exp.exchange(0, std::memory_order_relaxed);
    const int64_t cd_c = c.cpu_mtp_calls.exchange(0, std::memory_order_relaxed);
    const int64_t pe = c.pcie_exp.exchange(0, std::memory_order_relaxed);
    const double d = 32.0;
    const double total = (s_ms + b_ms + m_ms) / d;
    basalt::log::info("m5prof",
                      "32w (%.2f rows/w): total=%.2fms [body=%.2f settle=%.2f mtp=%.2f (%lldc) learn=%.2f] | "
                      "cpu_main=%.2fms (%.1f exp/w, %lldc, %.0fus/exp) cpu_mtp=%.2fms (%.1f exp/w, %lldc) pcie=%.1f exp/w",
                      (double) rw / d, total, b_ms / d, s_ms / d, m_ms / d, (long long) mc, l_ms / d, cm_ms / d,
                      (double) cm_e / d, (long long) cm_c, cm_e > 0 ? (cm_ms * 1000.0 / (double) cm_e) : 0.0, cd_ms / d,
                      (double) cd_e / d, (long long) cd_c, (double) pe / d);
}

}  // namespace basalt::models::mistral5::prof
