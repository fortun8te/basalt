// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prof.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (!ensure_positions(r.pos + r.n_tokens, err)) return {model::Status::Refused, "mistral5: " + err};
    stale_ = true;   // until the window is in
    const bool pr = prof::on();
    const auto ts0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    const auto tb0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
    if (pr) prof::get().settle_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(tb0 - ts0).count(), std::memory_order_relaxed);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    if (pr) {
        prof::get().body_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - tb0).count(), std::memory_order_relaxed);
        prof::get().rows.fetch_add(r.n_tokens, std::memory_order_relaxed);
        prof::maybe_report();
    }
    stale_ = false;
    return {};
}

// Lanes: the windows of n conversations as one forward on this session's stream (this one first, rows [0, n0)). Every
// product, the experts and the head read their weights once for all the rows; each lane's DeltaProduct and attention
// run over its own state and cache; each session ends as after its own decode_window. A row's result does not depend
// on the rows beside it, so a lane's picks are its solo window's.
model::Result Session::decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) {
    Session* S[kMaxLanes] = {};
    const model::DecodeRequest* R[kMaxLanes] = {};
    int total = 0, k = 1;
    bool batch = n > 1 && n <= kMaxLanes;
    for (int i = 0; batch && i < n; ++i) {
        Session* s = static_cast<Session*>(sessions[i]);
        batch = s != nullptr && reqs[i].n_tokens >= 1 && reqs[i].tokens != nullptr;
        for (int j = 0; batch && j < i; ++j) batch = sessions[j] != sessions[i];
        if (!batch) break;
        total += reqs[i].n_tokens;
        if (s == this) {
            S[0] = s;
            R[0] = &reqs[i];
        } else if (k < kMaxLanes) {
            S[k] = s;
            R[k++] = &reqs[i];
        }
    }
    if (!batch || !S[0] || k != n || total > kRows) {
        for (int i = 0; i < n; ++i)
            if (model::Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    // the round's work on this session's stream: the other lanes' own streams drained, then lent to it
    cudaStream_t own[kMaxLanes] = {};
    for (int i = 0; i < n; ++i) {
        own[i] = S[i]->stream_;
        if (S[i] != this) {
            cudaStreamSynchronize(own[i]);
            S[i]->stream_ = stream_;
        }
    }
    struct Restore {
        Session** s;
        cudaStream_t* own;
        int n;
        ~Restore() {
            for (int i = 0; i < n; ++i) s[i]->stream_ = own[i];
        }
    } restore{S, own, n};
    std::string err;
    Lane lanes[kMaxLanes];
    int32_t tok[kRows], pos[kRows];
    int r0 = 0;
    for (int i = 0; i < n; ++i) {
        Session& s = *S[i];
        const model::DecodeRequest& r = *R[i];
        if (s.stale_ && r.pos > 0) return stale();
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
        if (!s.prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!s.ensure_positions(r.pos + r.n_tokens, err)) return {model::Status::Refused, "mistral5: " + err};
        s.stale_ = true;
        if (!s.settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
        s.hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) s.hist_.size()));
        lanes[i] = Lane{&s, r0, r.n_tokens, s.keys_of(r.pos + r.n_tokens - 1)};
        for (int t = 0; t < r.n_tokens; ++t) {
            tok[r0 + t] = r.tokens[t];
            pos[r0 + t] = (int32_t) (r.pos + t);
        }
        r0 += r.n_tokens;
    }
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return {model::Status::Error, "mistral5: " + err};
    stage_rows(w_, tok, pos, total);
    bool any_head = false;
    for (int i = 0; i < n; ++i) {
        S[i]->lookups_ += (int64_t) R[i]->n_tokens * g_.n_used * g_.n_moe;
        any_head = any_head || R[i]->row_tokens || R[i]->next_token || R[i]->logits;
    }
    bool ok = true;
    try {
        // a batch shape's graph (the lanes' sessions, rows and keys' bounds): its first window runs direct, the next captures
        std::vector<int64_t> key{n, any_head ? 1 : 0};
        for (int i = 0; i < n; ++i) {
            key.push_back((int64_t) (intptr_t) S[i]);
            key.push_back(R[i]->n_tokens);
            key.push_back(lanes[i].keys);
        }
        const auto run = [&] {
            embed_streams(m_.embedding(), w_.io, total, g_.n_embd, w_.streams, stream_);
            body_lanes(w_, lanes, n, total, any_head ? total : 0, true);
        };
        if (auto it = batch_graphs_.find(key); it != batch_graphs_.end()) {
            ok = it->second.launch(stream_, err);
        } else if (batch_direct_.insert(key).second) {
            run();
        } else {
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                run();
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) batch_graphs_.emplace(std::move(key), std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(total, stream_);
    if (!ok || !check(err) || ex->failed(err)) return {model::Status::Error, "mistral5: " + err};
    const size_t V = (size_t) g_.n_vocab;
    for (int i = n - 1; i >= 0; --i) {   // this session's own rows last: the others' copies read them first
        Session& s = *S[i];
        const model::DecodeRequest& r = *R[i];
        s.win_pos_ = r.pos;
        s.win_rows_ = r.n_tokens;
        s.win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
        s.hist_.insert(s.hist_.end(), r.tokens, r.tokens + r.n_tokens);
        const bool want = r.row_tokens || r.next_token || r.logits;
        const int head = !want ? 0 : r.row_tokens ? r.n_tokens : 1;
        s.head_rows_ = head;
        if (!want) continue;
        const int first = lanes[i].r0 + lanes[i].n - head;
        if (&s != this || first != 0)
            cudaMemcpyAsync(s.logits_, logits_ + (size_t) first * V, (size_t) head * V * 4, cudaMemcpyDeviceToDevice, stream_);
        const int32_t* p = s.draw(r, 0, head, err);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + r.n_tokens, r.row_tokens);
        if (r.next_token) *r.next_token = p[head - 1];
        if (r.logits && core::device_copy(r.logits, s.logits_ + (size_t) (head - 1) * V, V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    for (int i = 0; i < n; ++i) S[i]->stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
