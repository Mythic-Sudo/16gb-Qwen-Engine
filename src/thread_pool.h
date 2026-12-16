// Minimal persistent thread pool with a blocking parallel_for. Original code.
#pragma once
#include "common.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace qe {

class ThreadPool {
public:
    explicit ThreadPool(int n) {
        if (n < 1) n = 1;
        for (int i = 1; i < n; ++i) workers_.emplace_back([this, i] { apply_thread_qos(); loop(i); });
        n_ = n;
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }
    // fn(begin, end, thread_index) over [0, n) split into contiguous chunks
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t, int)>& fn) {
        if (n <= 0) return;
        if (n_ == 1 || n < 2) { fn(0, n, 0); return; }
        {
            std::lock_guard<std::mutex> g(m_);
            fn_ = &fn;
            total_ = n;
            next_.store(0);
            pending_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        work(0);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return pending_ == 0; });
        fn_ = nullptr;
    }

private:
    void work(int ti) {
        const int64_t chunk = std::max<int64_t>(1, total_ / (n_ * 4));
        for (;;) {
            int64_t b = next_.fetch_add(chunk);
            if (b >= total_) break;
            (*fn_)(b, std::min(total_, b + chunk), ti);
        }
    }
    void loop(int ti) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            work(ti);
            {
                std::lock_guard<std::mutex> g(m_);
                if (--pending_ == 0) done_cv_.notify_one();
            }
        }
    }
    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int64_t, int64_t, int)>* fn_ = nullptr;
    int64_t total_ = 0;
    std::atomic<int64_t> next_{0};
    int pending_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

}  // namespace qe
