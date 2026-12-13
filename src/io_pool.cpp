// Original code.
#include "io_pool.h"
#include <fcntl.h>
#include <unistd.h>

namespace qe {

bool pread_full(int fd, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)dst;
    while (n > 0) {
        ssize_t r = pread(fd, p, (size_t)n, (off_t)off);
        if (r <= 0) return false;
        p += r;
        n -= (uint64_t)r;
        off += (uint64_t)r;
    }
    return true;
}

int open_for_streaming(const std::string& path, bool nocache) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
#ifdef __APPLE__
    if (nocache) fcntl(fd, F_NOCACHE, 1);
    fcntl(fd, F_RDAHEAD, 0);  // random access pattern: no kernel read-ahead
#else
    (void)nocache;
    posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    return fd;
}

void drop_file_cache(int fd, uint64_t off, uint64_t n) {
#ifdef __APPLE__
    (void)fd; (void)off; (void)n;
#else
    posix_fadvise(fd, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
#endif
}

IOPool::IOPool(const std::string& path, int threads, bool nocache) : nocache_(nocache) {
    fd_ = open_for_streaming(path, nocache);
    QE_CHECK(fd_ >= 0, "cannot open %s", path.c_str());
    for (int i = 0; i < threads; ++i) workers_.emplace_back(&IOPool::worker, this, i);
}

IOPool::~IOPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) t.join();
    if (fd_ >= 0) ::close(fd_);
}

uint64_t IOPool::read_all(const std::vector<ReadReq>& reqs) {
    if (reqs.empty()) return 0;
    std::unique_lock<std::mutex> lk(mu_);
    batch_ = &reqs;
    next_ = 0;
    done_ = 0;
    ++gen_;
    cv_work_.notify_all();
    cv_done_.wait(lk, [&] { return done_ == reqs.size(); });
    batch_ = nullptr;
    uint64_t total = 0;
    for (auto& r : reqs) total += r.size;
    if (!nocache_) return total;
    lk.unlock();
#ifndef __APPLE__
    for (auto& r : reqs) drop_file_cache(fd_, r.offset, r.size);
#endif
    return total;
}

void IOPool::worker(int) {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_work_.wait(lk, [&] { return stop_ || (batch_ && next_ < batch_->size()); });
        if (stop_) return;
        const ReadReq& r = (*batch_)[next_++];
        lk.unlock();
        bool ok = pread_full(fd_, r.dst, r.size, r.offset);
        QE_CHECK(ok, "read failed at offset %llu", (unsigned long long)r.offset);
        lk.lock();
        if (++done_ == batch_->size()) cv_done_.notify_one();
    }
}

}  // namespace qe
