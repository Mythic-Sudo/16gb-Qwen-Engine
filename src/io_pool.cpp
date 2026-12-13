// Original code.
#include "io_pool.h"
#include <sys/stat.h>
#include <algorithm>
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

bool FileSet::open(const std::vector<std::string>& paths, bool nocache) {
    close();
    uint64_t b = 0;
    for (auto& p : paths) {
        int fd = open_for_streaming(p, nocache);
        if (fd < 0) { close(); return false; }
        struct stat st;
        fstat(fd, &st);
        fds.push_back(fd);
        base.push_back(b);
        size.push_back((uint64_t)st.st_size);
        b += (uint64_t)st.st_size;
    }
    return !fds.empty();
}
void FileSet::close() {
    for (int fd : fds) ::close(fd);
    fds.clear(); base.clear(); size.clear();
}
bool FileSet::pread(void* dst, uint64_t n, uint64_t off) const {
    uint8_t* d = (uint8_t*)dst;
    for (size_t i = 0; i < fds.size() && n; ++i) {
        if (off >= base[i] + size[i]) continue;
        if (off < base[i]) return false;
        uint64_t take = std::min<uint64_t>(n, base[i] + size[i] - off);
        if (!pread_full(fds[i], d, take, off - base[i])) return false;
        d += take; off += take; n -= take;
    }
    return n == 0;
}
void FileSet::drop_cache(uint64_t off, uint64_t n) const {
    for (size_t i = 0; i < fds.size(); ++i) {
        uint64_t a = std::max(off, base[i]), b = std::min(off + n, base[i] + size[i]);
        if (a < b) drop_file_cache(fds[i], a - base[i], b - a);
    }
}

IOPool::IOPool(const std::vector<std::string>& paths, int threads, bool nocache) : nocache_(nocache) {
    QE_CHECK(files_.open(paths, nocache), "cannot open %s", paths.empty() ? "?" : paths[0].c_str());
    for (int i = 0; i < threads; ++i) workers_.emplace_back(&IOPool::worker, this, i);
}

IOPool::~IOPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) t.join();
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
    for (auto& r : reqs) files_.drop_cache(r.offset, r.size);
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
        bool ok = files_.pread(r.dst, r.size, r.offset);
        QE_CHECK(ok, "read failed at offset %llu", (unsigned long long)r.offset);
        lk.lock();
        if (++done_ == batch_->size()) cv_done_.notify_one();
    }
}

}  // namespace qe
