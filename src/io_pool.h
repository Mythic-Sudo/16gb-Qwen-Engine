// Parallel positional-read pool for streaming expert weights from SSD. Original code.
#pragma once
#include "common.h"
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace qe {

struct ReadReq {
    uint64_t offset;
    uint64_t size;
    void* dst;
};

// A model stored in one or more files (GGUF split shards), addressed with one offset space in
// which shard i starts at base[i], the sum of the earlier shards' sizes.
struct FileSet {
    std::vector<int> fds;
    std::vector<uint64_t> base, size;
    bool open(const std::vector<std::string>& paths, bool nocache);
    void close();
    bool pread(void* dst, uint64_t n, uint64_t off) const;  // may span shards
    void drop_cache(uint64_t off, uint64_t n) const;
    // round 55: ask the OS to start reading [off, off+n) into its file cache (no wait, no process memory)
    void advise(uint64_t off, uint64_t n) const;
    // round 55: bytes of [off, off+n) in the OS file cache now (mincore on a read-only map; touches nothing)
    uint64_t cached(uint64_t off, uint64_t n) const;
    std::vector<void*> maps;  // whole-shard read-only maps for cached() (nullptr: not mapped)
    ~FileSet() { close(); }
};

class IOPool {
public:
    // nocache: bypass the unified buffer cache (F_NOCACHE on macOS, fadvise on Linux)
    IOPool(const std::vector<std::string>& paths, int threads, bool nocache);
    ~IOPool();
    // Submit a batch and block until every read finished. Returns bytes read.
    uint64_t read_all(const std::vector<ReadReq>& reqs);
    int threads() const { return (int)workers_.size(); }
    bool nocache() const { return nocache_; }

private:
    void worker(int id);
    FileSet files_;
    bool nocache_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    const std::vector<ReadReq>* batch_ = nullptr;
    size_t next_ = 0, done_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// read [off, off+n) fully; returns false on error
bool pread_full(int fd, void* dst, uint64_t n, uint64_t off);
int open_for_streaming(const std::string& path, bool nocache);
void drop_file_cache(int fd, uint64_t off, uint64_t n);  // Linux fadvise; no-op on macOS
void advise_file_read(int fd, uint64_t off, uint64_t n);  // F_RDADVISE on macOS, WILLNEED on Linux

}  // namespace qe
