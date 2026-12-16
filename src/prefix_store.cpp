// Original code. See prefix_store.h.
#include "prefix_store.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

namespace qe {

static const char kMagic[8] = {'Q', 'E', 'P', 'F', 'X', '0', '0', '3'};

size_t lin_common(const Lineage& a, const Lineage& b) {
    size_t at = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i].second != b[i].second) return (size_t)at;
        if (a[i].first != b[i].first) return (size_t)std::min(a[i].first, b[i].first);
        at = (size_t)a[i].first;
    }
    return at;
}

Lineage lin_prefix(const Lineage& a, size_t n) {
    Lineage r;
    for (const auto& s : a) {
        if (n == 0) break;
        const uint64_t start = r.empty() ? 0 : r.back().first;
        if (start >= n) break;
        r.push_back({std::min<uint64_t>(s.first, n), s.second});
        if (s.first >= n) break;
    }
    return r;
}

static double wall_now() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return (double)tv.tv_sec + tv.tv_usec * 1e-6;
}

static bool mkdirs(const std::string& p) {
    std::string cur;
    for (size_t i = 0; i < p.size(); ++i) {
        cur += p[i];
        if ((p[i] == '/' && i > 0) || i + 1 == p.size()) {
            if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) return false;
        }
    }
    return true;
}

static uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

struct IoJob {
    uint64_t off;
    size_t len;
    uint8_t* p;
};

// run positioned reads (or writes) on a few threads: one stream of small requests leaves the SSD idle
static bool run_io(int fd, std::vector<IoJob>& jobs, bool write) {
    // split big jobs so the threads share the work
    std::vector<IoJob> js;
    const size_t piece = 8u << 20;
    for (auto& j : jobs)
        for (size_t o = 0; o < j.len; o += piece) js.push_back({j.off + o, std::min(piece, j.len - o), j.p + o});
    if (js.empty()) return true;
    const int nt = (int)std::min<size_t>(4, js.size());
    std::vector<int> ok((size_t)nt, 1);
    auto work = [&](int t) {
        for (size_t i = (size_t)t; i < js.size(); i += (size_t)nt) {
            size_t done = 0;
            while (done < js[i].len) {
                ssize_t r = write ? ::pwrite(fd, js[i].p + done, js[i].len - done, (off_t)(js[i].off + done))
                                  : ::pread(fd, js[i].p + done, js[i].len - done, (off_t)(js[i].off + done));
                if (r <= 0) { if (r < 0 && errno == EINTR) continue; ok[(size_t)t] = 0; return; }
                done += (size_t)r;
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) th.emplace_back(work, t);
    work(0);
    for (auto& x : th) x.join();
    for (int v : ok) if (!v) return false;
    return true;
}

static void no_cache(int fd) {
#ifdef F_NOCACHE
    fcntl(fd, F_NOCACHE, 1);  // keep these bytes out of the OS file cache (memory the model needs)
#else
    (void)fd;
#endif
}

bool PrefixStore::read_header(const std::string& path, Entry* e, std::vector<uint64_t>* part_n, uint64_t* hdr_bytes) const {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = false;
    do {
        char m[8];
        uint64_t id, parent;
        int32_t n0, n;
        uint32_t np, nr;
        if (::pread(fd, m, 8, 0) != 8 || std::memcmp(m, kMagic, 8) != 0) break;
        uint8_t h[32];
        if (::pread(fd, h, 32, 8) != 32) break;
        std::memcpy(&id, h, 8); std::memcpy(&parent, h + 8, 8); std::memcpy(&n0, h + 16, 4); std::memcpy(&n, h + 20, 4);
        std::memcpy(&np, h + 24, 4); std::memcpy(&nr, h + 28, 4);
        if (n0 < 0 || n <= n0 || n > (1 << 24) || np > 4096 || nr != rows_.size()) break;
        uint64_t off = 40;
        std::vector<uint64_t> pn(np), rw(nr);
        if (np && ::pread(fd, pn.data(), np * 8, (off_t)off) != (ssize_t)(np * 8)) break;
        off += np * 8;
        if (nr && ::pread(fd, rw.data(), nr * 8, (off_t)off) != (ssize_t)(nr * 8)) break;
        off += nr * 8;
        bool same = true;
        for (size_t i = 0; i < nr; ++i) same &= rw[i] == rows_[i];
        if (!same) break;
        e->toks.resize((size_t)n);
        if (::pread(fd, e->toks.data(), (size_t)n * 4, (off_t)off) != (ssize_t)n * 4) break;
        off += (uint64_t)n * 4;
        uint64_t nl = 0;
        if (::pread(fd, &nl, 8, (off_t)off) != 8 || nl == 0 || nl > (1u << 20)) break;
        off += 8;
        e->lin.resize((size_t)nl);
        if (::pread(fd, e->lin.data(), nl * 16, (off_t)off) != (ssize_t)(nl * 16)) break;
        off += nl * 16;
        if (e->lin.back().first != (uint64_t)n) break;
        e->id = id; e->parent = parent; e->n0 = n0; e->n = n; e->path = path;
        if (part_n) *part_n = pn;
        if (hdr_bytes) *hdr_bytes = off;
        ok = true;
    } while (false);
    ::close(fd);
    return ok;
}

// folders written by an older version of this store (another file layout) can never be read again:
// remove them so they do not hold SSD space. A folder counts only if its fingerprint.txt names this
// store ("qe-prefix vK|") with a lower K; its .qep/.tmp files and that note are all it holds.
static void drop_old_versions(const std::string& base, const std::string& fingerprint) {
    auto version = [](const std::string& f) -> int {
        if (f.compare(0, 11, "qe-prefix v") != 0) return -1;
        return std::atoi(f.c_str() + 11);
    };
    const int mine = version(fingerprint);
    if (mine <= 0) return;
    DIR* d = ::opendir(base.c_str());
    if (!d) return;
    std::vector<std::string> sub;
    while (dirent* de = ::readdir(d)) {
        std::string nm = de->d_name;
        if (nm.size() == 16 && nm.find_first_not_of("0123456789abcdef") == std::string::npos) sub.push_back(base + "/" + nm);
    }
    ::closedir(d);
    for (const std::string& p : sub) {
        FILE* f = std::fopen((p + "/fingerprint.txt").c_str(), "r");
        if (!f) continue;
        char buf[64] = {0};
        const bool got = std::fgets(buf, sizeof buf, f) != nullptr;
        std::fclose(f);
        const int v = got ? version(buf) : -1;
        if (v < 0 || v >= mine) continue;
        DIR* e = ::opendir(p.c_str());
        if (!e) continue;
        bool only_ours = true;
        std::vector<std::string> files;
        while (dirent* fe = ::readdir(e)) {
            std::string nm = fe->d_name;
            if (nm == "." || nm == "..") continue;
            const bool ours = nm == "fingerprint.txt" || (nm.size() > 4 && (nm.compare(nm.size() - 4, 4, ".qep") == 0 ||
                                                                           nm.compare(nm.size() - 4, 4, ".tmp") == 0));
            if (!ours) { only_ours = false; break; }
            files.push_back(p + "/" + nm);
        }
        ::closedir(e);
        if (!only_ours) continue;
        for (const std::string& fp : files) ::unlink(fp.c_str());
        ::rmdir(p.c_str());
    }
}

bool PrefixStore::open(const std::string& dir, const std::string& fingerprint, double budget_gb, const std::vector<size_t>& rows,
                       std::string* err) {
    on_ = false;
    ents_.clear();
    rows_ = rows;
    budget_ = (uint64_t)(budget_gb * 1e9);
    char hx[24];
    std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long)fnv1a(fingerprint));
    drop_old_versions(dir, fingerprint);
    dir_ = dir + "/" + hx;
    if (!mkdirs(dir_)) { if (err) *err = "cannot create " + dir_; return false; }
    {   // what the folder is for (the hash names the model and the engine's state layout)
        FILE* f = std::fopen((dir_ + "/fingerprint.txt").c_str(), "w");
        if (f) { std::fprintf(f, "%s\n", fingerprint.c_str()); std::fclose(f); }
    }
    DIR* d = ::opendir(dir_.c_str());
    if (!d) { if (err) *err = "cannot list " + dir_; return false; }
    while (dirent* de = ::readdir(d)) {
        std::string nm = de->d_name;
        const std::string p = dir_ + "/" + nm;
        if (nm.size() > 4 && nm.compare(nm.size() - 4, 4, ".tmp") == 0) { ::unlink(p.c_str()); continue; }  // a save cut short
        if (nm.size() < 5 || nm.compare(nm.size() - 4, 4, ".qep") != 0) continue;
        Entry e;
        if (!read_header(p, &e, nullptr, nullptr)) { ::unlink(p.c_str()); continue; }
        struct stat st;
        if (::stat(p.c_str(), &st) != 0) continue;
        e.bytes = (uint64_t)st.st_size;
        e.used = (double)st.st_mtime;
        next_id_ = std::max(next_id_, e.id + 1);
        ents_.push_back(std::move(e));
    }
    ::closedir(d);
    // drop entries whose parent is gone, or whose tokens do not extend the parent's (repeat: chains)
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < ents_.size(); ++i) {
            const Entry& e = ents_[i];
            bool good = true;
            if (e.parent) {
                int pi = index_of(e.parent);
                good = pi >= 0 && ents_[(size_t)pi].n == e.n0 &&
                       std::equal(ents_[(size_t)pi].toks.begin(), ents_[(size_t)pi].toks.end(), e.toks.begin()) &&
                       lin_common(ents_[(size_t)pi].lin, e.lin) >= (size_t)e.n0;
            } else {
                good = e.n0 == 0;
            }
            if (!good) { ::unlink(e.path.c_str()); ents_.erase(ents_.begin() + (long)i); changed = true; break; }
        }
    }
    evict(0);
    on_ = true;
    return true;
}

int PrefixStore::index_of(uint64_t id) const {
    for (size_t i = 0; i < ents_.size(); ++i) if (ents_[i].id == id) return (int)i;
    return -1;
}

uint64_t PrefixStore::total_bytes() const {
    uint64_t t = 0;
    for (auto& e : ents_) t += e.bytes;
    return t;
}

int PrefixStore::find(const int32_t* toks, size_t len, size_t limit) const {
    int best = -1;
    for (size_t i = 0; i < ents_.size(); ++i) {
        const Entry& e = ents_[i];
        if ((size_t)e.n > limit || (size_t)e.n > len) continue;
        if (best >= 0 && e.n <= ents_[(size_t)best].n) continue;
        if (std::memcmp(e.toks.data(), toks, (size_t)e.n * 4) == 0) best = (int)i;
    }
    return best;
}

bool PrefixStore::has(const int32_t* toks, size_t n) const {
    for (auto& e : ents_)
        if ((size_t)e.n == n && std::memcmp(e.toks.data(), toks, n * 4) == 0) return true;
    return false;
}

void PrefixStore::touch(int i) {
    const double t = wall_now();
    for (int j = i; j >= 0;) {
        Entry& e = ents_[(size_t)j];
        e.used = t;
        ::utimes(e.path.c_str(), nullptr);
        j = e.parent ? index_of(e.parent) : -1;
    }
}

void PrefixStore::evict(uint64_t incoming) {
    while (!ents_.empty() && total_bytes() + incoming > budget_) {
        // oldest leaf: removing an inner entry would orphan its children
        int pick = -1;
        for (size_t i = 0; i < ents_.size(); ++i) {
            bool leaf = true;
            for (auto& o : ents_) if (o.parent == ents_[i].id) { leaf = false; break; }
            if (leaf && (pick < 0 || ents_[i].used < ents_[(size_t)pick].used)) pick = (int)i;
        }
        if (pick < 0) break;
        ::unlink(ents_[(size_t)pick].path.c_str());
        ents_.erase(ents_.begin() + pick);
    }
}

uint64_t PrefixStore::save(const int32_t* toks, int n, const Lineage& lin_all, const std::vector<const std::vector<float>*>& parts,
                           const KvRows& kv) {
    if (!on_ || n <= 0 || has(toks, (size_t)n)) return 0;
    const Lineage lin = lin_prefix(lin_all, (size_t)n);
    if (lin.empty() || lin.back().first != (uint64_t)n) return 0;  // rows of unknown origin
    // parent: the longest saved prefix whose rows are these rows bit for bit
    int pi = -1;
    for (size_t i = 0; i < ents_.size(); ++i) {
        const Entry& c = ents_[i];
        if (c.n >= n || (pi >= 0 && c.n <= ents_[(size_t)pi].n)) continue;
        if (std::memcmp(c.toks.data(), toks, (size_t)c.n * 4) != 0) continue;
        if (lin_common(c.lin, lin) < (size_t)c.n) continue;
        pi = (int)i;
    }
    const int n0 = pi >= 0 ? ents_[(size_t)pi].n : 0;
    const uint64_t pid = pi >= 0 ? ents_[(size_t)pi].id : 0;
    const size_t nk = rows_.size() / 4;
    uint64_t hdr = 40 + parts.size() * 8 + rows_.size() * 8 + (uint64_t)n * 4 + 8 + lin.size() * 16, body = 0;
    for (auto* p : parts) body += p->size() * 4;
    for (size_t r : rows_) body += (uint64_t)(n - n0) * r;
    const uint64_t total = hdr + body;
    if (total > budget_) return 0;
    {   // leave the disk room: skip the save when it would leave under 2 GB free
        struct statvfs sv;
        if (::statvfs(dir_.c_str(), &sv) == 0 && (uint64_t)sv.f_bavail * sv.f_frsize < total + (2ull << 30)) return 0;
    }
    // keep the parent while making room for its child
    if (pi >= 0) ents_[(size_t)pi].used = wall_now();
    evict(total);
    const int pj = pid ? index_of(pid) : -1;
    if (pid && pj < 0) return 0;  // could not keep the parent (budget too small for both)
    Entry e;
    e.id = next_id_++;
    e.parent = pid;
    e.n0 = n0;
    e.n = n;
    e.toks.assign(toks, toks + n);
    e.lin = lin;
    char nm[40];
    std::snprintf(nm, sizeof nm, "/%llu", (unsigned long long)e.id);
    e.path = dir_ + nm + ".qep";
    const std::string tmp = dir_ + nm + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return 0;
    no_cache(fd);
    std::vector<uint8_t> h(hdr);
    uint8_t* q = h.data();
    std::memcpy(q, kMagic, 8);
    std::memcpy(q + 8, &e.id, 8);
    std::memcpy(q + 16, &e.parent, 8);
    int32_t a = n0, b = n;
    std::memcpy(q + 24, &a, 4);
    std::memcpy(q + 28, &b, 4);
    uint32_t np = (uint32_t)parts.size(), nr = (uint32_t)rows_.size();
    std::memcpy(q + 32, &np, 4);
    std::memcpy(q + 36, &nr, 4);
    uint64_t off = 40;
    for (auto* p : parts) { uint64_t c = p->size(); std::memcpy(q + off, &c, 8); off += 8; }
    for (size_t r : rows_) { uint64_t c = r; std::memcpy(q + off, &c, 8); off += 8; }
    std::memcpy(q + off, toks, (size_t)n * 4);
    off += (uint64_t)n * 4;
    {
        uint64_t nl = lin.size();
        std::memcpy(q + off, &nl, 8);
        off += 8;
        std::memcpy(q + off, lin.data(), lin.size() * 16);
    }
    std::vector<IoJob> jobs;
    jobs.push_back({0, (size_t)hdr, h.data()});
    off = hdr;
    for (auto* p : parts) {
        jobs.push_back({off, p->size() * 4, (uint8_t*)p->data()});
        off += p->size() * 4;
    }
    for (size_t k = 0; k < nk; ++k)
        for (int w = 0; w < 4; ++w) {
            const size_t len = (size_t)(n - n0) * rows_[k * 4 + (size_t)w];
            if (len) jobs.push_back({off, len, kv((int)k, w, n0, n - n0)});
            off += len;
        }
    const bool ok = run_io(fd, jobs, true);
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), e.path.c_str()) != 0) { ::unlink(tmp.c_str()); return 0; }
    e.bytes = total;
    e.used = wall_now();
    ents_.push_back(std::move(e));
    return total;
}

bool PrefixStore::load(int i, int from, std::vector<std::vector<float>>* parts, const KvRows& kv, uint64_t* bytes_read) {
    uint64_t rd = 0;
    const Entry top = ents_[(size_t)i];
    from = std::max(0, std::min(from, top.n));
    // walk the chain: each file holds the rows of its own span
    for (int j = i; j >= 0;) {
        const Entry& e = ents_[(size_t)j];
        Entry hdr_e;
        std::vector<uint64_t> pn;
        uint64_t hdr = 0;
        if (!read_header(e.path, &hdr_e, &pn, &hdr)) return false;
        const int a = std::max(from, e.n0), b = e.n;
        const bool want_parts = j == i;
        if (a < b || want_parts) {
            int fd = ::open(e.path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            no_cache(fd);
            std::vector<IoJob> jobs;
            uint64_t off = hdr;
            if (want_parts) {
                parts->assign(pn.size(), {});
                for (size_t p = 0; p < pn.size(); ++p) {
                    (*parts)[p].resize((size_t)pn[p]);
                    jobs.push_back({off, (size_t)pn[p] * 4, (uint8_t*)(*parts)[p].data()});
                    off += pn[p] * 4;
                }
            } else {
                for (uint64_t c : pn) off += c * 4;
            }
            const size_t nk = rows_.size() / 4;
            for (size_t k = 0; k < nk; ++k)
                for (int w = 0; w < 4; ++w) {
                    const size_t r = rows_[k * 4 + (size_t)w];
                    if (a < b && r) jobs.push_back({off + (uint64_t)(a - e.n0) * r, (size_t)(b - a) * r, kv((int)k, w, a, b - a)});
                    off += (uint64_t)(e.n - e.n0) * r;
                }
            for (auto& jb : jobs) rd += jb.len;
            const bool ok = run_io(fd, jobs, false);
            ::close(fd);
            if (!ok) return false;
        }
        if (e.n0 <= from) break;
        j = e.parent ? index_of(e.parent) : -1;
        if (j < 0) return false;
    }
    touch(i);
    if (bytes_read) *bytes_read = rd;
    return true;
}

}  // namespace qe
