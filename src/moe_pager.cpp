// moe_pager.cpp -- see moe_pager.h.
//
// Indexes every (layer, expert, role) slice of the GGUF once at startup, then
// reads those slices with O_DIRECT through io_uring into pinned staging and
// DMAs them to the caller. Nothing is cached on disk; the kernel page cache is
// never consulted for the streamed bytes.
#include "moe_pager.h"

#include "ggml.h"
#include "gguf.h"
#include "moe-platform.h"
#include "moe-uring.h"

#include "moe-gpu-compat.h"

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <filesystem>
#include <time.h>

static double now_s() {
    return moe_now_s();
}

moe_pager::~moe_pager() {
    if (prefill_ring_) {
        auto * ring = static_cast<io_uring *>(prefill_ring_);
        io_uring_queue_exit(ring);
        delete ring;
    }
    if (ring_) { io_uring_queue_exit((struct io_uring *) ring_); ring_ = nullptr; }
    for (int k = 0; k < NSTAGE; k++) {
        if (stage_ev_[k]) {
            cudaEventDestroy(static_cast<cudaEvent_t>(stage_ev_[k]));
            stage_ev_[k] = nullptr;
        }
    }
    if (stage_) { cudaFreeHost(stage_); stage_ = nullptr; }
    for (size_t k = 0; k < cache_ev_.size(); k++) {
        if (cache_ev_[k]) { cudaEventDestroy(cache_ev_[k]); cache_ev_[k] = nullptr; }
    }
    cache_ev_.clear();
    cache_ev_.shrink_to_fit();
    if (cache_) {
        if (cache_registered_) {
            cudaHostUnregister(cache_);
            moe_munmap(cache_, cache_bytes_);
        } else {
            cudaFreeHost(cache_);
        }
        cache_ = nullptr;
    }
    // fd_ may also be in fds_ (multi-shard); close it once via the fd_ branch below
    for (int sfd : fds_) {
        if (sfd >= 0 && sfd != fd_) moe_close(sfd);
    }
    fds_.clear();
    if (fd_ >= 0) { moe_close(fd_); fd_ = -1; }
    if (fd_pack_ >= 0) { moe_close(fd_pack_); fd_pack_ = -1; }
    if (fd_pack_buf_ >= 0) { moe_close(fd_pack_buf_); fd_pack_buf_ = -1; }
    if (fd_warm_ >= 0) { moe_close(fd_warm_); fd_warm_ = -1; }
}

void moe_pager::ensure_stage_events() {
    if (stage_ev_[0] != nullptr) return;
    for (int i = 0; i < NSTAGE; ++i) {
        cudaEvent_t created = nullptr;
        const cudaError_t error = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
        if (error != cudaSuccess) {
            for (int k = 0; k < i; ++k) {
                cudaEventDestroy(static_cast<cudaEvent_t>(stage_ev_[k]));
                stage_ev_[k] = nullptr;
            }
            fprintf(stderr, "moe_pager: stage event create failed: %s\n", cudaGetErrorString(error));
            return;
        }
        stage_ev_[i] = created;
    }
}

// the stage slot is reusable once the DMA that drained it completes; event
// sync is cheap when the copy already drained (the common case)
void moe_pager::sync_stage(int st) {
    if (st >= 0 && st < NSTAGE && stage_ev_[st]) {
        const double t0 = now_s();
        cudaEventSynchronize(static_cast<cudaEvent_t>(stage_ev_[st]));
        sync_stage_wait_us_ += (long) ((now_s() - t0) * 1e6);
    }
}

int moe_pager::pack_fd_buf() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (fd_pack_buf_ < 0 && !pack_path_.empty()) {
        fd_pack_buf_ = moe_open(pack_path_.c_str(), O_RDONLY);
        if (fd_pack_buf_ >= 0) {
            moe_file_advise(fd_pack_buf_, 0, 0, POSIX_FADV_RANDOM);
        }
    }
    return fd_pack_buf_;
}

void moe_lru::init(size_t n, uint64_t v) {
    last.assign(n, v);
    tick = v > 0 ? v : 1;
}

void moe_lru::hit(size_t s) {
    if (s < last.size()) last[s] = tick;
}

size_t moe_lru::victim(const char * pinned_or_null, size_t base, size_t n) const {
    size_t best = (size_t) -1;
    uint64_t coldest = std::numeric_limits<uint64_t>::max();
    for (size_t t = 0; t < n; t++) {
        if (pinned_or_null && pinned_or_null[t]) continue;
        const uint64_t v = (base + t) < last.size() ? last[base + t] : 0;
        if (v < coldest) { coldest = v; best = base + t; }
    }
    return best;
}

void moe_lru::miss(size_t s) {
    if (s < last.size()) last[s] = tick;
}

void moe_lru::prefill_miss(size_t s) {
    if (s < last.size()) last[s] = 0;
}

bool moe_pager::drop_gguf_pages() {
    bool ok = !fds_.empty();
    for (int fd : fds_) {
        if (fd == embedding_fd_) {
            if (embedding_begin_) {
                ok &= moe_file_advise(fd, 0, embedding_begin_, POSIX_FADV_DONTNEED) == 0;
            }
            ok &= moe_file_advise(fd, embedding_end_, 0, POSIX_FADV_DONTNEED) == 0;
        } else {
            ok &= moe_file_advise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
        }
    }
    if (fd_pack_ >= 0) ok &= moe_file_advise(fd_pack_, 0, 0, POSIX_FADV_DONTNEED) == 0;
    return ok;
}

long moe_pager::warm_pack_ranges(const uint64_t * offs, const size_t * lens, size_t n) {
    if (!offs || !lens || n == 0 || pack_path_.empty()) return 0;
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return offs[a] < offs[b]; });
    int fd = moe_open(pack_path_.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    moe_file_advise(fd, 0, 0, POSIX_FADV_RANDOM);
    long done = 0;
    for (size_t k = 0; k < n; k++) {
        const size_t i = order[k];
        if (lens[i] == 0) continue;
        if (moe_file_advise(fd, (moe_off_t) offs[i], (moe_off_t) lens[i], POSIX_FADV_WILLNEED) == 0) done++;
    }
    moe_close(fd);
    return done;
}

bool moe_pager::init(const char * gguf_path, int n_layer, int n_expert, int n_used, std::string & err) {
    path_ = gguf_path;
    n_layer_ = n_layer; n_expert_ = n_expert; n_used_ = n_used;

    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context * gctx = gguf_init_from_file(gguf_path, gp);
    if (!gctx) { err = "gguf_init_from_file failed"; return false; }

    idx_.assign((size_t) n_layer * n_expert * 3, moe_expert_slice{});
    role_bytes_.assign((size_t) n_layer * 3, 0);
    size_t per_expert_bytes = 0;

    // A split GGUF spreads the experts over several files; index them all so
    // O_DIRECT reads can address the fd that actually holds the tensor.
    struct shard_desc {
        std::string path;
        struct gguf_context * ctx;
        int64_t data_off;
        int fd;
        bool owned;
    };
    std::vector<shard_desc> shards;

    int n_split = 1;
    const int kid_split = gguf_find_key(gctx, "split.count");
    if (kid_split >= 0) {
        n_split = gguf_get_val_u16(gctx, kid_split);
    }

    fd_ = moe_open(gguf_path, O_RDONLY | O_DIRECT);
    if (fd_ < 0) fd_ = moe_open(gguf_path, O_RDONLY);
    if (fd_ < 0) { err = "open gguf_path failed"; gguf_free(gctx); return false; }
    fds_.push_back(fd_);
    shards.push_back({gguf_path, gctx, (int64_t) gguf_get_data_offset(gctx), fd_, false});

    if (n_split > 1) {
        char path_buf[1024];
        const char * split_prefix = strstr(gguf_path, "-00001-of-");
        const int prefix_len = split_prefix ? (int)(split_prefix - gguf_path) : (int)strlen(gguf_path);
        for (int i = 1; i < n_split; ++i) {
            snprintf(path_buf, sizeof(path_buf), "%.*s-%05d-of-%05d.gguf", prefix_len, gguf_path, i + 1, n_split);
            const std::string spath = path_buf;
            if (!std::filesystem::exists(spath)) {
                // a missing shard leaves its tensors unfindable; the search below errors out
                continue;
            }
            struct gguf_context * sctx = gguf_init_from_file(spath.c_str(), gp);
            if (!sctx) continue;
            int sfd = moe_open(spath.c_str(), O_RDONLY | O_DIRECT);
            if (sfd < 0) sfd = moe_open(spath.c_str(), O_RDONLY);
            if (sfd >= 0) fds_.push_back(sfd);
            shards.push_back({spath, sctx, (int64_t) gguf_get_data_offset(sctx), sfd, true});
        }
    }

    embedding_fd_ = -1;
    for (const auto & shard : shards) {
        const int64_t id = gguf_find_tensor(shard.ctx, "token_embd.weight");
        if (id < 0 || shard.fd < 0) continue;
        const size_t page = moe_page_size();
        const size_t begin = shard.data_off + gguf_get_tensor_offset(shard.ctx, id);
        const size_t end = begin + gguf_get_tensor_size(shard.ctx, id);
        embedding_fd_ = shard.fd;
        embedding_begin_ = begin / page * page;
        embedding_end_ = (end + page - 1) / page * page;
        break;
    }

    // role 0 = gate, role 1 = up, role 2 = down. qwen4exp on this box ships
    // SEPARATE gate/up tensors (no fused gate_up).
    for (int il = 0; il < n_layer; il++) {
        char role_names[3][128];
        snprintf(role_names[0], sizeof role_names[0], "blk.%d.ffn_gate_exps.weight", il);
        snprintf(role_names[1], sizeof role_names[1], "blk.%d.ffn_up_exps.weight", il);
        snprintf(role_names[2], sizeof role_names[2], "blk.%d.ffn_down_exps.weight", il);

        for (int r = 0; r < 3; r++) {
            bool found = false;
            for (const auto & sh : shards) {
                const int64_t tid = gguf_find_tensor(sh.ctx, role_names[r]);
                if (tid < 0) continue;
                const size_t tbytes = (size_t) gguf_get_tensor_size(sh.ctx, tid);
                if (tbytes % (size_t) n_expert) {
                    err = "expert tensor size not divisible by n_expert";
                    for (auto & shd : shards) if (shd.owned) gguf_free(shd.ctx);
                    gguf_free(gctx); return false;
                }
                const size_t per = tbytes / (size_t) n_expert;
                role_bytes_[(size_t) il * 3 + (size_t) r] = per;
                // experts of a tensor are contiguous: slice e begins at
                // base + e*per. Align DOWN for O_DIRECT and keep the pre-pad;
                // align the LENGTH up so the read is a whole number of blocks
                // (a short O_DIRECT read would otherwise DMA stale staging).
                for (int e = 0; e < n_expert; e++) {
                    const uint64_t fo = (uint64_t)(sh.data_off + gguf_get_tensor_offset(sh.ctx, tid)
                                            + (int64_t) e * (int64_t) per);
                    const uint64_t pre = (ALIGN - (fo % ALIGN)) % ALIGN;
                    moe_expert_slice & sl = idx_[((size_t) il * n_expert + e) * 3 + r];
                    sl.fd  = sh.fd;
                    sl.off = fo - pre;
                    sl.len = (uint32_t)(((per + pre + ALIGN - 1) / ALIGN) * ALIGN);
                    sl.pre = (uint32_t) pre;
                    if (il == 0 && e == 0) { per_expert_bytes += per; }
                }
                found = true;
                break;
            }
            if (!found) {
                char m[128];
                snprintf(m, sizeof m, "missing expert tensor %s", role_names[r]);
                err = m;
                for (auto & shd : shards) if (shd.owned) gguf_free(shd.ctx);
                gguf_free(gctx); return false;
            }
        }
    }
    for (auto & shd : shards) if (shd.owned) gguf_free(shd.ctx);
    gguf_free(gctx);
    bytes_per_expert_ = per_expert_bytes;

    // one staging slot must hold ALL THREE role reads of one expert: the
    // submit path lays them out back-to-back (boff), so sizing by the max
    // single-slice len would let concurrent requests overwrite each other.
    stage_bytes_ = 0;
    for (int jil = 0; jil < n_layer; jil++) {
        for (int je = 0; je < n_expert; je++) {
            const moe_expert_slice * se = &idx_[((size_t) jil * n_expert + je) * 3];
            stage_bytes_ = std::max(stage_bytes_,
                (size_t) se[0].len + se[1].len + se[2].len);
        }
    }
    if (cudaHostAlloc(&stage_, stage_bytes_ * NSTAGE, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc staging failed"; return false;
    }
    for (int i = NSTAGE - 1; i >= 0; i--) free_stage_.push_back(i);

    ring_ = new io_uring();
    if (io_uring_queue_init(256, (struct io_uring *) ring_, 0) < 0) {
        err = "io_uring_queue_init failed"; return false;
    }
    return true;
}

bool moe_pager::use_pack(const char * experts_bin, const char * index_txt, std::string & err) {
    if (n_layer_ <= 0 || n_expert_ <= 0) { err = "pager not indexed"; return false; }
    if (pack_mode_) { err = "pack already active"; return false; }
    std::ifstream f(index_txt);
    if (!f) { err = "cannot open pack index"; return false; }
    if (fd_pack_ < 0) {
        fd_pack_ = moe_open(experts_bin, O_RDONLY | O_DIRECT);
        if (fd_pack_ < 0) { err = "open experts.bin O_DIRECT failed"; return false; }
        pack_path_ = experts_bin;
    }
    // detect the index format: v4 carries a 4 KiB-aligned per-expert stride;
    // v3 packs are read the same way with stride == blob
    bool v4 = false;
    {
        std::ifstream hf(index_txt);
        std::string first;
        if (hf && std::getline(hf, first)) {
            v4 = first.find("v4") != std::string::npos;
        }
    }

    bsrc_.assign((size_t) n_layer_ * n_expert_ * 3, 0);
    // build into temporaries: a rejected pack must leave the GGUF index intact
    std::vector<moe_expert_slice> new_idx = idx_;
    std::vector<uint32_t>         new_bsrc(n_layer_ * n_expert_ * 3, 0);
    size_t max_blob = 0;
    std::string line;
    int rows = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int il, gu, dt;
        long long base = 0, stride = 0, blob = 0;
        if (v4) {
            if (!(is >> il >> gu >> dt >> base >> stride >> blob)) { err = "bad pack index line"; return false; }
        } else {
            stride = 0;
            if (!(is >> il >> gu >> dt >> base >> blob)) { err = "bad pack index line"; return false; }
            stride = blob;
        }
        if (base < 0 || stride <= 0 || blob <= 0) { err = "bad pack index offsets"; return false; }
        if (il < 0 || il >= n_layer_) { err = "pack index layer out of range"; return false; }
        const size_t g = role_bytes_[(size_t) il * 3 + 0];
        const size_t u = role_bytes_[(size_t) il * 3 + 1];
        const size_t d = role_bytes_[(size_t) il * 3 + 2];
        if (g + u + d != (size_t) blob) {
            err = "pack blob_bytes do not match the GGUF gate|up|down sizes";
            return false;
        }
        for (int e = 0; e < n_expert_; e++) {
            const uint64_t fbo  = (uint64_t) base + (uint64_t) e * (uint64_t) stride;
            const uint64_t pre  = (ALIGN - (fbo % ALIGN)) % ALIGN;
            const size_t   alen = (size_t) (((blob + pre + ALIGN - 1) / ALIGN) * ALIGN);
            moe_expert_slice * s = &new_idx[((size_t) il * n_expert_ + e) * 3];
            s[0].off = fbo - pre;
            s[0].len = (uint32_t) alen;
            s[0].pre = (uint32_t) pre;
            s[0].fd  = fd_pack_;
            s[1] = s[2] = moe_expert_slice{};
            uint32_t * b = &new_bsrc[((size_t) il * n_expert_ + e) * 3];
            b[0] = (uint32_t) pre;
            b[1] = (uint32_t) (pre + g);
            b[2] = (uint32_t) (pre + g + u);
            if (pre + blob > alen) { err = "pack blob read underruns"; return false; }
            max_blob = std::max(max_blob, alen);
        }
        rows++;
    }
    if (rows != n_layer_) {
        char m[128];
        snprintf(m, sizeof m, "pack index has %d rows, expected %d", rows, n_layer_);
        err = m;
        return false;
    }
    idx_.swap(new_idx);
    bsrc_.swap(new_bsrc);
    pack_mode_ = true;
    stage_bytes_ = max_blob;
    return true;
}

void moe_pager::attach_gpu(void * backend, size_t, size_t) { backend_ = backend; }

int moe_pager::find_(int key) const {
    for (int i = (int) reqs_.size() - 1; i >= 0; i--) {
        if (reqs_[i].used && reqs_[i].il * n_expert_ + reqs_[i].e == key) return i;
    }
    return -1;
}

int moe_pager::submit_(int key, bool demand) {
    // No free stage: drop the oldest COMPLETED-but-unclaimed prefetch (its
    // data is stale by definition - nobody demanded it while it sat ready).
    // Never drop in-flight reads: a later commit may be waiting on them.
    std::vector<int> & pool = demand ? free_demand_ : free_stage_;
    if (pool.empty()) {
        // fall back to stealing a slot from the OTHER pool only if it is free;
        // never evict an in-flight read, a later commit may be waiting on it
        const int need_ok = pack_mode_ ? 1 : 3;   // pack mode completes in 1 read
        for (size_t i = 0; i < reqs_.size(); i++) {
            if (reqs_[i].used && reqs_[i].done >= need_ok && reqs_[i].demand == demand) {
                pool.push_back(reqs_[i].stage);
                reqs_[i].used = false;
                break;
            }
        }
        if (pool.empty()) return -1;
    }
    const int il = key / n_expert_, e = key % n_expert_;
    const moe_expert_slice * s = slices(il, e);

    const int st = pool.back(); pool.pop_back();
    ensure_stage_events();
    sync_stage(st);
    const int ridx = (int) reqs_.size();
    int pending = 0;
    long got_self[3] = { -1, -1, -1 };
    size_t boff[3] = { 0, 0, 0 };
    boff[1] = s[0].len;
    boff[2] = s[0].len + s[1].len;
    // submit SQEs in file-offset order so the NVMe gets monotonic reads; the
    // stage layout stays [gate][up][down]
    int order[3] = { 0, 1, 2 };
    if (!pack_mode_) {
        std::sort(order, order + 3, [&](int a, int b) {
            const int fa = s[a].fd >= 0 ? s[a].fd : fd_;
            const int fb = s[b].fd >= 0 ? s[b].fd : fd_;
            if (fa != fb) return fa < fb;
            return s[a].off < s[b].off;
        });
    }
    // pack mode: the whole expert is one blob, so one read covers all roles
    const int nread = pack_mode_ ? 1 : 3;
    for (int oi = 0; oi < nread; oi++) {
        const int r = pack_mode_ ? 0 : order[oi];
        struct io_uring_sqe * sqe = io_uring_get_sqe((struct io_uring *) ring_);
        while (!sqe) {
            io_uring_submit((struct io_uring *) ring_);
            struct io_uring_cqe * cqe = nullptr;
            if (io_uring_wait_cqe((struct io_uring *) ring_, &cqe) == 0) {
                const uint64_t ud = cqe->user_data;
                const int res = cqe->res;
                io_uring_cqe_seen((struct io_uring *) ring_, cqe);
                const int rr = (int)(ud / 4);
                const int role = (int)(ud % 4);
                if (rr == ridx) { pending++; if (role >= 0 && role < 3) got_self[role] = res; }
                else if (rr < (int) reqs_.size() && reqs_[rr].used) {
                    reqs_[rr].done++;
                    if (role >= 0 && role < 3) reqs_[rr].got[role] = res;
                }
            }
            sqe = io_uring_get_sqe((struct io_uring *) ring_);
        }
        io_uring_prep_read(sqe, pack_mode_ ? fd_pack_ : (s[r].fd >= 0 ? s[r].fd : fd_),
                           stage_ + (size_t) st * stage_bytes_ + boff[r],
                           s[r].len, (moe_off_t) s[r].off);
        sqe->user_data = (uint64_t)((ridx * 4) + r);
    }
    const size_t boff_total = pack_mode_ ? s[0].len : boff[2] + s[2].len;
    Req q; q.il = il; q.e = e; q.stage = st; q.done = pending; q.used = true; q.demand = demand;
    q.got[0] = got_self[0]; q.got[1] = got_self[1]; q.got[2] = got_self[2];
    reqs_.push_back(q);
    int nsub = io_uring_submit((struct io_uring *) ring_);
    if (nsub <= 0) { fprintf(stderr, "pager submit failed il=%d e=%d nsub=%d\n", il, e, nsub); }
    if (pack_mode_) { io_ops_ += 1; io_bytes_ += (long) boff_total; n_pack_reads_ += 1; }
    else            { io_ops_ += 3; io_bytes_ += (long) boff_total; n_gguf_reads_ += 3; }
    return (int) reqs_.size() - 1;
}

// returns true when every read this request needs transferred its full length
bool moe_pager::wait_ok_(int r) {
    if (r < 0) return false;
    const moe_expert_slice * s = slices(reqs_[r].il, reqs_[r].e);
    const int need = pack_mode_ ? 1 : 3;
    while (reqs_[r].done < need) {
        struct io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe((struct io_uring *) ring_, &cqe) < 0) break;
        const uint64_t ud = cqe->user_data;
        const int res = cqe->res;
        io_uring_cqe_seen((struct io_uring *) ring_, cqe);
        const int rr = (int)(ud / 4);
        const int role = (int)(ud % 4);
        if (rr < (int) reqs_.size() && reqs_[rr].used) {
            reqs_[rr].done++;
            if (role >= 0 && role < 3) reqs_[rr].got[role] = res;
        }
    }
    for (int k = 0; k < need; k++) {
        if (reqs_[r].got[k] != (long) s[k].len) return false;
    }
    return true;
}

double moe_pager::wait_(int r) {
    if (r < 0) return 0.0;
    const double t0 = now_s();
    wait_ok_(r);
    return now_s() - t0;
}
// Balanced submit: prefetch()ed reads stay in flight until a demand commit()
// consumes them or reap() recycles a completed-but-unclaimed one. reap()
// must run often enough that free_stage_ never empties under prefetch load;
// each call also surfaces stuck completions for in-flight requests.
int moe_pager::reap() {
    std::lock_guard<std::mutex> lock(mtx_);
    int n = 0;
    struct io_uring * ring = (struct io_uring *) ring_;
    for (;;) {
        struct io_uring_cqe * cqe = nullptr;
        if (io_uring_peek_cqe(ring, &cqe) != 0 || !cqe) break;
        const uint64_t ud = cqe->user_data;
        const int res = cqe->res;
        io_uring_cqe_seen(ring, cqe);
        const int rr = (int)(ud / 4);
        const int role = (int)(ud % 4);
        if (rr < (int) reqs_.size() && reqs_[rr].used) {
            reqs_[rr].done++;
            if (role >= 0 && role < 3) reqs_[rr].got[role] = res;
            n++;
        }
    }
    return n;
}

bool moe_pager::reserve_staging(int n) {
    // Grow the staging arena to `n` slots. Only valid on a quiet ring (no
    // in-flight reads reference the old arena); the pool reserves once at
    // startup right after init, when the ring is guaranteed quiet.
    if (n <= 0) return true;
    for (size_t i = 0; i < reqs_.size(); i++) {
        if (reqs_[i].used) return false;
    }
    char * stage = nullptr;
    if (cudaHostAlloc(&stage, stage_bytes_ * (size_t) n, cudaHostAllocDefault) != cudaSuccess) {
        return false;
    }
    cudaFreeHost(stage_);
    stage_ = stage;
    free_stage_.clear();
    for (int i = n - 1; i >= 0; i--) free_stage_.push_back(i);
    return true;
}

bool moe_pager::reserve_staging_split(int n_total, int n_demand) {
    // Grow the arena to `n_total` slots, then split it into a demand-only pool
    // and a prefetch pool. Only valid on a quiet ring.
    if (n_total <= 0) return true;
    for (size_t i = 0; i < reqs_.size(); i++) {
        if (reqs_[i].used) return false;
    }
    char * stage = nullptr;
    if (cudaHostAlloc(&stage, stage_bytes_ * (size_t) n_total, cudaHostAllocDefault) != cudaSuccess) {
        return false;
    }
    cudaFreeHost(stage_);
    stage_ = stage;
    if (n_demand < 0) n_demand = 0;
    if (n_demand > n_total) n_demand = n_total;
    demand_stages_ = n_demand;
    free_stage_.clear();
    free_demand_.clear();
    // prefetch gets the tail, demand the head: nothing is shared
    for (int i = n_total - 1; i >= n_demand; i--) free_stage_.push_back(i);
    for (int i = n_demand - 1; i >= 0; i--) free_demand_.push_back(i);
    return true;
}

// ---- Tier 1: pinned host RAM cache --------------------------------------
bool moe_pager::init_cache(size_t bytes) {
    if (bytes == 0) return true;
    if (stage_bytes_ == 0 || n_layer_ <= 0) return false;
    // per-layer arena: slot size is the layer's exact gate|up|down bytes, so
    // small layers stop paying blk.4's stride; find/insert/evict stay O(1)
    // within a layer's slot range
    std::vector<size_t> per_layer((size_t) n_layer_, 0);
    size_t max_layer = 0;
    for (int il = 0; il < n_layer_; il++) {
        per_layer[il] = role_bytes_[(size_t) il * 3 + 0]
                      + role_bytes_[(size_t) il * 3 + 1]
                      + role_bytes_[(size_t) il * 3 + 2];
        max_layer = std::max(max_layer, per_layer[il]);
    }
    if (max_layer == 0) return false;
    // miss-weighted (Fate) per-layer slots, measured across p1/p2/p3 (M47 audit,
    // 75,485 misses). Falls back to uniform when not 48 layers or FATE=0.
    static const int fate_miss[48] = {
        2060, 1507, 1475,  657,  817, 1922, 1886, 2217,
        1722, 1314, 2193, 1644, 1804, 2058, 1632,  639,
         876, 1751, 1870, 1817, 1734, 2054, 2169, 1212,
        1586, 1343, 1811, 1641, 1882, 1936, 1553,  518,
         712, 1700, 1926, 1441, 1311, 1616, 1956,  921,
         984, 1409, 1904, 1205, 1759, 1570, 2002, 1769,
    };
    const char * fate_env = getenv("MOE_CACHE_FATE");
    const bool fate = (fate_env == nullptr || atoi(fate_env) != 0) && n_layer_ == 48;
    std::vector<int> slots_per_layer((size_t) n_layer_, 0);
    bool fate_used = false;
    if (fate) {
        size_t sum_w = 0;
        for (int il = 0; il < 48; il++) sum_w += (size_t) fate_miss[il];
        size_t used = 0;
        std::vector<double> ideal(n_layer_, 0.0);
        for (int il = 0; il < n_layer_; il++) {
            ideal[il] = (double) bytes * ((double) fate_miss[il] / (double) sum_w)
                      / (double) per_layer[il];
            int s = (int) ideal[il];
            if (s < 32) s = 32;
            if (s > 256) s = 256;
            slots_per_layer[il] = s;
            used += (size_t) s * per_layer[il];
        }
        if (used > bytes) {
            // too small for the 32-slot floor everywhere; uniform split instead
        } else {
            fate_used = true;
            // hand out remaining budget, most under-served layer first
            size_t remaining = bytes - used;
            for (;;) {
                int best = -1;
                double best_deficit = 0.0;
                for (int il = 0; il < n_layer_; il++) {
                    if (slots_per_layer[il] >= 256) continue;
                    if (per_layer[il] > remaining) continue;
                    const double deficit = ideal[il] - (double) slots_per_layer[il];
                    if (deficit > best_deficit) {
                        best_deficit = deficit;
                        best = il;
                    }
                }
                if (best < 0) break;
                slots_per_layer[best]++;
                remaining -= per_layer[best];
            }
        }
    }
    if (!fate_used) {
        // equal share per layer, then round-robin so no layer is starved
        for (int il = 0; il < n_layer_; il++) {
            slots_per_layer[il] = (int) ((bytes / (size_t) n_layer_) / per_layer[il]);
        }
        size_t remaining = bytes;
        for (int il = 0; il < n_layer_; il++) {
            remaining -= (size_t) slots_per_layer[il] * per_layer[il];
        }
        for (;;) {
            bool any = false;
            for (int il = 0; il < n_layer_ && remaining > 0; il++) {
                if (remaining >= per_layer[il]) {
                    slots_per_layer[il]++;
                    remaining -= per_layer[il];
                    any = true;
                }
            }
            if (!any) break;
        }
    } else {
        int mn = slots_per_layer[0], mx = slots_per_layer[0], tot = 0;
        size_t used = 0;
        for (int il = 0; il < n_layer_; il++) {
            mn = std::min(mn, slots_per_layer[il]);
            mx = std::max(mx, slots_per_layer[il]);
            tot += slots_per_layer[il];
            used += (size_t) slots_per_layer[il] * per_layer[il];
        }
        fprintf(stderr, "moe_pager: fate miss-weighted slots min=%d max=%d total=%d bytes=%zu\n",
                mn, mx, tot, used);
        for (int il = 0; il < n_layer_; il++) {
            fprintf(stderr, "[moe_fate] layer=%02d miss=%d per_layer_B=%zu slots=%d\n",
                    il, fate_miss[il], per_layer[il], slots_per_layer[il]);
        }
    }
    int total_slots = 0;
    for (int il = 0; il < n_layer_; il++) {
        total_slots += slots_per_layer[il];
    }
    if (total_slots == 0 || total_slots > std::numeric_limits<int>::max()) return false;
    cache_off_.resize((size_t) total_slots);
    layer_slot_base_.assign((size_t) n_layer_, 0);
    layer_slot_count_.assign((size_t) n_layer_, 0);
    cache_slot_key_.assign((size_t) total_slots, -1);
    {
        size_t off = 0, slot = 0;
        for (int il = 0; il < n_layer_; il++) {
            layer_slot_base_[il] = (int) slot;
            layer_slot_count_[il] = slots_per_layer[il];
            for (int s = 0; s < slots_per_layer[il]; s++, slot++) {
                cache_off_[slot] = off;
                off += per_layer[il];
            }
        }
        cache_bytes_ = off;
        cache_slots_ = total_slots;
    }
    const size_t total_bytes = cache_bytes_;
    const char * anonymous_env = getenv("MOE_CACHE_ANON");
    const char * victim_env = getenv("MOE_VICTIM_CACHE");
    const bool anonymous = anonymous_env ? atoi(anonymous_env) != 0 : (!victim_env || atoi(victim_env) != 0);
    if (anonymous) {
        void * memory = moe_mmap(nullptr, total_bytes, true, -1, 0);
        if (memory == MOE_MAP_FAILED) {
            cache_slots_ = 0;
            return false;
        }
        cache_ = (char *) memory;
        if (cudaHostRegister(cache_, total_bytes, cudaHostRegisterDefault) != cudaSuccess) {
            moe_munmap(cache_, total_bytes);
            cache_ = nullptr;
            cache_slots_ = 0;
            return false;
        }
        cache_registered_ = true;
    } else if (cudaHostAlloc(&cache_, total_bytes, cudaHostAllocDefault) != cudaSuccess) {
        cache_ = nullptr;
        cache_slots_ = 0;
        return false;
    }
    fprintf(stderr, "moe_pager: host cache anonymous=%d\n", anonymous ? 1 : 0);
    fprintf(stderr, "moe_pager: Tier 1 host cache %.2f GiB, %d slots (per-layer stride, largest %zu B)\n",
            (double) bytes / (1024.0*1024.0*1024.0), cache_slots_, max_layer);
    cache_idx_.assign((size_t) n_layer_ * n_expert_, -1);
    const char * tinylfu_env = getenv("MOE_CACHE_TINYLFU");
    if (tinylfu_env && atoi(tinylfu_env) != 0) {
        exp_freq_.assign(cache_idx_.size(), 0);
        cache_freq_tokens_.assign((size_t) n_layer_, 0);
    }
    cache_used_.assign((size_t) cache_slots_, 0);
    cache_stamp_.assign((size_t) cache_slots_, 0);
    cache_state_.assign((size_t) cache_slots_, 0);
    // Pre-create one cudaEvent_t per cache slot on the main thread (init_cache runs from the llama context init path)
    // Re-armed by cudaEventRecord on every admit; no cudaEventCreate on the doorbell worker thread.
    cache_ev_.assign((size_t) cache_slots_, nullptr);
    for (size_t k = 0; k < (size_t) cache_slots_; k++) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            cache_ev_[k] = ev;
        }
    }
    return true;
}

void moe_pager::cache_observe(int il, const int32_t * selected, size_t count, unsigned tokens) {
    if (exp_freq_.empty()) return;
    std::lock_guard<std::mutex> lock(mtx_);
    auto * freq = exp_freq_.data() + (size_t) il * n_expert_;
    auto & elapsed = cache_freq_tokens_[(size_t) il];
    elapsed += tokens;
    while (elapsed >= 256) {
        for (int e = 0; e < n_expert_; ++e) freq[e] >>= 1;
        elapsed -= 256;
    }
    for (size_t i = 0; i < count; ++i) {
        const int e = selected[i];
        if (e >= 0 && e < n_expert_ && freq[e] != UINT16_MAX) ++freq[e];
    }
}

const char * moe_pager::cache_find(int il, int expert) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!cache_ || il < 0 || il >= n_layer_ || expert < 0 || expert >= n_expert_) return nullptr;
    const int slot = cache_idx_[(size_t) il * n_expert_ + expert];
    if (slot < 0) {
        n_cache_miss_++;
        return nullptr;
    }
    if (cache_state_[(size_t) slot] == 1) {
        cudaEvent_t ev = cache_ev_[(size_t) slot];
        const cudaError_t q = ev ? cudaEventQuery(ev) : cudaErrorUnknown;
        if (q == cudaSuccess) {
            cache_state_[(size_t) slot] = 2;
            n_cache_inflight_--;
        } else if (q == cudaErrorNotReady) {
            // DtoH still in flight; the caller falls back to a demand read
            n_cache_miss_++;
            return nullptr;
        } else {
            // error: drop the entry so the slot self-heals; event object remains pre-created and reusable
            cache_idx_[(size_t) (il * n_expert_ + expert)] = -1;
            cache_used_[(size_t) slot] = 0;
            cache_state_[(size_t) slot] = 0;
            cache_stamp_[(size_t) slot] = 0;
            cache_slot_key_[(size_t) slot] = -1;
            n_cache_inflight_--;
            n_cache_evict_++;
            n_cache_miss_++;
            return nullptr;
        }
    }
    cache_stamp_[(size_t) slot] = ++cache_tick_;
    n_cache_hit_++;
    return cache_ + cache_off_[(size_t) slot];
}

bool moe_pager::cache_has(int il, int expert) {
    if (!cache_ || il < 0 || il >= n_layer_ || expert < 0 || expert >= n_expert_) return false;
    std::lock_guard<std::mutex> lock(mtx_);
    const int slot = cache_idx_[(size_t) il * n_expert_ + expert];
    if (slot < 0) return false;
    if (cache_state_[(size_t) slot] == 1) {
        const cudaEvent_t ev = cache_ev_[(size_t) slot];
        return ev && cudaEventQuery(ev) == cudaSuccess;
    }
    return true;
}

int moe_pager::cache_reserve_slot_locked(int il, int expert, const int32_t * selected, size_t count, bool frequency_gate) {
    const size_t key = (size_t) il * n_expert_ + expert;
    int slot = cache_idx_[key];
    if (slot < 0) {
        const int base_slot = layer_slot_base_[(size_t) il];
        const int n_slots = layer_slot_count_[(size_t) il];
        thread_local std::vector<char> pinned_tls;
        std::vector<char> & pinned = pinned_tls;
        if (pinned.capacity() < (size_t) n_slots) pinned.reserve((size_t) n_slots);
        pinned.assign((size_t) n_slots, 0);
        for (size_t index = 0; index < count; ++index) {
            const int current = selected[index];
            if (current < 0 || current >= n_expert_) continue;
            const int cached = cache_idx_[(size_t) il * n_expert_ + current];
            if (cached >= base_slot && cached < base_slot + n_slots) {
                pinned[(size_t) cached - (size_t) base_slot] = 1;
            }
        }
        const bool tinylfu = frequency_gate && !exp_freq_.empty();
        const int window = tinylfu ? std::min(n_slots, std::max(4, n_slots / 10)) : 0;
        const bool probation = tinylfu && exp_freq_[key] <= 1;
        long oldest = std::numeric_limits<long>::max();
        int chosen = -1;
        for (int current = 0; current < n_slots; ++current) {
            const int gs = base_slot + current;
            if (pinned[(size_t) current]) continue;
            if (cache_state_[(size_t) gs] == 1) {
                const cudaEvent_t ev = cache_ev_[(size_t) gs];
                if (ev && cudaEventQuery(ev) == cudaSuccess) {
                    cache_state_[(size_t) gs] = 2;
                    if (n_cache_inflight_ > 0) n_cache_inflight_--;
                } else {
                    continue; // still in flight: keep it
                }
            }
            if (!cache_used_[(size_t) gs]) {
                chosen = gs;
                break;
            }
            if (window < n_slots && tinylfu && (current < window) != probation) continue;
            if (cache_stamp_[(size_t) gs] < oldest) {
                oldest = cache_stamp_[(size_t) gs];
                chosen = gs;
            }
        }
        if (chosen < 0) return -1;
        slot = chosen;
        if (cache_used_[(size_t) slot]) {
            const int old_key = cache_slot_key_[(size_t) slot];
            if (tinylfu && slot - base_slot >= window && old_key >= 0 &&
                    exp_freq_[key] < exp_freq_[(size_t) old_key]) {
                ++n_cache_tinylfu_rejected_;
                return -1;
            }
            if (old_key >= 0) cache_idx_[(size_t) old_key] = -1;
            // Event object is pre-created at init_cache and reusable; do not destroy here (worker thread path).
            cache_state_[(size_t) slot] = 0;
            n_cache_evict_++;
        }
        cache_slot_key_[(size_t) slot] = (int) key;
        cache_idx_[key] = slot;
        cache_used_[(size_t) slot] = 1;
        n_cache_fill_++;
    }
    cache_stamp_[(size_t) slot] = ++cache_tick_;
    return slot;
}

char * moe_pager::cache_reserve(int il, int expert, const int32_t * selected, size_t count) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!cache_ || il < 0 || il >= n_layer_ || expert < 0 || expert >= n_expert_) return nullptr;
    const int slot = cache_reserve_slot_locked(il, expert, selected, count);
    if (slot < 0) return nullptr;
    return cache_ + cache_off_[(size_t) slot];
}

bool moe_pager::cache_admit_from(int il, int expert, const void * src, size_t bytes,
                                 const int32_t * selected, size_t count) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!cache_ || il < 0 || il >= n_layer_ || expert < 0 || expert >= n_expert_) return false;
    const size_t row_bytes = role_bytes_[(size_t) il * 3] + role_bytes_[(size_t) il * 3 + 1] + role_bytes_[(size_t) il * 3 + 2];
    // Pack reads include alignment padding; cache slots hold only the expert bytes.
    if (!src || bytes != row_bytes) return false;
    const size_t key = (size_t) il * n_expert_ + expert;
    const int existing = cache_idx_[key];
    if (existing >= 0) {
        if (cache_state_[(size_t) existing] == 1) {
            const cudaEvent_t ev = cache_ev_[(size_t) existing];
            if (ev && cudaEventQuery(ev) == cudaSuccess) {
                cache_state_[(size_t) existing] = 2;
                if (n_cache_inflight_ > 0) n_cache_inflight_--;
            }
        }
        cache_stamp_[(size_t) existing] = ++cache_tick_;
        n_cache_already_resident_++;
        return true;
    }
    const int slot = cache_reserve_slot_locked(il, expert, selected, count);
    if (slot < 0) return false;
    char * dst = cache_ + cache_off_[(size_t) slot];
    memcpy(dst, src, bytes);
    cache_state_[(size_t) slot] = 2; // host-to-host copy, ready immediately
    return true;
}

void moe_pager::cache_quiesce(cudaStream_t d2h_stream) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (d2h_stream) cudaStreamSynchronize(d2h_stream);
    for (size_t k = 0; k < cache_ev_.size(); k++) {
        if (cache_ev_[k]) {
            cudaEventDestroy(static_cast<cudaEvent_t>(cache_ev_[k]));
            cache_ev_[k] = nullptr;
        }
    }
    cache_state_.assign(cache_state_.size(), 0);
    n_cache_inflight_ = 0;
}

cudaEvent_t moe_pager::cache_admit_d2h(int il, int evicted_expert, const int32_t * selected, size_t count,
                                        const void * src_gate, const void * src_up, const void * src_down,
                                        size_t gate_bytes, size_t up_bytes, size_t down_bytes,
                                        cudaStream_t d2h_stream) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!cache_ || !d2h_stream) {
        const char * e = getenv("MOE_DESTRUCTOR_TRACE");
        if (e && atoi(e) != 0) fprintf(stderr, "[d2h_admit] skip cache=%p stream=%p\n", (void *) cache_, (void *) d2h_stream);
        return nullptr;
    }
    if (il < 0 || il >= n_layer_ || evicted_expert < 0 || evicted_expert >= n_expert_) return nullptr;
    // fast path: expert already resident in the Fate RAM victim cache; skip the DtoH entirely
    {
        const size_t key = (size_t) il * n_expert_ + evicted_expert;
        const int existing = cache_idx_[key];
        if (existing >= 0) {
            if (cache_state_[(size_t) existing] == 1) {
                const cudaEvent_t ev = cache_ev_[(size_t) existing];
                if (ev && cudaEventQuery(ev) == cudaSuccess) {
                    cache_state_[(size_t) existing] = 2;
                    if (n_cache_inflight_ > 0) n_cache_inflight_--;
                }
            }
            cache_stamp_[(size_t) existing] = ++cache_tick_;
            n_cache_already_resident_++;
            return nullptr;
        }
    }
    const int slot = cache_reserve_slot_locked(il, evicted_expert, selected, count, true);
    {
        const char * e = getenv("MOE_DESTRUCTOR_TRACE");
        if (e && atoi(e) != 0) fprintf(stderr, "[d2h_admit] il=%d e=%d slot=%d\n", il, evicted_expert, slot);
    }
    if (slot < 0) return nullptr;
    char * dst = cache_ + cache_off_[(size_t) slot];
    cudaError_t error = cudaMemcpyAsync(dst, src_gate, gate_bytes, cudaMemcpyDeviceToHost, d2h_stream);
    if (error == cudaSuccess)
        error = cudaMemcpyAsync(dst + gate_bytes, src_up, up_bytes, cudaMemcpyDeviceToHost, d2h_stream);
    if (error == cudaSuccess)
        error = cudaMemcpyAsync(dst + gate_bytes + up_bytes, src_down, down_bytes, cudaMemcpyDeviceToHost, d2h_stream);
    if (error != cudaSuccess) {
        // roll the slot back so the arena stays consistent
        cache_idx_[(size_t) (il * n_expert_ + evicted_expert)] = -1;
        cache_slot_key_[(size_t) slot] = -1;
        cache_used_[(size_t) slot] = 0;
        cache_stamp_[(size_t) slot] = 0;
        cache_state_[(size_t) slot] = 0;
        return nullptr;
    }
    cudaEvent_t ev = cache_ev_[(size_t) slot];
    if (ev) {
        if (cudaEventRecord(ev, d2h_stream) != cudaSuccess) {
            // Re-arm failed but event object is still reusable next call; not fatal in this path.
            cache_state_[(size_t) slot] = 2;
            return nullptr;
        }
    } else {
        // Fallback: pre-create at init_cache failed; do a safe inline create on this call.
        ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaStreamSynchronize(d2h_stream); // pay the full cost, refuse to leak the slot
            cache_state_[(size_t) slot] = 2;
            return nullptr; // nullptr: treat admission as ready-best-effort
        }
        if (cudaEventRecord(ev, d2h_stream) != cudaSuccess) {
            cudaEventDestroy(ev);
            cache_state_[(size_t) slot] = 2;
            return nullptr;
        }
        cache_ev_[(size_t) slot] = ev;
    }
    cache_state_[(size_t) slot] = 1;
    n_cache_inflight_++;
    return ev;
}

void moe_pager::cache_remove(int il, int expert) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!cache_ || il < 0 || il >= n_layer_ || expert < 0 || expert >= n_expert_) return;
    const size_t key = (size_t) il * n_expert_ + expert;
    const int slot = cache_idx_[key];
    if (slot < 0) return;
    if (cache_state_[(size_t) slot] == 1) {
        const cudaEvent_t ev = cache_ev_[(size_t) slot];
        const cudaError_t q = ev ? cudaEventQuery(ev) : cudaErrorUnknown;
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) {
                // error: drop the entry so the slot self-heals; keep pre-created event
                cache_idx_[key] = -1;
                cache_slot_key_[(size_t) slot] = -1;
                cache_used_[(size_t) slot] = 0;
                cache_state_[(size_t) slot] = 0;
                cache_stamp_[(size_t) slot] = 0;
                n_cache_evict_++;
                n_cache_inflight_--;
            }
            // not ready yet: leave the entry alone; the data is in the pool
            return;
        }
        // Ready: event is pre-created at init_cache and reusable by next admission; keep it.
        cache_state_[(size_t) slot] = 2;
        n_cache_inflight_--;
    }
    cache_idx_[key] = -1;
    cache_slot_key_[(size_t) slot] = -1;
    cache_used_[(size_t) slot] = 0;
    cache_stamp_[(size_t) slot] = 0;
    cache_state_[(size_t) slot] = 0;
}

bool moe_pager::prefetch(int il, int e) {
    std::lock_guard<std::mutex> lock(mtx_);
    const int key = il * n_expert_ + e;
    if (find_(key) >= 0) return true;
    const int r = submit_(key, false);
    if (r >= 0) n_pf_issued_++;
    return r >= 0;
}

bool moe_pager::fetch_direct_io(int il, int e, void * dst_gate, size_t gate_bytes,
                                void * dst_up, size_t up_bytes,
                                void * dst_down, size_t down_bytes, void * stream, int slot_idx) {
    (void) stream;
    if (il < 0 || il >= n_layer_ || e < 0 || e >= n_expert_) return false;
    const moe_expert_slice * s = slices(il, e);

    const int st = (slot_idx >= 0 ? slot_idx : 0) % (demand_stages_ > 0 ? demand_stages_ : 64);
    char * src = stage_ + (size_t) st * stage_bytes_;

    if (pack_mode_) {
        const int fd = fd_pack_;
        if (fd < 0 || !stage_) return false;
        moe_ssize_t r = moe_pread(fd, src, s[0].len, (moe_off_t) s[0].off);
        if (r != (moe_ssize_t) s[0].len) {
            n_io_fail_++;
            return false;
        }
    } else {
        if (!stage_) return false;
        size_t boff = 0;
        for (int k = 0; k < 3; k++) {
            const int kfd = s[k].fd >= 0 ? s[k].fd : fd_;
            if (kfd < 0) return false;
            moe_ssize_t r = moe_pread(kfd, src + boff, s[k].len, (moe_off_t) s[k].off);
            if (r != (moe_ssize_t) s[k].len) {
                n_io_fail_++;
                return false;
            }
            boff += s[k].len;
        }
    }

    const uint32_t * bsrc = pack_mode_ ? &bsrc_[(size_t) (il * n_expert_ + e) * 3] : nullptr;
    size_t off = 0;
    void * dst[3] = { dst_gate, dst_up, dst_down };
    size_t want[3] = { gate_bytes, up_bytes, down_bytes };
    for (int k = 0; k < 3; k++) {
        const size_t skip = pack_mode_ ? bsrc[k] : s[k].pre;
        const size_t avail = pack_mode_
            ? role_bytes_[(size_t) il * 3 + (size_t) k]
            : ((size_t) s[k].len - skip);
        cudaMemcpy(dst[k], src + (pack_mode_ ? 0 : off) + skip,
                   std::min(want[k], avail), cudaMemcpyHostToDevice);
        if (!pack_mode_) off += s[k].len;
    }
    return true;
}

bool moe_pager::commit(int il, int e, void * dst_gate, size_t gate_bytes,
                                  void * dst_up,     size_t up_bytes,
                                  void * dst_down,   size_t down_bytes) {
    std::lock_guard<std::mutex> lock(mtx_);
    return commit_locked(il, e, dst_gate, gate_bytes, dst_up, up_bytes, dst_down, down_bytes);
}

bool moe_pager::commit_locked(int il, int e, void * dst_gate, size_t gate_bytes,
                                  void * dst_up,     size_t up_bytes,
                                  void * dst_down,   size_t down_bytes) {
    const int key = il * n_expert_ + e;
    cudaStream_t ws = (cudaStream_t) worker_stream();
    if (!ws) {
        n_io_fail_++;
        return false;
    }

    // Tier 1 first: a resident host copy is a PCIe copy, not an NVMe read
    if (cache_ && cache_slots_ > 0) {
        const int cslot = cache_idx_[(size_t) key];
        if (cslot >= 0) {
            const moe_expert_slice * cs = slices(il, e);
            const char * csrc = cache_ + cache_off_[(size_t) cslot];
            // the cache holds the expert COMPACT (gate|up|down, no O_DIRECT
            // pre-pad), so the offsets are the role sizes, not bsrc_[], which
            // index the aligned staging read
            size_t coff = 0;
            void * cdst[3] = { dst_gate, dst_up, dst_down };
            size_t cwant[3] = { gate_bytes, up_bytes, down_bytes };
            for (int k = 0; k < 3; k++) {
                const size_t cav = pack_mode_
                    ? role_bytes_[(size_t) il * 3 + (size_t) k]
                    : ((size_t) cs[k].len - cs[k].pre);
                cudaMemcpy(cdst[k], csrc + coff, std::min(cwant[k], cav), cudaMemcpyHostToDevice);
                coff += cav;
            }
            cache_stamp_[(size_t) cslot] = ++cache_tick_;
            n_cache_hit_++;
            return true;
        }
        n_cache_miss_++;
    }

    int r = find_(key);
    const bool was_prefetch = (r >= 0); // in flight before demand arrived
    if (r < 0) r = submit_(key, true);
    if (r < 0) return false;
    if (!wait_ok_(r)) {
        n_io_fail_++;
        (reqs_[r].demand ? free_demand_ : free_stage_).push_back(reqs_[r].stage);
        reqs_[r].used = false;
        return false;
    }
    if (was_prefetch) n_pf_hit_++;
    const moe_expert_slice * s = slices(il, e);
    const uint32_t * bsrc = pack_mode_ ? &bsrc_[(size_t) (il * n_expert_ + e) * 3] : nullptr;
    char * src = stage_ + (size_t) reqs_[r].stage * stage_bytes_;
    // each slice starts at an aligned-down offset; skip the stored pre-pad
    // to reach the true expert data (len is aligned up for O_DIRECT).
    // pack mode: all three roles come out of the one blob read at bsrc[k]
    size_t off = 0;
    void * dst[3] = { dst_gate, dst_up, dst_down };
    size_t want[3] = { gate_bytes, up_bytes, down_bytes };
    for (int k = 0; k < 3; k++) {
        const size_t skip = pack_mode_ ? bsrc[k] : s[k].pre;
        // pack mode: the blob's role k spans role_bytes_[il][k]; GGUF mode
        // each slice carries its own length minus the pre-pad
        const size_t avail = pack_mode_
            ? role_bytes_[(size_t) il * 3 + (size_t) k]
            : ((size_t) s[k].len - skip);
        cudaMemcpy(dst[k], src + (pack_mode_ ? 0 : off) + skip,
                   std::min(want[k], avail), cudaMemcpyHostToDevice);
        if (!pack_mode_) off += s[k].len;
    }

    // keep a host copy so the next time this expert is demanded it comes over
    // PCIe instead of the NVMe
    if (cache_ && cache_slots_ > 0 && cache_idx_[(size_t) key] < 0) {
        const int base_slot = layer_slot_base_[(size_t) il];
        const int n_slots = layer_slot_count_[(size_t) il];
        int cslot = -1;
        for (int i = 0; i < n_slots; i++) {
            if (!cache_used_[(size_t) base_slot + i]) { cslot = base_slot + i; break; }
        }
        if (cslot < 0) {   // evict the least recently used
            long oldest = std::numeric_limits<long>::max();
            for (int i = 0; i < n_slots; i++) {
                const int gs = base_slot + i;
                if (cache_stamp_[(size_t) gs] < oldest) { oldest = cache_stamp_[(size_t) gs]; cslot = gs; }
            }
            const int old_key = cache_slot_key_[(size_t) cslot];
            if (old_key >= 0) cache_idx_[(size_t) old_key] = -1;
            n_cache_evict_++;
        }
        char * csrc = stage_ + (size_t) reqs_[r].stage * stage_bytes_;
        char * cdst = cache_ + cache_off_[(size_t) cslot];
        size_t at = 0;
        if (pack_mode_) {
            const uint32_t * cbs = &bsrc_[(size_t) key * 3];
            for (int k = 0; k < 3; k++) {
                const size_t nb = role_bytes_[(size_t) il * 3 + (size_t) k];
                memcpy(cdst + at, csrc + cbs[k], nb);
                at += nb;
            }
        } else {
            // compact layout: copy exactly role_bytes_ per role, not the
            // 4 KiB-rounded slice lengths (which include the O_DIRECT pad)
            const moe_expert_slice * cs = slices(il, e);
            const size_t * rb = &role_bytes_[(size_t) il * 3];
            size_t coff = 0;
            for (int k = 0; k < 3; k++) {
                const size_t nb = rb[k];
                memcpy(cdst + at, csrc + coff + cs[k].pre, nb);
                at += nb;
                coff += cs[k].len;
            }
        }
        cache_slot_key_[(size_t) cslot] = (int) key;
        cache_used_[(size_t) cslot] = 1;
        cache_stamp_[(size_t) cslot] = ++cache_tick_;
        cache_idx_[(size_t) key] = cslot;
        n_cache_fill_++;
    }

    (reqs_[r].demand ? free_demand_ : free_stage_).push_back(reqs_[r].stage);
    reqs_[r].used = false;
    return true;
}

bool moe_pager::use_warm_pack(const char * path, const char * index_txt, std::string & err) {
    if (n_layer_ <= 0 || n_expert_ <= 0) { err = "pager not indexed"; return false; }
    std::ifstream f(index_txt);
    if (!f) { err = "cannot open warm pack index"; return false; }
    std::vector<moe_expert_slice> widx((size_t) n_layer_ * n_expert_, moe_expert_slice{});
    std::vector<char> whas((size_t) n_layer_ * n_expert_, 0);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int il, e;
        long long off = 0, len = 0;
        if (!(is >> il >> e >> off >> len)) { err = "bad warm pack index line"; return false; }
        if (il < 0 || il >= n_layer_ || e < 0 || e >= n_expert_ || off < 0 || len <= 0) {
            err = "warm pack index out of range"; return false;
        }
        widx[(size_t) il * n_expert_ + e] = moe_expert_slice{-1, (uint64_t) off, (uint32_t) len, 0};
        whas[(size_t) il * n_expert_ + e] = 1;
    }
    int fd = moe_open(path, O_RDONLY);
    if (fd < 0) { err = "open warm pack failed"; return false; }
    moe_file_advise(fd, 0, 0, POSIX_FADV_RANDOM);
    {
        std::vector<char> buf(8 << 20);
        for (;;) {
            moe_ssize_t r = read(fd, buf.data(), buf.size());
            if (r <= 0) break;
        }
    }
    if (fd_warm_ >= 0) moe_close(fd_warm_);
    fd_warm_ = fd;
    warm_path_ = path;
    warm_idx_.swap(widx);
    warm_has_.swap(whas);
    return true;
}

bool moe_pager::warm_has(int il, int e) const {
    if (il < 0 || il >= n_layer_ || e < 0 || e >= n_expert_ || warm_has_.empty()) return false;
    return warm_has_[(size_t) il * n_expert_ + e] != 0;
}

int moe_pager::warm_fd() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (fd_warm_ < 0 && !warm_path_.empty()) {
        fd_warm_ = moe_open(warm_path_.c_str(), O_RDONLY);
        if (fd_warm_ >= 0) moe_file_advise(fd_warm_, 0, 0, POSIX_FADV_RANDOM);
    }
    return fd_warm_;
}

moe_pager::moe_pack_loc moe_pager::pack_loc(int il, int e) {
    moe_pack_loc L{-1, 0, 0, 0};
    if (il < 0 || il >= n_layer_ || e < 0 || e >= n_expert_) return L;
    if (!pack_mode_) return L;
    const moe_expert_slice * s = slices(il, e);
    L.fd = pack_fd_buf();
    L.off = s->off; L.len = s->len; L.pre = s->pre;
    return L;
}

moe_pager::moe_pack_loc moe_pager::pack_loc_buf(int il, int e) {
    moe_pack_loc L{-1, 0, 0, 0};
    if (il < 0 || il >= n_layer_ || e < 0 || e >= n_expert_) return L;
    if (!pack_mode_) return L;
    const moe_expert_slice * s = slices(il, e);
    L.fd = pack_fd_buf();
    L.off = s->off; L.len = s->len; L.pre = s->pre;
    return L;
}

void * moe_pager::worker_stream() {
    static cudaStream_t ws = nullptr;
    static std::once_flag flag;
    std::call_once(flag, [&]() {
        cudaError_t e = cudaStreamCreateWithFlags(&ws, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            fprintf(stderr, "pager worker_stream create failed: %d\n", (int) e);
            ws = nullptr;
        }
    });
    return (void *) ws;
}

void * moe_pager::worker_event() {
    static cudaEvent_t we = nullptr;
    static std::once_flag flag;
    std::call_once(flag, [&]() {
        cudaError_t e = cudaEventCreateWithFlags(&we, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            fprintf(stderr, "pager worker_event create failed: %d\n", (int) e);
            we = nullptr;
        }
    });
    return (void *) we;
}



bool moe_pager::fetch(int il, int e, void * dst_gate, size_t gate_bytes,
                                void * dst_up,     size_t up_bytes,
                                void * dst_down,   size_t down_bytes) {
    std::lock_guard<std::mutex> lock(mtx_);
    return commit_locked(il, e, dst_gate, gate_bytes, dst_up, up_bytes, dst_down, down_bytes);
}

bool moe_pager::fetch_prefill(int il, const moe_batch_target * targets, int count, void * stream, uint64_t & wait_us) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!pack_mode_ || !stage_ || !stream || count < 1 || count > 32 ||
            il < 0 || il >= n_layer_ || free_demand_.size() < (size_t) count) return false;
    if (!prefill_ring_) {
        auto * ring = new io_uring{};
        if (io_uring_queue_init(32, ring, 0) < 0) {
            delete ring;
            return false;
        }
        prefill_ring_ = ring;
    }
    auto * ring = static_cast<io_uring *>(prefill_ring_);
    auto ws = static_cast<cudaStream_t>(stream);
    int stages[32];
    int n_read = 0;
    bool ok = true;
    for (int i = 0; i < count; ++i) {
        const auto & t = targets[i];
        const auto * rb = &role_bytes_[(size_t) il * 3];
        if (t.expert < 0 || t.expert >= n_expert_ ||
                t.gate_bytes != rb[0] || t.up_bytes != rb[1] || t.down_bytes != rb[2]) return false;
    }
    auto copy = [&](int i, const char * src, const uint32_t * offsets) {
        const auto & t = targets[i];
        ok &= cudaMemcpyAsync(t.dst_gate, src + offsets[0], t.gate_bytes, cudaMemcpyHostToDevice, ws) == cudaSuccess;
        ok &= cudaMemcpyAsync(t.dst_up, src + offsets[1], t.up_bytes, cudaMemcpyHostToDevice, ws) == cudaSuccess;
        ok &= cudaMemcpyAsync(t.dst_down, src + offsets[2], t.down_bytes, cudaMemcpyHostToDevice, ws) == cudaSuccess;
    };
    for (int i = 0; i < count; ++i) {
        stages[i] = -1;
        const auto & t = targets[i];
        const size_t key = (size_t) il * n_expert_ + t.expert;
        const int slot = cache_ ? cache_idx_[key] : -1;
        if (slot >= 0 && (cache_state_[slot] == 2 ||
                (cache_state_[slot] == 1 && cache_ev_[slot] && cudaEventQuery(cache_ev_[slot]) == cudaSuccess))) {
            const uint32_t offsets[] = {0, (uint32_t) t.gate_bytes, (uint32_t) (t.gate_bytes + t.up_bytes)};
            copy(i, cache_ + cache_off_[slot], offsets);
            ++n_cache_hit_;
            continue;
        }
        const auto & slice = slices(il, t.expert)[0];
        const int stage = free_demand_[free_demand_.size() - 1 - (size_t) n_read++];
        stages[i] = stage;
        sync_stage(stage);
        auto * sqe = io_uring_get_sqe(ring);
        GGML_ASSERT(sqe);
        io_uring_prep_read(sqe, fd_pack_, stage_ + (size_t) stage * stage_bytes_, slice.len, slice.off);
        io_uring_sqe_set_data64(sqe, (uint64_t) i);
        ++io_ops_;
        ++n_pack_reads_;
        io_bytes_ += slice.len;
    }
    for (int submitted = 0; submitted < n_read;) {
        const int n = io_uring_submit(ring);
        if (n == -EINTR) continue;
        if (n <= 0) return false;
        submitted += n;
    }
    for (int done = 0; done < n_read; ++done) {
        struct io_uring_cqe * cqe = nullptr;
        const double started = now_s();
        int rc;
        do {
            rc = io_uring_wait_cqe(ring, &cqe);
        } while (rc == -EINTR);
        wait_us += (uint64_t) ((now_s() - started) * 1e6);
        if (rc < 0) return false;
        const uint64_t i = io_uring_cqe_get_data64(cqe);
        const int bytes = cqe->res;
        io_uring_cqe_seen(ring, cqe);
        if (i >= (uint64_t) count || stages[i] < 0 ||
                bytes != (int) slices(il, targets[i].expert)[0].len) {
            ok = false;
            continue;
        }
        const size_t key = (size_t) il * n_expert_ + targets[i].expert;
        copy((int) i, stage_ + (size_t) stages[i] * stage_bytes_, &bsrc_[key * 3]);
    }
    // Keep the host cache and staging sources pinned until all copies finish.
    ok &= cudaStreamSynchronize(ws) == cudaSuccess;
    if (!ok) ++n_io_fail_;
    return ok;
}

bool moe_pager::fetch_batch(int il, const moe_batch_target * targets, int n_targets, void * stream, bool sync_gpu) {
    if (n_targets <= 0) return true;
    fprintf(stderr, "[fetch_batch] START il=%d n_targets=%d\n", il, n_targets);
    for (int i = 0; i < n_targets; ++i) {
        fprintf(stderr, "[fetch_batch]   target i=%d exp=%d\n", i, targets[i].expert);
    }
    std::lock_guard<std::mutex> lock(mtx_);
    fprintf(stderr, "[fetch_batch] free_demand=%zu free_stage=%zu reqs=%zu\n",
            free_demand_.size(), free_stage_.size(), reqs_.size());
    cudaStream_t ws = stream ? (cudaStream_t) stream : (cudaStream_t) worker_stream();
    if (!ws) {
        n_io_fail_ += n_targets;
        return false;
    }

    struct TargetItem {
        int expert;
        int req_idx;
        int n_need;
        bool cache_hit;
        bool completed;
    };

    std::vector<TargetItem> items(n_targets);
    std::vector<int> pending_indices;
    pending_indices.reserve(n_targets);

    // 1. Check Tier 1 host cache or completed prefetches
    for (int i = 0; i < n_targets; ++i) {
        const int e = targets[i].expert;
        const int key = il * n_expert_ + e;
        items[i].expert = e;
        items[i].req_idx = -1;
        items[i].n_need = pack_mode_ ? 1 : 3;
        items[i].cache_hit = false;
        items[i].completed = false;

        if (cache_ && cache_slots_ > 0) {
            const int cslot = cache_idx_[(size_t) key];
            if (cslot >= 0) {
                const moe_expert_slice * cs = slices(il, e);
                const char * csrc = cache_ + cache_off_[(size_t) cslot];
                size_t coff = 0;
                void * cdst[3] = { targets[i].dst_gate, targets[i].dst_up, targets[i].dst_down };
                size_t cwant[3] = { targets[i].gate_bytes, targets[i].up_bytes, targets[i].down_bytes };
                for (int k = 0; k < 3; k++) {
                    const size_t cav = pack_mode_
                        ? role_bytes_[(size_t) il * 3 + (size_t) k]
                        : ((size_t) cs[k].len - cs[k].pre);
                    cudaMemcpyAsync(cdst[k], csrc + coff, std::min(cwant[k], cav),
                                    cudaMemcpyHostToDevice, ws);
                    coff += cav;
                }
                cache_stamp_[(size_t) cslot] = ++cache_tick_;
                n_cache_hit_++;
                items[i].cache_hit = true;
                items[i].completed = true;
                continue;
            }
            n_cache_miss_++;
        }

        int r = find_(key);
        if (r >= 0) {
            const int need = pack_mode_ ? 1 : 3;
            if (reqs_[r].done >= need) {
                items[i].completed = true;
                const moe_expert_slice * s = slices(il, targets[i].expert);
                bool ok = true;
                for (int k = 0; k < need; k++) {
                    if (reqs_[r].got[k] != (long) s[k].len) { ok = false; break; }
                }
                if (ok) {
                    const uint32_t * bsrc = pack_mode_ ? &bsrc_[(size_t) (il * n_expert_ + targets[i].expert) * 3] : nullptr;
                    char * src = stage_ + (size_t) reqs_[r].stage * stage_bytes_;
                    size_t off = 0;
                    void * dst[3] = { targets[i].dst_gate, targets[i].dst_up, targets[i].dst_down };
                    size_t want[3] = { targets[i].gate_bytes, targets[i].up_bytes, targets[i].down_bytes };
                    for (int k = 0; k < 3; k++) {
                        const size_t skip = pack_mode_ ? bsrc[k] : s[k].pre;
                        const size_t avail = pack_mode_ ? role_bytes_[(size_t) il * 3 + (size_t) k] : ((size_t) s[k].len - skip);
                        cudaMemcpyAsync(dst[k], src + (pack_mode_ ? 0 : off) + skip,
                                       std::min(want[k], avail), cudaMemcpyHostToDevice, ws);
                        if (!pack_mode_) off += s[k].len;
                    }
                    ensure_stage_events();
                    cudaEventRecord(static_cast<cudaEvent_t>(stage_ev_[(size_t) reqs_[r].stage]), ws);
                } else {
                    n_io_fail_++;
                }
                (reqs_[r].demand ? free_demand_ : free_stage_).push_back(reqs_[r].stage);
                reqs_[r].used = false;
                continue;
            }
            items[i].req_idx = r;
            pending_indices.push_back(i);
        }
    }

    // 2. Prepare SQEs for all targets needing read (QD = N)
    // DO NOT submit inside the loop!
    for (int i = 0; i < n_targets; ++i) {
        if (items[i].cache_hit || items[i].req_idx >= 0) continue;

        std::vector<int> & pool = free_demand_.empty() ? free_stage_ : free_demand_;
        if (pool.empty()) {
            const int need_ok = pack_mode_ ? 1 : 3;
            for (size_t q = 0; q < reqs_.size(); q++) {
                if (reqs_[q].used && reqs_[q].done >= need_ok) {
                    pool.push_back(reqs_[q].stage);
                    reqs_[q].used = false;
                    break;
                }
            }
        }
        if (pool.empty()) {
            fprintf(stderr, "fetch_batch: no staging slots free for expert %d\n", targets[i].expert);
            n_io_fail_++;
            continue;
        }

        const int st = pool.back(); pool.pop_back();
        ensure_stage_events();
        sync_stage(st);
        const int ridx = (int) reqs_.size();
        const int e = targets[i].expert;
        const moe_expert_slice * s = slices(il, e);

        size_t boff[3] = { 0, 0, 0 };
        boff[1] = s[0].len;
        boff[2] = s[0].len + s[1].len;
        // submit in file-offset order so the NVMe gets monotonic reads; the
        // stage layout stays [gate][up][down]
        int order[3] = { 0, 1, 2 };
        if (!pack_mode_) {
            std::sort(order, order + 3, [&](int a, int b) {
                const int fa = s[a].fd >= 0 ? s[a].fd : fd_;
                const int fb = s[b].fd >= 0 ? s[b].fd : fd_;
                if (fa != fb) return fa < fb;
                return s[a].off < s[b].off;
            });
        }
        const int nread = pack_mode_ ? 1 : 3;
        for (int oi = 0; oi < nread; oi++) {
            const int r = pack_mode_ ? 0 : order[oi];
            struct io_uring_sqe * sqe = io_uring_get_sqe((struct io_uring *) ring_);
            while (!sqe) {
                io_uring_submit((struct io_uring *) ring_);
                sqe = io_uring_get_sqe((struct io_uring *) ring_);
            }
            io_uring_prep_read(sqe, pack_mode_ ? fd_pack_ : (s[r].fd >= 0 ? s[r].fd : fd_),
                               stage_ + (size_t) st * stage_bytes_ + boff[r],
                               s[r].len, (moe_off_t) s[r].off);
            sqe->user_data = (uint64_t)((ridx * 4) + r);
        }
        const size_t boff_total = pack_mode_ ? s[0].len : boff[2] + s[2].len;

        Req q{};
        q.il = il; q.e = e; q.stage = st; q.done = 0; q.used = true; q.demand = true;
        q.got[0] = q.got[1] = q.got[2] = -1;
        reqs_.push_back(q);
        fprintf(stderr, "[fetch_batch] PREP sqe i=%d exp=%d ridx=%d st=%d\n", i, e, ridx, st);
        items[i].req_idx = ridx;
        pending_indices.push_back(i);
        if (pack_mode_) { io_ops_ += 1; io_bytes_ += (long) boff_total; n_pack_reads_ += 1; }
        else            { io_ops_ += 3; io_bytes_ += (long) boff_total; n_gguf_reads_ += 3; }
    }

    // 3. Submit ALL queued SQEs in ONE io_uring_submit call!
    int n_sub = io_uring_submit((struct io_uring *) ring_);
    fprintf(stderr, "[fetch_batch] SUBMITTED %d sqes, pending=%zu\n", n_sub, pending_indices.size());
    // 4. Reap completions: as each expert's reads complete, immediately enqueue cudaMemcpyAsync
    size_t pending_done = 0;
    while (pending_done < pending_indices.size()) {
        struct io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe((struct io_uring *) ring_, &cqe) < 0) {
            fprintf(stderr, "[fetch_batch] io_uring_wait_cqe failed!\n");
            break;
        }
        const uint64_t ud = cqe->user_data;
        const int res = cqe->res;
        io_uring_cqe_seen((struct io_uring *) ring_, cqe);

        const int rr = (int)(ud / 4);
        const int role = (int)(ud % 4);
        fprintf(stderr, "[fetch_batch] cqe res=%d ud=%lu rr=%d role=%d\n", res, (unsigned long)ud, rr, role);

        if (rr >= 0 && rr < (int) reqs_.size() && reqs_[rr].used) {
            reqs_[rr].done++;
            if (role >= 0 && role < 3) {
                reqs_[rr].got[role] = res;
            }

            const int need = pack_mode_ ? 1 : 3;
            if (reqs_[rr].done >= need) {
                for (size_t p = 0; p < pending_indices.size(); ++p) {
                    int it_idx = pending_indices[p];
                    if (items[it_idx].req_idx == rr && !items[it_idx].completed) {
                        const int e = reqs_[rr].e;
                        const moe_expert_slice * s = slices(il, e);
                        bool ok = true;
                        for (int k = 0; k < need; k++) {
                            if (reqs_[rr].got[k] != (long) s[k].len) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            items[it_idx].completed = true;
                            const uint32_t * bsrc = pack_mode_ ? &bsrc_[(size_t) (il * n_expert_ + e) * 3] : nullptr;
                            char * src = stage_ + (size_t) reqs_[rr].stage * stage_bytes_;
                            size_t off = 0;
                            void * dst[3] = { targets[it_idx].dst_gate, targets[it_idx].dst_up, targets[it_idx].dst_down };
                            size_t want[3] = { targets[it_idx].gate_bytes, targets[it_idx].up_bytes, targets[it_idx].down_bytes };
                            for (int k = 0; k < 3; k++) {
                                const size_t skip = pack_mode_ ? bsrc[k] : s[k].pre;
                                const size_t avail = pack_mode_
                                    ? role_bytes_[(size_t) il * 3 + (size_t) k]
                                    : ((size_t) s[k].len - skip);
                                cudaMemcpyAsync(dst[k], src + (pack_mode_ ? 0 : off) + skip,
                                               std::min(want[k], avail), cudaMemcpyHostToDevice, ws);
                                if (!pack_mode_) off += s[k].len;
                            }
                            ensure_stage_events();
                            cudaEventRecord(static_cast<cudaEvent_t>(stage_ev_[(size_t) reqs_[rr].stage]), ws);
                        } else {
                            n_io_fail_++;
                        }
                        (reqs_[rr].demand ? free_demand_ : free_stage_).push_back(reqs_[rr].stage);
                        reqs_[rr].used = false;
                        pending_done++;
                        break;
                    }
                }
            }
        }
    }

    // stream ordering for the caller is via WAIT(ready[]) events; stages go
    // back to the pool here and are recycled only after their stage_ev_ fires
    // at the next pop, so the host never blocks on ws mid-batch
    if (sync_gpu) {
        cudaError_t se = cudaStreamSynchronize(ws);
        if (se != cudaSuccess) {
            fprintf(stderr, "fetch_batch cudaStreamSynchronize failed: %d\n", (int) se);
            return false;
        }
    }
    fprintf(stderr, "[fetch_batch] FINISHED il=%d pending_done=%zu\n", il, pending_done);
    return true;
}
