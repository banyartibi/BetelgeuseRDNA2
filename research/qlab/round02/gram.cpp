// Trusted in-memory MXFP4 pair experiment. Reuse Q04 for magnitude and scale streams.
#include <random>
#define Q04_NO_MAIN
#include "../Q04/q04-codec.cpp"
#ifdef NUMPY_BLAS
#define cblas_sgemm_64 scipy_cblas_sgemm64_
#include <cblas_64.h>
#define gemm cblas_sgemm_64
#else
#include <cblas.h>
#define gemm cblas_sgemm
#endif

namespace {
constexpr int dim = 768;
constexpr int rows = 4096;
constexpr int slab = 256;
constexpr int step = 48;
constexpr int bins = 64;
constexpr int sign_header = 16 + 2 * bins;
using mat = std::vector<float>;
using triple = std::array<int32_t, 3>;

int position(int k, int w) {
    return w == dim ? k : (k % dim) * rows + k / dim;
}

int nibble(int j) {
    return j / 32 * 17 + 1 + j % 16;
}

// A nonzero predictor amplitude preserves the distinction between the two zeros.
mat normalized(const bytes & raw, int w, bool signed_input) {
    constexpr int levels[] = {1, 4, 8, 12, 16, 24, 32, 48};
    mat x(weights);
    for (int r = 0; r < weights; r += dim) {
        int peak = 0;
        for (int i = 0; i < dim; ++i) {
            peak = std::max(peak, int(raw[position(r + i, w) / 32 * 17]));
        }
        int64_t norm = 0;
        for (int i = 0; i < dim; ++i) {
            int j = position(r + i, w);
            int v = raw[nibble(j)] >> ((j / 16 % 2) * 4);
            int a = levels[v & 7] << std::max(0, 10 + raw[j / 32 * 17] - peak);
            x[r + i] = signed_input && (v & 8) ? -a : a;
            norm += int64_t(a) * a;
        }
        for (int i = 0; i < dim; ++i) {
            int a = int(x[r + i]);
            int64_t target = int64_t(64 * dim) * a * a;
            int k = 1;
            while (k < 16 && (2 * k + 1) * (2 * k + 1) * norm <= target) {
                ++k;
            }
            x[r + i] = a < 0 ? -k : k;
        }
    }
    return x;
}

// Integer sums in SGEMM: 4096*16*16 and 768*16*1024 are both below 2^24.
void accumulate(mat & gram, const float * a, const float * b, mat & quant) {
    gemm(CblasRowMajor, CblasTrans, CblasNoTrans, dim, dim, slab, 1, a, dim, b, dim, 1, gram.data(), dim);
    for (int i = 0; i < dim * dim; ++i) {
        quant[i] = std::clamp((int(gram[i]) + 16) >> 5, -1024, 1024);
    }
}

template<class Visit>
void predict(mat & x, const mat & up, Visit visit) {
    mat gram(dim * dim), cross(dim * dim), g(dim * dim), h(dim * dim);
    mat self(slab * dim), paired(slab * dim);
    std::array<int, dim> sum{}, bias{};
    for (int r = 0; r < rows; r += slab) {
        float * cur = x.data() + r * dim;
        if (r) {
            const float * prev = cur - slab * dim;
            accumulate(gram, prev, prev, g);
            for (int i = 0; i < slab * dim; ++i) {
                sum[i % dim] += int(prev[i]);
            }
            for (int i = 0; i < dim; ++i) {
                bias[i] = sum[i] * 4096 / (r + 512);
            }
            if (!up.empty()) {
                const float * u = up.data() + r * dim;
                accumulate(cross, u - slab * dim, prev, h);
                gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, slab, dim, dim, 1, u, dim, h.data(), dim, 0, paired.data(), dim);
            }
        }
        std::fill(self.begin(), self.end(), 0);
        for (int c = 0; c < dim; c += step) {
            for (int i = 0; i < slab; ++i) {
                for (int j = c; j < c + step; ++j) {
                    int k = i * dim + j;
                    auto scale = [r](float v) { return int(int64_t(v) * 8192 / (r + 6144)); };
                    visit(r * dim + k, triple{bias[j], scale(self[k]), scale(paired[k])});
                }
            }
            int end = c + step;
            if (r && end < dim) {
                gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, slab, dim - end, step, 1, cur + c, dim,
                     g.data() + c * dim + end, dim, 1, self.data() + end, dim);
            }
        }
    }
}

triple fit(const std::vector<triple> & z, const mat & x, int mode) {
    double a[3][4] = {};
    for (int k = 0; k < weights; ++k) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a[i][j] += double(z[k][i]) * z[k][j];
            }
            a[i][3] += double(z[k][i]) * x[k] * 4096;
        }
    }
    for (int i = 0; i < 3; ++i) {
        a[i][i] += 1.e8;
        if (!(mode & (1 << i))) {
            for (int j = 0; j < 3; ++j) {
                if (j != i) {
                    a[i][j] = a[j][i] = 0;
                }
            }
            a[i][3] = 0;
        }
    }
    for (int i = 0; i < 3; ++i) {
        double d = a[i][i];
        for (double & v : a[i]) {
            v /= d;
        }
        for (int j = 0; j < 3; ++j) {
            if (i == j) {
                continue;
            }
            double t = a[j][i];
            for (int k = 0; k < 4; ++k) {
                a[j][k] -= t * a[i][k];
            }
        }
    }
    triple out;
    for (int i = 0; i < 3; ++i) {
        out[i] = std::lround(std::clamp(a[i][3], -8., 8.) * 1024);
    }
    return out;
}

int context(const triple & beta, const triple & features, float x) {
    int64_t score = 0;
    for (int i = 0; i < 3; ++i) {
        score += int64_t(beta[i]) * features[i];
    }
    int confidence = std::min<int64_t>(bins - 1, std::abs(score * int(x)) >> 20);
    return 2 * confidence + (score < 0);
}

int order(int i) {
    int j = i % (slab * dim);
    return i - j + (j / step % slab) * dim + j / (step * slab) * step + j % step;
}

bytes encode_signs(mat & x, const mat & up, int mode, triple & beta) {
    std::vector<triple> features(weights);
    predict(x, up, [&](int k, triple z) { features[k] = z; });
    beta = fit(features, x, mode);
    bytes keys(weights);
    std::vector<model> table(bins);
    for (int i = 0; i < weights; ++i) {
        int k = order(i);
        keys[i] = context(beta, features[k], x[k]) ^ (x[k] < 0);
        ++table[keys[i] >> 1].counts[keys[i] & 1];
    }
    bytes dst(sign_header);
    dst.reserve(weights / 8 + sign_header);
    std::memcpy(dst.data() + 4, beta.data(), 12);
    bytes tmp;
    for (int i = 0; i < bins; ++i) {
        table[i].save(tmp, 2);
        std::memcpy(dst.data() + 16 + 2 * i, table[i].freq, 2);
    }
    uint32_t state = lower;
    for (int i = weights - 1; i >= 0; --i) {
        table[keys[i] >> 1].encode(dst, state, keys[i] & 1);
    }
    put(dst, 0, state);
    return dst;
}

mat decode_signs(bytes & raw, int w, const mat & up, const bytes & src) {
    mat x = normalized(raw, w, false);
    triple beta;
    std::memcpy(beta.data(), src.data() + 4, 12);
    std::vector<model> table(bins);
    for (int i = 0; i < bins; ++i) {
        std::memcpy(table[i].freq, src.data() + 16 + 2 * i, 2);
        table[i].freq[1] = total - table[i].freq[0];
        table[i].init(2);
    }
    size_t pos = src.size();
    uint32_t state = get(src, 0);
    predict(x, up, [&](int k, triple z) {
        int c = context(beta, z, x[k]);
        if ((c & 1) ^ table[c >> 1].decode(src, pos, state)) {
            x[k] = -x[k];
            int j = position(k, w);
            raw[nibble(j)] |= 8 << ((j / 16 % 2) * 4);
        }
    });
    assert(pos == sign_header && state == lower);
    return x;
}

// Use the original Q04 group format. Decode tables from the actual compressed blob.
bytes freeze() {
    build_frozen();
    bytes plain;
    for (const auto & m : g_mag) {
        auto p = reinterpret_cast<const uint8_t *>(m.freq);
        plain.insert(plain.end(), p, p + 16);
    }
    for (const auto & m : g_scale) {
        auto p = reinterpret_cast<const uint8_t *>(m.freq);
        plain.insert(plain.end(), p, p + 512);
    }
    auto blob = zcompress(plain);
    assert(blob.size() == g_frozen_zstd);
    return blob;
}

void load(const bytes & blob) {
    bytes buf = zdecompress(blob, nmag * 16 + nscale_ctx * 512);
    const uint8_t * p = buf.data();
    g_mag.assign(nmag, model{});
    g_scale.assign(nscale_ctx, model{});
    for (auto & m : g_mag) {
        std::memcpy(m.freq, p, 16);
        m.init(8);
        p += 16;
    }
    for (auto & m : g_scale) {
        std::memcpy(m.freq, p, 512);
        m.init(256);
        p += 512;
    }
    g_built = true;
}

// Minimize residual code length plus the estimated price of each dictionary index.
bytes select_labels(const bytes & raw, int w) {
    using costs = std::array<double, 8>;
    std::vector<costs> loss(rows);
    costs price[6][blockstate_n][8];
    for (int e = 0; e < 6; ++e) {
        for (int k = 0; k < blockstate_n; ++k) {
            for (int m = 0; m < 8; ++m) {
                for (int c = 0; c < 8; ++c) {
                    price[e][k][m][c] = bits - std::log2(g_mag[magctx(118 + e, c, k)].freq[m]);
                }
            }
        }
    }
    for (int b = 0; b < blocks; ++b) {
        auto p = &raw[17 * b];
        int six = 0, seven = 0;
        for (int j = 0; j < 32; ++j) {
            int m = magf(p, j);
            auto & out = loss[w == dim ? b / 24 : (32 * b + j) % rows];
            auto & cost = price[scalebin(p[0])][blockstate(six, seven, j)][m];
            for (int c = 0; c < 8; ++c) {
                out[c] += cost[c];
            }
            six += m == 6;
            seven += m == 7;
        }
    }
    bytes labels(rows);
    costs index{};
    for (int it = 0; it < 4; ++it) {
        int counts[8] = {};
        for (int i = 0; i < rows; ++i) {
            int best = 0;
            for (int c = 1; c < 8; ++c) {
                if (loss[i][c] + index[c] < loss[i][best] + index[best]) {
                    best = c;
                }
            }
            labels[i] = best;
            ++counts[best];
        }
        for (int c = 0; c < 8; ++c) {
            index[c] = -std::log2(counts[c] + 0.5);
        }
    }
    return labels;
}

bytes pack_labels(const bytes & labels) {
    model m{};
    for (auto s : labels) {
        ++m.counts[s];
    }
    bytes dst(4);
    m.save(dst, 8);
    uint32_t x = lower;
    for (auto i = labels.rbegin(); i != labels.rend(); ++i) {
        m.encode(dst, x, *i);
    }
    put(dst, 0, x);
    return dst;
}

bytes unpack_labels(const bytes & src) {
    size_t start = 32 + get(src, 16) + get(src, 20);
    uint32_t x = get(src, start);
    model m{};
    std::memcpy(m.freq, src.data() + start + 4, 16);
    m.init(8);
    size_t end = get(src, 24);
    bytes labels(rows);
    for (auto & s : labels) {
        s = m.decode(src, end, x);
    }
    assert(x == lower && end == start + 20);
    return labels;
}

bytes optimize(const bytes & raw, int w, bytes original, const bytes & cls) {
    scale_counts sh{};
    collect(raw, w, cls, sh, nullptr);
    std::vector<model> sm(nscale_ctx);
    bytes fr;
    for (int j = 0; j < nscale_ctx; ++j) {
        std::memcpy(sm[j].counts, sh[j].data(), 1024);
        sm[j].save(fr, 256);
    }
    bytes emb = zcompress(fr);
    double saving = -8.0 * emb.size();
    for (int j = 0; j < nscale_ctx; ++j) {
        for (int k = 0; k < 256; ++k) {
            if (sh[j][k]) {
                saving += sh[j][k] * std::log2(double(sm[j].freq[k]) / std::max<int>(g_scale[j].freq[k], 1));
            }
        }
    }
    if (saving <= 0 && !(get(original, 0) & 1)) {
        sm = g_scale;
        emb.clear();
    }
    auto labels = select_labels(raw, w);
    auto payload = pack_labels(labels);
    PackInfo info;
    bytes alt = pack(raw, w, labels, sm, g_mag, 4 | !emb.empty(), {}, emb, info);
    alt.resize(info.unpadded);
    size_t start = 32 + emb.size();
    alt.erase(alt.begin() + start, alt.begin() + get(alt, 24));
    alt.insert(alt.begin() + start, payload.begin(), payload.end());
    put(alt, 24, start + payload.size());
    put(alt, 8, alt.size());
    if (alt.size() < get(original, 8)) {
        align_to(alt, 128);
        return alt;
    }
    return original;
}

bytes encode(const bytes & raw, int w, mat & up, int mode, triple & beta, size_t & old) {
    auto cls = classes(raw, w);
    std::vector<model> sm = g_scale;
    bytes emb;
    for (int b = 0; b < blocks; ++b) {
        if (sm[leftctx(raw, w, b)].freq[raw[17 * b]] == 0) {
            scale_counts sh{};
            collect(raw, w, cls, sh, nullptr);
            bytes fr;
            for (int j = 0; j < nscale_ctx; ++j) {
                std::memcpy(sm[j].counts, sh[j].data(), 1024);
                sm[j].save(fr, 256);
            }
            emb = zcompress(fr);
            break;
        }
    }
    PackInfo info;
    bytes dst = pack(raw, w, cls, sm, g_mag, !emb.empty(), {}, emb, info);
    old = dst.size() + 16;
    if (mode & 8) {
        dst = optimize(raw, w, std::move(dst), cls);
    }
    mat x = normalized(raw, w, true);
    bytes signs = encode_signs(x, up, mode, beta);
    if (w == dim) {
        up = std::move(x);
    }
    if (signs.size() < weights / 8) {
        dst.resize(get(dst, 8));
        size_t start = get(dst, 24);
        dst.erase(dst.begin() + start, dst.begin() + start + weights / 8);
        dst.insert(dst.end(), signs.begin(), signs.end());
        put(dst, 28, signs.size());
        align_to(dst, 128);
    }
    return dst;
}

bytes decode(const bytes & src, mat & up) {
    size_t n = get(src, 28);
    int w = get(src, 4);
    bytes labels;
    if (get(src, 0) & 4) {
        labels = unpack_labels(src);
    }
    if (!n) {
        bytes raw = unpack(src, true, labels.empty() ? nullptr : &labels);
        if (w == dim) {
            up = normalized(raw, w, true);
        }
        return raw;
    }
    auto end = src.begin() + get(src, 8) - weights / 8;
    bytes base(src.begin(), end);
    base.insert(base.begin() + get(src, 24), weights / 8, 0);
    bytes raw = unpack(base, true, labels.empty() ? nullptr : &labels);
    mat x = decode_signs(raw, w, up, bytes(end, end + n));
    if (w == dim) {
        up = std::move(x);
    }
    return raw;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary);
    const int mode = std::stoi(argv[2]);
    auto read = [&](size_t offset) {
        bytes raw(17 * blocks);
        if (!f.seekg(offset).read(reinterpret_cast<char *>(raw.data()), raw.size())) {
            throw std::runtime_error("short read");
        }
        return raw;
    };
    std::array<bytes, 2> blobs;
    for (int i : {0, 1}) {
        g_sc = {};
        g_mc = {};
        int w = i ? rows : dim;
        int count;
        if (!(std::cin >> count) || count < 1) {
            return 2;
        }
        for (int j = 0; j < count; ++j) {
            size_t offset;
            std::cin >> offset;
            auto raw = read(offset);
            collect(raw, w, classes(raw, w), g_sc, &g_mc);
        }
        blobs[i] = freeze();
        std::cout << blobs[i].size() << (i ? '\n' : ' ');
    }
    size_t a, b;
    while (std::cin >> a >> b) {
        mat up_enc, up_dec;
        for (int i : {0, 1}) {
            int w = i ? rows : dim;
            auto raw = read(i ? b : a);
            if (mode & 16) {
                // Null control: independent signs, identical magnitude and scale planes.
                std::mt19937 rng(uint32_t((i ? b : a) / 17));
                for (int j = 0; j < blocks; ++j) {
                    for (int k = 1; k <= 16; ++k) {
                        raw[j * 17 + k] ^= rng() & 0x88;
                    }
                }
            }
            load(blobs[i]);
            triple beta;
            size_t old;
            auto t0 = timer::now();
            bytes dst = encode(raw, w, up_enc, mode, beta, old);
            auto t1 = timer::now();
            load(blobs[i]);
            auto result = decode(dst, up_dec);
            auto t2 = timer::now();
            if (result != raw) {
                std::cerr << "mismatch at " << (i ? b : a) << '\n';
                return 3;
            }
            std::cout << old << ' ' << dst.size() + 16 << ' ' << (get(dst, 28) ? get(dst, 28) : weights / 8) << ' '
                      << std::chrono::duration<double>(t1 - t0).count() << ' ' << std::chrono::duration<double>(t2 - t1).count()
                      << ' ' << beta[0] << ' ' << beta[1] << ' ' << beta[2] << std::endl;
        }
    }
}
