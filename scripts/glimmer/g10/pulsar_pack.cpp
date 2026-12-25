// Pulsar-IQ3 lossless packer/verifier for Muse Glimmer IQ3_XXS tensors.
// Layout per tensor: tiles of 32 rows x 1 block-column (256 weights).
//   tile = u16 grid_bitlen[32] | aux[32][34] (fp16 d + 8x aux32) | grid Huffman payload (rows concatenated, LSB-first)
// Grids use a global canonical Huffman code (max 12 bits) built from corpus counts.
// Byte-exact: decode reconstructs every original 98-byte IQ3_XXS block.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <queue>
#include <algorithm>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "gguf.h"

static void die(const char * m) { fprintf(stderr, "%s\n", m); exit(1); }

struct HuffNode { uint64_t w; int sym = -1, l = -1, r = -1; };
static std::vector<int> package_merge_lengths(const std::vector<uint64_t> & counts, int lmax) {
    const int n = counts.size();
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) w[i] = (double) counts[order[n - 1 - i]];
    struct Node { double wt; int a, b; };
    std::vector<std::vector<Node>> rows(lmax);
    for (int i = 0; i < n; ++i) rows[0].push_back({w[i], i, -1});
    for (int r = 1; r < lmax; ++r) {
        const auto & prev = rows[r - 1];
        size_t p = 0; int s = 0;
        while (s < n || p + 1 < prev.size()) {
            double ps = p + 1 < prev.size() ? prev[p].wt + prev[p + 1].wt : 1e300;
            double ss = s < n ? w[s] : 1e300;
            if (ss <= ps) rows[r].push_back({ss, s++, -1});
            else { rows[r].push_back({ps, (int)p, (int)p + 1}); p += 2; }
        }
    }
    std::vector<int> len_asc(n, 0);
    std::vector<std::pair<int,int>> st;
    for (int i = 0; i < 2 * n - 2; ++i) st.push_back({lmax - 1, i});
    while (!st.empty()) {
        auto [r, idx] = st.back(); st.pop_back();
        const Node & nd = rows[r][idx];
        if (nd.b < 0) len_asc[nd.a]++;
        else { st.push_back({r - 1, nd.a}); st.push_back({r - 1, nd.b}); }
    }
    std::vector<int> lens(n, 0);
    for (int i = 0; i < n; ++i) lens[order[n - 1 - i]] = len_asc[i];
    return lens;
}

struct Canon { uint32_t code[256]; int len[256]; };
static Canon make_canon(const std::vector<int> & lens) {
    Canon c{}; int maxl = 0;
    for (int l : lens) maxl = std::max(maxl, l);
    std::vector<int> bl(maxl + 1, 0);
    for (int l : lens) if (l) bl[l]++;
    std::vector<uint32_t> next(maxl + 1, 0);
    uint32_t code = 0;
    for (int bits = 1; bits <= maxl; ++bits) { code = (code + bl[bits - 1]) << 1; next[bits] = code; }
    for (int s = 0; s < 256; ++s) { c.len[s] = lens[s]; if (lens[s]) c.code[s] = next[lens[s]]++; }
    return c;
}
// reverse bits of code (LSB-first emission)
static uint32_t brev(uint32_t v, int len) { uint32_t r = 0; for (int i = 0; i < len; ++i) { r = (r << 1) | (v & 1); v >>= 1; } return r; }

struct TensorInfo { std::string name; int rows = 0, k = 0; uint64_t offset = 0, size = 0; int type = -1; };

static std::vector<TensorInfo> list_iq3(gguf_context * ctx, const uint8_t * base) {
    std::vector<TensorInfo> out;
    const int64_t n = gguf_get_n_tensors(ctx);
    const size_t data_off = gguf_get_data_offset(ctx);
    for (int64_t i = 0; i < n; ++i) {
        auto type = gguf_get_tensor_type(ctx, i);
        if (type != GGML_TYPE_IQ3_XXS) continue;
        TensorInfo t;
        t.name = gguf_get_tensor_name(ctx, i);
        const int64_t * shape = gguf_get_tensor_ne(ctx, i);
        t.k = (int) shape[0]; t.rows = (int) shape[1]; t.type = (int) type;
        t.offset = data_off + gguf_get_tensor_offset(ctx, i);
        t.size = gguf_get_tensor_size(ctx, i);
        (void) base;
        out.push_back(t);
    }
    return out;
}

static void write_all(FILE * f, const void * p, size_t n) { if (n && fwrite(p, 1, n, f) != n) die("write failed"); }

int main(int argc, char ** argv) {
    if (argc < 4 || (strcmp(argv[1], "pack") && strcmp(argv[1], "verify"))) {
        fprintf(stderr, "usage: %s pack|verify in.gguf out.pulsar [--max-tensors N] [--tensor NAME]\n", argv[0]);
        return 2;
    }
    const bool pack = !strcmp(argv[1], "pack");
    const char * in_path = argv[2], * out_path = argv[3];
    int max_tensors = -1; std::string only;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--max-tensors") && i + 1 < argc) max_tensors = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) only = argv[++i];
    }
    int fd = open(in_path, O_RDONLY);
    if (fd < 0) die("open input");
    struct stat st{}; if (fstat(fd, &st)) die("stat");
    const uint8_t * base = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) die("mmap");
    gguf_context * ctx = gguf_init_from_file(in_path, {true, nullptr});
    if (!ctx) die("gguf init");
    auto tensors = list_iq3(ctx, base);
    if (!only.empty()) tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [&](const TensorInfo & t) { return t.name != only; }), tensors.end());
    if (max_tensors >= 0 && (int) tensors.size() > max_tensors) tensors.resize(max_tensors);
    fprintf(stderr, "iq3 tensors selected: %zu\n", tensors.size());

    if (pack) {
        // pass 1: grid counts over selected tensors
        std::vector<uint64_t> counts(256, 0);
        for (auto & t : tensors) {
            const uint8_t * p = base + t.offset;
            const uint64_t nb = t.size / 98;
            for (uint64_t bidx = 0; bidx < nb; ++bidx)
                for (int j = 0; j < 64; ++j) counts[p[bidx * 98 + 2 + j]]++;
        }
        for (int i = 0; i < 256; ++i) if (!counts[i]) counts[i] = 1;
        auto lens = package_merge_lengths(counts, 12);
        Canon canon = make_canon(lens);
        uint32_t rcode[256]; int rlen[256];
        double avg = 0; uint64_t tot = 0;
        for (int s = 0; s < 256; ++s) { rcode[s] = brev(canon.code[s], canon.len[s]); rlen[s] = canon.len[s]; avg += (double)counts[s] * canon.len[s]; tot += counts[s]; }
        if (tot) avg /= tot;
        fprintf(stderr, "grid huffman avg bits %.4f (entropy-bound ~7.71-7.79)\n", avg);

        FILE * f = fopen(out_path, "wb");
        if (!f) die("open output");
        // placeholder header+directory written after payload sizes known: write payload first to temp offsets? simpler: two-pass sizes computed in memory per tensor then directory, then payloads.
        // Compute compressed size per tensor first (encode lengths only).
        struct Dir { TensorInfo t; uint64_t comp = 0; };
        std::vector<Dir> dirs;
        for (auto & t : tensors) {
            const uint8_t * p = base + t.offset;
            const int nb_row = t.k / 256;
            uint64_t comp = 0;
            for (int r0 = 0; r0 < t.rows; r0 += 32) {
                comp += 64 + 32 * 34 * nb_row;
                uint64_t tile_bits = 0;
                for (int r = r0; r < std::min(r0 + 32, t.rows); ++r)
                    for (int b = 0; b < nb_row; ++b) {
                        const uint8_t * blk = p + (size_t(r) * nb_row + b) * 98;
                        for (int j = 0; j < 64; ++j) tile_bits += (uint64_t) canon.len[blk[2 + j]];
                    }
                comp += ((tile_bits + 31) / 32) * 4;
                comp = (comp + 7) & ~uint64_t(7);
            }
            dirs.push_back({t, comp});
        }
        // header
        char magic[8] = {'P','U','L','S','A','R','1','0'};
        write_all(f, magic, 8);
        uint32_t ver = 1, nt = dirs.size();
        write_all(f, &ver, 4); write_all(f, &nt, 4);
        for (int s = 0; s < 256; ++s) { uint8_t l = (uint8_t) canon.len[s]; write_all(f, &l, 1); }
        uint64_t payload_off = 16 + 256 + [&] { uint64_t s = 0; for (auto & d : dirs) s += 2 + d.t.name.size() + 4 + 4 + 8 + 8 + 8; return s; }();
        payload_off = (payload_off + 7) & ~uint64_t(7);
        for (auto & d : dirs) {
            uint16_t nl = d.t.name.size(); write_all(f, &nl, 2);
            write_all(f, d.t.name.data(), nl);
            uint32_t rows = d.t.rows, kk = d.t.k;
            write_all(f, &rows, 4); write_all(f, &kk, 4);
            write_all(f, &d.t.size, 8); write_all(f, &d.comp, 8); write_all(f, &payload_off, 8);
            payload_off += d.comp;
        }
        { uint64_t target = dirs.empty() ? ftell(f) : ([&] { uint64_t s2 = 0; for (auto & d : dirs) s2 += 2 + d.t.name.size() + 4 + 4 + 8 + 8 + 8; s2 += 16 + 256; return (s2 + 7) & ~uint64_t(7); }());
          uint64_t fpos = ftell(f); static const uint8_t zeros[8] = {}; while (fpos < target) { write_all(f, zeros, 1); ++fpos; } }
        // payloads
        uint64_t total_raw = 0, total_comp = 0, total_elems = 0;
        std::vector<uint8_t> tilebuf;
        for (auto & d : dirs) {
            const TensorInfo & t = d.t;
            const uint8_t * p = base + t.offset;
            const int nb_row = t.k / 256;
            uint64_t start = ftell(f);
            for (int r0 = 0; r0 < t.rows; r0 += 32) {
                uint16_t bitlen[32] = {};
                // Encode all rows of the tile into one bit-contiguous LSB-first stream.
                // bitlen[ri] = bits for row ri over the whole row segment (nb_row blocks).
                std::vector<uint32_t> words;
                uint64_t cur = 0; int nbits = 0;
                for (int ri = 0; ri < 32; ++ri) {
                    int r = r0 + ri;
                    if (r >= t.rows) continue;
                    int total = 0;
                    for (int b = 0; b < nb_row; ++b) {
                        const uint8_t * blk = p + (size_t(r) * nb_row + b) * 98;
                        for (int j = 0; j < 64; ++j) {
                            uint8_t sym = blk[2 + j];
                            cur |= uint64_t(rcode[sym]) << nbits; nbits += rlen[sym]; total += rlen[sym];
                            while (nbits >= 32) { words.push_back((uint32_t) cur); cur >>= 32; nbits -= 32; }
                        }
                    }
                    if (total > 65535) { fprintf(stderr, "bitlen overflow %s\n", t.name.c_str()); exit(1); }
                    bitlen[ri] = (uint16_t) total;
                }
                if (nbits) words.push_back(cur);
                if (false) {}
                write_all(f, bitlen, 64);
                // aux per row per block? For kernel row-segment decode, aux stored per row: [block][34] contiguous per row
                for (int ri = 0; ri < 32; ++ri) {
                    int r = r0 + ri;
                    uint8_t auxbuf[34 * 256];
                    memset(auxbuf, 0, sizeof(auxbuf));
                    if (r < t.rows) {
                        for (int b = 0; b < nb_row; ++b) {
                            const uint8_t * blk = p + (size_t(r) * nb_row + b) * 98;
                            memcpy(auxbuf + b * 34, blk, 2);
                            memcpy(auxbuf + b * 34 + 2, blk + 66, 32);
                        }
                    }
                    write_all(f, auxbuf, 34 * nb_row);
                }
                write_all(f, words.data(), words.size() * 4);
                // pad tile to 8 relative to tensor payload start
                uint64_t fpos = ftell(f);
                uint64_t pad = (8 - ((fpos - start) & 7)) & 7;
                static const uint8_t zeros[8] = {};
                if (pad) write_all(f, zeros, pad);
            }
            uint64_t comp = ftell(f) - start;
            if (comp != d.comp) { fprintf(stderr, "size mismatch %s comp %llu dir %llu (bitlen u16 overflow if nb_row large)\n", t.name.c_str(), (unsigned long long)comp, (unsigned long long)d.comp); }
            total_raw += t.size; total_comp += comp; total_elems += (uint64_t) t.rows * t.k;
            fprintf(stderr, "packed %s raw=%llu comp=%llu bpw=%.4f\n", t.name.c_str(), (unsigned long long)t.size, (unsigned long long)comp, comp * 8.0 / ((double)t.rows * t.k));
        }
        fclose(f);
        fprintf(stderr, "TOTAL raw=%llu comp=%llu eff_bpw=%.4f (raw iq3 3.0625) saving_mib=%.2f\n",
                (unsigned long long)total_raw, (unsigned long long)total_comp,
                total_comp * 8.0 / (double) total_elems, (total_raw - (long long)total_comp) / 1048576.0);
        return 0;
    }

    // verify
    FILE * f = fopen(out_path, "rb");
    if (!f) die("open pulsar");
    char magic[8]; if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "PULSAR10", 8)) die("bad magic");
    uint32_t ver = 0, nt = 0;
    if (fread(&ver, 4, 1, f) != 1 || fread(&nt, 4, 1, f) != 1) die("header");
    uint8_t lens8[256]; if (fread(lens8, 1, 256, f) != 256) die("lens");
    std::vector<int> lens(256);
    for (int s = 0; s < 256; ++s) lens[s] = lens8[s];
    Canon canon = make_canon(lens);
    // decode LUT (12-bit peek, codes matched MSB-style as stored canonical)
    struct LUT { uint16_t sym; uint8_t len; };
    std::vector<LUT> lut(4096, {0, 0});
    for (int s = 0; s < 256; ++s) if (canon.len[s]) {
        int shift = 12 - canon.len[s];
        for (uint32_t i = canon.code[s] << shift; i < ((canon.code[s] + 1) << shift) && i < 4096; ++i) lut[i] = {(uint16_t) s, (uint8_t) canon.len[s]};
    }
    struct Dir { TensorInfo t; uint64_t comp = 0, off = 0; };
    std::vector<Dir> dirs;
    for (uint32_t i = 0; i < nt; ++i) {
        uint16_t nl; if (fread(&nl, 2, 1, f) != 1) die("dir");
        std::string name(nl, 0); if (fread(name.data(), 1, nl, f) != nl) die("dir name");
        Dir d; d.t.name = name;
        uint32_t rows, kk; if (fread(&rows, 4, 1, f) != 1 || fread(&kk, 4, 1, f) != 1) die("dir shape");
        d.t.rows = rows; d.t.k = kk;
        if (fread(&d.t.size, 8, 1, f) != 1 || fread(&d.comp, 8, 1, f) != 1 || fread(&d.off, 8, 1, f) != 1) die("dir sizes");
        dirs.push_back(d);
    }
    uint64_t total_raw = 0, total_comp = 0, total_elems = 0, mismatches = 0, bytes_checked = 0;
    std::vector<uint8_t> payload;
    for (auto & d : dirs) {
        const TensorInfo * orig = nullptr;
        for (auto & t : tensors) if (t.name == d.t.name) { orig = &t; break; }
        if (!orig) { fprintf(stderr, "verify: tensor not in gguf %s\n", d.t.name.c_str()); mismatches++; continue; }
        payload.resize(d.comp);
        if (fseek(f, (long) d.off, SEEK_SET) || fread(payload.data(), 1, d.comp, f) != d.comp) die("payload read");
        const uint8_t * p = base + orig->offset;
        const int nb_row = d.t.k / 256;
        size_t cursor = 0;
        std::vector<uint8_t> recon(98);
        for (int r0 = 0; r0 < d.t.rows; r0 += 32) {
            uint16_t bitlen[32];
            memcpy(bitlen, payload.data() + cursor, 64); cursor += 64;
            const uint8_t * auxp = payload.data() + cursor; cursor += 32 * 34 * nb_row;
            const uint8_t * gridp = payload.data() + cursor;
            uint32_t bitpos_of_row[32]; uint32_t acc = 0;
            for (int ri = 0; ri < 32; ++ri) { bitpos_of_row[ri] = acc; acc += bitlen[ri]; }
            cursor += (acc + 7) / 8;
            cursor = (cursor + 7) & ~size_t(7);
            for (int ri = 0; ri < 32; ++ri) {
                int r = r0 + ri;
                if (r >= d.t.rows) continue;
                // bit reader over gridp starting bitpos_of_row[ri], LSB-first words; canonical codes were emitted bit-reversed so stream MSB peek needs bit reversal per word? Encoder emitted rcode (bit-reversed canonical) LSB-first into words. Decoder: read bits LSB-first, accumulate into MSB-style code by shifting left per bit and match lengths incrementally.
                uint32_t bitpos = bitpos_of_row[ri];
                // incremental canonical decode
                std::vector<uint8_t> grids;
                grids.reserve(64 * nb_row);
                uint32_t code = 0; int clen = 0;
                // build (len,code)->sym map via lut on accumulated msb code peeked from a bit buffer
                uint32_t bitbuf = 0; int bitcnt = 0;
                {
                    const int skip = bitpos & 7;
                    if (skip) {
                        size_t gi = bitpos >> 3;
                        int byte = (gi < d.comp - size_t(gridp - payload.data())) ? gridp[gi] : 0;
                        bitbuf = (uint32_t) byte >> skip;
                        bitcnt = 8 - skip;
                        bitpos += 8;
                    }
                }
                auto refill = [&]() {
                    while (bitcnt <= 24) {
                        size_t gi = bitpos >> 3;
                        int byte = (gi < d.comp - size_t(gridp - payload.data())) ? gridp[gi] : 0;
                        bitbuf |= (uint32_t) byte << bitcnt;
                        bitcnt += 8; bitpos += 8;
                    }
                };
                // NOTE stream bits are LSB-first emission of bit-reversed codes; peeked integer's low bits are code bits in reverse order. To use LUT(msb canonical), reverse 12 bits of peek.
                auto peek12rev = [&]() -> uint32_t {
                    refill();
                    uint32_t v = bitbuf & 4095;
                    uint32_t r = 0; for (int i = 0; i < 12; ++i) { r = (r << 1) | (v & 1); v >>= 1; }
                    return r;
                };
                for (int idx = 0; idx < 64 * nb_row; ++idx) {
                    uint32_t key = peek12rev();
                    auto e = lut[key];
                    if (!e.len) { fprintf(stderr, "verify: bad huff code %s row %d idx %d\n", d.t.name.c_str(), r, idx); mismatches++; break; }
                    grids.push_back((uint8_t) e.sym);
                    // consume e.len bits
                    bitbuf >>= e.len; bitcnt -= e.len;
                    (void) code; (void) clen;
                }
                if ((int) grids.size() != 64 * nb_row) {
                    fprintf(stderr, "verify: short grid decode %s row %d got %zu want %d\n", d.t.name.c_str(), r, grids.size(), 64 * nb_row);
                    mismatches += nb_row;
                    continue;
                }
                for (int b = 0; b < nb_row; ++b) {
                    const uint8_t * blk = p + (size_t(r) * nb_row + b) * 98;
                    const uint8_t * auxrow = auxp + ri * 34 * nb_row + b * 34;
                    memcpy(recon.data(), auxrow, 2);
                    memcpy(recon.data() + 2, &grids[b * 64], 64);
                    memcpy(recon.data() + 66, auxrow + 2, 32);
                    bytes_checked += 98;
                    if (memcmp(recon.data(), blk, 98)) {
                        if (mismatches < 3) {
                            fprintf(stderr, "MISMATCH %s row %d block %d diffpos:", d.t.name.c_str(), r, b);
                            for (int i2 = 0; i2 < 98; ++i2) if (recon[i2] != blk[i2]) fprintf(stderr, " %d(%02x/%02x)", i2, recon[i2], blk[i2]);
                            fprintf(stderr, "\n");
                        }
                        ++mismatches;
                    }
                }
            }
        }
        total_raw += d.t.size; total_comp += d.comp; total_elems += (uint64_t) d.t.rows * d.t.k;
        fprintf(stderr, "verified %s raw=%llu comp=%llu bpw=%.4f\n", d.t.name.c_str(), (unsigned long long)d.t.size, (unsigned long long)d.comp, d.comp * 8.0 / ((double)d.t.rows * d.t.k));
    }
    fprintf(stderr, "VERIFY mismatches=%llu bytes_checked=%llu TOTAL eff_bpw=%.4f raw=%llu comp=%llu\n",
            (unsigned long long)mismatches, (unsigned long long)bytes_checked,
            total_comp * 8.0 / (double) total_elems, (unsigned long long)total_raw, (unsigned long long)total_comp);
    return mismatches ? 1 : 0;
}
