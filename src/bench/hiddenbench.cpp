// Hidden + wide-FoV layers (QUASAR layers 1-4): CPU decode and server zstd, timed on the payloads the server sent
// (2026-12-08). Built from quasar_client_decode_20261206/decbench.cpp (visible layer), same zstd settings and pool.
//   hiddenbench <frames dir> <out.csv> [encode]
// <frames dir>/frame_NNNNNN/ holds quads{1..4}.bin.zstd and depthOffsets{1..4}.bin.zstd (QUASAR's own files, export
// of quest2_replay_20261204) and, optionally, codes{1..4}.u16.zst (the same layer as a 10-bit depth image, zstd -3).
// Client (as QUASARReceiver: every stream of the frame decompressed in parallel on a 4-thread BS::thread_pool, one
// ZSTD_DCtx per stream): wall time of the 8 quad/offset streams; one after the other (sum); and, if present, the 4
// depth-image streams the same two ways.
// Server, desktop only (encode): each decoded quad/offset stream compressed again with ZSTDCodec's settings (level 3,
// dfast), layer by layer: the layer's two streams in parallel on the pool, then the next layer (as the streamer
// does); all 8 one after the other; and all 8 at once on the pool. same_bytes = every re-compressed size equals the size that was sent.
// Two passes over all frames; the second is reported.
#include <BS_thread_pool/BS_thread_pool.hpp>
#include <zstd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static size_t decode(ZSTD_DCtx* ctx, const std::vector<char>& in, std::vector<char>& out) {
    if (in.empty()) { out.clear(); return 0; }
    const unsigned long long fs = ZSTD_getFrameContentSize(in.data(), in.size());
    if (fs == ZSTD_CONTENTSIZE_ERROR || fs == ZSTD_CONTENTSIZE_UNKNOWN) throw std::runtime_error("bad zstd frame");
    out.resize(static_cast<size_t>(fs));
    const size_t r = ZSTD_decompressDCtx(ctx, out.data(), out.size(), in.data(), in.size());
    if (ZSTD_isError(r)) throw std::runtime_error(ZSTD_getErrorName(r));
    return r;
}

static bool readFile(const std::string& p, std::vector<char>& v) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    v.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: hiddenbench framesdir out.csv [encode]\n"); return 2; }
    const std::string dir = argv[1];
    const bool doEncode = argc > 3 && std::string(argv[3]) == "encode";
    std::vector<std::string> names;
    if (DIR* d = opendir(dir.c_str())) { while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.rfind("frame_", 0) == 0) names.push_back(n); } closedir(d); }
    std::sort(names.begin(), names.end());
    // per frame: 8 quad/offset streams (j = 2*(layer-1) + {0 quads, 1 offsets}), 4 depth-image streams (optional)
    std::vector<std::vector<std::vector<char>>> qs(names.size(), std::vector<std::vector<char>>(8));
    std::vector<std::vector<std::vector<char>>> cs(names.size(), std::vector<std::vector<char>>(4));
    std::vector<bool> hasCodes(names.size(), true);
    for (size_t i = 0; i < names.size(); i++) {
        for (int l = 1; l <= 4; l++) {
            const std::string b = dir + "/" + names[i] + "/";
            if (!readFile(b + "quads" + std::to_string(l) + ".bin.zstd", qs[i][2 * (l - 1)]) ||
                !readFile(b + "depthOffsets" + std::to_string(l) + ".bin.zstd", qs[i][2 * (l - 1) + 1])) {
                fprintf(stderr, "%s: missing layer %d\n", names[i].c_str(), l); return 3;
            }
            if (!readFile(b + "codes" + std::to_string(l) + ".u16.zst", cs[i][l - 1])) hasCodes[i] = false;
        }
    }
    BS::thread_pool<> pool(4);
    ZSTD_DCtx* ctx[8]; for (auto& c : ctx) c = ZSTD_createDCtx();
    ZSTD_CCtx* cct[8]; for (auto& c : cct) { c = ZSTD_createCCtx(); ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3);
                                             ZSTD_CCtx_setParameter(c, ZSTD_c_strategy, ZSTD_dfast); }
    std::vector<char> out[8], enc[8];
    FILE* o = fopen(argv[2], "w");
    fprintf(o, "frame,quad_bytes,quad_raw_bytes,quad_dec_parallel_ms,quad_dec_serial_ms,codes_bytes,codes_raw_bytes,"
               "codes_dec_parallel_ms,codes_dec_serial_ms,quad_enc_by_layer_ms,quad_enc_serial_ms,quad_enc_all_parallel_ms,same_bytes\n");
    for (int pass = 0; pass < 2; pass++) {
        double sQ = 0, sC = 0, sE = 0; size_t nC = 0;
        for (size_t i = 0; i < names.size(); i++) {
            size_t qb = 0; for (auto& s : qs[i]) qb += s.size();
            double t = nowMs();
            std::vector<std::future<size_t>> fu;
            for (int j = 0; j < 8; j++) fu.push_back(pool.submit_task([&, i, j]() { return decode(ctx[j], qs[i][j], out[j]); }));
            size_t qraw = 0; for (auto& f : fu) qraw += f.get();
            const double qPar = nowMs() - t;
            t = nowMs(); for (int j = 0; j < 8; j++) decode(ctx[j], qs[i][j], out[j]); const double qSer = nowMs() - t;
            double cPar = -1, cSer = -1; size_t cb = 0, craw = 0;
            std::vector<char> cout_[4];
            if (hasCodes[i]) {
                for (auto& s : cs[i]) cb += s.size();
                t = nowMs(); std::vector<std::future<size_t>> fc;
                for (int l = 0; l < 4; l++) fc.push_back(pool.submit_task([&, i, l]() { return decode(ctx[l], cs[i][l], cout_[l]); }));
                for (auto& f : fc) craw += f.get();
                cPar = nowMs() - t;
                t = nowMs(); for (int l = 0; l < 4; l++) decode(ctx[l], cs[i][l], cout_[l]); cSer = nowMs() - t;
                // the quad streams must be decoded again for the encoder below (ctx reuse does not touch out[])
            }
            double eLay = -1, eSer = -1, eAll = -1; int same = -1;
            if (doEncode && pass == 1) {
                auto encOne = [&](int j) {
                    enc[j].resize(ZSTD_compressBound(out[j].size()));
                    const size_t r = ZSTD_compress2(cct[j], enc[j].data(), enc[j].size(), out[j].data(), out[j].size());
                    if (ZSTD_isError(r)) throw std::runtime_error(ZSTD_getErrorName(r));
                    enc[j].resize(r); return r; };
                t = nowMs();
                for (int l = 0; l < 4; l++) {
                    auto a = pool.submit_task([&, l]() { return encOne(2 * l); });
                    auto b = pool.submit_task([&, l]() { return encOne(2 * l + 1); });
                    a.get(); b.get();
                }
                eLay = nowMs() - t;
                t = nowMs(); for (int j = 0; j < 8; j++) encOne(j); eSer = nowMs() - t;
                // all 8 streams of the four layers at once on the same 4-thread pool (layers not waited for one by one)
                t = nowMs(); { std::vector<std::future<size_t>> fa; for (int j = 0; j < 8; j++) fa.push_back(pool.submit_task([&, j]() { return encOne(j); }));
                               for (auto& f : fa) f.get(); } eAll = nowMs() - t;
                same = 1; for (int j = 0; j < 8; j++) if (enc[j].size() != qs[i][j].size()) same = 0;
            }
            if (pass == 1) {
                sQ += qPar; if (cPar >= 0) { sC += cPar; nC++; } if (eLay >= 0) sE += eLay;
                fprintf(o, "%s,%zu,%zu,%.4f,%.4f,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n", names[i].c_str(), qb, qraw, qPar, qSer,
                        cb, craw, cPar, cSer, eLay, eSer, eAll, same);
            }
        }
        if (pass == 1) printf("frames %zu: quads decode %.3f ms, codes decode %.3f ms (%zu frames), quads encode by layer %.3f ms\n",
                              names.size(), sQ / names.size(), nC ? sC / nC : -1.0, nC, doEncode ? sE / names.size() : -1.0);
    }
    fclose(o);
    for (auto& c : ctx) ZSTD_freeDCtx(c);
    for (auto& c : cct) ZSTD_freeCCtx(c);
    return 0;
}
