// QUASAR client decode of the visible layer, timed offline on the payloads the server sent (2026-12-06).
//   decbench <payload dir> <out.csv> [encode]
// Input: <dir>/visible_<NNNNNN>_<ref|res>.bin, each the serialized layer-0 payload (QUASAR_DUMP_VISIBLE_PAYLOAD_DIR):
// ref = ReferenceFrame {u32 quadsSize, u32 offsetsSize} + quads.zstd + offsets.zstd;
// res = ResidualFrame {u32 x4} + updatedQuads, updatedOffsets, revealedQuads, revealedOffsets (each zstd).
// Decode as QUASARReceiver does: one persistent ZSTD_DCtx per stream, ZSTD_getFrameContentSize -> resize ->
// ZSTD_decompressDCtx; the streams of a frame decompressed in parallel on a 4-thread BS::thread_pool (wall time),
// and once more one after the other on one thread (sum). zstd and the pool are the client's own (third_party).
// Two passes over all frames; the second is reported (warm code, cold data per frame).
// Server side, on the desktop only: each decoded stream is compressed again as the server does (ZSTDCodec defaults:
// level 3, strategy dfast, no workers; streams in parallel on the pool, and one after the other), alone on an idle
// machine; same_bytes = the re-compressed size equals the size that was sent (parameters reproduce the server's).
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

struct Stream { const char* p; size_t n; };

static size_t decode(ZSTD_DCtx* ctx, const Stream& s, std::vector<char>& out) {
    if (s.n == 0) { out.clear(); return 0; }
    const unsigned long long fs = ZSTD_getFrameContentSize(s.p, s.n);
    if (fs == ZSTD_CONTENTSIZE_ERROR) throw std::runtime_error("not a zstd frame");
    if (fs != ZSTD_CONTENTSIZE_UNKNOWN) out.resize(static_cast<size_t>(fs));
    const size_t r = ZSTD_decompressDCtx(ctx, out.data(), out.size(), s.p, s.n);
    if (ZSTD_isError(r)) throw std::runtime_error(ZSTD_getErrorName(r));
    out.resize(r); return r;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: decbench dir out.csv\n"); return 2; }
    std::vector<std::string> names;
    if (DIR* d = opendir(argv[1])) { while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.rfind("visible_", 0) == 0) names.push_back(n); } closedir(d); }
    std::sort(names.begin(), names.end());
    std::vector<std::vector<char>> data(names.size());
    for (size_t i = 0; i < names.size(); i++) { std::ifstream f(std::string(argv[1]) + "/" + names[i], std::ios::binary); data[i].assign(std::istreambuf_iterator<char>(f), {}); }
    BS::thread_pool<> pool(4);
    ZSTD_DCtx* ctx[4]; for (auto& c : ctx) c = ZSTD_createDCtx();
    ZSTD_CCtx* cct[4]; for (auto& c : cct) { c = ZSTD_createCCtx(); ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3);
                                             ZSTD_CCtx_setParameter(c, ZSTD_c_strategy, ZSTD_dfast); }
    std::vector<char> enc[4];
    const bool doEncode = argc > 3 && std::string(argv[3]) == "encode";
    std::vector<char> out[4];
    FILE* o = fopen(argv[2], "w");
    fprintf(o, "index,file,type,payload_bytes,raw_bytes,parallel_ms,serial_ms,serial_quads_ms,serial_offsets_ms,enc_parallel_ms,enc_serial_ms,same_bytes\n");
    for (int pass = 0; pass < 2; pass++) {
        double sumPar = 0, sumSer = 0;
        for (size_t i = 0; i < names.size(); i++) {
            const bool res = names[i].find("_res") != std::string::npos;
            const auto& b = data[i]; const int k = res ? 4 : 2;
            uint32_t h[4] = {0, 0, 0, 0}; memcpy(h, b.data(), sizeof(uint32_t) * k);
            std::vector<Stream> st; size_t off = sizeof(uint32_t) * k;
            for (int j = 0; j < k; j++) { st.push_back({b.data() + off, h[j]}); off += h[j]; }
            if (off != b.size()) { fprintf(stderr, "%s: size mismatch %zu vs %zu\n", names[i].c_str(), off, b.size()); return 3; }
            double t = nowMs();
            std::vector<std::future<size_t>> fu;
            for (int j = 0; j < k; j++) fu.push_back(pool.submit_task([&, j]() { return decode(ctx[j], st[j], out[j]); }));
            size_t raw = 0; for (auto& f : fu) raw += f.get();
            const double par = nowMs() - t;
            double serQ = 0, serO = 0;   // serial time of the quad streams (even j) and of the depth-offset streams (odd j)
            for (int j = 0; j < k; j++) { const double tj = nowMs(); decode(ctx[j], st[j], out[j]); (j % 2 ? serO : serQ) += nowMs() - tj; }
            const double ser = serQ + serO;
            sumPar += par; sumSer += ser;
            double ePar = -1, eSer = -1; int same = -1;
            if (doEncode && pass == 1) {
                auto encOne = [&](int j) {
                    enc[j].resize(ZSTD_compressBound(out[j].size()));
                    const size_t r = ZSTD_compress2(cct[j], enc[j].data(), enc[j].size(), out[j].data(), out[j].size());
                    if (ZSTD_isError(r)) throw std::runtime_error(ZSTD_getErrorName(r));
                    enc[j].resize(r); return r; };
                t = nowMs(); std::vector<std::future<size_t>> fe;
                for (int j = 0; j < k; j++) fe.push_back(pool.submit_task([&, j]() { return st[j].n ? encOne(j) : size_t(0); }));
                for (auto& f : fe) f.get();
                ePar = nowMs() - t;
                t = nowMs(); for (int j = 0; j < k; j++) if (st[j].n) encOne(j); eSer = nowMs() - t;
                same = 1; for (int j = 0; j < k; j++) if (st[j].n && enc[j].size() != st[j].n) same = 0;
            }
            if (pass == 1) fprintf(o, "%zu,%s,%s,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n", i, names[i].c_str(), res ? "res" : "ref", b.size(), raw, par, ser, serQ, serO, ePar, eSer, same);
        }
        if (pass == 1) printf("frames %zu mean parallel %.3f ms serial %.3f ms\n", names.size(), sumPar / names.size(), sumSer / names.size());
    }
    fclose(o);
    for (auto& c : ctx) ZSTD_freeDCtx(c);
    for (auto& c : cct) ZSTD_freeCCtx(c);
    return 0;
}
