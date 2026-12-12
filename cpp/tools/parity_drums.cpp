// Parity of the C++ drum stage against the PyTorch reference dumps (py/dump_refs_drums.py).
//
//   dettato_parity_drums MODEL.gguf REFS/<fixture> [--device cpu|gpu|N] [--threads N] [--tol X]
//                        [--skip features,nets,e2e]
//                        [--cq-chunk FRAMES]   (the windowed cq branch above 1.5 windows; 0 = one graph)
//                        [--poll P]            (CPU: a persistent ggml threadpool with polling level P, an experiment)
//
// 1. features: the level gain; with Python's 16 kHz signal given, the features against the reference's (each block and
//    the whole, within the tolerance); with our resampler, reported.
// 2. networks on the reference features: the probabilities of every model, each expert's router and their mean.
// 3. hits: decode of (2); the stage on Python's 16 kHz signal (the same hits, a velocity at most one step of its
//    rounding away); transcribe() as shipped (our resampler; agreement reported).
//
// Exit status 0 when every compared tensor is within --tol relative L2 and the hits of (3) agree as said.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <ggml-cpu.h>
#include <ggml.h>

#include "backend.hpp"
#include "common.hpp"
#include "drums/decode.hpp"
#include "drums/drums.hpp"
#include "drums/features.hpp"
#include "drums/nets.hpp"
#include "dsp/resample.hpp"
#include "model_file.hpp"
#include "npy.hpp"

using namespace dtt;

namespace
{
int g_fail = 0;
double g_tol = 1e-4;
bool g_gpu = false;

bool exists(const std::string& p)
{
    std::ifstream f(p);
    return f.good();
}

double relL2(const float* a, const double* ref, size_t n, double* max_abs = nullptr, double* ref_max = nullptr)
{
    double num = 0, den = 0, ma = 0, rm = 0;

    for (size_t i = 0; i < n; i++) {
        const double d = a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        ma = std::max(ma, std::abs(d));
        rm = std::max(rm, std::abs(ref[i]));
    }

    if (max_abs) {
        *max_abs = ma;
    }

    if (ref_max) {
        *ref_max = rm;
    }

    return std::sqrt(num / std::max(den, 1e-30));
}

/** One tensor against its reference: relative L2 within the tolerance. */
void report(const std::string& name, const std::vector<float>& ours, const npy::Array& ref)
{
    if (ours.size() != ref.size()) {
        std::printf("  %-18s SIZE MISMATCH ours %zu ref %zu\n", name.c_str(), ours.size(), ref.size());
        g_fail++;
        return;
    }

    double ma, rm;
    const double r = relL2(ours.data(), ref.data.data(), ref.size(), &ma, &rm);
    const bool ok = r <= g_tol;
    g_fail += ok ? 0 : 1;
    std::printf("  %-18s rel_l2 %.3e  max_abs %.3e  (ref max %.3e)  %s\n", name.c_str(), r, ma, rm, ok ? "ok" : "FAIL");
}

/**
 * The (T, C) features against the reference's: the three blocks (columns [lo | hi | cq]) and the whole. Both sides are
 * float16 values, so where the float32 values behind them lie on either side of a rounding boundary an element is one
 * float16 step off; how many differ is printed with the whole.
 */
void reportFeatures(const std::vector<float>& ours, const npy::Array& ref, int T, bool required)
{
    const int C = static_cast<int>(ref.shape[1]);

    if (ours.size() != ref.size()) {
        std::printf("  %-18s SIZE MISMATCH ours %zu ref %zu\n", "feats", ours.size(), ref.size());
        g_fail += required ? 1 : 0;
        return;
    }

    auto columns = [&](const char* name, int c0, int c1, bool count) {
        double num = 0, den = 0, ma = 0;
        size_t diff = 0;

        for (int t = 0; t < T; t++) {
            for (int c = c0; c < c1; c++) {
                const size_t i = static_cast<size_t>(t) * C + c;
                const double d = ours[i] - ref.data[i];
                num += d * d;
                den += ref.data[i] * ref.data[i];
                ma = std::max(ma, std::abs(d));
                diff += d != 0.0 ? 1 : 0;
            }
        }

        const double r = std::sqrt(num / std::max(den, 1e-30));
        const bool ok = r <= g_tol;
        g_fail += required && !ok ? 1 : 0;
        std::printf("  %-18s rel_l2 %.3e  max_abs %.3e", name, r, ma);

        if (count) {
            const size_t n = static_cast<size_t>(T) * (c1 - c0);
            std::printf("; %zu of %zu elements differ (%.4f%%)", diff, n, 100.0 * diff / std::max<size_t>(1, n));
        }

        std::printf("  %s\n", required ? (ok ? "ok" : "FAIL") : "(reported)");
    };

    // dettato/drums/features.py: 128 mel bands below 7.8 kHz, 32 above, the rest log-frequency bands
    columns("lo", 0, 128, false);
    columns("hi", 128, 160, false);
    columns("cq", 160, C, false);
    columns("feats", 0, C, true);
}

std::string arg(int argc, char** argv, const char* key, const char* def)
{
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], key) == 0) {
            return argv[i + 1];
        }
    }

    return def;
}

struct RefHits {
    std::vector<double> on, off, vel;
    std::vector<int> pitch;
};

RefHits loadHits(const std::string& dir)
{
    RefHits h;
    const auto on = npy::load(dir + "/hits_onset.npy"), off = npy::load(dir + "/hits_offset.npy"),
               p = npy::load(dir + "/hits_pitch.npy"), v = npy::load(dir + "/hits_velocity.npy");
    h.on = on.data;
    h.off = off.data;
    h.vel = v.data;

    for (double x: p.data) {
        h.pitch.push_back(static_cast<int>(x));
    }

    return h;
}

/** Exact: same list, element for element (onset/offset bit for bit, velocity as float). */
bool compareHits(const std::string& name, const std::vector<DrumHit>& ours, const RefHits& ref, bool required)
{
    size_t exact = 0;
    long first_bad = -1;

    for (size_t i = 0; i < std::min(ours.size(), ref.on.size()); i++) {
        const auto& h = ours[i];

        if (h.onset == ref.on[i] && h.offset == ref.off[i] && h.pitch == ref.pitch[i]
            && h.velocity == static_cast<float>(ref.vel[i])) {
            exact++;
        } else if (first_bad < 0) {
            first_bad = static_cast<long>(i);
        }
    }

    // order-free agreement: (pitch, onset) pairs in common
    std::multimap<std::pair<int, long>, size_t> idx;

    for (size_t i = 0; i < ref.on.size(); i++) {
        idx.emplace(std::make_pair(ref.pitch[i], std::lround(ref.on[i] * 1000)), i);
    }

    size_t common = 0, vel_eq = 0;

    for (const auto& h: ours) {
        auto it = idx.find({h.pitch, std::lround(h.onset * 1000)});

        if (it != idx.end()) {
            common++;
            vel_eq += h.velocity == static_cast<float>(ref.vel[it->second]) ? 1 : 0;
            idx.erase(it);
        }
    }

    const bool ok = exact == ours.size() && exact == ref.on.size();
    const double agree = static_cast<double>(common) / std::max<size_t>(1, std::max(ours.size(), ref.on.size()));

    if (required) {
        g_fail += (g_gpu ? agree >= 0.98 : ok) ? 0 : 1;
    }

    std::printf("  %-18s ours %zu, ref %zu, identical in order %zu; "
                "(pitch, onset) in common %zu (%.2f%% of ref), same velocity %zu  %s\n",
                name.c_str(),
                ours.size(),
                ref.on.size(),
                exact,
                common,
                100.0 * common / std::max<size_t>(1, ref.on.size()),
                vel_eq,
                ok ? "exact"
                   : (required ? (g_gpu ? (agree >= 0.98 ? "ok (GPU: >= 98%)" : "FAIL (GPU: < 98%)") : "MISMATCH")
                               : "(reported)"));

    if (!ok && first_bad >= 0) {
        const auto& h = ours[first_bad];
        std::printf("    first difference at %ld: ours (%.4f, %d, %.3f) ref (%.4f, %d, %.3f)\n",
                    first_bad,
                    h.onset,
                    h.pitch,
                    h.velocity,
                    ref.on[first_bad],
                    ref.pitch[first_bad],
                    ref.vel[first_bad]);
    }

    return ok;
}

/**
 * Hits from our own features (Python's 16 kHz signal given) against the reference. Our float16 features differ from the
 * reference's in ~0.04% of the elements by one float16 step (see reportFeatures), which moves the networks' outputs by
 * ~1e-6: a velocity can then round to the other side of a 3rd-decimal boundary. Required: the same hits in the same
 * order (onset, offset, key), every velocity within one step (0.001) of the reference's.
 */
void compareHitsRounded(const std::string& name, const std::vector<DrumHit>& ours, const RefHits& ref)
{
    bool same_hits = ours.size() == ref.on.size();
    size_t vel_step = 0, vel_bad = 0;

    for (size_t i = 0; same_hits && i < ours.size(); i++) {
        const auto& h = ours[i];

        if (h.onset != ref.on[i] || h.offset != ref.off[i] || h.pitch != ref.pitch[i]) {
            same_hits = false;
            std::printf(
                "    hit %zu differs: ours (%.4f, %d) ref (%.4f, %d)\n", i, h.onset, h.pitch, ref.on[i], ref.pitch[i]);
            break;
        }

        if (h.velocity == static_cast<float>(ref.vel[i])) {
            continue;
        }

        const bool one_step = std::abs(h.velocity - ref.vel[i]) <= 0.0010001;
        vel_step += one_step ? 1 : 0;
        vel_bad += one_step ? 0 : 1;
        std::printf("    hit %zu (%.4f s, key %d): velocity ours %.3f ref %.3f  %s\n",
                    i,
                    h.onset,
                    h.pitch,
                    h.velocity,
                    ref.vel[i],
                    one_step ? "(one step)" : "FAIL");
    }

    const bool ok = same_hits && vel_bad == 0;
    g_fail += ok ? 0 : 1;
    std::printf("  %-18s ours %zu, ref %zu: %s; %zu velocities one step away  %s\n",
                name.c_str(),
                ours.size(),
                ref.on.size(),
                same_hits ? "the same hits in the same order" : "DIFFERENT HITS",
                vel_step,
                ok ? "ok" : "FAIL");
}

void printTiming(const DrumTiming& t, double total)
{
    std::printf(
        "    time: total %.0f ms = embed %.0f + trunk %.0f + cq %.0f + adapter %.0f + host GRU %.0f (+ %.0f other); "
        "compute buffer %.0f MB\n",
        total,
        t.embed,
        t.trunk,
        t.cq,
        t.adapter,
        t.host_gru,
        total - t.embed - t.trunk - t.cq - t.adapter - t.host_gru,
        t.compute_bytes / 1e6);
}

double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s MODEL.gguf REFS/<fixture> [--device cpu|gpu|N] [--threads N] [--tol X] "
                     "[--skip features,nets,e2e]\n",
                     argv[0]);
        return 2;
    }

    const std::string model = argv[1], dir = argv[2];
    const std::string skip = arg(argc, argv, "--skip", "");

    try {
        Backend be(arg(argc, argv, "--device", "cpu"), std::stoi(arg(argc, argv, "--threads", "0")));

        // --poll P: a persistent CPU threadpool with polling level P (0 = workers sleep at barriers), instead of ggml's
        // default per-graph pool (an experiment for the shared Backend: how the CPU backend copes with busy cores)
        ggml_threadpool_t pool = nullptr;

        if (be.isCpu() && arg(argc, argv, "--poll", "")[0] != '\0') {
            ggml_threadpool_params tp = ggml_threadpool_params_default(be.threads());
            tp.poll = static_cast<uint32_t>(std::stoi(arg(argc, argv, "--poll", "0")));
            pool = ggml_threadpool_new(&tp);
            ggml_backend_cpu_set_threadpool(be.get(), pool);
            std::printf("persistent threadpool, poll %u\n", tp.poll);
        }

        // the CPU standard: 1e-4 and exact hits; on a GPU (f16 weights, f16 matmul inputs) 1e-2 and >= 98% of the hits
        g_gpu = !be.isCpu();
        g_tol = std::stod(arg(argc, argv, "--tol", g_gpu ? "1e-2" : "1e-4"));
        std::printf("backend: %s (tolerance %.0e%s)\n",
                    be.name().c_str(),
                    g_tol,
                    g_gpu ? ", hits: >= 98% in common" : ", hits: exact");

        ModelFile mf(model, be.get());
        std::printf("weights: %.1f MB\n", mf.bytes() / 1e6);
        DrumTranscriber dt(mf, be);

        if (arg(argc, argv, "--cq-chunk", "")[0] != '\0') {
            dt.nets().setCqChunk(
                std::stoi(arg(argc, argv, "--cq-chunk", "0"))); // force / disable the windowed cq branch
        }

        std::printf(
            "cq branch: %s\n",
            dt.nets().cqChunk() > 0
                ? format("windows of %d frames above %d frames", dt.nets().cqChunk(), dt.nets().cqChunk() * 3 / 2)
                      .c_str()
                : "one graph");

        const auto x44 = npy::load(dir + "/x44.npy").f32();
        const auto x16ref_d = npy::load(dir + "/x16.npy");
        const auto x16ref = x16ref_d.f32();
        const auto feats_ref = npy::load(dir + "/feats.npy");
        const int Tref = static_cast<int>(feats_ref.shape[0]);
        std::printf("fixture: %s, %.1f s, T %d\n", dir.c_str(), x44.size() / 44100.0, Tref);

        // ---- 1. features
        if (skip.find("features") == std::string::npos) {
            std::printf("features (Python's 16 kHz signal given):\n");
            const double gain = DrumFeatures::levelGain(x44.data(), x44.size());
            const double gref = npy::load(dir + "/gain.npy").data[0];
            const double gd = std::abs(gain - gref) / gref;
            g_fail += gd <= 1e-15 ? 0 : 1;
            std::printf(
                "  %-18s ours %.17g ref %.17g (rel %.2e)  %s\n", "gain", gain, gref, gd, gd <= 1e-15 ? "ok" : "FAIL");

            int T = 0;
            auto t0 = std::chrono::steady_clock::now();
            const auto f = dt.features().compute(x44.data(), x44.size(), T, &x16ref, be.threads());
            const double ms = msSince(t0);

            if (T != Tref) {
                std::printf("  T: ours %d ref %d  FAIL\n", T, Tref);
                g_fail++;
            } else {
                reportFeatures(f, feats_ref, T, true);
            }

            std::printf("    (%.0f ms)\n", ms);

            // the 16 kHz signal the features make themselves: the level-normalised signal through dtt::resample
            std::printf("features (our resampler):\n");
            const float g32 = static_cast<float>(gain);
            std::vector<float> x(x44.size());

            for (size_t i = 0; i < x.size(); i++) {
                x[i] = x44[i] * g32;
            }

            const auto x16 = resample(x.data(), x.size(), 44100, 16000, be.threads());

            if (x16.size() == x16ref.size()) {
                double ma, rm;
                const double r = relL2(x16.data(), x16ref_d.data.data(), x16ref.size(), &ma, &rm);
                std::printf("  %-18s rel_l2 %.3e  max_abs %.3e  (ref max %.3e)  (reported: a soxr stand-in)\n",
                            "x16",
                            r,
                            ma,
                            rm);
            } else {
                std::printf("  x16 length: ours %zu ref %zu  FAIL\n", x16.size(), x16ref.size());
                g_fail++;
            }

            int T2 = 0;
            t0 = std::chrono::steady_clock::now();
            const auto f2 = dt.features().compute(x44.data(), x44.size(), T2, nullptr, be.threads());
            const double ms2 = msSince(t0);

            if (T2 == Tref) {
                reportFeatures(f2, feats_ref, T2, false);
            }

            std::printf("    (%.0f ms; %d threads)\n", ms2, be.threads());
        }

        // ---- 2. networks on the reference features
        DrumProbs P;

        if (skip.find("nets") == std::string::npos) {
            std::printf("networks (reference features):\n");
            DrumTiming tm;
            const auto fr = feats_ref.f32();
            const auto t0 = std::chrono::steady_clock::now();
            P = dt.nets().run(fr.data(), Tref, true, &tm);
            const double ms = msSince(t0);

            for (auto& [k, v]: std::vector<std::pair<std::string, const std::vector<float>*>> {{"kit", &P.kit},
                                                                                               {"kit_vel", &P.kit_vel},
                                                                                               {"drum", &P.drum},
                                                                                               {"timpani", &P.timpani},
                                                                                               {"vel", &P.vel}}) {
                report("P_" + k, *v, npy::load(dir + "/P_" + k + ".npy"));
            }

            // each expert's router: the sigmoid of the reference's logit
            for (size_t i = 0; i < P.routers.size(); i++) {
                const std::string name = format("ex%zu_router", i);

                if (!exists(dir + "/" + name + ".npy")) {
                    continue;
                }

                const double logit = npy::load(dir + "/" + name + ".npy").data[0];
                const double want = static_cast<double>(1.0f / (1.0f + std::exp(-static_cast<float>(logit))));
                const double e = std::abs(P.routers[i] - want);
                g_fail += e <= g_tol ? 0 : 1;
                std::printf("  %-18s ours %.9f ref %.9f (abs %.2e)  %s\n",
                            name.c_str(),
                            P.routers[i],
                            want,
                            e,
                            e <= g_tol ? "ok" : "FAIL");
            }

            const double rref = npy::load(dir + "/P_router.npy").data[0];
            const double rd = std::abs(P.router - rref);
            g_fail += rd <= g_tol ? 0 : 1;
            std::printf("  %-18s ours %.9f ref %.9f (abs %.2e)  %s\n",
                        "P_router",
                        P.router,
                        rref,
                        rd,
                        rd <= g_tol ? "ok" : "FAIL");
            std::printf("    (on the reference features, every model)\n");
            printTiming(tm, ms);
        }

        // ---- 3. hits
        if (skip.find("e2e") == std::string::npos) {
            std::printf("hits:\n");
            const RefHits ref = loadHits(dir);

            if (!P.drum.empty()) {
                std::string m;
                const auto h = dt.decoder().decode(P, m);
                compareHits("decode(P)", h, ref, true);
            }

            {
                // the stage step by step on Python's 16 kHz signal
                int T = 0;
                const auto f = dt.features().compute(x44.data(), x44.size(), T, &x16ref, be.threads());
                const DrumProbs Pf = dt.nets().run(f.data(), T, false);
                std::string m;
                const auto h = dt.decoder().decode(Pf, m);

                if (g_gpu) {
                    compareHits("transcribe(x16 in)", h, ref, true);
                } else {
                    compareHitsRounded("transcribe(x16 in)", h, ref);
                }

                std::printf("    router %.9f -> %s\n", Pf.router, m.c_str());
            }

            {
                // shorter than 0.1 s: no hits, router None (NaN here), as the reference
                DrumInfo i0;
                const auto h0 = dt.transcribe(x44.data(), std::min<size_t>(x44.size(), 4409), &i0);
                const bool ok = h0.empty() && std::isnan(i0.router) && i0.model.empty();
                g_fail += ok ? 0 : 1;
                std::printf("  %-18s %zu hits, router %f, model '%s'  %s\n",
                            "transcribe(<0.1 s)",
                            h0.size(),
                            i0.router,
                            i0.model.c_str(),
                            ok ? "ok" : "FAIL");
            }

            {
                // the pipeline's overload: its own 16 kHz signal of the same audio
                // (here dtt::resample of x44, unscaled)
                const auto a16 = resample(x44.data(), x44.size(), 44100, 16000, be.threads());
                DrumInfo i3;
                const auto t0 = std::chrono::steady_clock::now();
                const auto h3 = dt.transcribe(x44.data(), x44.size(), a16.data(), a16.size(), &i3);
                const double ms = msSince(t0);
                compareHits("transcribe(+16k)", h3, ref, false);
                std::printf(
                    "    router %.6f -> %s  (%.0f ms; the 16 kHz signal given)\n", i3.router, i3.model.c_str(), ms);
            }

            DrumInfo info2;
            const auto t0 = std::chrono::steady_clock::now();
            const auto h2 = dt.transcribe(x44.data(), x44.size(), &info2);
            const double ms = msSince(t0);
            compareHits("transcribe()", h2, ref, false);
            std::printf("    router %.6f -> %s  (%.0f ms)\n", info2.router, info2.model.c_str(), ms);
        }

        if (pool != nullptr) {
            ggml_backend_cpu_set_threadpool(be.get(), nullptr);
            ggml_threadpool_free(pool);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    std::printf(g_fail ? "%d check(s) FAILED\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
