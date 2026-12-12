// Parity of the C++ grouper against the PyTorch reference dumps (py/dump_refs_grouper.py).
//
//   dettato_parity_grouper MODEL.gguf REFS_GROUPER/<fixture> [--device cpu|gpu|N] [--threads N] [--tol X]
//                          [--stages tuning,window,features,predict,decode,e2e,hops,sensitivity]
//                          [--variant f16_exactpcen]
//
// What each step of the stage produces, against the reference (tensors: relative L2 <= --tol; decode: exact), then end
// to end from the audio and the reference input notes (track assignment: adjusted Rand index, names, note counts).
// Exit status 0 when every checked item passes. A stage whose reference files the fixture lacks is skipped, and says
// so.
//
//   tuning       the tuning estimate; our resampler against the reference's retuned audio (reported)
//   window       one window of notes: the front end, the readers' inputs, the network's outputs
//   features     the transcriber's pass on the reference's (retuned) audio into the grouper's store, and the per-note
//                inputs gathered from it
//   predict      the network over the song on the reference features, then the decode and the tracks
//   decode       the decode on the reference predictions
//   e2e          from the audio and the input notes to the tracks, the steps the pipeline runs: an adjusted Rand index
//                of at least 0.95 against the variant's tracks; on the CPU, with the reference's audio, the same tracks
//   hops         (not by default) a pass at hop 0.25 gives the store the same features as the pipeline's hop 0.5
//   sensitivity  (not by default) the decode of the reference predictions with noise added

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "npy.hpp"

#include "backend.hpp"
#include "common.hpp"
#include "dsp/resample.hpp"
#include "grouper/decode.hpp"
#include "grouper/front.hpp"
#include "grouper/grouper.hpp"
#include "grouper/notenet.hpp"
#include "grouper/retune.hpp"
#include "model_file.hpp"
#include "transcriber/transcriber.hpp"

using namespace dtt;
namespace fs = std::filesystem;

namespace
{
int g_fail = 0;
double g_tol = 1e-4;
constexpr double E2E_ARI = 0.95; // end to end: the least adjusted Rand index against the variant's tracks

struct Stat {
    double max_abs = 0, ref_max = 0, rel_l2 = 0;
};

Stat compare(const float* a, const double* ref, size_t n)
{
    Stat s;
    double num = 0, den = 0;

    for (size_t i = 0; i < n; i++) {
        const double d = a[i] - ref[i];
        s.max_abs = std::max(s.max_abs, std::abs(d));
        s.ref_max = std::max(s.ref_max, std::abs(ref[i]));
        num += d * d;
        den += ref[i] * ref[i];
    }

    s.rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    return s;
}

/** Compares the first n values (all if n == 0). tol < 0: report only. */
double report(const std::string& name, const std::vector<float>& ours, const npy::Array& ref, double tol, size_t n = 0)
{
    if (n == 0) {
        if (ours.size() != ref.size()) {
            std::printf("  %-26s SIZE MISMATCH ours %zu ref %zu\n", name.c_str(), ours.size(), ref.size());
            g_fail++;
            return INFINITY;
        }

        n = ref.size();
    }

    if (ours.size() < n || ref.size() < n) {
        std::printf("  %-26s SIZE MISMATCH ours %zu ref %zu (need %zu)\n", name.c_str(), ours.size(), ref.size(), n);
        g_fail++;
        return INFINITY;
    }

    const Stat s = compare(ours.data(), ref.data.data(), n);
    const char* verdict = tol < 0 ? "(report)" : (s.rel_l2 <= tol ? "ok" : "FAIL");

    if (tol >= 0 && s.rel_l2 > tol) {
        g_fail++;
    }

    std::printf("  %-26s rel_l2 %.3e  max_abs %.3e  (ref max %.3e)  %s\n",
                name.c_str(),
                s.rel_l2,
                s.max_abs,
                s.ref_max,
                verdict);
    return s.rel_l2;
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

bool exists(const std::string& p)
{
    return fs::exists(p);
}

double secs(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<int64_t> i64(const npy::Array& a)
{
    return std::vector<int64_t>(a.data.begin(), a.data.end());
}

/** Adjusted Rand index of two labelings (sklearn's adjusted_rand_score). */
double ari(const std::vector<int64_t>& a, const std::vector<int64_t>& b)
{
    const size_t n = a.size();

    if (n != b.size() || n == 0) {
        return NAN;
    }

    std::map<std::pair<int64_t, int64_t>, double> nij;
    std::map<int64_t, double> ai, bj;

    for (size_t i = 0; i < n; i++) {
        nij[{a[i], b[i]}] += 1;
        ai[a[i]] += 1;
        bj[b[i]] += 1;
    }

    auto c2 = [](double x) { return x * (x - 1) / 2; };
    double s = 0, sa = 0, sb = 0;

    for (auto& [k, v]: nij) {
        s += c2(v);
    }

    for (auto& [k, v]: ai) {
        sa += c2(v);
    }

    for (auto& [k, v]: bj) {
        sb += c2(v);
    }

    if ((ai.size() == bj.size() && (ai.size() == 1 || ai.size() == n))) {
        return 1.0;
    }

    const double expct = sa * sb / c2(static_cast<double>(n)), mx = (sa + sb) / 2;
    return mx == expct ? 1.0 : (s - expct) / (mx - expct);
}

/** The share of positions where two labelings agree. */
double sameShare(const std::vector<int64_t>& a, const std::vector<int64_t>& b)
{
    size_t k = 0;

    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        k += a[i] == b[i];
    }

    return static_cast<double>(k) / std::max<size_t>(b.size(), 1);
}

/** Per note (the features' order): the decoded track it is in and that track's instrument, -1 for a note in none. */
struct Labels {
    std::vector<int64_t> track, inst;
};

Labels labelsOf(const NoteGroups& groups, int n)
{
    Labels l;
    l.track.assign(n, -1);
    l.inst.assign(n, -1);

    for (size_t g = 0; g < groups.size(); g++) {
        for (int i: groups[g].second) {
            l.track[i] = static_cast<int64_t>(g);
            l.inst[i] = groups[g].first;
        }
    }

    return l;
}

/** "name count, name count, ..." of tracks. */
std::string trackList(const std::vector<GroupTrack>& t)
{
    std::string s;

    for (const GroupTrack& x: t) {
        s += format("%s%s %zu", s.empty() ? "" : ", ", x.instrument.c_str(), x.notes.size());
    }

    return s;
}

std::string refTrackList(const std::string& dir, const std::vector<std::string>& names)
{
    const auto inst = npy::load(dir + "/inst.npy"), off = npy::load(dir + "/off.npy");
    std::string s;

    for (size_t k = 0; k < inst.size(); k++) {
        s += format("%s%s %lld",
                    s.empty() ? "" : ", ",
                    names[static_cast<size_t>(inst.data[k])].c_str(),
                    static_cast<long long>(off.data[k + 1] - off.data[k]));
    }

    return s;
}

/** Our tracks vs a reference tracks/ dir: same names in order,
 *  same notes (times and pitch; velocity reported apart). */
void compareTracks(const char* what,
                   const std::vector<GroupTrack>& ours,
                   const std::string& dir,
                   const std::vector<std::string>& names,
                   bool must_match)
{
    const auto inst = npy::load(dir + "/inst.npy"), off = npy::load(dir + "/off.npy"),
               notes = npy::load(dir + "/notes.npy");
    bool same = ours.size() == inst.size();
    size_t ntp = 0, nvel = 0, ntot = 0;
    double dt = 0, dvel = 0, svel = 0;

    for (size_t k = 0; same && k < ours.size(); k++) {
        same = names[static_cast<size_t>(inst.data[k])] == ours[k].instrument
               && ours[k].notes.size() == static_cast<size_t>(off.data[k + 1] - off.data[k]);

        for (size_t j = 0; same && j < ours[k].notes.size(); j++) {
            const double* r = notes.data.data() + (static_cast<size_t>(off.data[k]) + j) * 4;
            double d = 0;

            for (int c = 0; c < 3; c++) {
                d = std::max(d, std::abs(ours[k].notes[j][c] - r[c]));
            }

            dt = std::max(dt, d);
            ntp += d <= 1e-9;
            const double dv = std::abs(ours[k].notes[j][3] - r[3]);
            nvel += dv == 0;
            dvel = std::max(dvel, dv);
            svel += dv;
            ntot++;
        }
    }

    const bool ok = same && ntp == ntot && nvel == ntot;

    if (must_match && !ok) {
        g_fail++;
    }

    if (!same) {
        std::printf("  %-26s tracks differ (names / note counts)%s\n", what, must_match ? "  FAIL" : "");
        return;
    }

    std::printf(
        "  %-26s %s: onset/offset/pitch identical %zu/%zu (max diff %.1e s), velocity identical %zu/%zu (mean |d| "
        "%.2f, max %.0f)%s\n",
        what,
        ok ? "identical tracks" : "same tracks, notes differ",
        ntp,
        ntot,
        dt,
        nvel,
        ntot,
        svel / std::max<size_t>(ntot, 1),
        dvel,
        must_match ? (ok ? "  ok" : "  FAIL") : "");
}

struct Fixture {
    std::string dir;
    double r = 1.0;
    std::vector<float> audio, y;
    std::vector<std::array<double, 3>> notes;
};

Fixture loadFixture(const std::string& dir)
{
    Fixture f;
    f.dir = dir;
    f.audio = npy::load(dir + "/audio16k.npy").f32();
    const auto tun = npy::load(dir + "/tuning.npy");
    f.r = tun.data[3];
    f.y = exists(dir + "/retuned.npy") ? npy::load(dir + "/retuned.npy").f32() : f.audio;
    const auto ni = npy::load(dir + "/notes_in.npy");

    for (size_t i = 0; i < ni.shape[0]; i++) {
        f.notes.push_back({ni.data[3 * i], ni.data[3 * i + 1], ni.data[3 * i + 2]});
    }

    return f;
}

/** The reference's per-note inputs (<fixture>/feats). */
GroupFeatures refFeatures(const std::string& fd, bool f32acc)
{
    GroupFeatures g;
    const auto meta = npy::load(fd + "/meta.npy"), feat = npy::load(fd + (f32acc ? "/feat_f32acc.npy" : "/feat.npy")),
               fsc = npy::load(fd + (f32acc ? "/fsc_f32acc.npy" : "/fsc.npy"));
    g.n = static_cast<int>(meta.shape[0]);
    g.meta = meta.f32();
    g.feat.assign(feat.data.begin(), feat.data.end());
    g.fsc = fsc.f32();
    return g;
}

/** Input notes on the retuned audio's time axis. */
std::vector<std::array<double, 3>> onRetuned(const std::vector<std::array<double, 3>>& notes, double r)
{
    std::vector<std::array<double, 3>> out = notes;

    for (auto& q: out) {
        q[0] /= r;
        q[1] /= r;
    }

    return out;
}

/**
 * The per-note inputs as the pipeline makes them: one transcriber pass on y with the grouper's store as its sink, then
 * the gather from the store. seconds: the pass, the gather.
 */
GroupFeatures songFeatures(const Grouper& gr,
                           Transcriber& tr,
                           const std::vector<float>& y,
                           const std::vector<std::array<double, 3>>& notes_y,
                           double hop,
                           double seconds[2])
{
    auto store = gr.makeStoreSink();
    Maps maps2;
    Transcriber::RunOptions ro;
    ro.hop_frac = hop;
    ro.sink = store.get();
    ro.tap_mask = (1u << TapSink::HIDDEN) | (1u << TapSink::STEM);
    ro.sub_maps = &maps2;
    ro.sub_step = 64000;

    auto t0 = std::chrono::steady_clock::now();
    tr.run(y.data(), y.size(), ro);
    seconds[0] = secs(t0);

    t0 = std::chrono::steady_clock::now();
    GroupFeatures f = gr.featuresFromStore(y.data(), y.size(), notes_y, *store, maps2, tr);
    seconds[1] = secs(t0);
    return f;
}

/** Loads Grouper.predict's outputs as py/dump_refs_grouper.py writes them (<fixture>/pred). */
GroupPredictions loadPredictions(const std::string& pd,
                                 std::vector<double>& on,
                                 std::vector<double>& off,
                                 std::vector<double>& pitch)
{
    GroupPredictions P;
    const auto probs = npy::load(pd + "/probs.npy"), emb = npy::load(pd + "/emb.npy"), h = npy::load(pd + "/h.npy");
    P.n = static_cast<int>(probs.shape[0]);
    P.K = static_cast<int>(probs.shape[1]);
    P.E = static_cast<int>(emb.shape[1]);
    P.D = static_cast<int>(h.shape[1]);
    P.W = npy::load(pd + "/W.npy").data[0];
    P.probs = probs.f32();
    P.emb = emb.f32();
    P.h = h.f32();

    const auto t0 = npy::load(pd + "/win_t0.npy");
    const auto woff = i64(npy::load(pd + "/win_off.npy")), sel = i64(npy::load(pd + "/win_sel.npy"));
    const auto we = npy::load(pd + "/win_emb.npy"), wp = npy::load(pd + "/win_probs.npy");

    for (size_t w = 0; w + 1 < woff.size(); w++) {
        GroupWindow g;
        g.t0 = t0.data[w];

        for (int64_t i = woff[w]; i < woff[w + 1]; i++) {
            g.sel.push_back(static_cast<int>(sel[i]));
        }

        g.emb.assign(we.data.begin() + woff[w] * P.E, we.data.begin() + woff[w + 1] * P.E);
        g.probs.assign(wp.data.begin() + woff[w] * P.K, wp.data.begin() + woff[w + 1] * P.K);
        P.wins.push_back(std::move(g));
    }

    on = npy::load(pd + "/notes_on.npy").data;
    off = npy::load(pd + "/notes_off.npy").data;
    pitch = npy::load(pd + "/notes_pitch.npy").data;
    return P;
}

/** Exact comparison of two integer arrays; prints the first difference. Returns 1 on mismatch. */
int compareExact(const char* name, const std::vector<int64_t>& ours, const std::vector<int64_t>& ref)
{
    size_t diff = 0, first = SIZE_MAX;
    const size_t n = std::min(ours.size(), ref.size());

    for (size_t i = 0; i < n; i++) {
        if (ours[i] != ref[i]) {
            diff++;

            if (first == SIZE_MAX) {
                first = i;
            }
        }
    }

    const bool ok = ours.size() == ref.size() && diff == 0;
    std::printf("  %-10s %7zu values  %s", name, ref.size(), ok ? "exact" : "MISMATCH");

    if (!ok) {
        std::printf(" (sizes ours %zu ref %zu, %zu differ", ours.size(), ref.size(), diff);

        if (first != SIZE_MAX) {
            std::printf(", first at %zu: ours %lld ref %lld",
                        first,
                        static_cast<long long>(ours[first]),
                        static_cast<long long>(ref[first]));
        }

        std::printf(")");
    }

    std::printf("\n");
    return ok ? 0 : 1;
}

/**
 * groupDecode on <fixture>/pred with the track head, the credit matrix and the parameters of <fixture>/decode: the
 * tracks, their instruments and their notes must be the reference's. Returns the number of mismatches.
 */
int checkDecode(const std::string& fixture_dir)
{
    const std::string pd = fixture_dir + "/pred", dd = fixture_dir + "/decode";
    std::vector<double> on, off, pitch;
    const GroupPredictions P = loadPredictions(pd, on, off, pitch);

    std::vector<TrackHeadLayer> th;

    for (int i = 0; exists(dd + "/th_w" + std::to_string(i) + ".npy"); i++) {
        const auto w = npy::load(dd + "/th_w" + std::to_string(i) + ".npy"),
                   b = npy::load(dd + "/th_b" + std::to_string(i) + ".npy");
        TrackHeadLayer L;
        L.out = static_cast<int>(w.shape[0]);
        L.in = static_cast<int>(w.shape[1]);
        L.w = w.data;
        L.b = b.data;
        th.push_back(std::move(L));
    }

    const auto credit = npy::load(dd + "/credit.npy").data;
    const auto pv = npy::load(dd + "/params.npy").data;
    GroupDecodeParams prm;
    prm.tau = pv[0];
    prm.tau2 = pv[1];
    prm.lam = pv[2];
    prm.min_notes = static_cast<int>(pv[3]);
    prm.refine = static_cast<int>(pv[4]);
    prm.alpha = pv[5];
    prm.ec = pv[6] != 0;
    prm.merge = pv[7] != 0;
    prm.absorb = pv[8];
    prm.absorb_frac = pv[9];

    std::printf("  %d notes, %zu windows\n", P.n, P.wins.size());
    const NoteGroups groups = groupDecode(P, on, off, pitch, th, prm, credit);
    std::vector<int64_t> gk, goff {0}, gids;

    for (const auto& [k, ids]: groups) {
        gk.push_back(k);
        gids.insert(gids.end(), ids.begin(), ids.end());
        goff.push_back(static_cast<int64_t>(gids.size()));
    }

    int fails = 0;
    fails += compareExact("groups_k", gk, i64(npy::load(dd + "/groups_k.npy")));
    fails += compareExact("groups_off", goff, i64(npy::load(dd + "/groups_off.npy")));
    fails += compareExact("groups_ids", gids, i64(npy::load(dd + "/groups_ids.npy")));
    std::printf("  -> %zu tracks:", groups.size());

    for (const auto& [k, ids]: groups) {
        std::printf(" %d(%zu)", k, ids.size());
    }

    std::printf("  %s\n", fails ? "MISMATCH" : "identical to the reference");
    return fails;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s MODEL.gguf REFS_GROUPER/<fixture> [--device cpu|gpu|N] [--threads N] [--tol X] "
                     "[--stages tuning,window,features,predict,decode,e2e,hops,sensitivity] [--variant NAME]\n",
                     argv[0]);
        return 2;
    }

    const std::string model = argv[1], dir = argv[2];
    g_tol = std::stod(arg(argc, argv, "--tol", "1e-4"));
    const std::string stages_s = arg(argc, argv, "--stages", "tuning,window,features,predict,decode,e2e");
    std::set<std::string> stages;

    for (size_t a = 0, b; a < stages_s.size(); a = b + 1) {
        b = stages_s.find(',', a);

        if (b == std::string::npos) {
            b = stages_s.size();
        }

        stages.insert(stages_s.substr(a, b - a));
    }

    const std::string variant = arg(argc, argv, "--variant", "f16_exactpcen");

    try {
        Backend be(arg(argc, argv, "--device", "cpu"), std::stoi(arg(argc, argv, "--threads", "0")));
        const bool gpu = !be.isCpu();
        std::printf("backend: %s\n", be.name().c_str());
        ModelFile mf(model, be.get());
        Grouper gr(mf, be);
        std::vector<std::string> names; // the model's instrument table
        {
            std::stringstream list(mf.str("gr.instruments"));

            for (std::string name; std::getline(list, name, ',');) {
                names.push_back(name);
            }
        }

        // a stage asked for whose reference files this fixture lacks
        auto have = [&](const char* stage, const std::string& file) {
            if (!stages.count(stage)) {
                return false;
            }

            if (!exists(file)) {
                std::printf("[%s] skipped: %s is not in this fixture\n", stage, file.c_str());
                return false;
            }

            return true;
        };

        const Fixture fx = loadFixture(dir);
        std::printf("fixture %s: %.1f s, %zu input notes, r %.6f\n",
                    dir.c_str(),
                    fx.audio.size() / 16000.0,
                    fx.notes.size(),
                    fx.r);

        // ---------------------------------------------------------------- tuning + resampler
        if (stages.count("tuning")) {
            std::printf("[tuning]\n");
            const auto tun = npy::load(dir + "/tuning.npy");
            double delta, strength, shift, r;
            const auto t0 = std::chrono::steady_clock::now();
            retune::ratio(fx.audio.data(), fx.audio.size(), delta, strength, shift, r);
            const double ms = secs(t0) * 1e3;
            const double dd = std::abs(delta - tun.data[0]), ds = std::abs(strength - tun.data[1]);
            const bool ok =
                dd <= 1e-6 && ds <= 1e-7 && (shift != 0) == (tun.data[2] != 0) && std::abs(r - tun.data[3]) <= 1e-9;
            g_fail += ok ? 0 : 1;
            std::printf("  cents %.9f (ref %.9f, diff %.1e), strength %.9f (ref %.9f, diff %.1e), shift %.4f, "
                        "r %.9f  %s  (%.0f ms)\n",
                        delta,
                        tun.data[0],
                        dd,
                        strength,
                        tun.data[1],
                        ds,
                        shift,
                        r,
                        ok ? "ok" : "FAIL",
                        ms);

            if (exists(dir + "/retuned.npy")) {
                const auto t1 = std::chrono::steady_clock::now();
                const auto y = resample(fx.audio.data(), fx.audio.size(), 16000.0, 16000.0 / tun.data[3], be.threads());
                const double rms = secs(t1) * 1e3;
                std::printf("  resampled %zu samples (ref %zu) in %.0f ms\n", y.size(), fx.y.size(), rms);

                if (y.size() == fx.y.size()) {
                    report("retuned audio vs soxr HQ", y, npy::load(dir + "/retuned.npy"), -1);
                } else {
                    g_fail++;
                    std::printf("  retuned length differs  FAIL\n");
                }
            }
        }

        // ---------------------------------------------------------------- one window: front end, readers, network
        if (have("window", dir + "/win/X.npy")) {
            std::printf("[window] %s/win\n", dir.c_str());
            const std::string wd = dir + "/win";
            const GroupFront fr(mf);
            NoteNet net(mf, be);

            // the front end on the window's audio
            const auto audio = npy::load(wd + "/audio.npy").f32();
            const int Tf = static_cast<int>(audio.size() / GroupFront::HOP);
            const int C = fr.channels(), F = fr.bins(), NE = fr.extBins();
            std::vector<float> X(static_cast<size_t>(C) * Tf * F), P(static_cast<size_t>(NE) * Tf);
            auto t0 = std::chrono::steady_clock::now();
            fr.logHcqt(audio.data(), audio.size(), X.data(), P.data());
            const double t_hcqt = secs(t0);
            report("X_log (log HCQT)", X, npy::load(wd + "/X_log.npy"), g_tol);
            report("P (linear power)", P, npy::load(wd + "/P.npy"), g_tol);
            t0 = std::chrono::steady_clock::now();
            fr.pcen(X.data(), C, Tf, F);
            const double t_pcen = secs(t0);
            report("PCEN (exact conv)", X, npy::load(wd + "/X_pcen_exact.npy"), g_tol);
            GroupFront::standardise(X.data(), C, Tf, F);
            report("X (exact PCEN, standardised)", X, npy::load(wd + "/X_exact.npy"), g_tol);
            report("X vs reference (FFT PCEN)", X, npy::load(wd + "/X.npy"), -1);
            std::printf("  (front, one thread: log HCQT %.0f ms, PCEN %.0f ms)\n", t_hcqt * 1e3, t_pcen * 1e3);

            // the readers' inputs from the reference's front end, collated notes and taps
            const auto Xr = npy::load(wd + "/X.npy").f32(), Pr = npy::load(wd + "/P.npy").f32();
            const auto notes = npy::load(wd + "/notes.npy"), mask = npy::load(wd + "/mask.npy"),
                       feat = npy::load(wd + "/feat.npy");
            const int N = static_cast<int>(notes.shape[0]);
            int nr = 0;

            for (double m: mask.data) {
                nr += m != 0;
            }

            NoteNet::Inputs in;
            net.resize(in, 1, N, Tf, fr);
            const auto nt = notes.f32(), ft = feat.f32();
            t0 = std::chrono::steady_clock::now();
            net.fillSlot(in, 0, fr, nt.data(), nr, ft.data(), Xr.data(), Pr.data());
            const double t_fill = secs(t0);
            const size_t nd = static_cast<size_t>(nr) * net.d();
            report("hd_raw", in.hd, npy::load(wd + "/hd_raw.npy"), g_tol, static_cast<size_t>(nr) * net.hdIn());
            report("prof_raw", in.prof, npy::load(wd + "/prof_raw.npy"), g_tol, static_cast<size_t>(nr) * net.profIn());
            {
                const int Tq = net.frames(Tf), PL = net.lanes();
                std::vector<float> rt(in.R.size());

                for (int c = 0; c < 4; c++) {
                    for (int t = 0; t < Tq; t++) {
                        for (int p = 0; p < PL; p++) {
                            rt[(static_cast<size_t>(c) * Tq + t) * PL + p] =
                                in.R[(static_cast<size_t>(t) * PL + p) * 4 + c];
                        }
                    }
                }

                report("rasters", rt, npy::load(wd + "/rasters.npy"), g_tol);
            }

            report("s15 standardised taps",
                   in.s15,
                   npy::load(wd + "/s15_in.npy"),
                   g_tol,
                   static_cast<size_t>(nr) * net.nTaps() * net.tapDim());

            // the network's outputs on those inputs
            t0 = std::chrono::steady_clock::now();
            net.run(in);
            const double t_net = secs(t0);
            t0 = std::chrono::steady_clock::now();
            net.run(in); // again, warm (graph built, buffers allocated, shaders compiled)
            const double t_net2 = secs(t0);
            std::printf(
                "  readers %.0f ms, network %.0f ms first / %.0f ms warm\n", t_fill * 1e3, t_net * 1e3, t_net2 * 1e3);
            std::vector<float> v;
            const double tol_net = gpu ? -1 : g_tol;
            net.hidden(v);
            report("h (ln_out)", v, npy::load(wd + "/h.npy"), tol_net, nd);
            net.heads(v);
            const int K = net.nInst(), E = net.embDim(), OD = net.outDim();
            std::vector<float> inst(static_cast<size_t>(nr) * K), emb(static_cast<size_t>(nr) * E), keep(nr);

            for (int j = 0; j < nr; j++) {
                const float* o = v.data() + static_cast<size_t>(j) * OD;
                double ss = 0;

                for (int c = 0; c < E; c++) {
                    ss += static_cast<double>(o[K + c]) * o[K + c];
                }

                for (int c = 0; c < K; c++) {
                    inst[static_cast<size_t>(j) * K + c] = o[c];
                }

                for (int c = 0; c < E; c++) {
                    emb[static_cast<size_t>(j) * E + c] = static_cast<float>(o[K + c] / std::max(std::sqrt(ss), 1e-12));
                }

                keep[j] = o[K + E];
            }

            report("inst logits", inst, npy::load(wd + "/inst.npy"), tol_net, inst.size());
            report("emb", emb, npy::load(wd + "/emb.npy"), tol_net, emb.size());
            report("keep", keep, npy::load(wd + "/keep.npy"), tol_net, keep.size());

            // the argmax of the instrument logits
            const auto ir = npy::load(wd + "/inst.npy");
            int agree = 0;

            for (int j = 0; j < nr; j++) {
                const float* a = inst.data() + static_cast<size_t>(j) * K;
                const double* b = ir.data.data() + static_cast<size_t>(j) * K;
                agree += (std::max_element(a, a + K) - a) == (std::max_element(b, b + K) - b);
            }

            std::printf("  instrument argmax agreement %d / %d\n", agree, nr);
        }

        // ---------------------------------------------------------------- the pass, the store, the gather
        Transcriber tr(mf, be, 4, LaneNet::Taps {true, true});
        const std::vector<std::array<double, 3>> nin = onRetuned(fx.notes, fx.r);
        GroupFeatures f_ref_audio; // of the features stage: the e2e stage starts from the same audio and notes
        bool have_f_ref_audio = false;

        if (stages.count("features")) {
            std::printf(
                "[features] one transcriber pass on the reference (retuned) audio into the store, then the gather\n");
            const std::string fd = dir + "/feats";
            double s[2];
            f_ref_audio = songFeatures(gr, tr, fx.y, nin, 0.5, s);
            have_f_ref_audio = true;
            const GroupFeatures& f = f_ref_audio;
            std::printf("  pass at hop 0.5: %.2f s; gather: %.2f s\n", s[0], s[1]);

            const double tol = gpu ? -1 : g_tol;
            const auto meta = npy::load(fd + "/meta.npy");
            report("meta", f.meta, meta, tol);
            size_t same = 0;

            for (size_t i = 0; i < meta.size() && i < f.meta.size(); i++) {
                same += static_cast<double>(f.meta[i]) == meta.data[i];
            }

            std::printf("  meta: %zu / %zu values bit-identical\n", same, meta.size());

            // the taps as the model reads them: int8 per row and the row's scale. An int8 one off is a tap within half
            // a step of a rounding boundary.
            const auto q = npy::load(fd + "/feat.npy");
            size_t eq = 0, d1 = 0;
            int dmax = 0;

            if (q.size() != f.feat.size()) {
                std::printf("  int8 taps: SIZE MISMATCH ours %zu ref %zu\n", f.feat.size(), q.size());
                g_fail++;
            } else {
                for (size_t i = 0; i < q.size(); i++) {
                    const int d = std::abs(static_cast<int>(f.feat[i]) - static_cast<int>(q.data[i]));
                    eq += d == 0;
                    d1 += d == 1;
                    dmax = std::max(dmax, d);
                }

                const double share = static_cast<double>(eq) / std::max<size_t>(q.size(), 1);
                const bool ok = dmax <= 1 && share >= 0.9999;
                g_fail += gpu || ok ? 0 : 1;
                std::printf("  int8 taps: %.5f equal, %.5f off by 1, max diff %d  %s\n",
                            share,
                            static_cast<double>(d1) / std::max<size_t>(q.size(), 1),
                            dmax,
                            gpu ? "(report)" : (ok ? "ok" : "FAIL"));
            }

            report("fsc", f.fsc, npy::load(fd + "/fsc.npy"), tol);
        }

        // ---------------------------------------------------------------- the store at another hop
        if (stages.count("hops")) {
            std::printf("[hops] the features from a pass at hop 0.25 against those from a pass at hop 0.5\n");
            double s[2];
            const GroupFeatures f0 = have_f_ref_audio ? f_ref_audio : songFeatures(gr, tr, fx.y, nin, 0.5, s);
            const GroupFeatures f1 = songFeatures(gr, tr, fx.y, nin, 0.25, s);
            auto bitsEq = [](const std::vector<float>& a, const std::vector<float>& b) {
                size_t k = 0;

                for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
                    k += std::memcmp(&a[i], &b[i], sizeof(float)) == 0;
                }

                return k;
            };

            size_t feq = 0;

            for (size_t i = 0; i < std::min(f0.feat.size(), f1.feat.size()); i++) {
                feq += f0.feat[i] == f1.feat[i];
            }

            const size_t meq = bitsEq(f0.meta, f1.meta), seq = bitsEq(f0.fsc, f1.fsc);
            const bool ok = f0.n == f1.n && f1.meta.size() == f0.meta.size() && f1.feat.size() == f0.feat.size()
                            && f1.fsc.size() == f0.fsc.size() && meq == f0.meta.size() && feq == f0.feat.size()
                            && seq == f0.fsc.size();
            g_fail += gpu || ok ? 0 : 1;
            std::printf("  pass at hop 0.25: %.2f s; gather: %.2f s\n", s[0], s[1]);
            std::printf("  bit-identical: meta %zu/%zu, int8 taps %zu/%zu, fsc %zu/%zu  %s\n",
                        meq,
                        f0.meta.size(),
                        feq,
                        f0.feat.size(),
                        seq,
                        f0.fsc.size(),
                        gpu ? "(report)" : (ok ? "ok" : "FAIL"));
        }

        // ---------------------------------------------------------------- predict + decode on the reference features
        const std::string vdir = dir + "/" + variant;

        if (have("predict", vdir + "/pred/probs.npy")) {
            std::printf("[predict] on the reference features (float16 taps); target: the %s variant\n",
                        variant.c_str());
            const GroupFeatures f = refFeatures(dir + "/feats", variant == "exact");
            const auto t0 = std::chrono::steady_clock::now();
            const GroupPredictions P = gr.predict(fx.y.data(), fx.y.size(), f);
            const double s = secs(t0);
            std::printf("  %zu windows, %.2f s\n", P.wins.size(), s);

            const double tol = gpu ? -1 : 1e-4;
            report("probs vs " + variant, P.probs, npy::load(vdir + "/pred/probs.npy"), tol);
            report("emb vs " + variant, P.emb, npy::load(vdir + "/pred/emb.npy"), tol);
            report("h vs " + variant, P.h, npy::load(vdir + "/pred/h.npy"), tol);
            report("probs vs ref (FFT PCEN)", P.probs, npy::load(dir + "/pred/probs.npy"), -1);

            const NoteGroups groups = gr.decode(f, P);
            const Labels ours = labelsOf(groups, f.n);
            const auto tracks = gr.tracks(f, groups, fx.r);
            const auto lv = i64(npy::load(vdir + "/tracks/labels_track.npy")),
                       lr = i64(npy::load(dir + "/tracks/labels_track.npy"));
            const auto iv = i64(npy::load(vdir + "/tracks/labels_inst.npy")),
                       ir = i64(npy::load(dir + "/tracks/labels_inst.npy"));
            std::printf("  tracks: ARI vs %s %.4f (same instrument %.4f); vs ref %.4f (%.4f)\n",
                        variant.c_str(),
                        ari(ours.track, lv),
                        sameShare(ours.inst, iv),
                        ari(ours.track, lr),
                        sameShare(ours.inst, ir));
            std::printf("  ours:     %s\n  %-9s %s\n  ref:      %s\n",
                        trackList(tracks).c_str(),
                        (variant + ":").c_str(),
                        refTrackList(vdir + "/tracks", names).c_str(),
                        refTrackList(dir + "/tracks", names).c_str());

            if (!gpu) {
                compareTracks(("tracks vs " + variant).c_str(), tracks, vdir + "/tracks", names, true);
            }
        }

        if (have("sensitivity", vdir + "/pred/probs.npy")) {
            // how much the decode alone moves when the predictions move by GPU-sized amounts: the variant's predictions
            // with relative noise eps (probabilities, embeddings, h, the windows' values), decoded again
            const double eps = std::stod(arg(argc, argv, "--eps", "2e-4"));
            std::printf("[sensitivity] decode of the %s predictions with %.0e relative noise\n", variant.c_str(), eps);
            const GroupFeatures f = refFeatures(dir + "/feats", false);
            std::vector<double> on, off, pitch;
            const GroupPredictions P0 = loadPredictions(vdir + "/pred", on, off, pitch);
            const auto lv = i64(npy::load(vdir + "/tracks/labels_track.npy"));
            std::mt19937_64 rng(1);
            std::normal_distribution<double> nd(0.0, 1.0);
            auto jitter = [&](std::vector<float>& v, int row, bool unit, bool half) {
                for (size_t r = 0; r * row < v.size(); r++) {
                    double ss = 0;

                    for (int c = 0; c < row; c++) {
                        float& x = v[r * row + c];
                        x = static_cast<float>(x * (1.0 + eps * nd(rng)) + (unit ? eps * 0.1 * nd(rng) : 0.0));
                        ss += static_cast<double>(x) * x;
                    }

                    for (int c = 0; c < row; c++) {
                        float& x = v[r * row + c];

                        if (unit) {
                            x = static_cast<float>(x / std::sqrt(ss));
                        }

                        if (half) {
                            x = roundHalf(x);
                        }
                    }
                }
            };

            double amin = 1, asum = 0;
            const int trials = 10;
            std::string sizes;

            for (int t = 0; t < trials; t++) {
                GroupPredictions P = P0;
                jitter(P.probs, P.K, false, false);
                jitter(P.emb, P.E, true, false);
                jitter(P.h, P.D, false, true);

                for (GroupWindow& w: P.wins) {
                    jitter(w.emb, P.E, true, true);
                    jitter(w.probs, P.K, false, true);
                }

                const NoteGroups groups = gr.decode(f, P);
                const auto tracks = gr.tracks(f, groups, fx.r);
                const double a = ari(labelsOf(groups, f.n).track, lv);
                amin = std::min(amin, a);
                asum += a;
                sizes += format("  trial %d: ARI %.4f  %s\n", t, a, trackList(tracks).c_str());
            }

            std::printf("%s  ARI vs %s over %d trials: mean %.4f, min %.4f\n",
                        sizes.c_str(),
                        variant.c_str(),
                        trials,
                        asum / trials,
                        amin);
        }

        if (stages.count("decode")) {
            for (const std::string v:
                 {std::string(""), std::string("/f16_exactpcen"), std::string("/f32_fftpcen"), std::string("/exact")}) {
                if (exists(dir + v + "/pred/probs.npy")) {
                    std::printf("[decode] on the reference predictions of %s\n", (dir + v).c_str());
                    g_fail += checkDecode(dir + v);
                }
            }
        }

        // ---------------------------------------------------------------- end to end
        if (stages.count("e2e")) {
            const bool retunes = exists(dir + "/retuned.npy");
            auto t0 = std::chrono::steady_clock::now();
            const Grouper::Retune rt = gr.retune(fx.audio.data(), fx.audio.size());
            const double t_retune = secs(t0);

            // with the reference's retuned audio and ratio in place of ours (they differ by the resampler), then ours
            for (int given = retunes ? 1 : 0; given >= 0; given--) {
                std::printf("[e2e] from the audio and the input notes%s\n",
                            retunes ? (given ? " (the reference's retuned audio)" : " (our resampler)") : "");
                const std::vector<float>& y = given ? fx.y : rt.y;
                const double r = given ? fx.r : rt.r;

                // the features: those of the features stage when it ran on the same audio and ratio
                GroupFeatures f;
                double s[2] = {0, 0};
                const bool reuse = have_f_ref_audio && r == fx.r && y == fx.y;

                if (reuse) {
                    f = f_ref_audio;
                } else {
                    f = songFeatures(gr, tr, y, onRetuned(fx.notes, r), 0.5, s);
                }

                t0 = std::chrono::steady_clock::now();
                const GroupPredictions P = gr.predict(y.data(), y.size(), f);
                const double t_predict = secs(t0);
                t0 = std::chrono::steady_clock::now();
                const NoteGroups groups = gr.decode(f, P);
                const auto tracks = gr.tracks(f, groups, r);
                const double t_decode = secs(t0);
                const Labels ours = labelsOf(groups, f.n);

                if (reuse) {
                    std::printf("  tuning + retune %.2f s, features: those of the features stage, predict %.2f s, "
                                "decode %.3f s\n",
                                t_retune,
                                t_predict,
                                t_decode);
                } else {
                    std::printf("  tuning + retune %.2f s, pass %.2f s, gather %.2f s, predict %.2f s, decode %.3f s\n",
                                t_retune,
                                s[0],
                                s[1],
                                t_predict,
                                t_decode);
                }

                size_t notes_out = 0;

                for (const GroupTrack& t: tracks) {
                    notes_out += t.notes.size();
                }

                std::printf("  tuning %.2f c, strength %.3f, retune %.2f c, r %.6f, notes %zu -> %zu\n",
                            rt.delta,
                            rt.strength,
                            rt.shift,
                            r,
                            fx.notes.size(),
                            notes_out);

                const auto lr = i64(npy::load(dir + "/tracks/labels_track.npy")),
                           ir = i64(npy::load(dir + "/tracks/labels_inst.npy"));
                const auto lv = i64(npy::load(vdir + "/tracks/labels_track.npy")),
                           iv = i64(npy::load(vdir + "/tracks/labels_inst.npy"));

                // the acceptance test: the notes fall into the same tracks as the variant's
                const double agreement = ari(ours.track, lv);
                const bool agrees = agreement >= E2E_ARI;
                g_fail += agrees ? 0 : 1;
                std::printf("  ARI vs ref %.4f (same instrument %.4f), vs %s %.4f (%.4f)  %s\n",
                            ari(ours.track, lr),
                            sameShare(ours.inst, ir),
                            variant.c_str(),
                            agreement,
                            sameShare(ours.inst, iv),
                            agrees ? "ok" : "FAIL");
                std::printf("  ours:     %s\n  %-9s %s\n  ref:      %s\n",
                            trackList(tracks).c_str(),
                            (variant + ":").c_str(),
                            refTrackList(vdir + "/tracks", names).c_str(),
                            refTrackList(dir + "/tracks", names).c_str());

                // on the CPU, from the reference's audio: the variant's tracks, note for note
                if (!gpu && (given || !retunes)) {
                    compareTracks(("tracks vs " + variant).c_str(), tracks, vdir + "/tracks", names, true);
                }

                compareTracks("tracks vs ref", tracks, dir + "/tracks", names, false);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    std::printf(g_fail ? "%d check(s) FAILED\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
