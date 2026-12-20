#include "evidence/features.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "common.hpp"
#include "evidence/hidden_store.hpp"
#include "numeric.hpp"

namespace dtt::ev
{

std::vector<NoteSpan> noteSpans(const std::vector<TranscribedNote>& notes, int T)
{
    std::vector<NoteSpan> sp(notes.size());

    for (size_t i = 0; i < notes.size(); i++) {
        const TranscribedNote& n = notes[i];

        // the nearest frames, with the clips of transcribe_with_evidence
        const long a = static_cast<long>(std::nearbyint(n.onset / HOP));
        const int A = static_cast<int>(std::clamp(a, 0L, static_cast<long>(T - 1)));
        const long b = static_cast<long>(std::nearbyint(n.offset / HOP));
        const int B = static_cast<int>(std::clamp(b, static_cast<long>(A + 1), static_cast<long>(T)));
        sp[i] = {n.pitch - PITCH_LO, A, B, n.slot};
    }

    return sp;
}

std::vector<float> mapEvidence(const Maps& maps, const std::vector<NoteSpan>& sp)
{
    constexpr int NF = N_MAP - 2;
    const int T = maps.T;
    std::vector<float> out(sp.size() * NF, 0.0f);
    auto c = [T](int t) { return std::clamp(t, 0, T - 1); };

    for (size_t i = 0; i < sp.size(); i++) {
        const auto [L, A, B, S] = sp[i];
        DTT_CHECK(S == 1 || S == 2, "note voice %d", S);
        const Head on = S == 1 ? ONSET : ONSET2, fr = S == 1 ? FRAME : FRAME2, off = S == 1 ? OFFSET : OFFSET2;
        const Head o_on = S == 1 ? ONSET2 : ONSET, o_fr = S == 1 ? FRAME2 : FRAME;
        const int span = std::max(B - A, 1);
        float* f = out.data() + i * NF;
        int k = 0;

        for (int d = -2; d <= 2; d++) {
            f[k++] = maps.at(on, c(A + d), L);
        }

        for (int j = 0; j < 8; j++) {
            f[k++] = maps.at(fr, c(A + (j * span) / 8), L);
        }

        for (int d: {1, 3, 6, 12}) {
            f[k++] = maps.at(fr, c(B - 1 + d), L);
        }

        float mx = 0.0f;

        for (int d = 1; d <= 5; d++) {
            const float v = A - d >= 0 ? maps.at(fr, c(A - d), L) : 0.0f;
            mx = d == 1 ? v : std::max(mx, v);
        }

        f[k++] = mx;

        // the highest offset probability over [A + 1, B + 12) and its relative position (first maximum)
        float om = 0.0f, opos = 0.0f;
        const int s0 = A + 1, s1 = std::min(B + 12, T);

        if (s1 > s0) {
            int j = 0;
            float best = maps.at(off, s0, L);

            for (int t = s0 + 1; t < s1; t++) {
                const float v = maps.at(off, t, L);

                if (v > best) {
                    best = v;
                    j = t - s0;
                }
            }

            om = best;
            opos = static_cast<float>(std::min(static_cast<double>(j + 1) / span, 2.0));
        }

        f[k++] = om;
        f[k++] = opos;
        f[k++] = maps.at(off, c(B - 1), L);
        float m3 = maps.at(o_on, c(A - 1), L);
        m3 = std::max(m3, maps.at(o_on, c(A), L));
        m3 = std::max(m3, maps.at(o_on, c(A + 1), L));
        f[k++] = m3;
        f[k++] = maps.at(o_fr, c(A), L);
        float s = maps.at(o_fr, c(A), L); // the mean of four points of the note

        for (int j = 1; j < 4; j++) {
            s += maps.at(o_fr, c(A + (j * span) / 4), L);
        }

        f[k++] = s / 4.0f;
        f[k++] = S == 2 ? 1.0f : 0.0f;

        for (int dl: {-1, 1, -12, 12, 19, 24}) {
            const int l2 = L + dl;
            const bool ok = l2 >= 0 && l2 < N_KEYS;
            const int lc = std::clamp(l2, 0, N_KEYS - 1);
            float v = maps.at(ONSET, c(A - 1), lc);
            v = std::max(v, maps.at(ONSET, c(A), lc));
            v = std::max(v, maps.at(ONSET, c(A + 1), lc));
            f[k++] = ok ? v : 0.0f;
        }

        DTT_CHECK(k == NF, "map feature count %d", k);
    }

    return out;
}

void stdQ(const float* x, int8_t* q, float* log_sd)
{
    constexpr int n = C_H;
    const double mean = std::accumulate(x, x + n, 0.0) / n;
    double var = 0.0;

    for (int i = 0; i < n; i++) {
        const double d = x[i] - mean;
        var += d * d;
    }

    const float mu = static_cast<float>(mean);
    const float sd = static_cast<float>(std::sqrt(var / n)) + 1e-6f;
    *log_sd = std::log(sd);

    for (int i = 0; i < n; i++) {
        const float z = std::clamp((x[i] - mu) / sd, -3.96f, 3.96f);
        q[i] = static_cast<int8_t>(std::nearbyint(z * Q));
    }
}

Gathered gatherHidden(const HiddenStore& hs, const std::vector<NoteSpan>& sp)
{
    Gathered g;
    const size_t N = sp.size();
    g.at.assign(N * C_H, 0.0f);
    g.mean.assign(N * C_H, 0.0f);

    if (N == 0) {
        return g;
    }

    DTT_CHECK(hs.channels() > 0,
              "the evidence sink received no hidden state: run the transcriber (built with Taps.hidden) with "
              "tap mask 1 << TapSink::HIDDEN");
    DTT_CHECK(hs.complete(), "the transcriber pass has not finished (no final framesFinal call)");
    DTT_CHECK(hs.channels() == C_H, "hidden tap has %d channels, the evidence expects %d", hs.channels(), C_H);

    for (size_t i = 0; i < N; i++) {
        const auto [L, A, B, S] = sp[i];
        const float* h = hs.hidden(A, L);
        const float* ca = hs.prefix(A, L);
        const float* cb = hs.prefix(B, L);

        if (h == nullptr || ca == nullptr || cb == nullptr) {
            g.misses++;
            continue;
        }

        std::memcpy(g.at.data() + i * C_H, h, C_H * sizeof(float));
        const float n = static_cast<float>(std::max(B - A, 1));
        float* m = g.mean.data() + i * C_H;

        for (int c = 0; c < C_H; c++) {
            m[c] = (cb[c] - ca[c]) / n;
        }
    }

    return g;
}

std::vector<float> assembleEvidence(const std::vector<float>& mapf, const Gathered& g, std::vector<int8_t>* qout)
{
    constexpr int NF = N_MAP - 2;
    const size_t N = mapf.size() / NF;
    std::vector<float> ev(N * N_EV);

    if (qout != nullptr) {
        qout->assign(N * 2 * C_H, 0);
    }

    int8_t qa[C_H], qm[C_H];

    for (size_t i = 0; i < N; i++) {
        float la, lm;
        stdQ(g.at.data() + i * C_H, qa, &la);
        stdQ(g.mean.data() + i * C_H, qm, &lm);
        float* e = ev.data() + i * N_EV;

        // the map numbers and the two log-spreads go through float16
        for (int j = 0; j < NF; j++) {
            e[j] = roundToHalf(mapf[i * NF + j]);
        }

        e[NF] = roundToHalf(la);
        e[NF + 1] = roundToHalf(lm);

        for (int c = 0; c < C_H; c++) {
            e[N_MAP + c] = static_cast<float>(qa[c]) / Q;
            e[N_MAP + C_H + c] = static_cast<float>(qm[c]) / Q;
        }

        if (qout != nullptr) {
            std::memcpy(qout->data() + i * 2 * C_H, qa, C_H);
            std::memcpy(qout->data() + i * 2 * C_H + C_H, qm, C_H);
        }
    }

    return ev;
}

void inputNotes(const std::vector<TranscribedNote>& notes, std::vector<InNote>& k, std::vector<int>& order)
{
    const size_t n = notes.size();
    std::vector<InNote> raw(n);

    for (size_t i = 0; i < n; i++) {
        const TranscribedNote& t = notes[i];
        const double on = roundDecimals(t.onset, 4);
        const double off = roundDecimals(t.offset, 4);

        // conf_vel: (conf - ONSET_TH) / (1 - ONSET_TH) mapped to 1..127
        const double x = (static_cast<double>(t.conf) - 0.25) / (1.0 - 0.25);
        const double v = std::clamp(std::nearbyint(1.0 + 126.0 * x), 1.0, 127.0);
        raw[i] = {t.pitch, static_cast<int>(v), static_cast<float>(on), static_cast<float>(std::max(off, on + 1e-3))};
    }

    // by onset, then pitch
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (raw[a].on != raw[b].on) {
            return raw[a].on < raw[b].on;
        }

        return raw[a].pitch < raw[b].pitch;
    });

    k.resize(n);

    for (size_t i = 0; i < n; i++) {
        k[i] = raw[order[i]];
    }
}

} // namespace dtt::ev
