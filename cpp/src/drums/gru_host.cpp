#include "drums/gru_host.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

#include <ggml.h>

#include "common.hpp"
#include "model_file.hpp"
#include "numeric.hpp"
#include "parallel.hpp"

namespace dtt
{

namespace
{
    /** A weight matrix (rows, cols) row-major -> its transpose (cols, rows). */
    std::vector<float> transposed(const float* w, int rows, int cols)
    {
        std::vector<float> t(static_cast<size_t>(rows) * cols);

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                t[static_cast<size_t>(c) * rows + r] = w[static_cast<size_t>(r) * cols + c];
            }
        }

        return t;
    }

    /**
     * One step of PyTorch's GRUCell, in place on the state h (H values).
     * wt: W_hh transposed (H, 3H); b: b_hh (3H); gi: W_ih x + b_ih (3H); gh: 3H values of scratch.
     */
    void gruStep(int H, const float* wt, const float* b, const float* gi, float* h, float* gh)
    {
        const int G = 3 * H;

        // gh = W_hh h + b_hh, one column of W_hh (a contiguous row of wt) at a time
        std::copy_n(b, G, gh);

        for (int k = 0; k < H; k++) {
            const float hk = h[k];
            const float* w = wt + static_cast<size_t>(k) * G;

            for (int j = 0; j < G; j++) {
                gh[j] += w[j] * hk;
            }
        }

        for (int j = 0; j < H; j++) {
            const float r = sigmoid(gi[j] + gh[j]);
            const float z = sigmoid(gi[H + j] + gh[H + j]);
            const float n = std::tanh(gi[2 * H + j] + r * gh[2 * H + j]);
            h[j] = n + z * (h[j] - n);
        }
    }
} // namespace

DrumGru::DrumGru(const ModelFile& mf, const std::string& name)
{
    ggml_tensor* w = mf.tensor(name + ".hh.w"); // ne [H, 3H, 2]
    DTT_CHECK_MODEL(w->ne[1] == 3 * w->ne[0] && w->ne[2] == 2, "%s.hh.w is not (2, 3H, H)", name.c_str());
    mH = static_cast<int>(w->ne[0]);
    const int H = mH, G = 3 * H;
    const auto wh = mf.hostF32(name + ".hh.w");
    const auto bh = mf.hostF32(name + ".hh.b");
    DTT_CHECK_MODEL(static_cast<int>(bh.size()) == 2 * G, "%s.hh.b size", name.c_str());

    for (int d = 0; d < 2; d++) {
        mWt[d] = transposed(wh.data() + static_cast<size_t>(d) * G * H, G, H);
        mB[d].assign(bh.begin() + d * G, bh.begin() + (d + 1) * G);
    }
}

void DrumGru::run(int dir, const float* gi, int gi_stride, int N, float* out, int out_stride) const
{
    const int H = mH;
    std::vector<float> h(H, 0.0f), gh(3 * H);

    for (int s = 0; s < N; s++) {
        const int t = dir == 0 ? s : N - 1 - s;
        gruStep(H, mWt[dir].data(), mB[dir].data(), gi + static_cast<size_t>(t) * gi_stride, h.data(), gh.data());
        std::copy(h.begin(), h.end(), out + static_cast<size_t>(t) * out_stride);
    }
}

void DrumGru::runBoth(const float* gi, int N, float* out, int threads) const
{
    const int G = 3 * mH;
    parallelFor(2, threads, [&](int dir) { run(dir, gi + dir * G, 2 * G, N, out + dir * mH, 2 * mH); });
}

DrumBandGru::DrumBandGru(const ModelFile& mf, const std::string& p)
{
    const char* dn[2] = {"f", "r"};

    for (int d = 0; d < 2; d++) {
        ggml_tensor* w = mf.tensor(p + ".bgru.hh" + dn[d] + ".w"); // ne [m, 3m]
        mM = static_cast<int>(w->ne[0]);
        const int m = mM;
        mWt[d] = transposed(mf.hostF32(p + ".bgru.hh" + dn[d] + ".w").data(), 3 * m, m);

        // b_hr and b_hz are already in the input projections: only b_hn is left of b_hh
        const auto bn = mf.hostF32(p + ".bgru.hh" + dn[d] + ".bn");
        DTT_CHECK_MODEL(static_cast<int>(bn.size()) == m, "%s.bgru.hh%s.bn size", p.c_str(), dn[d]);
        mB[d].assign(3 * m, 0.0f);
        std::copy(bn.begin(), bn.end(), mB[d].begin() + 2 * m);
    }

    mProjW = mf.hostF32(p + ".bgru.proj.w"); // (W, 4m)
    mProjB = mf.hostF32(p + ".bgru.proj.b");
    mW = static_cast<int>(mProjB.size());
    DTT_CHECK_MODEL(static_cast<int>(mProjW.size()) == mW * 4 * mM, "%s.bgru.proj.w is not (W, 4m)", p.c_str());
}

void DrumBandGru::run(const float* gi, int N, int F, float* out, int threads) const
{
    const int m = mM, G = 3 * m, W = mW;
    threads = std::min(threads, N / 64 + 1); // a thread is not worth starting for less
    parallelRanges(N, threads, [&](int n0, int n1) {
        std::vector<float> h(m), gh(G), feat(4 * m); // feat: [h_fwd | h_rev | mean fwd | mean rev]

        for (int t = n0; t < n1; t++) {
            const float* g0 = gi + static_cast<size_t>(t) * F * 2 * G;

            for (int d = 0; d < 2; d++) {
                float* mean = feat.data() + (2 + d) * m;
                std::fill(h.begin(), h.end(), 0.0f);
                std::fill(mean, mean + m, 0.0f);

                for (int s = 0; s < F; s++) {
                    const int f = d == 0 ? s : F - 1 - s;
                    gruStep(m,
                            mWt[d].data(),
                            mB[d].data(),
                            g0 + static_cast<size_t>(f) * 2 * G + d * G,
                            h.data(),
                            gh.data());

                    for (int j = 0; j < m; j++) {
                        mean[j] += h[j] / static_cast<float>(F);
                    }
                }

                std::copy(h.begin(), h.end(), feat.begin() + d * m); // the final state: torch's hn[d]
            }

            float* o = out + static_cast<size_t>(t) * W;

            for (int k = 0; k < W; k++) {
                const float* w = mProjW.data() + static_cast<size_t>(k) * 4 * m;
                o[k] = std::inner_product(feat.begin(), feat.end(), w, mProjB[k]);
            }
        }
    });
}

} // namespace dtt
