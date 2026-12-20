#include "drums/features.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <ggml.h>

#include "common.hpp"
#include "model_file.hpp"
#include "parallel.hpp"

namespace dtt
{

namespace
{
    DrumFeatures::Spec makeSpec(const ModelFile& mf, const std::string& p, const std::string& fb, int n_fft, int hop)
    {
        DrumFeatures::Spec s;
        s.hop = hop;
        s.stft = std::make_unique<PowerStft>(n_fft, hop, mf.hostF32(p + ".win." + std::to_string(n_fft)));
        const auto dense = mf.hostF32(p + ".fb." + fb);
        const int nb = n_fft / 2 + 1;
        DTT_CHECK_MODEL(dense.size() % nb == 0, "filterbank %s does not have %d bins", fb.c_str(), nb);
        s.bands = static_cast<int>(dense.size() / nb);

        for (int r = 0; r < s.bands; r++) {
            const float* row = dense.data() + static_cast<size_t>(r) * nb;
            int a = 0, b = nb;

            while (a < nb && row[a] == 0.0f) {
                a++;
            }

            while (b > a && row[b - 1] == 0.0f) {
                b--;
            }

            s.start.push_back(a);
            s.len.push_back(b - a);
            s.off.push_back(s.w.size());
            s.w.insert(s.w.end(), row + a, row + b);
        }

        return s;
    }
} // namespace

DrumFeatures::DrumFeatures(const ModelFile& mf, const std::string& p)
{
    mSr = static_cast<int>(mf.u32(p + ".sample_rate"));
    mFloor = mf.f32(p + ".log_floor");
    mLevelDbfs = mf.f32(p + ".level_dbfs");
    const int cq_nfft = static_cast<int>(mf.u32(p + ".cq_nfft"));
    mLo = makeSpec(mf, p, "lo", 512, SR16 / 100);
    mHi = makeSpec(mf, p, "hi", 1411, mSr / 100);
    mCq = makeSpec(mf, p, "cq", cq_nfft, SR16 / 100);
}

DrumFeatures::~DrumFeatures() = default;

double DrumFeatures::levelGain(const float* x, size_t n)
{
    const double sum_sq =
        std::accumulate(x, x + n, 0.0, [](double acc, float v) { return acc + static_cast<double>(v) * v; });
    const double rms = std::sqrt(sum_sq / static_cast<double>(n)) + 1e-9;
    return std::pow(10.0, -18.0 / 20.0) / rms;
}

void DrumFeatures::logspec(
    const float* x, size_t n, int frames, const Spec& s, float* out, int stride, int threads) const
{
    const int nb = s.stft->bins();
    parallelRanges(frames, threads, [&](int f0, int f1) {
        constexpr int BLOCK = 32;
        std::vector<float> power(static_cast<size_t>(BLOCK) * nb);

        for (int b0 = f0; b0 < f1; b0 += BLOCK) {
            const int nf = std::min(BLOCK, f1 - b0);
            s.stft->compute(x, n, b0, nf, power.data());

            for (int k = 0; k < nf; k++) {
                float* o = out + static_cast<size_t>(b0 + k) * stride;

                for (int r = 0; r < s.bands; r++) {
                    const float* w = s.w.data() + s.off[r];
                    const float* p = power.data() + static_cast<size_t>(k) * nb + s.start[r];
                    double acc = 0.0;

                    for (int i = 0; i < s.len[r]; i++) {
                        acc += static_cast<double>(w[i]) * p[i];
                    }

                    o[r] = std::log(static_cast<float>(acc) + mFloor);
                }
            }
        }
    });
}

std::vector<float> DrumFeatures::normalise(const float* x44, size_t n)
{
    const float g32 = static_cast<float>(levelGain(x44, n));
    std::vector<float> x(n);

    for (size_t i = 0; i < n; i++) {
        x[i] = x44[i] * g32;
    }

    return x;
}

std::vector<float>
    DrumFeatures::compute(const float* x, size_t n, const float* x16, size_t n16, int& T, int threads) const
{
    const int f_lo = static_cast<int>(1 + n16 / mLo.hop), f_hi = static_cast<int>(1 + n / mHi.hop);
    const int f_cq = static_cast<int>(1 + n16 / mCq.hop);
    T = std::min({static_cast<int>(n16 / 160), f_lo, f_hi, f_cq});
    T = std::max(T, 0);

    const int C = bands();
    std::vector<float> feats(static_cast<size_t>(T) * C);
    logspec(x16, n16, T, mLo, feats.data(), C, threads);
    logspec(x, n, T, mHi, feats.data() + mLo.bands, C, threads);
    logspec(x16, n16, T, mCq, feats.data() + mLo.bands + mHi.bands, C, threads);

    // features() returns float16; probabilities() casts back to float32
    std::vector<ggml_fp16_t> h(feats.size());
    ggml_fp32_to_fp16_row(feats.data(), h.data(), static_cast<int64_t>(feats.size()));
    ggml_fp16_to_fp32_row(h.data(), feats.data(), static_cast<int64_t>(feats.size()));
    return feats;
}

} // namespace dtt
