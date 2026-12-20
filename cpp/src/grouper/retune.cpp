#include "grouper/retune.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>
#include <vector>

#include "dsp/stft.hpp"

namespace dtt::retune
{

namespace
{
    constexpr int N_FFT = 8192, HOP = 1024, H = 6, BLOCK = 512;
    constexpr double FMIN = 65.0, FMAX = 1000.0, STEP_C = 5.0;
    constexpr float REL = 0.5f;
} // namespace

void tuning(const float* y, size_t n, double& cents_out, double& strength)
{
    cents_out = 0.0;
    strength = 0.0;

    if (n < static_cast<size_t>(N_FFT)) {
        return;
    }

    // a symmetric Hann window (np.hanning); frames that start every HOP samples
    std::vector<float> win(N_FFT);

    for (int i = 0; i < N_FFT; i++) {
        win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / (N_FFT - 1)));
    }

    const PowerStft stft(N_FFT, HOP, std::move(win), false);
    const int nfr = 1 + static_cast<int>((n - N_FFT) / HOP), nb = stft.bins();

    // the candidate fundamentals: every STEP_C cents from FMIN up to FMAX, as cents from A440
    const double c_lo = 1200.0 * std::log2(FMIN / 440.0), c_hi = 1200.0 * std::log2(FMAX / 440.0);
    std::vector<double> cents;

    for (int i = 0; c_lo + i * STEP_C < c_hi; i++) {
        cents.push_back(c_lo + i * STEP_C);
    }

    const size_t nc = cents.size();

    // per harmonic: each candidate's place between two bins, and whether it is inside the spectrum
    struct Harm {
        std::vector<char> ok;
        std::vector<int> i0;
        std::vector<float> w;
        float coef;
    };

    std::vector<Harm> harm(H);

    for (int h = 1; h <= H; h++) {
        Harm& hm = harm[h - 1];
        hm.ok.resize(nc);
        hm.i0.resize(nc);
        hm.w.resize(nc);
        hm.coef = static_cast<float>(std::pow(0.85, h - 1));

        for (size_t i = 0; i < nc; i++) {
            const double f0 = 440.0 * std::pow(2.0, cents[i] / 1200.0);
            const double fb = h * f0 * N_FFT / SR;
            hm.ok[i] = fb < nb - 2;
            hm.i0[i] = static_cast<int>(std::floor(fb));
            hm.w[i] = static_cast<float>(fb - std::floor(fb));
        }
    }

    std::vector<double> cs; // every peak's deviation from the equal-tempered grid, cents in [-50, 50)
    std::vector<float> ws; // and its salience
    std::vector<float> power(static_cast<size_t>(BLOCK) * nb);
    std::vector<float> S; // (nb, frames): the square root of the magnitude
    std::vector<float> sal; // (nc, frames): the harmonic salience of every candidate

    for (int b0 = 0; b0 < nfr; b0 += BLOCK) {
        const size_t nf = static_cast<size_t>(std::min(BLOCK, nfr - b0));
        stft.compute(y, n, b0, static_cast<int>(nf), power.data());
        S.assign(static_cast<size_t>(nb) * nf, 0.0f);

        for (size_t k = 0; k < nf; k++) {
            for (int b = 0; b < nb; b++) {
                S[static_cast<size_t>(b) * nf + k] = std::sqrt(std::sqrt(power[k * nb + b]));
            }
        }

        sal.assign(nc * nf, 0.0f);

        for (int h = 0; h < H; h++) {
            const Harm& hm = harm[h];

            for (size_t i = 0; i < nc; i++) {
                if (!hm.ok[i]) {
                    continue;
                }

                const float w = hm.w[i], w1 = 1.0f - w;
                const float* s0 = S.data() + static_cast<size_t>(hm.i0[i]) * nf;
                const float* s1 = s0 + nf;
                float* row = sal.data() + i * nf;

                for (size_t t = 0; t < nf; t++) {
                    row[t] += hm.coef * (w1 * s0[t] + w * s1[t]);
                }
            }
        }

        std::vector<float> mx(nf, -INFINITY);

        for (size_t i = 0; i < nc; i++) {
            for (size_t t = 0; t < nf; t++) {
                mx[t] = std::max(mx[t], sal[i * nf + t]);
            }
        }

        // the peaks over the candidates above half the frame's maximum, refined by a parabola through their neighbours
        for (size_t j = 0; j + 2 < nc; j++) {
            const float* a = sal.data() + j * nf;
            const float* b = a + nf;
            const float* c = b + nf;

            for (size_t t = 0; t < nf; t++) {
                if (b[t] > a[t] && b[t] >= c[t] && b[t] > REL * mx[t] && mx[t] > 0.0f) {
                    const float A = a[t], B = b[t], C = c[t];
                    const float d = (0.5f * (A - C)) / (((A - 2.0f * B) + C) - 1e-12f);
                    const double peak = cents[j + 1] + std::clamp(d, -1.0f, 1.0f) * STEP_C;
                    cs.push_back(peak - 100.0 * std::floor((peak + 50.0) / 100.0));
                    ws.push_back(B);
                }
            }
        }
    }

    const double wsum = std::accumulate(ws.begin(), ws.end(), 0.0);

    if (!(wsum > 0.0)) {
        return;
    }

    // the weighted circular mean of the deviations: c cents is the angle 2 pi c / 100
    std::complex<double> mean = 0.0;

    for (size_t i = 0; i < cs.size(); i++) {
        mean += static_cast<double>(ws[i]) * std::polar(1.0, 2.0 * std::numbers::pi * cs[i] / 100.0);
    }

    mean /= wsum;
    cents_out = std::arg(mean) * 100.0 / (2.0 * std::numbers::pi);
    strength = std::abs(mean);
}

void ratio(const float* y, size_t n, double& delta, double& strength, double& shift, double& r)
{
    tuning(y, n, delta, strength);
    shift = (std::abs(delta) >= MIN_CENTS && strength >= MIN_STRENGTH) ? -delta : 0.0;
    r = std::pow(2.0, shift / 1200.0);
}

} // namespace dtt::retune
