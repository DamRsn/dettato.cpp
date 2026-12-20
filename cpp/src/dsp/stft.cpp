#include "dsp/stft.hpp"

#include <algorithm>
#include <complex>

#include "common.hpp"
#include "pocketfft_hdronly.h"

namespace dtt
{

PowerStft::PowerStft(int n_fft, int hop, std::vector<float> window, bool centred)
    : mNfft(n_fft)
    , mHop(hop)
    , mWindow(std::move(window))
    , mCentred(centred)
{
    DTT_CHECK_MODEL(static_cast<int>(mWindow.size()) == n_fft, "window length %zu != n_fft %d", mWindow.size(), n_fft);
}

void PowerStft::compute(const float* x, size_t n, int first, int count, float* out) const
{
    const int N = mNfft, nb = bins();
    const long offset = mCentred ? -N / 2 : 0;

    // Frames in blocks, so the scratch stays small for long signals.
    constexpr int BLOCK = 256;
    std::vector<float> frames(static_cast<size_t>(std::min(BLOCK, std::max(count, 0))) * N);
    std::vector<std::complex<float>> spec(frames.size() / N * nb);

    for (int f0 = 0; f0 < count; f0 += BLOCK) {
        const int nf = std::min(BLOCK, count - f0);

        for (int k = 0; k < nf; k++) {
            const long start = static_cast<long>(first + f0 + k) * mHop + offset;
            float* fr = frames.data() + static_cast<size_t>(k) * N;

            for (int i = 0; i < N; i++) {
                const long j = start + i;
                fr[i] = (j >= 0 && j < static_cast<long>(n)) ? x[j] * mWindow[i] : 0.0f;
            }
        }

        pocketfft::shape_t shape = {static_cast<size_t>(nf), static_cast<size_t>(N)};
        pocketfft::stride_t sin = {static_cast<ptrdiff_t>(N * sizeof(float)), sizeof(float)};
        pocketfft::stride_t sout = {static_cast<ptrdiff_t>(nb * sizeof(std::complex<float>)),
                                    sizeof(std::complex<float>)};
        pocketfft::r2c(shape, sin, sout, 1, pocketfft::FORWARD, frames.data(), spec.data(), 1.0f, 1);

        for (int k = 0; k < nf; k++) {
            const std::complex<float>* s = spec.data() + static_cast<size_t>(k) * nb;
            float* o = out + static_cast<size_t>(f0 + k) * nb;

            for (int b = 0; b < nb; b++) {
                o[b] = std::norm(s[b]);
            }
        }
    }
}

} // namespace dtt
