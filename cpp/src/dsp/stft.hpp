#pragma once

#include <cstddef>
#include <vector>

namespace dtt
{

/** Power spectra of windowed frames of a signal. */
class PowerStft
{
public:
    /**
     * centred: frame t is centred on sample t * hop, with zeros outside the signal (torch.stft with center=True,
     * pad_mode="constant"). Otherwise it starts at sample t * hop.
     */
    PowerStft(int n_fft, int hop, std::vector<float> window, bool centred = true);

    int bins() const { return mNfft / 2 + 1; }

    /** |X|^2 of the frames [first, first + count): count rows of bins() floats. */
    void compute(const float* x, size_t n, int first, int count, float* out) const;

private:
    int mNfft;
    int mHop;
    std::vector<float> mWindow;
    bool mCentred;
};

} // namespace dtt
