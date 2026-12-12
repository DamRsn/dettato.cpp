#include "drums/drums.hpp"

#include <cmath>
#include <limits>

#include "backend.hpp"
#include "common.hpp"
#include "drums/decode.hpp"
#include "drums/features.hpp"
#include "drums/nets.hpp"
#include "dsp/resample.hpp"
#include "model_file.hpp"

namespace dtt
{

DrumTranscriber::DrumTranscriber(const ModelFile& mf, const Backend& be)
    : mFeatures(std::make_unique<DrumFeatures>(mf))
    , mNets(std::make_unique<DrumNets>(mf, be))
{
    mSampleRate = static_cast<int>(mf.u32("dr.sample_rate"));
    mThreads = be.threads();
    mBe = &be;
    mDecoder = std::make_unique<DrumDecoder>(mf);
}

DrumTranscriber::~DrumTranscriber() = default;

std::vector<DrumHit> DrumTranscriber::transcribe(const float* audio44k, size_t n, DrumInfo* info) const
{
    // shorter than 0.1 s: nothing to transcribe
    if (n < static_cast<size_t>(mSampleRate / 10)) {
        if (info != nullptr) {
            info->router = std::numeric_limits<float>::quiet_NaN();
            info->model.clear();
        }

        return {};
    }

    int T = 0;
    std::vector<float> feats;
    {
        // the level-normalised signal and its 16 kHz version (dtt::resample standing in for the reference's soxr HQ)
        const std::vector<float> x = DrumFeatures::normalise(audio44k, n);
        const std::vector<float> x16 = resample(x.data(), n, mSampleRate, DrumFeatures::SR16, mThreads);
        feats = mFeatures->compute(x.data(), n, x16.data(), x16.size(), T, mThreads);
    }

    mBe->throwIfCancelled();

    // the drum-kit network runs only when the router picks it
    const DrumProbs P = mNets->run(feats.data(), T, false);

    std::string model;
    auto hits = mDecoder->decode(P, model);

    if (info != nullptr) {
        info->router = static_cast<float>(P.router);
        info->model = model;
    }

    return hits;
}

} // namespace dtt
