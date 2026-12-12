#include "drums/drums.hpp"

#include <cmath>
#include <limits>

#include "backend.hpp"
#include "common.hpp"
#include "drums/decode.hpp"
#include "drums/features.hpp"
#include "drums/nets.hpp"
#include "model_file.hpp"

namespace dtt
{

DrumTranscriber::DrumTranscriber(const ModelFile& mf, const Backend& be)
    : mFeatures(std::make_unique<DrumFeatures>(mf))
    , mNets(std::make_unique<DrumNets>(mf, be))
{
    mSampleRate = static_cast<int>(mf.u32("dr.sample_rate"));
    mMinSourceRate = static_cast<int>(mf.u32("dr.min_source_rate"));
    mThreads = be.threads();
    mBe = &be;
    mDecoder = std::make_unique<DrumDecoder>(mf);
}

DrumTranscriber::~DrumTranscriber() = default;

std::vector<DrumHit> DrumTranscriber::transcribe(const float* audio44k, size_t n, DrumInfo* info) const
{
    return run(audio44k, n, nullptr, info);
}

std::vector<DrumHit> DrumTranscriber::transcribe(
    const float* audio44k, size_t n, const float* audio16k, size_t n16, DrumInfo* info) const
{
    if (audio16k == nullptr) {
        return run(audio44k, n, nullptr, info);
    }

    // x16 = resample(x44 * gain) = gain * resample(x44): the features multiply by the gain as numpy does (float32)
    const float g32 = static_cast<float>(DrumFeatures::levelGain(audio44k, n));
    std::vector<float> x16(n16);

    for (size_t i = 0; i < n16; i++) {
        x16[i] = audio16k[i] * g32;
    }

    return run(audio44k, n, &x16, info);
}

std::vector<DrumHit>
    DrumTranscriber::run(const float* audio44k, size_t n, const std::vector<float>* x16, DrumInfo* info) const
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
    const auto feats = mFeatures->compute(audio44k, n, T, x16, mThreads);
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
