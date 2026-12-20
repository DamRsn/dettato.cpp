#pragma once

#include <cstddef>
#include <memory>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace dtt
{

class Backend;
class ModelFile;

/** DrumTranscriber.probabilities: all maps at 50 fps, row-major (frame, key). */
struct DrumProbs {
    double router = 0;
    int N = 0; // frames of every map
    int K = 0, KT = 0; // drum keys (61), timpani keys (13)
    std::vector<float> kit, kit_vel; // (N, K); empty when the drum-kit model was skipped
    std::vector<float> drum, timpani, vel; // (N, K), (N, KT), (N, K): the experts' average
    std::vector<double> routers; // each expert's sigmoid(router logit)
};

/**
 * The drum networks (dettato/drums/model.py): the drum-kit DrumNet and the orchestral experts, on one ggml backend.
 *
 * Everything but the recurrences runs in ggml graphs, built for the song at hand; the GRUs run on the host between them
 * (drums/gru_host.hpp), their input projections being the graphs' outputs.
 *
 * Per DrumNet: the stem CNN as one graph per input chunk (embed / embed_long, the reference's chunking), then the band
 * GRU; over the whole song, the conv block, the GRU block, the song attention (flash attention), the family towers'
 * GRUs and the heads. Per expert, additionally: the cq branch (GroupNorm over the whole song), the adapter with its
 * 2-layer GRU and attention, the heads and the router.
 */
class DrumNets
{
public:
    static constexpr int CQ_CHUNK_AUTO = -1;

    /** @param cq_chunk The window of the experts' cq branch in output frames (see cqChunk()). */
    DrumNets(const ModelFile& mf, const Backend& be, int cq_chunk = CQ_CHUNK_AUTO);
    ~DrumNets();

    /**
     * probabilities(feats): feats (T, 280) as float32 (the float16 values). The reference runs every model;
     * all_models = false skips the drum-kit model when the router reaches its threshold (its maps would not be read:
     * P.kit / P.kit_vel stay empty). The experts always run (the router needs them).
     */
    DrumProbs run(const float* feats, int T, bool all_models) const;

    /**
     * The cq branch runs over the whole song in one graph up to 1.5 windows of this many output frames (50 fps); longer
     * songs run it window by window in four passes (bounded memory, 2-3x its convolutions). 0: always one graph.
     * CQ_CHUNK_AUTO: 4000 on a GPU, 12000 on the CPU backend.
     */
    int cqChunk() const { return mCqChunk; }

    struct Net;
    struct Expert;

private:
    class Exec;
    struct Trunk;
    struct ExpertOut;
    DrumProbs run(Exec& ex, const float* feats, int T, bool all_models) const;

    /**
     * Throws when the backend lacks an op of any of the graphs: they are built as run() builds them, for a short input,
     * and not computed. Their size follows the song, so every run() checks its own again.
     */
    void checkOps() const;

    /** threads, here and below: for the recurrences, on the host. */
    std::vector<float>
        embedChunk(Exec& ex, const Net& w, const float* feats, int stride, int a, int b, int threads) const;
    std::vector<float>
        embed(Exec& ex, const Net& w, const float* feats, int stride, int T, bool long_path, int threads) const;

    /** The trunk and the heads of a DrumNet over the embedded song c (N, W). */
    Trunk trunk(Exec& ex, const Net& w, const std::vector<float>& c, int N, int threads) const;
    ggml_tensor* cqConv(struct ggml_context* ctx, const Expert& w, int i, struct ggml_tensor* x) const;
    ggml_tensor* cqProj(struct ggml_context* ctx, const Expert& w, struct ggml_tensor* z3) const;
    std::vector<float> cqChunked(Exec& ex, const Expert& w, const float* cqin, int T) const;

    ExpertOut expert(Exec& ex, const Expert& w, const float* feats, int T, int threads) const;

    const Backend& mBe;
    int mK = 0, mKT = 0, mW = 0, mNMel = 160, mNCq = 120, mChunk = 8000, mMargin = 200, mKitLongAbove = 9000;
    int mAttnHeads = 2, mExHeads = 4, mTbPad = 7, mTbDil = 1;

    // GPU: 80 s windows above 2 min (a 4-min song: 3 windows, ~0.26 GB of compute buffer instead of ~0.69 GB). CPU
    // (host memory, and the windows cost 2-3x the branch's convolutions): 4-min windows above 6 min (up to ~1 GB).
    int mCqChunk = 4000;
    float mThRouter = 0.5f;
    std::unique_ptr<Net> mKit;
    std::vector<std::unique_ptr<Expert>> mExperts;
};

} // namespace dtt
