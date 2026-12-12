#pragma once

// The grouper (dettato/grouper/core.py Grouper): every note into an instrument track, each track named by one of 73
// instruments.
//
//   notes + audio -> tuning normalisation (retune.hpp) -> the transcriber's pass on that audio, its hidden and stem
//   taps kept where a note can read them and gathered per note -> 24 s windows of notes through NoteNet (notenet.hpp,
//   on the ggml backend; front end on the CPU, front.hpp) -> per-note probabilities / embeddings -> decode.hpp ->
//   tracks.

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "grouper/decode.hpp"
#include "transcriber/transcriber.hpp"

namespace dtt
{

class Backend;
class GroupFront;
class ModelFile;
class NoteNet;

struct GroupTrack {
    std::string instrument;
    int program = 0;
    std::vector<std::array<double, 4>> notes; // onset s, offset s, pitch, velocity 1..127, sorted by onset
};

/** The model's per-note inputs (core.py features / _Song). */
struct GroupFeatures {
    int n = 0;
    std::vector<float> meta; // (n, 12) float32, notes sorted by (onset, pitch)
    std::vector<int8_t> feat; // (n, 3, 368)
    std::vector<float> fsc; // (n, 3), values rounded through float16
};

/**
 * Stage 3. Usage, with the one transcriber pass the pipeline shares between the evidence repairer and the grouper:
 *
 *     const Grouper::Retune rt = gr.retune(x16, n);
 *     auto store = gr.makeStoreSink();
 *     tr.run(rt.y.data(), rt.y.size(), options); // options: sink = store, both taps, sub_maps = &maps2
 *     auto f = gr.featuresFromStore(rt.y.data(), rt.y.size(), notes_y, *store, maps2, tr);
 *     auto P = gr.predict(rt.y.data(), rt.y.size(), f);
 *     auto tracks = gr.tracks(f, gr.decode(f, P), rt.r);
 */
class Grouper
{
public:
    Grouper(const ModelFile& mf, const Backend& be);
    ~Grouper();
    Grouper(const Grouper&) = delete;
    Grouper& operator=(const Grouper&) = delete;

    /**
     * The tuning normalisation: y is the audio on A440 (a copy of x16 when it is not retuned). delta: the tuning in
     * cents, with its strength; shift: the retune applied, in cents;
     * r: its ratio, a time on x16 being r times the time on y.
     */
    struct Retune {
        double delta = 0, strength = 0, shift = 0, r = 1;
        std::vector<float> y;
    };

    Retune retune(const float* x16, size_t n) const;

    /**
     * A sink for the transcriber pass on y (both taps, any hop that contains the hop-0.5 windows: 0.5 or 0.25). It
     * keeps the float16-accumulated taps of the hop-0.5 windows at the (frame, lane) pairs a note could read (near
     * onsets in the final maps), so that featuresFromStore can gather them later; memory grows with the note frames.
     */
    std::unique_ptr<TapSink> makeStoreSink() const;

    /**
     * The model's inputs for notes_y, (onset, offset, pitch) on y's time axis in any order. maps2: that pass's hop-0.5
     * sub-maps (RunOptions::sub_maps, sub_step 64000); store: the sink from makeStoreSink(); tr: a Transcriber built
     * with both the hidden and stem taps. Notes whose frames the store lacks are gathered from a pass over just the
     * hop-0.5 windows covering them (tr.run with RunOptions::only); progress reports that pass.
     */
    GroupFeatures featuresFromStore(const float* y,
                                    size_t n,
                                    const std::vector<std::array<double, 3>>& notes_y,
                                    TapSink& store,
                                    const Maps& maps2,
                                    Transcriber& tr,
                                    const std::function<bool(float)>& progress = {}) const;

    /**
     * Grouper.predict over a song: audio y (16 kHz) and its features. progress(fraction) after each batch of windows;
     * returning false cancels (throws Cancelled), as in Transcriber::run.
     */
    GroupPredictions predict(const float* y,
                             size_t n,
                             const GroupFeatures& f,
                             const std::function<bool(float)>& progress = {}) const;

    /** decode.py's decode: the notes of f in tracks, each with its instrument (an index into names()). */
    NoteGroups decode(const GroupFeatures& f, const GroupPredictions& P) const;

    /** Grouper._tracks: the decoded groups as tracks, largest first; times are multiplied by r. */
    std::vector<GroupTrack> tracks(const GroupFeatures& f, NoteGroups groups, double r) const;

    const GroupFront& front() const { return *mFront; }
    /** Frees the network's compute buffer (it is rebuilt by the next predict()). */
    void release();
    const NoteNet& net() const { return *mNet; }
    NoteNet& net() { return *mNet; }
    int instruments() const { return static_cast<int>(mNames.size()); }
    const std::vector<std::string>& names() const { return mNames; }
    const std::vector<int>& programs() const { return mPrograms; }
    const GroupDecodeParams& decodeParams() const { return mDec; }
    double windowS() const { return mWindowS; }
    double windowHop() const { return mWindowHop; }
    int maxNotes() const { return mMaxNotes; }

private:
    const Backend& mBe;
    std::unique_ptr<NoteNet> mNet;
    std::unique_ptr<GroupFront> mFront;
    std::vector<std::string> mNames;
    std::vector<int> mPrograms;
    std::vector<double> mCredit;
    std::vector<TrackHeadLayer> mTh;
    GroupDecodeParams mDec;
    double mWindowS = 24.0, mWindowHop = 0.5;
    int mMaxNotes = 768;
    int mBatch = 4;
};

} // namespace dtt
