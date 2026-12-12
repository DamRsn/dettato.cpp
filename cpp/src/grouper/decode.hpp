#pragma once

// The grouper's decode (dettato/grouper/decode.py), in double precision on the CPU: per-window average-linkage clusters
// chained across windows (Hungarian matching), size-weighted agglomeration of the tracklets, k-means refines,
// small-track folding, absorb_small, track-head naming with expected credit, merging. scipy's linkage / fcluster /
// linear_sum_assignment are ported so ties break the same way.

#include <utility>
#include <vector>

namespace dtt
{

/** One window's predictions as Grouper.predict keeps them in `wins` (values already rounded through float16). */
struct GroupWindow {
    double t0 = 0;
    std::vector<int> sel; // note indices of the window
    std::vector<float> emb; // (m, E) row-major
    std::vector<float> probs; // (m, K) row-major
};

/** Grouper.predict's output. */
struct GroupPredictions {
    int n = 0, K = 0, E = 0, D = 0;
    double W = 0; // window length, s
    std::vector<float> probs; // (n, K) float32
    std::vector<float> emb; // (n, E) float32 unit vectors
    std::vector<float> h; // (n, D), values rounded through float16 (Python keeps them as float16)
    std::vector<GroupWindow> wins;
};

struct GroupDecodeParams {
    double tau = 0.1, tau2 = 0.4, lam = 0.5;
    int min_notes = 30, refine = 2;
    double alpha = 0.5;
    bool ec = true, merge = true;
    double absorb = 0.3, absorb_frac = 0.25;
};

/** One Linear layer of the track head, applied in float64: y = w x + b, w (out, in) row-major. */
struct TrackHeadLayer {
    int out = 0, in = 0;
    std::vector<double> w, b;
};

/** The decoded tracks: each an instrument's index and the ids of its notes, ascending. */
using NoteGroups = std::vector<std::pair<int, std::vector<int>>>;

/**
 * decode(P, (on, off, pitch), th, **params) -> the tracks in the order Python's dict yields them.
 * credit: (K, K) row-major CREDIT matrix (predicted, true).
 */
NoteGroups groupDecode(const GroupPredictions& P,
                       const std::vector<double>& on,
                       const std::vector<double>& off,
                       const std::vector<double>& pitch,
                       const std::vector<TrackHeadLayer>& th,
                       const GroupDecodeParams& prm,
                       const std::vector<double>& credit);

} // namespace dtt
