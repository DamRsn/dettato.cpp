// The grouper's decode (dettato/grouper/decode.py), in double precision on the CPU.

#include "grouper/decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace dtt
{

namespace
{
    constexpr double INF = std::numeric_limits<double>::infinity();

    double dot(const double* a, const double* b, int n)
    {
        return std::inner_product(a, a + n, b, 0.0);
    }

    /** The first largest of n values. */
    template <typename T>
    int argmax(const T* v, int n)
    {
        return static_cast<int>(std::max_element(v, v + n) - v);
    }

    /** Rows of length K, each scaled to unit length, in place. */
    void normaliseRows(std::vector<double>& x, int K)
    {
        for (size_t r = 0; r < x.size(); r += K) {
            const double norm = std::max(std::sqrt(dot(&x[r], &x[r], K)), 1e-9);

            for (int k = 0; k < K; k++) {
                x[r + k] /= norm;
            }
        }
    }

    /** The rows of x (row length K) picked by idx, as a new matrix. */
    std::vector<double> rows(const std::vector<double>& x, int K, const std::vector<int>& idx)
    {
        std::vector<double> out(idx.size() * K);

        for (size_t r = 0; r < idx.size(); r++) {
            std::copy_n(&x[static_cast<size_t>(idx[r]) * K], K, &out[r * K]);
        }

        return out;
    }

    /** The sums of the rows of x (row length K) that share a label: (n_labels, K). */
    std::vector<double> sumByLabel(const std::vector<double>& x, int K, const std::vector<int>& label, int n_labels)
    {
        std::vector<double> sums(static_cast<size_t>(n_labels) * K, 0.0);

        for (size_t r = 0; r < label.size(); r++) {
            for (int k = 0; k < K; k++) {
                sums[static_cast<size_t>(label[r]) * K + k] += x[r * K + k];
            }
        }

        return sums;
    }

    /** np.unique(x, return_inverse=True): the distinct values in ascending order and each element's place in them. */
    void unique(const std::vector<int>& x, std::vector<int>& values, std::vector<int>& inverse)
    {
        values = x;
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        inverse.resize(x.size());

        for (size_t i = 0; i < x.size(); i++) {
            inverse[i] = static_cast<int>(std::lower_bound(values.begin(), values.end(), x[i]) - values.begin());
        }
    }

    /** How many times each of 0 .. n - 1 occurs in x. */
    std::vector<double> counts(const std::vector<int>& x, int n)
    {
        std::vector<double> c(static_cast<size_t>(n), 0.0);

        for (int v: x) {
            c[v] += 1.0;
        }

        return c;
    }

    /** The indices of v, by ascending value; equal values keep their order. */
    std::vector<int> sortedOrder(const std::vector<double>& v)
    {
        std::vector<int> order(v.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] < v[b]; });
        return order;
    }

    // ----------------------------------------------------------------------------------------------- clustering
    /**
     * Merges the two closest of n clusters until no two are within `limit` of each other. D holds their (n, n)
     * distances, INF where two may not merge. When cluster j is merged into cluster i, `merged(i, j, D, d)` writes to
     * d[t] the distance from the result to every cluster t (D is still as it was before the merge). Returns the
     * cluster each one ends up in.
     */
    template <class Merged>
    std::vector<int> agglomerate(std::vector<double> D, int n, double limit, const Merged& merged)
    {
        std::vector<int> into(static_cast<size_t>(n));
        std::iota(into.begin(), into.end(), 0);
        std::vector<char> left(static_cast<size_t>(n), 1); // the clusters not merged into another

        for (int i = 0; i < n; i++) {
            D[static_cast<size_t>(i) * n + i] = INF;
        }

        // every row's smallest distance and its column, kept up to date: the closest pair is the smallest of them
        std::vector<double> row_min(static_cast<size_t>(n));
        std::vector<int> row_arg(static_cast<size_t>(n));
        auto scanRow = [&](int r) {
            const double* row = &D[static_cast<size_t>(r) * n];
            row_arg[r] = static_cast<int>(std::min_element(row, row + n) - row);
            row_min[r] = row[row_arg[r]];
        };

        for (int r = 0; r < n; r++) {
            scanRow(r);
        }

        std::vector<double> d(static_cast<size_t>(n));

        while (true) {
            const int i = static_cast<int>(std::min_element(row_min.begin(), row_min.end()) - row_min.begin());
            const int j = row_arg[i];

            // none left to merge (every distance infinite), or none close enough
            if (std::isinf(row_min[i]) || !(row_min[i] <= limit)) {
                break;
            }

            merged(i, j, D, d);
            left[j] = 0;
            std::replace(into.begin(), into.end(), j, i);

            for (int t = 0; t < n; t++) {
                const double dt = left[t] && t != i ? d[t] : INF;
                D[static_cast<size_t>(i) * n + t] = dt;
                D[static_cast<size_t>(t) * n + i] = dt;
                D[static_cast<size_t>(j) * n + t] = INF;
                D[static_cast<size_t>(t) * n + j] = INF;
            }

            scanRow(i);
            scanRow(j);

            for (int t = 0; t < n; t++) {
                if (t == i || t == j) {
                    continue;
                }

                const double dt = D[static_cast<size_t>(t) * n + i];

                if (row_arg[t] == i || row_arg[t] == j) {
                    scanRow(t);
                } else if (dt < row_min[t] || (dt == row_min[t] && i < row_arg[t])) {
                    row_min[t] = dt;
                    row_arg[t] = i;
                }
            }
        }

        return into;
    }

    /**
     * Average-linkage clustering of m points, cut at distance t: scipy's fcluster(linkage(y, "average"), t,
     * "distance"). D: their (m, m) distances. Returns each point's cluster, numbered from 0 in order of appearance.
     */
    std::vector<int> averageLinkage(std::vector<double> D, int m, double t)
    {
        std::vector<double> size(static_cast<size_t>(m), 1.0);
        const std::vector<int> into =
            agglomerate(std::move(D), m, t, [&](int i, int j, const std::vector<double>& dist, std::vector<double>& d) {
                for (int k = 0; k < m; k++) {
                    d[k] = (size[i] * dist[static_cast<size_t>(i) * m + k]
                            + size[j] * dist[static_cast<size_t>(j) * m + k])
                           / (size[i] + size[j]);
                }

                size[i] += size[j];
            });

        std::vector<int> label(static_cast<size_t>(m)), label_of(static_cast<size_t>(m), -1);
        int n_labels = 0;

        for (int i = 0; i < m; i++) {
            if (label_of[into[i]] < 0) {
                label_of[into[i]] = n_labels++;
            }

            label[i] = label_of[into[i]];
        }

        return label;
    }

    // ----------------------------------------------------------------------------------------------- assignment
    // The rectangular linear sum assignment problem, solved as SciPy's linear_sum_assignment solves it (a port of
    // scipy/optimize/rectangular_lsap/rectangular_lsap.cpp, BSD-3-Clause: see NOTICE): shortest augmenting paths.
    int64_t augmentingPath(int64_t nc,
                           const double* cost,
                           std::vector<double>& u,
                           std::vector<double>& v,
                           std::vector<int64_t>& path,
                           std::vector<int64_t>& row4col,
                           std::vector<double>& spc,
                           int64_t i,
                           std::vector<char>& SR,
                           std::vector<char>& SC,
                           std::vector<int64_t>& remaining,
                           double* p_minVal)
    {
        double minVal = 0;
        int64_t num_remaining = nc;

        for (int64_t it = 0; it < nc; it++) {
            remaining[it] = nc - it - 1;
        }

        std::fill(SR.begin(), SR.end(), 0);
        std::fill(SC.begin(), SC.end(), 0);
        std::fill(spc.begin(), spc.end(), INF);
        int64_t sink = -1;

        while (sink == -1) {
            int64_t index = -1;
            double lowest = INF;
            SR[i] = 1;

            for (int64_t it = 0; it < num_remaining; it++) {
                const int64_t j = remaining[it];
                const double r = minVal + cost[i * nc + j] - u[i] - v[j];

                if (r < spc[j]) {
                    path[j] = i;
                    spc[j] = r;
                }

                if (spc[j] < lowest || (spc[j] == lowest && row4col[j] == -1)) {
                    lowest = spc[j];
                    index = it;
                }
            }

            minVal = lowest;

            if (minVal == INF) {
                return -1;
            }

            const int64_t j = remaining[index];

            if (row4col[j] == -1) {
                sink = j;
            } else {
                i = row4col[j];
            }

            SC[j] = 1;
            remaining[index] = remaining[--num_remaining];
        }

        *p_minVal = minVal;
        return sink;
    }

    /** scipy linear_sum_assignment(cost) (minimise), cost (nr, nc) row-major -> (row_ind, col_ind). */
    void linearSumAssignment(
        const std::vector<double>& cost_in, int nr_in, int nc_in, std::vector<int>& rows, std::vector<int>& cols)
    {
        rows.clear();
        cols.clear();
        int64_t nr = nr_in, nc = nc_in;

        if (nr == 0 || nc == 0) {
            return;
        }

        const bool transpose = nc < nr;
        std::vector<double> cost(cost_in.begin(), cost_in.begin() + nr * nc);

        if (transpose) {
            std::vector<double> t(static_cast<size_t>(nr * nc));

            for (int64_t i = 0; i < nr; i++) {
                for (int64_t j = 0; j < nc; j++) {
                    t[j * nr + i] = cost[i * nc + j];
                }
            }

            cost.swap(t);
            std::swap(nr, nc);
        }

        for (double c: cost) {
            if (c != c || c == -INF) {
                throw std::invalid_argument("linearSumAssignment: invalid cost");
            }
        }

        std::vector<double> u(nr, 0), v(nc, 0), spc(nc);
        std::vector<int64_t> path(nc, -1), col4row(nr, -1), row4col(nc, -1), remaining(nc);
        std::vector<char> SR(nr), SC(nc);

        for (int64_t curRow = 0; curRow < nr; curRow++) {
            double minVal;
            const int64_t sink =
                augmentingPath(nc, cost.data(), u, v, path, row4col, spc, curRow, SR, SC, remaining, &minVal);

            if (sink < 0) {
                throw std::invalid_argument("linearSumAssignment: infeasible cost matrix");
            }

            u[curRow] += minVal;

            for (int64_t i = 0; i < nr; i++) {
                if (SR[i] && i != curRow) {
                    u[i] += minVal - spc[col4row[i]];
                }
            }

            for (int64_t j = 0; j < nc; j++) {
                if (SC[j]) {
                    v[j] -= minVal - spc[j];
                }
            }

            int64_t j = sink;

            while (true) {
                const int64_t i = path[j];
                row4col[j] = i;
                std::swap(col4row[i], j);

                if (i == curRow) {
                    break;
                }
            }
        }

        if (transpose) {
            std::vector<int64_t> order(nr);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return col4row[a] < col4row[b]; });

            for (int64_t q: order) {
                rows.push_back(static_cast<int>(col4row[q]));
                cols.push_back(static_cast<int>(q));
            }
        } else {
            for (int64_t i = 0; i < nr; i++) {
                rows.push_back(static_cast<int>(i));
                cols.push_back(static_cast<int>(col4row[i]));
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- decode.py
    /** _cluster: one window's notes clustered on 1 - e e^T + lam (1 - p p^T), p row-normalised, cut at tau. */
    std::vector<int> clusterWindow(const GroupWindow& w, int E, int K, double tau, double lam)
    {
        const int m = static_cast<int>(w.sel.size());
        const std::vector<double> e(w.emb.begin(), w.emb.end());
        std::vector<double> p(w.probs.begin(), w.probs.end());
        normaliseRows(p, K);
        std::vector<double> D(static_cast<size_t>(m) * m, 0.0);

        for (int i = 0; i < m; i++) {
            for (int j = i + 1; j < m; j++) {
                double d = 1.0 - dot(&e[static_cast<size_t>(i) * E], &e[static_cast<size_t>(j) * E], E);

                if (lam > 0) {
                    d += lam * (1.0 - dot(&p[static_cast<size_t>(i) * K], &p[static_cast<size_t>(j) * K], K));
                }

                D[static_cast<size_t>(i) * m + j] = D[static_cast<size_t>(j) * m + i] = std::max(d, 0.0);
            }
        }

        return averageLinkage(std::move(D), m, tau);
    }

    /** _chain: every window's clusters, matched with the tracks its notes already have. -> each note's track. */
    std::vector<int> groupChain(const GroupPredictions& P, const std::vector<double>& on, double tau, double lam)
    {
        const int n = P.n;
        std::vector<int> track(n, -1), owner(n, -1);
        std::vector<double> best_w(n, -1.0);
        int n_glob = 0;
        const double W = P.W;
        std::vector<size_t> order(P.wins.size());
        std::iota(order.begin(), order.end(), size_t {0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return P.wins[a].t0 < P.wins[b].t0; });

        for (size_t wi: order) {
            const GroupWindow& w = P.wins[wi];
            const int m = static_cast<int>(w.sel.size());

            if (m == 0) {
                continue;
            }

            const std::vector<int> lab = clusterWindow(w, P.E, P.K, tau, lam);
            const int nl = *std::max_element(lab.begin(), lab.end()) + 1;
            std::vector<int> glob_of(nl, -1);
            std::vector<int> prev(m), gids;

            for (int i = 0; i < m; i++) {
                prev[i] = owner[w.sel[i]];

                if (prev[i] >= 0) {
                    gids.push_back(prev[i]);
                }
            }

            // a cluster takes the track it shares the most notes with (one cluster per track)
            if (!gids.empty()) {
                std::sort(gids.begin(), gids.end());
                gids.erase(std::unique(gids.begin(), gids.end()), gids.end());
                const int ng = static_cast<int>(gids.size());
                std::vector<double> overlap(static_cast<size_t>(nl) * ng, 0.0), cost(overlap.size());

                for (int i = 0; i < m; i++) {
                    if (prev[i] >= 0) {
                        const int c =
                            static_cast<int>(std::lower_bound(gids.begin(), gids.end(), prev[i]) - gids.begin());
                        overlap[static_cast<size_t>(lab[i]) * ng + c] += 1.0;
                    }
                }

                for (size_t q = 0; q < overlap.size(); q++) {
                    cost[q] = -overlap[q];
                }

                std::vector<int> r, c;
                linearSumAssignment(cost, nl, ng, r, c);

                for (size_t q = 0; q < r.size(); q++) {
                    if (overlap[static_cast<size_t>(r[q]) * ng + c[q]] > 0) {
                        glob_of[r[q]] = gids[c[q]];
                    }
                }
            }

            for (int li = 0; li < nl; li++) {
                if (glob_of[li] < 0) {
                    glob_of[li] = n_glob++;
                }
            }

            // a note keeps the track of the window it is most central in
            for (int i = 0; i < m; i++) {
                const int s = w.sel[i];
                const int g = glob_of[lab[i]];
                owner[s] = g;
                const double wt = std::min(std::max(1.0 - std::abs((on[s] - w.t0) / W - 0.5) * 2, 0.05), 1.0);

                if (wt > best_w[s]) {
                    track[s] = g;
                    best_w[s] = wt;
                }
            }
        }

        return track;
    }

    /**
     * _agglo: the M tracklets merged while two are within tau2 of each other. A tracklet is its mean embedding `me`
     * (M, E) and mean instrument vector `mp` (M, K); the distance is (1 - me me^T) + lam (1 - mp mp^T), and a merged
     * tracklet has the size-weighted means. Above `cap` tracklets only the largest start out able to merge.
     */
    std::vector<int> agglo(
        std::vector<double> me, int E, std::vector<double> mp, int K, double lam, std::vector<double> size, double tau2)
    {
        constexpr int cap = 600;
        const int M = static_cast<int>(size.size());
        auto distance = [&](int a, int b) {
            double d = 1.0 - dot(&me[static_cast<size_t>(a) * E], &me[static_cast<size_t>(b) * E], E);

            if (lam > 0) {
                d += lam * (1.0 - dot(&mp[static_cast<size_t>(a) * K], &mp[static_cast<size_t>(b) * K], K));
            }

            return d;
        };

        std::vector<double> D(static_cast<size_t>(M) * M);

        for (int a = 0; a < M; a++) {
            for (int b = a; b < M; b++) {
                D[static_cast<size_t>(a) * M + b] = D[static_cast<size_t>(b) * M + a] = distance(a, b);
            }
        }

        if (M > cap) {
            std::vector<double> negative_size(size);

            for (double& v: negative_size) {
                v = -v;
            }

            const std::vector<int> largest_first = sortedOrder(negative_size);

            for (int q = cap; q < M; q++) {
                const int s = largest_first[q];

                for (int t = 0; t < M; t++) {
                    D[static_cast<size_t>(s) * M + t] = INF;
                    D[static_cast<size_t>(t) * M + s] = INF;
                }
            }
        }

        return agglomerate(
            std::move(D), M, tau2, [&](int i, int j, const std::vector<double>&, std::vector<double>& d) {
                for (int e = 0; e < E; e++) {
                    double& a = me[static_cast<size_t>(i) * E + e];
                    a = (size[i] * a + size[j] * me[static_cast<size_t>(j) * E + e]) / (size[i] + size[j]);
                }

                for (int k = 0; k < K; k++) {
                    double& a = mp[static_cast<size_t>(i) * K + k];
                    a = (size[i] * a + size[j] * mp[static_cast<size_t>(j) * K + k]) / (size[i] + size[j]);
                }

                size[i] += size[j];

                for (int t = 0; t < M; t++) {
                    d[t] = distance(t, i);
                }
            });
    }

    /** _tracklet: the chained tracks, then merged by agglo(). -> each note's track, -1 for a note without one. */
    std::vector<int>
        groupTracklet(const GroupPredictions& P, const std::vector<double>& on, double tau1, double tau2, double lam)
    {
        const std::vector<int> tr = groupChain(P, on, tau1, lam);
        std::vector<int> idx;

        for (int i = 0; i < static_cast<int>(tr.size()); i++) {
            if (tr[i] >= 0) {
                idx.push_back(i);
            }
        }

        std::vector<int> sub(idx.size()), tids, inv;

        for (size_t r = 0; r < idx.size(); r++) {
            sub[r] = tr[idx[r]];
        }

        unique(sub, tids, inv);
        const int M = static_cast<int>(tids.size());

        if (M < 2) {
            return tr;
        }

        // every tracklet's mean embedding and mean (unit-length) instrument vector
        const int E = P.E, K = P.K;
        std::vector<double> emb(idx.size() * E), probs(idx.size() * K);

        for (size_t r = 0; r < idx.size(); r++) {
            std::copy_n(&P.emb[static_cast<size_t>(idx[r]) * E], E, &emb[r * E]);
            std::copy_n(&P.probs[static_cast<size_t>(idx[r]) * K], K, &probs[r * K]);
        }

        normaliseRows(probs, K);
        const std::vector<double> size = counts(inv, M);
        std::vector<double> me = sumByLabel(emb, E, inv, M), mp = sumByLabel(probs, K, inv, M);

        for (int t = 0; t < M; t++) {
            for (int e = 0; e < E; e++) {
                me[static_cast<size_t>(t) * E + e] /= size[t];
            }

            for (int k = 0; k < K; k++) {
                mp[static_cast<size_t>(t) * K + k] /= size[t];
            }
        }

        const std::vector<int> lab = agglo(std::move(me), E, std::move(mp), K, lam, size, tau2);
        std::vector<int> out(tr.size(), -1);

        for (size_t r = 0; r < idx.size(); r++) {
            out[idx[r]] = lab[inv[r]];
        }

        return out;
    }

    /** track_stats: pitch mean / spread / lowest / highest (as pitch / 64 - 1), log size and the share of notes that
     *  sound together with another. */
    std::vector<double>
        trackStats(const std::vector<double>& on, const std::vector<double>& off, const std::vector<double>& pitch)
    {
        const size_t n = pitch.size();
        std::vector<double> p(n);

        for (size_t i = 0; i < n; i++) {
            p[i] = pitch[i] / 64.0 - 1.0;
        }

        double poly = 0.0;

        if (n <= 3000) {
            for (size_t i = 0; i < n; i++) {
                int overlapping = 0; // as track_stats counts: the note itself too, when it lasts over 30 ms

                for (size_t j = 0; j < n; j++) {
                    overlapping += std::min(off[i], off[j]) > std::max(on[i], on[j]) + 0.03;
                }

                poly += overlapping > 1 ? 1.0 : 0.0;
            }

            poly /= static_cast<double>(n);
        }

        const double mean = std::accumulate(p.begin(), p.end(), 0.0) / static_cast<double>(n);
        double var = 0.0;

        for (double v: p) {
            var += (v - mean) * (v - mean);
        }

        return {mean,
                std::sqrt(var / static_cast<double>(n)),
                *std::min_element(p.begin(), p.end()),
                *std::max_element(p.begin(), p.end()),
                std::log1p(static_cast<double>(n)) / 5,
                poly};
    }

    /** The log-probabilities of a track's instrument: its notes' summed probabilities, mixed (alpha) with the track
     *  head's reading of the notes' mean hidden state and the track's statistics. */
    std::vector<double> trackLogits(const std::vector<int>& ids,
                                    const GroupPredictions& P,
                                    const std::vector<double>& on,
                                    const std::vector<double>& off,
                                    const std::vector<double>& pitch,
                                    const std::vector<TrackHeadLayer>& th,
                                    double alpha)
    {
        const int K = P.K;
        std::vector<double> pn(K, 0.0);

        for (int i: ids) {
            for (int k = 0; k < K; k++) {
                pn[k] += static_cast<double>(P.probs[static_cast<size_t>(i) * K + k]);
            }
        }

        const double ps = std::accumulate(pn.begin(), pn.end(), 0.0);
        std::vector<double> ln(K);

        for (int k = 0; k < K; k++) {
            ln[k] = std::log(std::max(pn[k] / ps, 1e-9));
        }

        if (th.empty() || alpha <= 0 || P.h.empty()) {
            return ln;
        }

        // the track head's input: the mean hidden state, then the track's statistics
        const int D = P.D;
        std::vector<double> x(D, 0.0);

        for (int i: ids) {
            for (int d = 0; d < D; d++) {
                x[d] += static_cast<double>(P.h[static_cast<size_t>(i) * D + d]) / static_cast<double>(ids.size());
            }
        }

        std::vector<double> ton(ids.size()), toff(ids.size()), tp(ids.size());

        for (size_t q = 0; q < ids.size(); q++) {
            ton[q] = on[ids[q]];
            toff[q] = std::max(off[ids[q]], on[ids[q]] + 0.02);
            tp[q] = pitch[ids[q]];
        }

        const std::vector<double> st = trackStats(ton, toff, tp);
        x.insert(x.end(), st.begin(), st.end());

        // Linear layers with GELU between them
        for (size_t li = 0; li < th.size(); li++) {
            const TrackHeadLayer& L = th[li];

            if (static_cast<int>(x.size()) != L.in) {
                throw std::invalid_argument("track head: input size mismatch");
            }

            std::vector<double> y(L.out);

            for (int o = 0; o < L.out; o++) {
                y[o] = dot(&L.w[static_cast<size_t>(o) * L.in], x.data(), L.in) + L.b[o];
            }

            if (li + 1 < th.size()) {
                for (double& v: y) {
                    v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
                }
            }

            x.swap(y);
        }

        // log_softmax
        const double mx = *std::max_element(x.begin(), x.end());
        double sum_exp = 0.0;

        for (double v: x) {
            sum_exp += std::exp(v - mx);
        }

        std::vector<double> z(K);

        for (int k = 0; k < K; k++) {
            z[k] = alpha * (x[k] - mx - std::log(sum_exp)) + (1 - alpha) * ln[k];
        }

        return z;
    }

    /**
     * absorb_small: a track with less than `frac` of the notes whose centre is within tau_a (1 - share / frac) of a
     * larger track's is dissolved, each of its notes going to the larger track it is nearest to. Repeated until no
     * track qualifies. inv: each note's track; emb: (n, E).
     */
    std::vector<int> absorbSmall(std::vector<int> inv, const std::vector<double>& emb, int E, double frac, double tau_a)
    {
        const int n = static_cast<int>(inv.size());

        if (n == 0 || frac <= 0 || tau_a <= 0) {
            return inv;
        }

        std::vector<double> e = emb;
        normaliseRows(e, E);

        while (true) {
            std::vector<int> tids, lab;
            unique(inv, tids, lab);
            const int M = static_cast<int>(tids.size());

            if (M < 2) {
                break;
            }

            const std::vector<double> size = counts(lab, M);
            std::vector<double> cen = sumByLabel(e, E, lab, M);

            for (int t = 0; t < M; t++) {
                for (int d = 0; d < E; d++) {
                    cen[static_cast<size_t>(t) * E + d] /= size[t];
                }
            }

            bool absorbed = false;

            for (int t: sortedOrder(size)) { // smallest first
                const double share = size[t] / static_cast<double>(n);

                if (share >= frac) {
                    break;
                }

                std::vector<int> big;

                for (int q = 0; q < M; q++) {
                    if (size[q] > size[t]) {
                        big.push_back(q);
                    }
                }

                const double within = tau_a * (1.0 - share / frac);
                const bool near = std::any_of(big.begin(), big.end(), [&](int q) {
                    return 1.0 - dot(&cen[static_cast<size_t>(q) * E], &cen[static_cast<size_t>(t) * E], E) < within;
                });

                if (!near) {
                    continue;
                }

                std::vector<double> cb = rows(cen, E, big);
                normaliseRows(cb, E);
                std::vector<double> score(big.size());

                for (int r = 0; r < n; r++) {
                    if (lab[r] != t) {
                        continue;
                    }

                    for (size_t b = 0; b < big.size(); b++) {
                        score[b] = dot(&e[static_cast<size_t>(r) * E], &cb[b * E], E);
                    }

                    inv[r] = tids[big[argmax(score.data(), static_cast<int>(big.size()))]];
                }

                absorbed = true;
                break; // sizes and centres changed: start over
            }

            if (!absorbed) {
                break;
            }
        }

        return inv;
    }
} // namespace

NoteGroups groupDecode(const GroupPredictions& P,
                       const std::vector<double>& on,
                       const std::vector<double>& off,
                       const std::vector<double>& pitch,
                       const std::vector<TrackHeadLayer>& th,
                       const GroupDecodeParams& prm,
                       const std::vector<double>& credit)
{
    const int n = static_cast<int>(on.size());

    if (n == 0) {
        return {};
    }

    if (P.n != n || static_cast<int>(off.size()) != n || static_cast<int>(pitch.size()) != n) {
        throw std::invalid_argument("groupDecode: note count mismatch");
    }

    const int E = P.E, K = P.K;

    if (static_cast<int64_t>(credit.size()) != static_cast<int64_t>(K) * K) {
        throw std::invalid_argument("groupDecode: CREDIT is not K x K");
    }

    // the tracklets chained across the windows and agglomerated; idx: the notes that have a track
    const std::vector<int> track = groupTracklet(P, on, prm.tau, prm.tau2, prm.lam);
    std::vector<int> idx;

    for (int i = 0; i < n; i++) {
        if (track[i] >= 0) {
            idx.push_back(i);
        }
    }

    if (idx.empty()) {
        return {};
    }

    const int ni = static_cast<int>(idx.size());
    std::vector<int> sub(ni), tids, inv;

    for (int r = 0; r < ni; r++) {
        sub[r] = track[idx[r]];
    }

    unique(sub, tids, inv);
    const int T = static_cast<int>(tids.size());
    std::vector<double> size = counts(inv, T);
    std::vector<double> emb(static_cast<size_t>(ni) * E), pr(static_cast<size_t>(ni) * K);

    for (int r = 0; r < ni; r++) {
        std::copy_n(&P.emb[static_cast<size_t>(idx[r]) * E], E, &emb[static_cast<size_t>(r) * E]);
        std::copy_n(&P.probs[static_cast<size_t>(idx[r]) * K], K, &pr[static_cast<size_t>(r) * K]);
    }

    std::vector<double> pr_unit = pr;
    normaliseRows(pr_unit, K);
    auto bigTracks = [&] {
        std::vector<int> big;

        for (int t = 0; t < T; t++) {
            if (size[t] >= prm.min_notes) {
                big.push_back(t);
            }
        }

        return big;
    };

    // refine: every note to the big track whose centre (embedding, and instrument vector weighted lam) it is nearest
    for (int it = 0; it < prm.refine; it++) {
        const std::vector<int> big = bigTracks();

        if (big.size() < 2) {
            break;
        }

        const int nb = static_cast<int>(big.size());
        std::vector<double> ce = rows(sumByLabel(emb, E, inv, T), E, big);
        std::vector<double> cp = rows(sumByLabel(pr, K, inv, T), K, big);
        normaliseRows(ce, E);
        normaliseRows(cp, K);
        std::vector<double> score(nb);

        for (int r = 0; r < ni; r++) {
            for (int b = 0; b < nb; b++) {
                score[b] = dot(&emb[static_cast<size_t>(r) * E], &ce[static_cast<size_t>(b) * E], E);

                if (prm.lam > 0) {
                    score[b] += prm.lam * dot(&pr_unit[static_cast<size_t>(r) * K], &cp[static_cast<size_t>(b) * K], K);
                }
            }

            inv[r] = big[argmax(score.data(), nb)];
        }

        size = counts(inv, T);
    }

    // fold every small track into the big one whose instrument mass is most like its own
    std::vector<double> mass = sumByLabel(pr, K, inv, T);
    normaliseRows(mass, K);
    std::vector<int> big = bigTracks();

    if (big.empty()) {
        big.push_back(argmax(size.data(), T));
    }

    for (int t = 0; t < T; t++) {
        if (size[t] == 0 || std::find(big.begin(), big.end(), t) != big.end()) {
            continue;
        }

        std::vector<double> score(big.size());

        for (size_t b = 0; b < big.size(); b++) {
            score[b] = dot(&mass[static_cast<size_t>(big[b]) * K], &mass[static_cast<size_t>(t) * K], K);
        }

        std::replace(inv.begin(), inv.end(), t, big[argmax(score.data(), static_cast<int>(big.size()))]);
    }

    if (prm.absorb > 0 && prm.absorb_frac > 0) {
        inv = absorbSmall(inv, emb, E, prm.absorb_frac, prm.absorb);
    }

    // naming: the instrument with the highest expected credit; tracks of the same name merge (in first-seen order)
    std::vector<int> ts, unused;
    unique(inv, ts, unused);
    NoteGroups out;
    std::map<int, size_t> pos;

    for (int t: ts) {
        std::vector<int> ids;

        for (int r = 0; r < ni; r++) {
            if (inv[r] == t) {
                ids.push_back(idx[r]);
            }
        }

        const std::vector<double> z = trackLogits(ids, P, on, off, pitch, th, prm.alpha);
        int k = argmax(z.data(), K);

        if (prm.ec) {
            // softmax(z), without its normalisation, weighs the credit each instrument would earn
            const double zm = *std::max_element(z.begin(), z.end());
            std::vector<double> q(K), expected(K);

            for (int c = 0; c < K; c++) {
                q[c] = std::exp(z[c] - zm);
            }

            for (int c = 0; c < K; c++) {
                expected[c] = dot(&credit[static_cast<size_t>(c) * K], q.data(), K);
            }

            k = argmax(expected.data(), K);
        }

        auto it = prm.merge ? pos.find(k) : pos.end();

        if (it != pos.end()) {
            auto& dst = out[it->second].second;
            dst.insert(dst.end(), ids.begin(), ids.end());
        } else {
            if (prm.merge) {
                pos[k] = out.size();
            }

            out.emplace_back(k, ids);
        }
    }

    for (auto& [k, ids]: out) {
        std::sort(ids.begin(), ids.end());
    }

    return out;
}

} // namespace dtt
