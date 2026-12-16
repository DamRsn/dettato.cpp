#pragma once

#include <algorithm>
#include <future>
#include <vector>

namespace dtt
{

/**
 * Splits [0, n) into up to `threads` ranges and calls f(begin, end) for each, one of them on the calling thread. Returns
 * when all are done and rethrows what f threw. No thread outlives the call whatever throws, starting a thread included:
 * the future of a std::async waits for its thread when it is destroyed.
 */
template <class Index, class F>
void parallelRanges(Index n, int threads, const F& f)
{
    if (n <= 0) {
        return;
    }

    const Index count = std::min(static_cast<Index>(std::max(threads, 1)), n);
    const Index size = (n + count - 1) / count;
    std::vector<std::future<void>> others;

    for (Index begin = size; begin < n; begin += size) {
        const Index end = std::min(n, begin + size);
        others.push_back(std::async(std::launch::async, [&f, begin, end] { f(begin, end); }));
    }

    f(Index {0}, size);

    for (std::future<void>& other: others) {
        other.get();
    }
}

/** Calls f(i) for every i in [0, n) on up to `threads` threads, as parallelRanges() does. */
template <class Index, class F>
void parallelFor(Index n, int threads, const F& f)
{
    parallelRanges(n, threads, [&f](Index begin, Index end) {
        for (Index i = begin; i < end; i++) {
            f(i);
        }
    });
}

} // namespace dtt
