// parallelFor and parallelRanges: every index once, and an exception on any thread reaches the caller. The default
// thread count.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "backend.hpp"
#include "parallel.hpp"

TEST_CASE("parallelFor and parallelRanges cover every index once", "[pure][threads]")
{
    for (int n: {0, 1, 2, 7, 64, 1000}) {
        for (int threads: {-1, 0, 1, 2, 3, 8, 100}) {
            INFO(n << " items on " << threads << " threads");
            std::vector<int> seen(n, 0);
            dtt::parallelFor(n, threads, [&](int i) { seen[i]++; });
            CHECK(seen == std::vector<int>(n, 1));

            std::atomic<int> ranges {0};
            dtt::parallelRanges(n, threads, [&](int begin, int end) {
                ranges++;

                for (int i = begin; i < end; i++) {
                    seen[i]++;
                }
            });
            CHECK(seen == std::vector<int>(n, 2));
            CHECK(ranges <= std::max(threads, 1));
        }
    }
}

TEST_CASE("an exception on any thread reaches the caller, after the other threads are done", "[pure][threads]")
{
    for (int bad: {0, 3, 7}) { // on the calling thread, on one between, on the last
        std::atomic<int> done {0};
        const auto run = [&] {
            dtt::parallelFor(8, 8, [&](int i) {
                if (i == bad) {
                    throw std::runtime_error("some reason");
                }

                done++;
            });
        };

        CHECK_THROWS_AS(run(), std::runtime_error);
        CHECK(done == 7);
    }
}

TEST_CASE("the default thread count is between 1 and the logical CPUs", "[pure][threads]")
{
    const int n = dtt::defaultThreadCount();
    CHECK(n >= 1);
    CHECK(n <= static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
}
