#pragma once

#include <cstdarg>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "dettato/error.hpp"

namespace dtt
{

/** How the library's internals fail: with the Error the public API returns for it. */
struct Failure : std::runtime_error {
    Failure(Error e, const std::string& why)
        : std::runtime_error(why)
        , error(e)
    {
    }

    Error error;
};

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline std::string
    format(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string s(n > 0 ? static_cast<size_t>(n) : 0, '\0');

    if (n > 0) {
        std::vsnprintf(s.data(), s.size() + 1, fmt, ap2);
    }

    va_end(ap2);
    return s;
}

/** CPU threads when the caller did not choose: the physical performance cores this process may use
 *  (cpu_threads.cpp). */
int defaultThreadCount();

/** Throws a Failure with this Error unless cond holds; the rest is its message, printf style. */
#define DTT_REQUIRE(error, cond, ...)                                                                                  \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            throw ::dtt::Failure(error, ::dtt::format(__VA_ARGS__));                                                   \
        }                                                                                                              \
    } while (0)

/** A check of the library's own work: it only fails on a bug. */
#define DTT_CHECK(cond, ...) DTT_REQUIRE(::dtt::Error::Internal, cond, __VA_ARGS__)

/** A check of what the checkpoint holds. */
#define DTT_CHECK_MODEL(cond, ...) DTT_REQUIRE(::dtt::Error::InvalidCheckpoint, cond, __VA_ARGS__)

} // namespace dtt
