#pragma once

#include <string_view>

#include "dettato/log.hpp"

namespace dtt
{

/**
 * Points ggml's log hook, one per process, at the library's sink, in place of ggml's own handler, which writes every
 * message to stderr whatever its level. Idempotent. Called before the library's first ggml call (the device list, a
 * backend), so the default is silence whether or not the host ever calls setLogCallback.
 */
void installLogHook();

/** Whether a message of this level would reach the callback: for messages that cost something to make. */
bool logEnabled(LogLevel level);

/** One message of the library's own, without the prefix and the newline, which are added here. */
void logMessage(LogLevel level, std::string_view text);

} // namespace dtt
