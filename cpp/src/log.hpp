#pragma once

#include <string_view>

#include "dettato/log.hpp"

namespace dtt
{

/** Whether a message of this level would reach the callback: for messages that cost something to make. */
bool logEnabled(LogLevel level);

/** One message of the library's own, without the prefix and the newline, which are added here. */
void logMessage(LogLevel level, std::string_view text);

} // namespace dtt
