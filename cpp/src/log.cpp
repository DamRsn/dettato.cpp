#include "log.hpp"

#include <mutex>
#include <string>
#include <utility>

#include <ggml.h>

namespace dtt
{

namespace
{
    LogCallback gCallback;
    LogLevel gMaxLevel = LogLevel::Warn;
    std::once_flag gHooked;

    LogLevel translate(ggml_log_level level)
    {
        switch (level) {
            case GGML_LOG_LEVEL_NONE:
                return LogLevel::Info;
            case GGML_LOG_LEVEL_DEBUG:
                return LogLevel::Debug;
            case GGML_LOG_LEVEL_INFO:
                return LogLevel::Info;
            case GGML_LOG_LEVEL_WARN:
                return LogLevel::Warn;
            case GGML_LOG_LEVEL_ERROR:
                return LogLevel::Error;
            case GGML_LOG_LEVEL_CONT: // forward() gives it the level of the message it continues
                return LogLevel::Info;
        }

        return LogLevel::Info;
    }

    /** ggml's log hook: its messages go to the callback at their own level. */
    void forward(ggml_log_level level, const char* text, void*)
    {
        if (!gCallback) {
            return;
        }

        // per thread: ggml may log from its worker threads
        thread_local LogLevel t_last = LogLevel::Info;

        const LogLevel l = level == GGML_LOG_LEVEL_CONT ? t_last : translate(level);
        t_last = l;

        if (l > gMaxLevel) {
            return;
        }

        gCallback(l, text);
    }
} // namespace

void setLogCallback(LogCallback callback, LogLevel max_level)
{
    gCallback = std::move(callback);
    gMaxLevel = max_level;

    // ggml's hook is one per process, so it is taken only when a host asks for the messages: one that never does keeps
    // the hook it has (in NeuralNote, muscriptor.cpp's). Once: ggml_log_set writes a global without synchronisation.
    if (gCallback) {
        std::call_once(gHooked, [] { ggml_log_set(forward, nullptr); });
    }
}

bool logEnabled(LogLevel level)
{
    return gCallback && level <= gMaxLevel;
}

void logMessage(LogLevel level, std::string_view text)
{
    if (!logEnabled(level)) {
        return;
    }

    gCallback(level, "dettato: " + std::string(text) + "\n");
}

} // namespace dtt
