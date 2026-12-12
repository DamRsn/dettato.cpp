#pragma once

#include <functional>
#include <string_view>

namespace dtt
{

/** Ordered most severe first, so a threshold compares as `<=`. */
enum class LogLevel {
    Off,
    Error,
    Warn,
    Info,
    Debug,
};

/**
 * @param level Severity of this message.
 * @param text One log line, newline included. Valid only for the duration of the call.
 */
using LogCallback = std::function<void(LogLevel level, std::string_view text)>;

/**
 * Install the sink the library's messages are written to, each prefixed `dettato: `:
 *
 *   Error  why a load() or a transcribe() failed
 *   Warn   why Auto passed over the GPU and loaded on the CPU; a note repaired without its hidden states (a bug)
 *   Debug  the wall time of every stage of a transcribe(), and what the grouper's store kept
 *
 * ggml's own messages come through the same sink, without the prefix. The default is silence: the library never writes
 * to stdout or stderr, and before its first ggml call it points ggml's log hook at this sink, in place of ggml's own
 * handler, which writes every message to stderr. (ggml's Vulkan backend writes some errors and warnings straight to
 * std::cerr, bypassing the hook.)
 *
 * ggml has one log hook per process (ggml_log_set), and the library that took it last receives ggml's messages for
 * every library in the process. A host that links another library on the same ggml (NeuralNote links muscriptor.cpp,
 * which takes the hook the same way) should give both the same sink.
 *
 * Process-global: the last call wins for every Pipeline. Not synchronised; call it before loading a model. The
 * callback must be safe to call from several threads at once: it runs on the thread that called load() or
 * transcribe(), and for ggml's messages on whichever thread ggml logs from, which on a GPU includes the drum stage's
 * thread, running alongside the other stages.
 *
 * @param callback Where messages go. Empty restores silence.
 * @param max_level How far down to report. Anything less severe is dropped before the callback sees it, so `Warn`
 *        passes warnings and errors, and `Debug` passes everything.
 */
void setLogCallback(LogCallback callback, LogLevel max_level = LogLevel::Warn);

} // namespace dtt
