#include "backend.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>
#include <thread>

#include <ggml-cpu.h>

#include "common.hpp"
#include "log.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace dtt
{

int defaultThreadCount()
{
#if defined(__APPLE__)
    int performance_cores = 0; // absent on an Intel Mac, which has hyper-threading
    size_t size = sizeof(performance_cores);

    if (sysctlbyname("hw.perflevel0.physicalcpu", &performance_cores, &size, nullptr, 0) == 0
        && performance_cores > 0) {
        return performance_cores;
    }
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency() / 2));
}

bool Backend::isGpu(ggml_backend_dev_t dev)
{
    const auto t = ggml_backend_dev_type(dev);
    return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

size_t Backend::deviceCount()
{
    static const size_t count = []() -> size_t {
        installLogHook(); // listing the devices is the library's first ggml call

#if defined(_WIN32) && defined(DETTATO_HAS_VULKAN)
        if (LoadLibraryW(L"vulkan-1.dll") == nullptr) {
            return 0; // no Vulkan loader: the first Vulkan call would fault (see the header)
        }

        // Implicit Vulkan layers, which screen recorders and overlays install system-wide, can crash the driver when
        // ggml creates its device (found by muscriptor.cpp): keep them out of the instance created here. The loader
        // reads the variable in vkCreateInstance only; a value that is already set is left alone.
        const wchar_t* layers = L"VK_LOADER_LAYERS_DISABLE";
        const bool set =
            GetEnvironmentVariableW(layers, nullptr, 0) == 0 && SetEnvironmentVariableW(layers, L"~implicit~") != 0;
#endif
        size_t n = 0;

        try {
            n = ggml_backend_dev_count();
        } catch (...) {
            n = 0; // a backend that throws while it lists its devices (a broken driver) leaves the CPU
        }
#if defined(_WIN32) && defined(DETTATO_HAS_VULKAN)
        if (set) {
            SetEnvironmentVariableW(layers, nullptr);
        }
#endif
        return n;
    }();
    return count;
}

namespace
{
    /**
     * A driver that refuses to start a device throws (Vulkan) or gives nothing (Metal). ggml-vulkan keeps the device it
     * could not start and would use it half-built the next time, so a refusal is remembered and the device not tried
     * again in this process.
     */
    ggml_backend_ptr startGpu(ggml_backend_dev_t dev)
    {
        static std::mutex mutex;
        static std::map<ggml_backend_dev_t, std::string> refused;
        const std::lock_guard<std::mutex> lock(mutex);

        if (!refused.contains(dev)) {
            std::string reason = "no reason given";

            try {
                if (ggml_backend_ptr backend {ggml_backend_dev_init(dev, nullptr)}) {
                    return backend;
                }
            } catch (const std::exception& e) {
                reason = e.what();
            }

            refused.emplace(dev, reason);
        }

        throw Failure(Error::DeviceUnavailable,
                      format("could not start %s: %s", ggml_backend_dev_description(dev), refused.at(dev).c_str()));
    }
} // namespace

Backend::Backend(const std::string& device, int n_threads)
{
    installLogHook(); // for a caller that names the CPU, which does not list the devices

    mThreads = n_threads > 0 ? n_threads : defaultThreadCount();
    ggml_backend_dev_t dev = nullptr;
    const bool is_index = !device.empty() && std::all_of(device.begin(), device.end(), [](char c) {
        return std::isdigit(static_cast<unsigned char>(c));
    });

    if (is_index) {
        const size_t i = std::stoul(device);
        DTT_REQUIRE(Error::DeviceUnavailable, i < deviceCount(), "no device %zu (%zu devices)", i, deviceCount());
        dev = ggml_backend_dev_get(i);
    } else if (device == "gpu" || device == "auto") {
        // Discrete before integrated.
        for (auto want: {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU}) {
            for (size_t i = 0; i < deviceCount() && dev == nullptr; i++) {
                if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == want) {
                    dev = ggml_backend_dev_get(i);
                }
            }
        }

        DTT_REQUIRE(Error::DeviceUnavailable, dev != nullptr || device == "auto", "no GPU device");
    } else {
        DTT_REQUIRE(Error::DeviceUnavailable,
                    device == "cpu",
                    "unknown device '%s' (cpu, gpu, auto or an index)",
                    device.c_str());
    }

    if (dev != nullptr && isGpu(dev)) {
        mBackend = startGpu(dev);
        mIsCpu = false;
        mName = std::string(ggml_backend_dev_name(dev)) + " (" + ggml_backend_dev_description(dev) + ")";
    } else {
        mBackend.reset(ggml_backend_cpu_init());
        DTT_REQUIRE(Error::OutOfMemory, mBackend != nullptr, "could not initialise the CPU backend");
        ggml_backend_cpu_set_n_threads(mBackend.get(), mThreads);
        ggml_backend_cpu_set_abort_callback(
            mBackend.get(),
            [](void* self) {
                const auto& f = static_cast<Backend*>(self)->mCancel;
                return f && f();
            },
            this);
        mIsCpu = true;
        mName = format("CPU (%d threads)", mThreads);
    }
}

void Backend::compute(ggml_cgraph* graph) const
{
    throwIfCancelled();
    const ggml_status st = ggml_backend_graph_compute(mBackend.get(), graph);

    DTT_REQUIRE(Error::Cancelled, st != GGML_STATUS_ABORTED, "cancelled");
    DTT_REQUIRE(Error::OutOfMemory, st != GGML_STATUS_ALLOC_FAILED, "%s ran out of memory in a graph", mName.c_str());
    DTT_CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed (status %d)", static_cast<int>(st));
}

void Backend::requireSupported(ggml_cgraph* graph, const char* what) const
{
    const std::string bad = firstUnsupportedOp(graph);
    DTT_REQUIRE(Error::DeviceUnavailable, bad.empty(), "%s cannot run %s: %s", mName.c_str(), what, bad.c_str());
}

std::string Backend::firstUnsupportedOp(ggml_cgraph* graph) const
{
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        ggml_tensor* t = ggml_graph_node(graph, i);

        if (!ggml_backend_supports_op(mBackend.get(), t)) {
            // the op, then each tensor's type and shape (ne, fastest first), marked when it is not contiguous
            auto desc = [](const ggml_tensor* x) {
                return format("%s [%lld, %lld, %lld, %lld]%s",
                              ggml_type_name(x->type),
                              static_cast<long long>(x->ne[0]),
                              static_cast<long long>(x->ne[1]),
                              static_cast<long long>(x->ne[2]),
                              static_cast<long long>(x->ne[3]),
                              ggml_is_contiguous(x) ? "" : " non-contiguous");
            };

            std::string s = std::string(ggml_op_desc(t)) + " " + t->name + ": " + desc(t);

            for (int j = 0; j < GGML_MAX_SRC && t->src[j] != nullptr; j++) {
                s += std::string(j == 0 ? " <- " : ", ") + desc(t->src[j]);
            }

            return s;
        }
    }

    return {};
}

bool Backend::matmulBroadcastsDim3() const
{
    if (mBcast3 < 0) {
        ggml_init_params p {4 * ggml_tensor_overhead(), nullptr, true};
        const ggml_context_ptr ctx(ggml_init(p));
        ggml_tensor* a = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 8, 2, 1);
        ggml_tensor* b = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 16, 2, 4);
        mBcast3 = ggml_backend_supports_op(mBackend.get(), ggml_mul_mat(ctx.get(), a, b)) ? 1 : 0;
    }

    return mBcast3 == 1;
}

} // namespace dtt
