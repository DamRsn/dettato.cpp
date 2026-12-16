#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <ggml-cpp.h>

namespace dtt
{

/**
 * A dettato GGUF: every tensor uploaded once to the backend's memory, the metadata readable by key. Tensors the CPU
 * front ends need (filterbanks, windows) are also readable back as host copies.
 */
class ModelFile
{
public:
    ModelFile(const std::string& path, ggml_backend_t backend);

    /** @return The tensor; throws if the file has no such tensor. */
    ggml_tensor* tensor(const std::string& name) const;
    ggml_tensor* findTensor(const std::string& name) const;

    /** @return A tensor's data as float32 on the host (any stored float type). */
    std::vector<float> hostF32(const std::string& name) const;

    bool has(const std::string& key) const;
    uint32_t u32(const std::string& key) const;
    float f32(const std::string& key) const;
    std::string str(const std::string& key) const;
    std::vector<int32_t> i32s(const std::string& key) const;

private:
    /** @return The index of a key that holds a value of this type; throws if the file has no such key. */
    int64_t keyId(const std::string& key, gguf_type type) const;

    gguf_context_ptr mGguf;
    ggml_context_ptr mCtx;
    ggml_backend_buffer_ptr mBuffer;
    std::unordered_map<std::string, ggml_tensor*> mTensors;
};

} // namespace dtt
