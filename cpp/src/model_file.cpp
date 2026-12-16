#include "model_file.hpp"

#include <cstdio>
#include <memory>

#include "common.hpp"

namespace dtt
{

ModelFile::ModelFile(const std::string& path, ggml_backend_t backend)
{
    ggml_context* ctx = nullptr;
    mGguf.reset(gguf_init_from_file(path.c_str(), {/*no_alloc*/ true, &ctx}));
    mCtx.reset(ctx);
    DTT_CHECK_MODEL(mGguf != nullptr, "cannot read %s as GGUF", path.c_str());
    DTT_CHECK_MODEL(has("dettato.format_version"), "%s is not a dettato checkpoint", path.c_str());

    const uint32_t version = u32("dettato.format_version");
    DTT_REQUIRE(Error::UnsupportedCheckpointVersion,
                version == 1,
                "%s has format version %u, this build reads version 1",
                path.c_str(),
                version);

    DTT_CHECK_MODEL(gguf_get_n_tensors(mGguf.get()) > 0, "%s holds no tensors", path.c_str());
    mBuffer.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
    DTT_REQUIRE(
        Error::OutOfMemory, mBuffer != nullptr, "cannot allocate the weights on %s", ggml_backend_name(backend));
    ggml_backend_buffer_set_usage(mBuffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // UTF-8 name, like gguf_init_from_file
    std::unique_ptr<FILE, int (*)(FILE*)> f(ggml_fopen(path.c_str(), "rb"), &std::fclose);
    DTT_CHECK_MODEL(f != nullptr, "cannot open %s", path.c_str());
    const size_t data0 = gguf_get_data_offset(mGguf.get());
    std::vector<uint8_t> tmp;

    for (int64_t i = 0; i < gguf_get_n_tensors(mGguf.get()); i++) {
        const char* name = gguf_get_tensor_name(mGguf.get(), i);
        ggml_tensor* t = ggml_get_tensor(ctx, name);
        DTT_CHECK_MODEL(t != nullptr, "tensor %s missing from context", name);

        const size_t n = ggml_nbytes(t);
        tmp.resize(n);

#if defined(_WIN32)
        DTT_CHECK_MODEL(
            _fseeki64(f.get(), static_cast<long long>(data0 + gguf_get_tensor_offset(mGguf.get(), i)), SEEK_SET) == 0,
            "seek failed");
#else
        DTT_CHECK_MODEL(fseeko(f.get(), static_cast<off_t>(data0 + gguf_get_tensor_offset(mGguf.get(), i)), SEEK_SET)
                            == 0,
                        "seek failed");
#endif
        DTT_CHECK_MODEL(std::fread(tmp.data(), 1, n, f.get()) == n, "short read for %s", name);
        ggml_backend_tensor_set(t, tmp.data(), 0, n);

        mTensors.emplace(name, t);
    }
}

ggml_tensor* ModelFile::findTensor(const std::string& name) const
{
    auto it = mTensors.find(name);
    return it == mTensors.end() ? nullptr : it->second;
}

ggml_tensor* ModelFile::tensor(const std::string& name) const
{
    ggml_tensor* t = findTensor(name);
    DTT_CHECK_MODEL(t != nullptr, "checkpoint has no tensor %s", name.c_str());
    return t;
}

std::vector<float> ModelFile::hostF32(const std::string& name) const
{
    ggml_tensor* t = tensor(name);
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(static_cast<size_t>(n));

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    } else {
        DTT_CHECK_MODEL(
            t->type == GGML_TYPE_F16, "%s: unsupported host type %s", name.c_str(), ggml_type_name(t->type));
        std::vector<ggml_fp16_t> h(static_cast<size_t>(n));
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        ggml_fp16_to_fp32_row(h.data(), out.data(), n);
    }

    return out;
}

int64_t ModelFile::keyId(const std::string& key, gguf_type type) const
{
    // gguf aborts the process on a key of another type than the one it is asked for
    const int64_t id = gguf_find_key(mGguf.get(), key.c_str());
    DTT_CHECK_MODEL(id >= 0, "checkpoint has no key %s", key.c_str());
    DTT_CHECK_MODEL(
        gguf_get_kv_type(mGguf.get(), id) == type, "%s is not of type %s", key.c_str(), gguf_type_name(type));
    return id;
}

bool ModelFile::has(const std::string& key) const
{
    return gguf_find_key(mGguf.get(), key.c_str()) >= 0;
}

uint32_t ModelFile::u32(const std::string& key) const
{
    return gguf_get_val_u32(mGguf.get(), keyId(key, GGUF_TYPE_UINT32));
}

float ModelFile::f32(const std::string& key) const
{
    return gguf_get_val_f32(mGguf.get(), keyId(key, GGUF_TYPE_FLOAT32));
}

std::string ModelFile::str(const std::string& key) const
{
    return gguf_get_val_str(mGguf.get(), keyId(key, GGUF_TYPE_STRING));
}

std::vector<int32_t> ModelFile::i32s(const std::string& key) const
{
    const int64_t id = keyId(key, GGUF_TYPE_ARRAY);
    DTT_CHECK_MODEL(gguf_get_arr_type(mGguf.get(), id) == GGUF_TYPE_INT32, "%s is not an int32 array", key.c_str());
    const auto* p = static_cast<const int32_t*>(gguf_get_arr_data(mGguf.get(), id));
    return std::vector<int32_t>(p, p + gguf_get_arr_n(mGguf.get(), id));
}

} // namespace dtt
