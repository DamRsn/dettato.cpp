#pragma once

// Small numeric helpers the stages share.

#include <cmath>

#include <ggml.h>

namespace dtt
{

/** The logistic function. */
inline float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

/** x rounded to the nearest float16 value: the reference keeps some of its arrays as float16. */
inline float roundToHalf(float x)
{
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

/** x rounded to a number of decimals. */
inline double roundDecimals(double x, int decimals)
{
    const double scale = std::pow(10.0, decimals);
    return std::nearbyint(x * scale) / scale;
}

} // namespace dtt
