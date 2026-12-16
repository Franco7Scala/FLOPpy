#pragma once

#include "../cost_utils.h"

#include <ATen/record_function.h>

namespace floppy::native {

/**
 * Computes the legacy FLOPpy cost for upsampling operations.
 *
 * FLOP = 4 * numero_elementi_output
 */
OperatorCost calculate_upsampling_flops(
    const at::RecordFunction& function
);

/**
 * Computes FLOP and memory cost for grid_sampler_2d / grid_sampler_3d:
 *
 * FLOP = 4 * output_elements (bilinear/trilinear interpolation per output coordinate)
 */
OperatorCost calculate_grid_sampler_flops(
    const at::RecordFunction& function
);

}  // namespace floppy::native
