#include "upsampling_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace floppy::native {

OperatorCost calculate_upsampling_flops(
    const at::RecordFunction& function
) {
    /*
     * Common observed signature:
     *
     * 0: input
     * 1: output_size
     * 2+: mode-specific parameters
     */
    const auto inputs = function.inputs();

    if (
        inputs.size() < 2 ||
        !inputs[0].isTensor() ||
        !inputs[1].isIntList()
    ) {
        return {};
    }

    const at::Tensor& input =
        inputs[0].toTensor();

    if (
        !input.defined() ||
        input.dim() < 3 ||
        input.dim() > 5
    ) {
        return {};
    }

    const std::size_t spatial_dimensions =
        static_cast<std::size_t>(
            input.dim() - 2
        );

    const std::vector<int64_t> output_size =
        inputs[1].toIntVector();

    if (output_size.size() != spatial_dimensions) {
        return {};
    }

    std::uint64_t output_elements =
        dimension_to_uint64(
            input.size(0)
        );

    output_elements =
        checked_multiply(
            output_elements,
            dimension_to_uint64(
                input.size(1)
            )
        );

    for (const int64_t dimension : output_size) {
        output_elements =
            checked_multiply(
                output_elements,
                dimension_to_uint64(
                    dimension
                )
            );
    }

    const std::uint64_t flops = checked_multiply(
        output_elements,
        4
    );
    const std::uint64_t output_bytes = checked_multiply(
        output_elements,
        tensor_element_bytes(input)
    );
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_grid_sampler_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    const at::Tensor& grid = inputs[1].toTensor();

    if (
        !input.defined() ||
        !grid.defined() ||
        input.dim() < 4 ||
        grid.dim() != input.dim() ||
        input.size(0) != grid.size(0)
    ) {
        return {};
    }

    std::uint64_t output_elements = checked_multiply(
        dimension_to_uint64(input.size(0)),
        dimension_to_uint64(input.size(1))
    );

    for (int64_t d = 1; d < grid.dim() - 1; ++d) {
        output_elements = checked_multiply(
            output_elements,
            dimension_to_uint64(grid.size(d))
        );
    }

    const std::uint64_t flops = checked_multiply(output_elements, 4);
    const std::uint64_t output_bytes = checked_multiply(
        output_elements,
        tensor_element_bytes(input)
    );
    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
