#include "embedding_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstdint>

namespace floppy::native {

OperatorCost calculate_embedding_flops(
    const at::RecordFunction& function
) {
    /*
     * Signature of aten::embedding:
     *
     * 0: weight
     * 1: indices
     * 2: padding_idx
     * 3: scale_grad_by_freq
     * 4: sparse
     */
    const auto inputs = function.inputs();

    if (inputs.size() < 2) {
        return {};
    }

    if (
        !inputs[0].isTensor() ||
        !inputs[1].isTensor()
    ) {
        return {};
    }

    const at::Tensor& weight =
        inputs[0].toTensor();

    const at::Tensor& indices =
        inputs[1].toTensor();

    if (
        !weight.defined() ||
        !indices.defined() ||
        weight.dim() < 2
    ) {
        return {};
    }

    const std::uint64_t index_count =
        tensor_numel(indices);

    const std::uint64_t embedding_dimension =
        dimension_to_uint64(
            weight.size(-1)
        );

    const std::uint64_t flops = checked_multiply(
        index_count,
        embedding_dimension
    );

    const std::uint64_t output_bytes = checked_multiply(
        flops,
        tensor_element_bytes(weight)
    );

    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
