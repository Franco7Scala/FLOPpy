#include "indexing_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>

namespace floppy::native {

namespace {

const at::Tensor* tensor_input_at(
    const at::RecordFunction& function,
    const std::size_t index
) {
    const auto inputs = function.inputs();

    if (index >= inputs.size() || !inputs[index].isTensor()) {
        return nullptr;
    }

    const at::Tensor& tensor = inputs[index].toTensor();
    return tensor.defined() ? &tensor : nullptr;
}

}  // namespace

OperatorCost calculate_destination_indexing_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* destination = tensor_input_at(function, 0);
    if (destination == nullptr) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(*destination);
    return make_cost(function, flops, tensor_bytes(*destination));
}

OperatorCost calculate_index_select_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (
        inputs.size() < 3 ||
        !inputs[0].isTensor() ||
        !inputs[1].isInt() ||
        !inputs[2].isTensor()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    const at::Tensor& index = inputs[2].toTensor();

    if (!input.defined() || !index.defined() || input.dim() <= 0) {
        return {};
    }

    int64_t dimension = inputs[1].toInt();

    if (dimension < 0) {
        dimension += input.dim();
    }

    if (dimension < 0 || dimension >= input.dim()) {
        return {};
    }

    std::uint64_t output_elements = tensor_numel(index);

    for (int64_t current = 0; current < input.dim(); ++current) {
        if (current == dimension) {
            continue;
        }

        output_elements = checked_multiply(
            output_elements,
            dimension_to_uint64(input.size(current))
        );
    }

    const std::uint64_t output_bytes = checked_multiply(
        output_elements,
        tensor_element_bytes(input)
    );
    return make_cost(function, output_elements, output_bytes);
}

OperatorCost calculate_gather_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* self = tensor_input_at(function, 0);
    const at::Tensor* index = tensor_input_at(function, 2);
    if (index == nullptr) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(*index);
    const std::uint64_t elem_bytes =
        self != nullptr ? tensor_element_bytes(*self) : sizeof(float);
    const std::uint64_t output_bytes = checked_multiply(flops, elem_bytes);
    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_bincount_flops(
    const at::RecordFunction& function
) {
    const at::Tensor* input = tensor_input_at(function, 0);
    if (input == nullptr) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(*input);
    const std::uint64_t output_bytes = checked_multiply(
        flops,
        static_cast<std::uint64_t>(sizeof(int64_t))
    );
    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
