#include "loss_ops.h"

#include "../cost_utils.h"
#include <ATen/ATen.h>

#include <algorithm>
#include <cstdint>

namespace floppy::native {

OperatorCost calculate_mse_loss_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (inputs.size() < 3) {
        return {};
    }

    if (
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[2].isInt()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    const at::Tensor& target = inputs[1].toTensor();

    if (
        !input.defined() ||
        !target.defined() ||
        input.sizes() != target.sizes()
    ) {
        return {};
    }

    const std::uint64_t elements = tensor_numel(input);
    const int64_t reduction = inputs[2].toInt();

    std::uint64_t flops = checked_multiply(elements, 2);

    if (reduction == 0) {
        return make_cost(function, flops, tensor_bytes(input));
    }

    if (reduction == 1 || reduction == 2) {
        flops = checked_add(flops, elements);
    }
    else {
        return {};
    }

    if (reduction == 1) {
        flops = checked_add(flops, 1);
    }

    return make_cost(function, flops, tensor_element_bytes(input));
}

OperatorCost calculate_nll_loss_forward_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (
        inputs.empty() ||
        !inputs[0].isTensor()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();

    if (!input.defined()) {
        return {};
    }

    const std::uint64_t flops = tensor_numel(input);
    const std::uint64_t elem_bytes = tensor_element_bytes(input);
    std::uint64_t output_bytes = elem_bytes;

    if (
        inputs.size() >= 4 &&
        inputs[3].isInt() &&
        inputs[3].toInt() == 0 &&
        inputs[1].isTensor()
    ) {
        const at::Tensor& target = inputs[1].toTensor();
        if (target.defined()) {
            output_bytes = checked_multiply(tensor_numel(target), elem_bytes);
        }
    }

    return make_cost(function, flops, output_bytes);
}

OperatorCost calculate_pointwise_loss_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (
        inputs.size() < 3 ||
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[2].isInt()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    const at::Tensor& target = inputs[1].toTensor();
    if (!input.defined() || !target.defined()) {
        return {};
    }

    const std::uint64_t elements = (std::max)(tensor_numel(input), tensor_numel(target));
    const int64_t reduction = inputs[2].toInt();
    std::uint64_t flops = checked_multiply(elements, 3);

    if (reduction == 0) {
        const std::uint64_t output_bytes = checked_multiply(
            elements,
            tensor_element_bytes(input)
        );
        return make_cost(function, flops, output_bytes);
    }

    if (reduction != 1 && reduction != 2) {
        return {};
    }

    flops = checked_add(flops, elements);
    if (reduction == 1) {
        flops = checked_add(flops, 1);
    }

    return make_cost(function, flops, tensor_element_bytes(input));
}

OperatorCost calculate_bce_loss_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();
    if (
        inputs.size() < 4 ||
        !inputs[0].isTensor() ||
        !inputs[1].isTensor() ||
        !inputs[3].isInt()
    ) {
        return {};
    }

    const at::Tensor& input = inputs[0].toTensor();
    const at::Tensor& target = inputs[1].toTensor();
    if (!input.defined() || !target.defined()) {
        return {};
    }

    const std::uint64_t elements = (std::max)(tensor_numel(input), tensor_numel(target));
    const int64_t reduction = inputs[3].toInt();
    std::uint64_t flops = checked_multiply(elements, 6);

    if (reduction == 0) {
        const std::uint64_t output_bytes = checked_multiply(
            elements,
            tensor_element_bytes(input)
        );
        return make_cost(function, flops, output_bytes);
    }

    if (reduction != 1 && reduction != 2) {
        return {};
    }

    flops = checked_add(flops, elements);
    if (reduction == 1) {
        flops = checked_add(flops, 1);
    }

    return make_cost(function, flops, tensor_element_bytes(input));
}

}  // namespace floppy::native
