#pragma once

#include <ATen/ATen.h>
#include <ATen/record_function.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace floppy::native {

struct OperatorCost {
    std::uint64_t flops = 0;
    std::uint64_t memory_bytes = 0;
    std::uint64_t bit_width = 0;
};

inline std::uint64_t checked_multiply(
    const std::uint64_t first,
    const std::uint64_t second
) {
    if (
        first != 0 &&
        second >
            (std::numeric_limits<std::uint64_t>::max)() / first
    ) {
        throw std::overflow_error(
            "FLOP/BOP count overflow during multiplication."
        );
    }

    return first * second;
}

inline std::uint64_t checked_add(
    const std::uint64_t first,
    const std::uint64_t second
) {
    if (
        second >
        (std::numeric_limits<std::uint64_t>::max)() - first
    ) {
        throw std::overflow_error(
            "FLOP/BOP count overflow during addition."
        );
    }

    return first + second;
}

inline std::uint64_t dimension_to_uint64(
    const int64_t dimension
) {
    if (dimension < 0) {
        throw std::runtime_error(
            "Negative tensor dimension encountered."
        );
    }

    return static_cast<std::uint64_t>(dimension);
}

inline std::uint64_t tensor_numel(
    const at::Tensor& tensor
) {
    if (!tensor.defined()) {
        return 0;
    }

    const int64_t numel = tensor.numel();

    if (numel < 0) {
        throw std::runtime_error(
            "Invalid tensor element count."
        );
    }

    return static_cast<std::uint64_t>(numel);
}

inline std::uint64_t tensor_element_bytes(
    const at::Tensor& tensor
) {
    if (!tensor.defined()) {
        return 0;
    }

    return static_cast<std::uint64_t>(tensor.element_size());
}

inline std::uint64_t tensor_bytes(
    const at::Tensor& tensor
) {
    if (!tensor.defined()) {
        return 0;
    }

    return checked_multiply(
        tensor_numel(tensor),
        tensor_element_bytes(tensor)
    );
}

struct InputSummary {
    std::uint64_t total_bytes = 0;
    std::uint64_t bit_width = 32;
};

inline InputSummary summarize_inputs(
    const at::RecordFunction& function
) {
    std::uint64_t total = 0;
    std::uint64_t bit_width = 0;

    for (const c10::IValue& value : function.inputs()) {
        if (value.isTensor()) {
            const at::Tensor& tensor = value.toTensor();
            if (tensor.defined()) {
                const std::uint64_t elem_bytes =
                    static_cast<std::uint64_t>(tensor.element_size());
                if (bit_width == 0 && elem_bytes != 0) {
                    bit_width = checked_multiply(elem_bytes, 8);
                }
                total = checked_add(
                    total,
                    checked_multiply(tensor_numel(tensor), elem_bytes)
                );
            }
        }
        else if (value.isTensorList()) {
            const c10::List<at::Tensor> tensors = value.toTensorList();
            for (const at::Tensor& tensor : tensors) {
                if (tensor.defined()) {
                    const std::uint64_t elem_bytes =
                        static_cast<std::uint64_t>(tensor.element_size());
                    if (bit_width == 0 && elem_bytes != 0) {
                        bit_width = checked_multiply(elem_bytes, 8);
                    }
                    total = checked_add(
                        total,
                        checked_multiply(tensor_numel(tensor), elem_bytes)
                    );
                }
            }
        }
    }

    return InputSummary{total, bit_width != 0 ? bit_width : 32};
}

inline std::uint64_t sum_input_tensor_bytes(
    const at::RecordFunction& function
) {
    return summarize_inputs(function).total_bytes;
}

inline OperatorCost make_cost(
    const at::RecordFunction& function,
    const std::uint64_t flops,
    const std::uint64_t output_bytes
) {
    const InputSummary summary = summarize_inputs(function);
    return OperatorCost{
        flops,
        checked_add(summary.total_bytes, output_bytes),
        summary.bit_width
    };
}

}  // namespace floppy::native
