#include "sorting_ops.h"

#include "../cost_utils.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace floppy::native {

OperatorCost calculate_sorting_flops(
    const at::RecordFunction& function
) {
    const auto inputs = function.inputs();

    if (
        inputs.empty() ||
        !inputs[0].isTensor()
    ) {
        return {};
    }

    const at::Tensor& input =
        inputs[0].toTensor();

    if (!input.defined()) {
        return {};
    }

    const std::uint64_t input_elements =
        tensor_numel(input);

    if (input_elements == 0) {
        return {};
    }

    const double logarithm =
        std::log2(
            static_cast<double>(
                (std::max)(
                    static_cast<std::uint64_t>(2),
                    input_elements
                )
            )
        );

    const std::uint64_t flops = static_cast<std::uint64_t>(
        static_cast<double>(input_elements) * logarithm
    );

    const char* raw_name = function.name();
    const std::string_view op_name =
        raw_name != nullptr ? std::string_view(raw_name) : std::string_view();

    const std::uint64_t elem_bytes = tensor_element_bytes(input);
    const std::uint64_t idx_bytes = static_cast<std::uint64_t>(sizeof(int64_t));
    std::uint64_t output_bytes = 0;

    if (op_name == "aten::argsort") {
        output_bytes = checked_multiply(input_elements, idx_bytes);
    }
    else if (op_name == "aten::topk" && inputs.size() >= 2 && inputs[1].isInt()) {
        const std::uint64_t k = dimension_to_uint64(inputs[1].toInt());
        std::uint64_t out_elements = 1;
        if (input.dim() > 0) {
            int64_t dim = (inputs.size() >= 3 && inputs[2].isInt()) ? inputs[2].toInt() : -1;
            if (dim < 0) {
                dim += input.dim();
            }
            if (dim >= 0 && dim < input.dim() && input.size(dim) > 0) {
                out_elements = checked_multiply(
                    input_elements / dimension_to_uint64(input.size(dim)),
                    k
                );
            }
            else {
                out_elements = 0;
            }
        }
        output_bytes = checked_multiply(out_elements, checked_add(elem_bytes, idx_bytes));
    }
    else {
        output_bytes = checked_multiply(input_elements, checked_add(elem_bytes, idx_bytes));
    }

    return make_cost(function, flops, output_bytes);
}

}  // namespace floppy::native
