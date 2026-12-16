#include "operator_registry.h"

#include "operators/attention_ops.h"
#include "operators/convolution_ops.h"
#include "operators/elementwise_ops.h"
#include "operators/embedding_ops.h"
#include "operators/indexing_ops.h"
#include "operators/linear_ops.h"
#include "operators/loss_ops.h"
#include "operators/memory_ops.h"
#include "operators/normalization_ops.h"
#include "operators/optimizer_ops.h"
#include "operators/pooling_ops.h"
#include "operators/recurrent_ops.h"
#include "operators/sorting_ops.h"
#include "operators/upsampling_ops.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace floppy::native {

const OperatorRegistry& OperatorRegistry::instance() {
    static const OperatorRegistry registry;
    return registry;
}

CostCalculator OperatorRegistry::find(
    const std::string_view operator_name
) const {
    return find_entry_sv(operator_name).calculator;
}

bool OperatorRegistry::contains(
    const std::string_view operator_name
) const {
    return find_entry_sv(operator_name).calculator != nullptr;
}

std::vector<std::string> OperatorRegistry::supported_operators() const {
    std::vector<std::string> names;
    names.reserve(size_);
    for (const Slot& slot : slots_) {
        if (slot.suffix_data != nullptr) {
            std::string full_name;
            full_name.reserve(6 + slot.suffix_len);
            full_name.append("aten::");
            full_name.append(slot.suffix_data, slot.suffix_len);
            names.emplace_back(std::move(full_name));
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

void OperatorRegistry::insert(
    const char* full_name,
    const CostCalculator calculator,
    const ScopeKind scope_kind
) {
    if (
        full_name == nullptr ||
        std::strncmp(full_name, "aten::", 6) != 0
    ) {
        throw std::runtime_error(
            "OperatorRegistry entries must start with 'aten::'."
        );
    }

    const char* suffix = full_name + 6;
    const std::size_t suffix_len = std::strlen(suffix);
    if (suffix_len == 0 || suffix_len > 65535) {
        throw std::runtime_error(
            "Invalid operator suffix length in OperatorRegistry."
        );
    }

    if (size_ >= kTableSize / 2) {
        throw std::runtime_error(
            "OperatorRegistry hash table capacity exceeded."
        );
    }

    std::uint32_t h = 2166136261u;
    for (std::size_t i = 0; i < suffix_len; ++i) {
        h ^= static_cast<std::uint32_t>(static_cast<unsigned char>(suffix[i]));
        h *= 16777619u;
    }

    std::size_t idx = static_cast<std::size_t>(h) & kTableMask;
    for (;;) {
        Slot& slot = slots_[idx];
        if (slot.suffix_data == nullptr) {
            slot.suffix_data = suffix;
            slot.calculator = calculator;
            slot.hash = h;
            slot.suffix_len = static_cast<std::uint16_t>(suffix_len);
            slot.scope_kind = scope_kind;
            ++size_;
            return;
        }
        if (
            slot.hash == h &&
            slot.suffix_len == suffix_len &&
            std::memcmp(slot.suffix_data, suffix, suffix_len) == 0
        ) {
            slot.calculator = calculator;
            slot.scope_kind = scope_kind;
            return;
        }
        idx = (idx + 1) & kTableMask;
    }
}

OperatorRegistry::OperatorRegistry() {
    struct RawEntry {
        const char* name;
        CostCalculator calculator;
        ScopeKind scope_kind;
    };

    static constexpr RawEntry kEntries[] = {
        // Arithmetic, pointwise & activations
        {"aten::add", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::add_", &calculate_add_inplace_flops, ScopeKind::Leaf},
        {"aten::sub", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::mul", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::div", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::exp", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::log", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::pow", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::neg", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::abs", &calculate_abs_flops, ScopeKind::Leaf},
        {"aten::relu", &calculate_unary_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::sigmoid", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::tanh", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::sqrt", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::rsqrt", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::gelu", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::silu", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::mish", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::leaky_relu", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::elu", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::celu", &calculate_unary_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::selu", &calculate_unary_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::hardswish", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::hardsigmoid", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::hardtanh", &calculate_unary_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::softplus", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::softshrink", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::log_sigmoid_forward", &calculate_unary_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::_prelu_kernel", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::glu", &calculate_glu_flops, ScopeKind::ShallowComposite},
        {"aten::threshold", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp_min", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp_max", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::sin", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::cos", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::tan", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::asin", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::acos", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::atan", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::atan2", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::sinh", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::cosh", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::erf", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::erfc", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::expm1", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::log1p", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::log2", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::log10", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::reciprocal", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::square", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::floor", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::ceil", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::round", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::trunc", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::frac", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::sign", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::sgn", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::logit", &calculate_unary_elementwise_flops, ScopeKind::Leaf},
        {"aten::xlogy", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::hypot", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::maximum", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::minimum", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::fmax", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::fmin", &calculate_binary_elementwise_flops, ScopeKind::Leaf},
        {"aten::lerp", &calculate_lerp_flops, ScopeKind::Leaf},
        {"aten::sub_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::exp_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::log_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::pow_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::neg_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::abs_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::relu_", &calculate_inplace_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::sigmoid_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::tanh_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::sqrt_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::rsqrt_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::gelu_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::silu_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::mish_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::leaky_relu_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::elu_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::celu_", &calculate_inplace_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::selu_", &calculate_inplace_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::hardswish_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::hardsigmoid_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::hardtanh_", &calculate_inplace_elementwise_flops, ScopeKind::ShallowComposite},
        {"aten::threshold_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp_min_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::clamp_max_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::sin_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::cos_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::tan_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::asin_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::acos_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::atan_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::atan2_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::sinh_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::cosh_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::erf_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::erfc_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::expm1_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::log1p_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::log2_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::log10_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::reciprocal_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::square_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::floor_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::ceil_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::round_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::trunc_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::frac_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::sign_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::sgn_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::logit_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::xlogy_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::hypot_", &calculate_inplace_elementwise_flops, ScopeKind::Leaf},
        {"aten::addcmul", &calculate_complex_elementwise_flops, ScopeKind::Leaf},
        {"aten::addcdiv", &calculate_complex_elementwise_flops, ScopeKind::Leaf},

        // Foreach & Optimizer ops
        {"aten::_foreach_add", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_add_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_sub", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_sub_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_mul", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_mul_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_div", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_div_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_sqrt", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_sqrt_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_exp", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_exp_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_neg", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_neg_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_maximum", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_maximum_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_minimum", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_minimum_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_pow", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_pow_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_abs", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_abs_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_reciprocal", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_reciprocal_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_clamp_min", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_clamp_min_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_clamp_max", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_clamp_max_", &calculate_foreach_elementwise_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_norm", &calculate_foreach_norm_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_addcmul", &calculate_foreach_complex_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_addcmul_", &calculate_foreach_complex_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_addcdiv", &calculate_foreach_complex_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_addcdiv_", &calculate_foreach_complex_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_lerp", &calculate_foreach_lerp_flops, ScopeKind::DeepComposite},
        {"aten::_foreach_lerp_", &calculate_foreach_lerp_flops, ScopeKind::DeepComposite},
        {"aten::mul_", &calculate_optimizer_unary_inplace_flops, ScopeKind::Leaf},
        {"aten::div_", &calculate_optimizer_unary_inplace_flops, ScopeKind::Leaf},
        {"aten::lerp_", &calculate_lerp_inplace_flops, ScopeKind::Leaf},
        {"aten::addcmul_", &calculate_complex_optimizer_inplace_flops, ScopeKind::Leaf},
        {"aten::addcdiv_", &calculate_complex_optimizer_inplace_flops, ScopeKind::Leaf},
        {"aten::_fused_adam", &calculate_fused_adam_flops, ScopeKind::DeepComposite},
        {"aten::_fused_adam_", &calculate_fused_adam_flops, ScopeKind::DeepComposite},
        {"aten::_fused_adamw", &calculate_fused_adam_flops, ScopeKind::DeepComposite},
        {"aten::_fused_adamw_", &calculate_fused_adam_flops, ScopeKind::DeepComposite},
        {"aten::_fused_sgd", &calculate_fused_sgd_flops, ScopeKind::DeepComposite},
        {"aten::_fused_sgd_", &calculate_fused_sgd_flops, ScopeKind::DeepComposite},
        {"aten::_fused_adagrad", &calculate_fused_adagrad_flops, ScopeKind::DeepComposite},
        {"aten::_fused_adagrad_", &calculate_fused_adagrad_flops, ScopeKind::DeepComposite},

        // Normalization & Softmax & Losses & Embeddings & Attention
        {"aten::native_layer_norm", &calculate_native_layer_norm_flops, ScopeKind::Leaf},
        {"aten::rms_norm", &calculate_rms_norm_flops, ScopeKind::ShallowComposite},
        {"aten::native_group_norm", &calculate_group_norm_flops, ScopeKind::Leaf},
        {"aten::native_batch_norm", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::_native_batch_norm_legit", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::_native_batch_norm_legit_no_training", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::cudnn_batch_norm", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::miopen_batch_norm", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::mkldnn_batch_norm", &calculate_batch_norm_flops, ScopeKind::Leaf},
        {"aten::_softmax", &calculate_softmax_flops, ScopeKind::Leaf},
        {"aten::_log_softmax", &calculate_softmax_flops, ScopeKind::Leaf},
        {"aten::mse_loss", &calculate_mse_loss_flops, ScopeKind::ShallowComposite},
        {"aten::nll_loss_forward", &calculate_nll_loss_forward_flops, ScopeKind::ShallowComposite},
        {"aten::nll_loss2d_forward", &calculate_nll_loss_forward_flops, ScopeKind::ShallowComposite},
        {"aten::binary_cross_entropy", &calculate_bce_loss_flops, ScopeKind::ShallowComposite},
        {"aten::smooth_l1_loss", &calculate_pointwise_loss_flops, ScopeKind::ShallowComposite},
        {"aten::huber_loss", &calculate_pointwise_loss_flops, ScopeKind::ShallowComposite},
        {"aten::embedding", &calculate_embedding_flops, ScopeKind::ShallowComposite},
        {"aten::_scaled_dot_product_flash_attention", &calculate_flash_attention_flops, ScopeKind::Leaf},
        {"aten::_scaled_dot_product_efficient_attention", &calculate_flash_attention_flops, ScopeKind::Leaf},
        {"aten::_scaled_dot_product_flash_attention_for_cpu", &calculate_flash_attention_flops, ScopeKind::Leaf},
        {"aten::_scaled_dot_product_cudnn_attention", &calculate_flash_attention_flops, ScopeKind::Leaf},

        // Indexing, Pooling, Upsampling, Sorting, Recurrent
        {"aten::scatter", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::scatter_", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::scatter_add", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::scatter_add_", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::scatter_reduce", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::scatter_reduce_", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::index_add", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::index_add_", &calculate_destination_indexing_flops, ScopeKind::ShallowComposite},
        {"aten::index_select", &calculate_index_select_flops, ScopeKind::Leaf},
        {"aten::gather", &calculate_gather_flops, ScopeKind::Leaf},
        {"aten::bincount", &calculate_bincount_flops, ScopeKind::ShallowComposite},
        {"aten::max_pool1d", &calculate_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::max_pool2d_with_indices", &calculate_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::max_pool3d_with_indices", &calculate_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::avg_pool2d", &calculate_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::avg_pool3d", &calculate_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::adaptive_avg_pool1d", &calculate_adaptive_avg_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::adaptive_avg_pool2d", &calculate_adaptive_avg_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::adaptive_avg_pool3d", &calculate_adaptive_avg_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::adaptive_max_pool2d", &calculate_adaptive_max_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::adaptive_max_pool3d", &calculate_adaptive_max_pooling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_nearest1d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::_upsample_nearest_exact1d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_linear1d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_nearest2d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::_upsample_nearest_exact2d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_bilinear2d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::_upsample_bilinear2d_aa", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_bicubic2d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_nearest3d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::_upsample_nearest_exact3d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::upsample_trilinear3d", &calculate_upsampling_flops, ScopeKind::ShallowComposite},
        {"aten::grid_sampler_2d", &calculate_grid_sampler_flops, ScopeKind::ShallowComposite},
        {"aten::grid_sampler_3d", &calculate_grid_sampler_flops, ScopeKind::ShallowComposite},
        {"aten::topk", &calculate_sorting_flops, ScopeKind::ShallowComposite},
        {"aten::sort", &calculate_sorting_flops, ScopeKind::ShallowComposite},
        {"aten::argsort", &calculate_sorting_flops, ScopeKind::ShallowComposite},
        {"aten::rnn_tanh", &calculate_recurrent_flops, ScopeKind::DeepComposite},
        {"aten::rnn_relu", &calculate_recurrent_flops, ScopeKind::DeepComposite},
        {"aten::gru", &calculate_recurrent_flops, ScopeKind::DeepComposite},
        {"aten::lstm", &calculate_recurrent_flops, ScopeKind::DeepComposite},

        // Linear algebra & Convolution
        {"aten::dot", &calculate_dot_flops, ScopeKind::Leaf},
        {"aten::mv", &calculate_mv_flops, ScopeKind::Leaf},
        {"aten::addmv", &calculate_addmv_flops, ScopeKind::ShallowComposite},
        {"aten::addmv_", &calculate_addmv_flops, ScopeKind::ShallowComposite},
        {"aten::addr", &calculate_addr_flops, ScopeKind::ShallowComposite},
        {"aten::addr_", &calculate_addr_flops, ScopeKind::ShallowComposite},
        {"aten::mm", &calculate_mm_flops, ScopeKind::Leaf},
        {"aten::bmm", &calculate_bmm_flops, ScopeKind::Leaf},
        {"aten::baddbmm", &calculate_baddbmm_flops, ScopeKind::ShallowComposite},
        {"aten::addmm", &calculate_addmm_flops, ScopeKind::ShallowComposite},
        {"aten::_grouped_mm", &calculate_grouped_mm_flops, ScopeKind::ShallowComposite},
        {"aten::_cdist_forward", &calculate_cdist_flops, ScopeKind::ShallowComposite},
        {"aten::_pdist_forward", &calculate_pdist_flops, ScopeKind::ShallowComposite},
        {"aten::_convolution", &calculate_convolution_flops, ScopeKind::ShallowComposite},

        // Memory traffic & Reductions
        {"aten::cat", &calculate_cat_memory_cost, ScopeKind::Leaf},
        {"aten::clone", &calculate_clone_memory_cost, ScopeKind::ShallowComposite},
        {"aten::copy_", &calculate_copy_memory_cost, ScopeKind::Leaf},
        {"aten::masked_fill", &calculate_same_shape_memory_cost, ScopeKind::ShallowComposite},
        {"aten::masked_fill_", &calculate_same_shape_memory_cost, ScopeKind::ShallowComposite},
        {"aten::where", &calculate_same_shape_memory_cost, ScopeKind::ShallowComposite},
        {"aten::native_dropout", &calculate_same_shape_memory_cost, ScopeKind::ShallowComposite},
        {"aten::sum", &calculate_sum_prod_reduction_flops, ScopeKind::Leaf},
        {"aten::prod", &calculate_sum_prod_reduction_flops, ScopeKind::Leaf},
        {"aten::amax", &calculate_sum_prod_reduction_flops, ScopeKind::Leaf},
        {"aten::amin", &calculate_sum_prod_reduction_flops, ScopeKind::Leaf},
        {"aten::mean", &calculate_mean_reduction_flops, ScopeKind::ShallowComposite},
        {"aten::aminmax", &calculate_aminmax_reduction_flops, ScopeKind::Leaf},
        {"aten::var", &calculate_var_std_reduction_flops, ScopeKind::ShallowComposite},
        {"aten::std", &calculate_var_std_reduction_flops, ScopeKind::ShallowComposite},
        {"aten::var_mean", &calculate_var_std_reduction_flops, ScopeKind::ShallowComposite},
        {"aten::std_mean", &calculate_var_std_reduction_flops, ScopeKind::ShallowComposite},
        {"aten::linalg_vector_norm", &calculate_vector_norm_flops, ScopeKind::ShallowComposite},
        {"aten::cumsum", &calculate_cumulative_ops_flops, ScopeKind::Leaf},
        {"aten::cumprod", &calculate_cumulative_ops_flops, ScopeKind::Leaf},
        {"aten::max", &calculate_max_min_ops_flops, ScopeKind::ShallowComposite},
        {"aten::min", &calculate_max_min_ops_flops, ScopeKind::ShallowComposite}
    };

    for (const RawEntry& entry : kEntries) {
        insert(entry.name, entry.calculator, entry.scope_kind);
    }
}

}  // namespace floppy::native
