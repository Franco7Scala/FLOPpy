#pragma once

#include "cost_utils.h"

#include <ATen/record_function.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace floppy::native {

using CostCalculator = OperatorCost (*)(
    const at::RecordFunction&
);

enum class ScopeKind : std::uint8_t {
    Leaf = 0,
    ShallowComposite = 1,
    DeepComposite = 2
};

struct OperatorEntry {
    CostCalculator calculator = nullptr;
    ScopeKind scope_kind = ScopeKind::ShallowComposite;
};

class OperatorRegistry {
public:
    static const OperatorRegistry& instance();

    inline OperatorEntry find_entry(const char* raw_name) const noexcept {
        if (
            raw_name == nullptr ||
            raw_name[0] != 'a' ||
            raw_name[1] != 't' ||
            raw_name[2] != 'e' ||
            raw_name[3] != 'n' ||
            raw_name[4] != ':' ||
            raw_name[5] != ':'
        ) {
            return {};
        }

        const char* suffix = raw_name + 6;
        const char* p = suffix;
        std::uint32_t h = 2166136261u;
        while (*p != '\0') {
            h ^= static_cast<std::uint32_t>(static_cast<unsigned char>(*p));
            h *= 16777619u;
            ++p;
        }

        const std::size_t suffix_len = static_cast<std::size_t>(p - suffix);
        if (suffix_len == 0 || suffix_len > 65535) {
            return {};
        }

        std::size_t idx = static_cast<std::size_t>(h) & kTableMask;
        for (;;) {
            const Slot& slot = slots_[idx];
            if (slot.suffix_data == nullptr) {
                return {};
            }
            if (
                slot.hash == h &&
                slot.suffix_len == suffix_len &&
                std::memcmp(slot.suffix_data, suffix, suffix_len) == 0
            ) {
                return OperatorEntry{slot.calculator, slot.scope_kind};
            }
            idx = (idx + 1) & kTableMask;
        }
    }

    inline OperatorEntry find_entry_sv(
        const std::string_view operator_name
    ) const noexcept {
        if (
            operator_name.size() <= 6 ||
            operator_name.compare(0, 6, "aten::") != 0
        ) {
            return {};
        }

        const std::string_view suffix = operator_name.substr(6);
        const std::size_t suffix_len = suffix.size();
        if (suffix_len > 65535) {
            return {};
        }

        std::uint32_t h = 2166136261u;
        for (const char ch : suffix) {
            h ^= static_cast<std::uint32_t>(static_cast<unsigned char>(ch));
            h *= 16777619u;
        }

        std::size_t idx = static_cast<std::size_t>(h) & kTableMask;
        for (;;) {
            const Slot& slot = slots_[idx];
            if (slot.suffix_data == nullptr) {
                return {};
            }
            if (
                slot.hash == h &&
                slot.suffix_len == suffix_len &&
                std::memcmp(slot.suffix_data, suffix.data(), suffix_len) == 0
            ) {
                return OperatorEntry{slot.calculator, slot.scope_kind};
            }
            idx = (idx + 1) & kTableMask;
        }
    }

    CostCalculator find(
        std::string_view operator_name
    ) const;

    bool contains(
        std::string_view operator_name
    ) const;

    std::vector<std::string>
    supported_operators() const;

private:
    static constexpr std::size_t kTableSize = 1024;
    static constexpr std::size_t kTableMask = kTableSize - 1;

    struct Slot {
        const char* suffix_data = nullptr;
        CostCalculator calculator = nullptr;
        std::uint32_t hash = 0;
        std::uint16_t suffix_len = 0;
        ScopeKind scope_kind = ScopeKind::ShallowComposite;
    };

    OperatorRegistry();

    void insert(
        const char* full_name,
        CostCalculator calculator,
        ScopeKind scope_kind
    );

    OperatorRegistry(
        const OperatorRegistry&
    ) = delete;

    OperatorRegistry& operator=(
        const OperatorRegistry&
    ) = delete;

    std::array<Slot, kTableSize> slots_{};
    std::size_t size_ = 0;
};

}  // namespace floppy::native
