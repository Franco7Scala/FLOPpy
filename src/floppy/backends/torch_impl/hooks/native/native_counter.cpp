#include "native_counter.h"

#include "cost_utils.h"
#include "diagnostics.h"
#include "dtype_utils.h"
#include "operator_registry.h"

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace floppy::native {

class NativeCounter;

static thread_local NativeCounter* tls_active_counter = nullptr;

struct ScopeGuardPool {
    void* slot = nullptr;
    bool destroyed = false;
    ~ScopeGuardPool() {
        destroyed = true;
        if (slot != nullptr) {
            ::operator delete(slot);
            slot = nullptr;
        }
    }
};

static thread_local ScopeGuardPool tls_scope_guard_pool;

class ScopeGuardContext final
    : public at::ObserverContext {
public:
    ScopeGuardContext(
        NativeCounter* counter,
        bool disabled_callback
    )
        : counter_(counter),
          disabled_callback_(disabled_callback) {
    }

    ~ScopeGuardContext() override;

    void release_scope() noexcept;

    static void* operator new(std::size_t size) {
        if (size == sizeof(ScopeGuardContext) && tls_scope_guard_pool.slot != nullptr) {
            void* ptr = tls_scope_guard_pool.slot;
            tls_scope_guard_pool.slot = nullptr;
            return ptr;
        }
        return ::operator new(size);
    }

    static void operator delete(void* ptr) noexcept {
        if (ptr == nullptr) {
            return;
        }
        if (!tls_scope_guard_pool.destroyed && tls_scope_guard_pool.slot == nullptr) {
            tls_scope_guard_pool.slot = ptr;
            return;
        }
        ::operator delete(ptr);
    }

    static void operator delete(void* ptr, std::size_t) noexcept {
        operator delete(ptr);
    }

private:
    NativeCounter* counter_ = nullptr;
    bool disabled_callback_ = false;
};

class NativeCounter {
public:
    explicit NativeCounter(bool collect_diagnostics = false)
        : collect_diagnostics_(collect_diagnostics) {
    }

    NativeCounter(const NativeCounter&) = delete;
    NativeCounter& operator=(const NativeCounter&) = delete;
    NativeCounter(NativeCounter&&) = delete;
    NativeCounter& operator=(NativeCounter&&) = delete;

    ~NativeCounter() {
        stop_noexcept();
    }

    void start() {
        if (active_) {
            throw std::runtime_error(
                "NativeCounter is already active."
            );
        }

        if (tls_active_counter != nullptr) {
            throw std::runtime_error(
                "Another NativeCounter is already active "
                "in the current thread."
            );
        }

        paused_ = false;
        in_canonical_scope_ = false;

        tls_active_counter = this;
        active_ = true;

        try {
            static const std::unordered_set<at::RecordScope> kFunctionScopes{
                at::RecordScope::FUNCTION
            };

            at::RecordFunctionCallback callback(
                &NativeCounter::on_function_start,
                &NativeCounter::on_function_end
            );

            callback
                .needsInputs(true)
                .needsOutputs(false)
                .needsIds(false)
                .samplingProb(1.0)
                .scopes(kFunctionScopes);

            callback_handle_ =
                at::addThreadLocalCallback(
                    std::move(callback)
                );
        }
        catch (...) {
            active_ = false;
            in_canonical_scope_ = false;
            tls_active_counter = nullptr;
            callback_handle_ = at::INVALID_CALLBACK_HANDLE;
            throw;
        }
    }

    void stop() {
        if (!active_) {
            return;
        }

        if (callback_handle_ != at::INVALID_CALLBACK_HANDLE) {
            at::removeCallback(callback_handle_);
            callback_handle_ = at::INVALID_CALLBACK_HANDLE;
        }

        paused_ = false;
        in_canonical_scope_ = false;
        active_ = false;

        if (tls_active_counter == this) {
            tls_active_counter = nullptr;
        }
    }

    void reset() {
        event_count_ = 0;
        total_flops_ = 0;
        total_bops_ = 0;
        total_memory_bytes_ = 0;
        paused_ = false;

        in_canonical_scope_ = false;
        if (!operator_counts_.empty()) {
            operator_counts_.clear();
        }
        if (!operator_input_signatures_.empty()) {
            operator_input_signatures_.clear();
        }
        if (!operator_flops_.empty()) {
            operator_flops_.clear();
        }
        if (!operator_bops_.empty()) {
            operator_bops_.clear();
        }
        if (!operator_memory_bytes_.empty()) {
            operator_memory_bytes_.clear();
        }
        if (!operator_errors_.empty()) {
            operator_errors_.clear();
        }
    }

    void restart() {
        reset();
        start();
    }

    std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>
    stop_and_consume() {
        stop();
        return {
            total_flops_,
            total_bops_,
            total_memory_bytes_
        };
    }

    void pause() {
        paused_ = true;
        if (active_ && callback_handle_ != at::INVALID_CALLBACK_HANDLE) {
            at::disableCallback(callback_handle_);
        }
    }

    void resume() {
        paused_ = false;
        if (
            active_ &&
            callback_handle_ != at::INVALID_CALLBACK_HANDLE &&
            !in_canonical_scope_
        ) {
            at::reenableCallback(callback_handle_);
        }
    }

    void add_flops(std::uint64_t value) {
        total_flops_ = checked_add(total_flops_, value);
    }

    void add_bops(std::uint64_t value) {
        total_bops_ = checked_add(total_bops_, value);
    }

    void add_memory_bytes(std::uint64_t value) {
        total_memory_bytes_ = checked_add(total_memory_bytes_, value);
    }

    bool active() const {
        return active_;
    }

    bool paused() const {
        return paused_;
    }

    bool collect_diagnostics() const {
        return collect_diagnostics_;
    }

    void set_collect_diagnostics(bool enabled) {
        collect_diagnostics_ = enabled;
    }

    std::uint64_t event_count() const {
        return event_count_;
    }

    std::uint64_t total_flops() const {
        return total_flops_;
    }

    std::uint64_t total_bops() const {
        return total_bops_;
    }

    std::uint64_t total_memory_bytes() const {
        return total_memory_bytes_;
    }

    std::unordered_map<std::string, std::uint64_t>
    operator_counts() const {
        return operator_counts_;
    }

    std::unordered_map<std::string, std::string>
    operator_input_signatures() const {
        return operator_input_signatures_;
    }

    std::unordered_map<std::string, std::uint64_t>
    operator_flops() const {
        return operator_flops_;
    }

    std::unordered_map<std::string, std::uint64_t>
    operator_bops() const {
        return operator_bops_;
    }

    std::unordered_map<std::string, std::uint64_t>
    operator_memory_bytes() const {
        return operator_memory_bytes_;
    }

    std::unordered_map<std::string, std::string>
    operator_errors() const {
        return operator_errors_;
    }

    std::vector<std::string>
    supported_operators() const {
        return registry_->supported_operators();
    }

private:
    friend class ScopeGuardContext;

    static std::unique_ptr<at::ObserverContext>
    on_function_start(
        const at::RecordFunction& function
    ) {
        NativeCounter* counter = tls_active_counter;

        if (
            counter == nullptr ||
            !counter->active_ ||
            counter->paused_
        ) {
            return nullptr;
        }

        if (!counter->collect_diagnostics_ && counter->in_canonical_scope_) {
            return nullptr;
        }

        const char* raw_name = function.name();
        if (raw_name == nullptr) {
            return nullptr;
        }

        if (counter->collect_diagnostics_) {
            counter->record_diagnostics(function, std::string_view(raw_name));
            if (counter->in_canonical_scope_) {
                return nullptr;
            }
        }

        const OperatorEntry entry = counter->registry_->find_entry(raw_name);
        if (entry.calculator == nullptr) {
            return nullptr;
        }

        try {
            const OperatorCost cost = entry.calculator(function);

            if (cost.flops == 0 && cost.memory_bytes == 0) {
                return nullptr;
            }

            std::uint64_t bops = 0;
            if (cost.flops > 0) {
                const std::uint64_t bit_width =
                    cost.bit_width != 0
                        ? cost.bit_width
                        : get_effective_bit_width(function);
                bops = checked_multiply(cost.flops, bit_width);
            }

            counter->add_flops(cost.flops);
            counter->add_bops(bops);
            counter->add_memory_bytes(cost.memory_bytes);

            if (counter->collect_diagnostics_) {
                const std::string name_key(raw_name);
                counter->operator_flops_[name_key] =
                    checked_add(counter->operator_flops_[name_key], cost.flops);
                counter->operator_bops_[name_key] =
                    checked_add(counter->operator_bops_[name_key], bops);
                counter->operator_memory_bytes_[name_key] =
                    checked_add(counter->operator_memory_bytes_[name_key], cost.memory_bytes);
            }

            if (entry.scope_kind == ScopeKind::Leaf) {
                return nullptr;
            }

            counter->in_canonical_scope_ = true;
            bool disabled_callback = false;
            if (
                entry.scope_kind == ScopeKind::DeepComposite &&
                !counter->collect_diagnostics_ &&
                counter->callback_handle_ != at::INVALID_CALLBACK_HANDLE
            ) {
                at::disableCallback(counter->callback_handle_);
                disabled_callback = true;
            }
            return std::make_unique<ScopeGuardContext>(counter, disabled_callback);
        }
        catch (const std::exception& error) {
            if (counter->collect_diagnostics_) {
                counter->operator_errors_[std::string(raw_name)] = error.what();
            }
        }
        catch (...) {
            if (counter->collect_diagnostics_) {
                counter->operator_errors_[std::string(raw_name)] =
                    "Unknown FLOP/memory calculation error.";
            }
        }

        return nullptr;
    }

    static void on_function_end(
        const at::RecordFunction&,
        at::ObserverContext* context
    ) {
        if (context == nullptr) {
            return;
        }

        static_cast<ScopeGuardContext*>(context)->release_scope();
    }

    void record_diagnostics(
        const at::RecordFunction& function,
        const std::string_view operator_name
    ) {
        ++event_count_;
        const std::string name_key(operator_name);
        ++operator_counts_[name_key];

        try {
            operator_input_signatures_[name_key] =
                describe_inputs(function);
        }
        catch (const std::exception& error) {
            operator_input_signatures_[name_key] =
                std::string("<input inspection failed: ") +
                error.what() +
                ">";
        }
        catch (...) {
            operator_input_signatures_[name_key] =
                "<input inspection failed>";
        }
    }

    void stop_noexcept() noexcept {
        if (!active_) {
            return;
        }

        try {
            if (callback_handle_ != at::INVALID_CALLBACK_HANDLE) {
                at::removeCallback(callback_handle_);
            }
        }
        catch (...) {
        }

        callback_handle_ = at::INVALID_CALLBACK_HANDLE;
        paused_ = false;
        in_canonical_scope_ = false;
        active_ = false;

        if (tls_active_counter == this) {
            tls_active_counter = nullptr;
        }
    }

private:
    bool active_ = false;
    bool collect_diagnostics_ = false;
    bool in_canonical_scope_ = false;
    bool paused_ = false;

    const OperatorRegistry* registry_ = &OperatorRegistry::instance();

    at::CallbackHandle callback_handle_ =
        at::INVALID_CALLBACK_HANDLE;

    std::uint64_t event_count_ = 0;
    std::uint64_t total_flops_ = 0;
    std::uint64_t total_bops_ = 0;
    std::uint64_t total_memory_bytes_ = 0;

    std::unordered_map<std::string, std::uint64_t>
        operator_counts_;

    std::unordered_map<std::string, std::string>
        operator_input_signatures_;

    std::unordered_map<std::string, std::uint64_t>
        operator_flops_;

    std::unordered_map<std::string, std::uint64_t>
        operator_bops_;

    std::unordered_map<std::string, std::uint64_t>
        operator_memory_bytes_;

    std::unordered_map<std::string, std::string>
        operator_errors_;
};

ScopeGuardContext::~ScopeGuardContext() {
    release_scope();
}

void ScopeGuardContext::release_scope() noexcept {
    if (counter_ != nullptr) {
        counter_->in_canonical_scope_ = false;
        if (
            disabled_callback_ &&
            counter_->active_ &&
            counter_->callback_handle_ != at::INVALID_CALLBACK_HANDLE &&
            !counter_->paused_
        ) {
            at::reenableCallback(counter_->callback_handle_);
        }
        counter_ = nullptr;
    }
}

void bind_native_counter(py::module_& module) {
    module.doc() =
        "Native FLOP, BOP, and memory traffic counter for PyTorch ATen operators.";

    py::class_<NativeCounter>(
        module,
        "NativeCounter"
    )
        .def(
            py::init<bool>(),
            py::arg("collect_diagnostics") = false
        )
        .def("start", &NativeCounter::start)
        .def("stop", &NativeCounter::stop)
        .def("reset", &NativeCounter::reset)
        .def("restart", &NativeCounter::restart)
        .def("stop_and_consume", &NativeCounter::stop_and_consume)
        .def("pause", &NativeCounter::pause)
        .def("resume", &NativeCounter::resume)
        .def("add_flops", &NativeCounter::add_flops)
        .def("add_bops", &NativeCounter::add_bops)
        .def("add_memory_bytes", &NativeCounter::add_memory_bytes)
        .def_property_readonly("active", &NativeCounter::active)
        .def_property_readonly("paused", &NativeCounter::paused)
        .def_property(
            "collect_diagnostics",
            &NativeCounter::collect_diagnostics,
            &NativeCounter::set_collect_diagnostics
        )
        .def_property_readonly("event_count", &NativeCounter::event_count)
        .def_property_readonly("total_flops", &NativeCounter::total_flops)
        .def_property_readonly("total_bops", &NativeCounter::total_bops)
        .def_property_readonly(
            "total_memory_bytes",
            &NativeCounter::total_memory_bytes
        )
        .def_property_readonly("operator_counts", &NativeCounter::operator_counts)
        .def_property_readonly(
            "operator_input_signatures",
            &NativeCounter::operator_input_signatures
        )
        .def_property_readonly("operator_flops", &NativeCounter::operator_flops)
        .def_property_readonly("operator_bops", &NativeCounter::operator_bops)
        .def_property_readonly(
            "operator_memory_bytes",
            &NativeCounter::operator_memory_bytes
        )
        .def_property_readonly("operator_errors", &NativeCounter::operator_errors)
        .def_property_readonly(
            "supported_operators",
            &NativeCounter::supported_operators
        )
        .def(
            "__enter__",
            [](NativeCounter& self) -> NativeCounter& {
                self.start();
                return self;
            },
            py::return_value_policy::reference_internal
        )
        .def(
            "__exit__",
            [](
                NativeCounter& self,
                const py::object&,
                const py::object&,
                const py::object&
            ) {
                self.stop();
                return false;
            }
        );
}

}  // namespace floppy::native
