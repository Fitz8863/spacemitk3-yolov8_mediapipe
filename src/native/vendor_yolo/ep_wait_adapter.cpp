// Process-local completion waiting; core selection and model execution stay
// with the installed runtime. No global SDK or arbiter settings are changed.
#include <spert_engine.hpp>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace spert { namespace detail {
Status sync_impl(Future* future) {
    using RealSync = Status (*)(Future*);
    static RealSync real_sync = [] {
        auto function = reinterpret_cast<RealSync>(
            dlsym(RTLD_NEXT, "_ZN5spert6detail9sync_implEPNS0_6FutureE"));
        if (!function) {
            std::fputs("EP_WAIT could not resolve the original sync_impl\n", stderr);
            std::abort();
        }
        std::fputs("EP_WAIT blocking completion enabled; wait_ms=1000\n", stderr);
        return function;
    }();
    // The bounded wait neither consumes nor releases the Future. Keep the
    // original final synchronization, including genuine terminal Timeout and
    // the original unbounded wait when the bounded wait expires.
    (void)sync_timeout_impl(future, 1000);
    return real_sync(future);
}
}}
