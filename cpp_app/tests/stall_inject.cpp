// Link only into the board fault-test executable; never included in all_cpp.
#include "runtime_control.hpp"
#include <cstdlib>
#include <cstring>
#include <unistd.h>

using cppall::ProgressStage;
using cppall::RuntimeControl;
extern "C" void original(RuntimeControl*, ProgressStage, unsigned, int64_t)
    asm("__real__ZN6cppall14RuntimeControl9completedENS_13ProgressStageEjl");
extern "C" void injected(RuntimeControl*, ProgressStage, unsigned, int64_t)
    asm("__wrap__ZN6cppall14RuntimeControl9completedENS_13ProgressStageEjl");
extern "C" void injected(RuntimeControl* ctl, ProgressStage stage, unsigned id, int64_t seq) {
    const char* mode = std::getenv("P0_TEST_STALL");
    static thread_local bool triggered = false;
    if (!triggered && mode && seq >= 50 &&
        ((stage == ProgressStage::source && id==0 && !std::strcmp(mode,"capture")) ||
         (stage == ProgressStage::inference && id==2 && !std::strcmp(mode,"inference")) ||
         (stage == ProgressStage::display && id==2 && !std::strcmp(mode,"display")))) {
        triggered=true;
        sleep(40);
    }
    original(ctl,stage,id,seq);
}
