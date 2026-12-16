// Linux stub of <mach/mach_time.h> for the syntax check only (tests/objc_check.sh)
#pragma once
#include <stdint.h>
typedef struct { uint32_t numer, denom; } mach_timebase_info_data_t;
static inline int mach_timebase_info(mach_timebase_info_data_t* t) { t->numer = t->denom = 1; return 0; }
static inline uint64_t mach_absolute_time(void) { return 0; }
