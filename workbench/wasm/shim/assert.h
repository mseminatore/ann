#ifndef SHIM_ASSERT_H
#define SHIM_ASSERT_H

#define assert(x) ((x) ? (void)0 : __builtin_trap())

#endif
