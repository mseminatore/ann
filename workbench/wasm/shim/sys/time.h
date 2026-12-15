#ifndef SHIM_SYS_TIME_H
#define SHIM_SYS_TIME_H
struct timeval { long tv_sec; long tv_usec; };
int gettimeofday(struct timeval *tv, void *tz);
#endif
