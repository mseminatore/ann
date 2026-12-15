#ifndef SHIM_STDLIB_H
#define SHIM_STDLIB_H

#include <stddef.h>

#define RAND_MAX 0x7fffffff
#define EXIT_FAILURE 1
#define EXIT_SUCCESS 0

void *malloc(size_t n);
void *calloc(size_t n, size_t sz);
void *realloc(void *p, size_t n);
void  free(void *p);
void *aligned_alloc(size_t align, size_t n);
int   posix_memalign(void **out, size_t align, size_t n);

int   rand(void);
void  srand(unsigned seed);

int    abs(int x);
int    atoi(const char *s);
double atof(const char *s);
double strtod(const char *s, char **end);
char  *getenv(const char *name);
void   exit(int code) __attribute__((noreturn));
void   abort(void) __attribute__((noreturn));
void   qsort(void *base, size_t n, size_t sz, int (*cmp)(const void *, const void *));

#endif
