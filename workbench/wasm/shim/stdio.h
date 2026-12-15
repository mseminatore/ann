/* Minimal freestanding <stdio.h> for the libann WebAssembly build.
 * Files live in an in-memory table (see libc.c); JS registers/reads them. */
#ifndef SHIM_STDIO_H
#define SHIM_STDIO_H

#include <stddef.h>
#include <stdarg.h>

typedef struct SHIM_FILE FILE;

#define EOF (-1)
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2

extern FILE *stdin, *stdout, *stderr;

FILE  *fopen(const char *name, const char *mode);
int    fclose(FILE *f);
int    ferror(FILE *f);
size_t fread(void *p, size_t size, size_t n, FILE *f);
size_t fwrite(const void *p, size_t size, size_t n, FILE *f);
int    fseek(FILE *f, long off, int whence);
long   ftell(FILE *f);
void   rewind(FILE *f);
char  *fgets(char *s, int n, FILE *f);
int    fgetc(FILE *f);
int    fflush(FILE *f);
int    fputs(const char *s, FILE *f);
int    fputc(int c, FILE *f);
int    puts(const char *s);
int    putchar(int c);

int fprintf(FILE *f, const char *fmt, ...);
int printf(const char *fmt, ...);
int sprintf(char *buf, const char *fmt, ...);
int snprintf(char *buf, size_t n, const char *fmt, ...);
int vfprintf(FILE *f, const char *fmt, va_list ap);
int vprintf(const char *fmt, va_list ap);
int vsprintf(char *buf, const char *fmt, va_list ap);
int vsnprintf(char *buf, size_t n, const char *fmt, va_list ap);
int fscanf(FILE *f, const char *fmt, ...);
int sscanf(const char *s, const char *fmt, ...);

#endif
