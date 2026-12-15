/* Tiny freestanding libc for running libann under WebAssembly (wasm32, no WASI,
 * no Emscripten). Provides exactly what tensor.c / ann.c / json.c need:
 *   - a first-fit heap allocator (32-byte aligned, as tensor.c asks for)
 *   - an in-memory "file system" so ann_load_network_binary() etc. work unmodified
 *   - printf-family / scanf-family formatting, strtod, a PRNG
 * Transcendental math (exp/log/pow/tanh/sin/cos) comes from JS via imports.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>

#define EXPORT(n) __attribute__((export_name(n)))

/* ------------------------------------------------------------------ */
/* host imports                                                       */
/* ------------------------------------------------------------------ */
extern void js_write(int fd, const char *p, int n);
extern double js_now_ms(void);

/* ------------------------------------------------------------------ */
/* memory and string helpers (bulk-memory instructions)               */
/* ------------------------------------------------------------------ */
void *memcpy(void *d, const void *s, size_t n) { return __builtin_memcpy(d, s, n); }
void *memmove(void *d, const void *s, size_t n) { return __builtin_memmove(d, s, n); }
void *memset(void *d, int c, size_t n) { return __builtin_memset(d, c, n); }

int memcmp(const void *a, const void *b, size_t n)
{
	const unsigned char *x = a, *y = b;
	for (size_t i = 0; i < n; i++)
		if (x[i] != y[i]) return x[i] - y[i];
	return 0;
}

size_t strlen(const char *s) { const char *p = s; while (*p) p++; return (size_t)(p - s); }

int strcmp(const char *a, const char *b)
{
	while (*a && *a == *b) { a++; b++; }
	return (unsigned char)*a - (unsigned char)*b;
}

int strncmp(const char *a, const char *b, size_t n)
{
	for (size_t i = 0; i < n; i++)
	{
		if (a[i] != b[i]) return (unsigned char)a[i] - (unsigned char)b[i];
		if (!a[i]) return 0;
	}
	return 0;
}

char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)) {} return r; }

char *strncpy(char *d, const char *s, size_t n)
{
	size_t i = 0;
	for (; i < n && s[i]; i++) d[i] = s[i];
	for (; i < n; i++) d[i] = 0;
	return d;
}

char *strcat(char *d, const char *s) { strcpy(d + strlen(d), s); return d; }

char *strchr(const char *s, int c)
{
	for (;; s++)
	{
		if (*s == (char)c) return (char *)s;
		if (!*s) return 0;
	}
}

char *strstr(const char *h, const char *n)
{
	size_t nl = strlen(n);
	if (!nl) return (char *)h;
	for (; *h; h++)
		if (!strncmp(h, n, nl)) return (char *)h;
	return 0;
}

char *strtok(char *s, const char *delim)
{
	static char *save;
	if (s) save = s;
	if (!save) return 0;
	while (*save && strchr(delim, *save)) save++;
	if (!*save) { save = 0; return 0; }
	char *start = save;
	while (*save && !strchr(delim, *save)) save++;
	if (*save) *save++ = 0; else save = 0;
	return start;
}

char *strdup(const char *s)
{
	size_t n = strlen(s) + 1;
	char *p = malloc(n);
	if (p) memcpy(p, s, n);
	return p;
}

/* ------------------------------------------------------------------ */
/* heap allocator: first-fit free list, 32-byte header => 32B aligned  */
/* ------------------------------------------------------------------ */
#define HDR 32u
#define PAGE 65536u

typedef struct Blk { size_t size; struct Blk *next; } Blk;

extern unsigned char __heap_base;
static unsigned char *heap_cur;
static Blk *freelist;
static size_t heap_used, heap_peak;

static void heap_init(void)
{
	size_t b = (size_t)&__heap_base;
	heap_cur = (unsigned char *)((b + 31u) & ~31u);
}

void *malloc(size_t n)
{
	if (!heap_cur) heap_init();
	if (n == 0) n = 1;
	n = (n + 31u) & ~31u;

	/* first fit, splitting large blocks */
	Blk **pp = &freelist;
	for (Blk *b = freelist; b; pp = &b->next, b = b->next)
	{
		if (b->size >= n)
		{
			if (b->size >= n + HDR + 32u)
			{
				Blk *rest = (Blk *)((unsigned char *)b + HDR + n);
				rest->size = b->size - n - HDR;
				rest->next = b->next;
				*pp = rest;
				b->size = n;
			}
			else
				*pp = b->next;
			heap_used += b->size;
			if (heap_used > heap_peak) heap_peak = heap_used;
			return (unsigned char *)b + HDR;
		}
	}

	/* bump */
	size_t need = (size_t)heap_cur + HDR + n;
	size_t have = (size_t)__builtin_wasm_memory_size(0) * PAGE;
	if (need > have)
	{
		size_t pages = (need - have + PAGE - 1) / PAGE;
		if (pages < 16) pages = 16;
		if (__builtin_wasm_memory_grow(0, pages) == (size_t)-1)
		{
			pages = (need - have + PAGE - 1) / PAGE;
			if (__builtin_wasm_memory_grow(0, pages) == (size_t)-1)
				return 0;
		}
	}
	Blk *b = (Blk *)heap_cur;
	b->size = n;
	b->next = 0;
	heap_cur += HDR + n;
	heap_used += n;
	if (heap_used > heap_peak) heap_peak = heap_used;
	return (unsigned char *)b + HDR;
}

void free(void *p)
{
	if (!p) return;
	Blk *b = (Blk *)((unsigned char *)p - HDR);
	heap_used -= b->size;
	b->next = freelist;
	freelist = b;
}

void *calloc(size_t n, size_t sz)
{
	size_t t = n * sz;
	void *p = malloc(t);
	if (p) memset(p, 0, t);
	return p;
}

void *realloc(void *p, size_t n)
{
	if (!p) return malloc(n);
	Blk *b = (Blk *)((unsigned char *)p - HDR);
	if (b->size >= n) return p;
	void *q = malloc(n);
	if (!q) return 0;
	memcpy(q, p, b->size);
	free(p);
	return q;
}

void *aligned_alloc(size_t align, size_t n) { (void)align; return malloc(n); }   /* always 32B aligned */

int posix_memalign(void **out, size_t align, size_t n)
{
	(void)align;
	*out = malloc(n);
	return *out ? 0 : 12;
}

EXPORT("shim_heap_used") size_t shim_heap_used(void) { return heap_used; }
EXPORT("shim_heap_peak") size_t shim_heap_peak(void) { return heap_peak; }
EXPORT("shim_malloc") void *shim_malloc(size_t n) { return malloc(n); }
EXPORT("shim_free") void shim_free(void *p) { free(p); }

/* ------------------------------------------------------------------ */
/* misc stdlib                                                        */
/* ------------------------------------------------------------------ */
static unsigned rng_state = 2463534242u;

int rand(void)
{
	unsigned x = rng_state;
	x ^= x << 13; x ^= x >> 17; x ^= x << 5;
	rng_state = x;
	return (int)(x & 0x7fffffff);
}

void srand(unsigned seed) { rng_state = seed ? seed : 2463534242u; }
EXPORT("shim_srand") void shim_srand(unsigned seed) { srand(seed); }

int abs(int x) { return x < 0 ? -x : x; }
double fmax(double a, double b) { return a != a ? b : b != b ? a : (a > b ? a : b); }
double fmin(double a, double b) { return a != a ? b : b != b ? a : (a < b ? a : b); }
float fmaxf(float a, float b) { return a != a ? b : b != b ? a : (a > b ? a : b); }
float fminf(float a, float b) { return a != a ? b : b != b ? a : (a < b ? a : b); }
time_t time(time_t *t) { if (t) *t = 0; return 0; }
#include <sys/time.h>
int gettimeofday(struct timeval *tv, void *tz)
{
	(void)tz;
	double ms = js_now_ms();
	tv->tv_sec = (long)(ms / 1000.0);
	tv->tv_usec = (long)((ms - (double)tv->tv_sec * 1000.0) * 1000.0);
	return 0;
}
char *getenv(const char *name) { (void)name; return 0; }
void abort(void) { __builtin_trap(); }
void exit(int code) { (void)code; __builtin_trap(); }

void qsort(void *base, size_t n, size_t sz, int (*cmp)(const void *, const void *))
{
	unsigned char *a = base;
	unsigned char tmp[64];
	if (sz > sizeof tmp) return;
	for (size_t i = 1; i < n; i++)
	{
		memcpy(tmp, a + i * sz, sz);
		size_t j = i;
		while (j > 0 && cmp(a + (j - 1) * sz, tmp) > 0)
		{
			memcpy(a + j * sz, a + (j - 1) * sz, sz);
			j--;
		}
		memcpy(a + j * sz, tmp, sz);
	}
}

double strtod(const char *s, char **end)
{
	const char *p = s;
	while (*p == ' ' || (*p >= '\t' && *p <= '\r')) p++;
	int neg = 0;
	if (*p == '-') { neg = 1; p++; } else if (*p == '+') p++;
	double v = 0;
	int any = 0;
	while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; any = 1; }
	if (*p == '.')
	{
		p++;
		double scale = 0.1;
		while (*p >= '0' && *p <= '9') { v += (*p - '0') * scale; scale *= 0.1; p++; any = 1; }
	}
	if (!any) { if (end) *end = (char *)s; return 0; }
	if (*p == 'e' || *p == 'E')
	{
		const char *q = p + 1;
		int eneg = 0, e = 0, eany = 0;
		if (*q == '-') { eneg = 1; q++; } else if (*q == '+') q++;
		while (*q >= '0' && *q <= '9') { e = e * 10 + (*q - '0'); q++; eany = 1; }
		if (eany)
		{
			p = q;
			double f = 1;
			while (e-- > 0) f *= 10;
			v = eneg ? v / f : v * f;
		}
	}
	if (end) *end = (char *)p;
	return neg ? -v : v;
}

double atof(const char *s) { return strtod(s, 0); }

int atoi(const char *s)
{
	while (*s == ' ' || (*s >= '\t' && *s <= '\r')) s++;
	int neg = 0, v = 0;
	if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
	while (*s >= '0' && *s <= '9') v = v * 10 + (*s++ - '0');
	return neg ? -v : v;
}

/* ------------------------------------------------------------------ */
/* in-memory files                                                    */
/* ------------------------------------------------------------------ */
#define MAXFILES 16

typedef struct { char name[96]; unsigned char *data; size_t size, cap; int used; } MemFile;

struct SHIM_FILE { MemFile *mf; size_t pos; int writable; int fd; int eof; };

static MemFile files[MAXFILES];
static struct SHIM_FILE std_in = { 0, 0, 0, 0, 0 };
static struct SHIM_FILE std_out = { 0, 0, 1, 1, 0 };
static struct SHIM_FILE std_err = { 0, 0, 1, 2, 0 };
FILE *stdin = &std_in;
FILE *stdout = &std_out;
FILE *stderr = &std_err;

static MemFile *mf_find(const char *name)
{
	for (int i = 0; i < MAXFILES; i++)
		if (files[i].used && !strcmp(files[i].name, name)) return &files[i];
	return 0;
}

static MemFile *mf_create(const char *name)
{
	MemFile *m = mf_find(name);
	if (!m)
	{
		for (int i = 0; i < MAXFILES; i++)
			if (!files[i].used) { m = &files[i]; break; }
		if (!m) return 0;
		m->used = 1;
		m->data = 0; m->cap = 0;
		strncpy(m->name, name, sizeof m->name - 1);
		m->name[sizeof m->name - 1] = 0;
	}
	m->size = 0;
	return m;
}

static int mf_reserve(MemFile *m, size_t need)
{
	if (need <= m->cap) return 1;
	size_t cap = m->cap ? m->cap : 256;
	while (cap < need) cap *= 2;
	unsigned char *d = realloc(m->data, cap);
	if (!d) return 0;
	m->data = d;
	m->cap = cap;
	return 1;
}

FILE *fopen(const char *name, const char *mode)
{
	MemFile *m;
	int writable = (mode[0] == 'w' || mode[0] == 'a' || mode[1] == '+');
	if (mode[0] == 'w')
		m = mf_create(name);
	else
	{
		m = mf_find(name);
		if (!m && mode[0] == 'a') m = mf_create(name);
	}
	if (!m) return 0;
	struct SHIM_FILE *f = malloc(sizeof *f);
	if (!f) return 0;
	f->mf = m;
	f->pos = (mode[0] == 'a') ? m->size : 0;
	f->writable = writable;
	f->fd = -1;
	f->eof = 0;
	return f;
}

int ferror(FILE *f) { (void)f; return 0; }   /* the in-memory files never fail */

int fclose(FILE *f)
{
	if (f && f->fd < 0) free(f);
	return 0;
}

size_t fread(void *p, size_t size, size_t n, FILE *f)
{
	if (!f || !f->mf || !size || !n) return 0;
	size_t avail = f->mf->size > f->pos ? f->mf->size - f->pos : 0;
	size_t items = avail / size;
	if (items > n) items = n;
	memcpy(p, f->mf->data + f->pos, items * size);
	f->pos += items * size;
	if (items < n) f->eof = 1;
	return items;
}

size_t fwrite(const void *p, size_t size, size_t n, FILE *f)
{
	size_t bytes = size * n;
	if (!f || !bytes) return 0;
	if (f->fd >= 0) { js_write(f->fd, p, (int)bytes); return n; }
	if (!f->mf || !f->writable) return 0;
	if (!mf_reserve(f->mf, f->pos + bytes)) return 0;
	memcpy(f->mf->data + f->pos, p, bytes);
	f->pos += bytes;
	if (f->pos > f->mf->size) f->mf->size = f->pos;
	return n;
}

int fseek(FILE *f, long off, int whence)
{
	if (!f || !f->mf) return -1;
	long base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? (long)f->pos : (long)f->mf->size;
	long np = base + off;
	if (np < 0) return -1;
	f->pos = (size_t)np;
	f->eof = 0;
	return 0;
}

long ftell(FILE *f) { return f && f->mf ? (long)f->pos : -1; }
void rewind(FILE *f) { fseek(f, 0, SEEK_SET); }
int fflush(FILE *f) { (void)f; return 0; }

int fgetc(FILE *f)
{
	unsigned char c;
	return fread(&c, 1, 1, f) == 1 ? c : EOF;
}

char *fgets(char *s, int n, FILE *f)
{
	int i = 0;
	while (i < n - 1)
	{
		int c = fgetc(f);
		if (c == EOF) break;
		s[i++] = (char)c;
		if (c == '\n') break;
	}
	if (!i) return 0;
	s[i] = 0;
	return s;
}

int fputs(const char *s, FILE *f) { size_t n = strlen(s); fwrite(s, 1, n, f); return 0; }
int fputc(int c, FILE *f) { unsigned char ch = (unsigned char)c; fwrite(&ch, 1, 1, f); return c; }
int puts(const char *s) { fputs(s, stdout); fputc('\n', stdout); return 0; }
int putchar(int c) { fputc(c, stdout); return c; }

/* host-side access to the in-memory files */
EXPORT("shim_file_put")
int shim_file_put(const char *name, const unsigned char *data, size_t size)
{
	MemFile *m = mf_create(name);
	if (!m || !mf_reserve(m, size)) return -1;
	memcpy(m->data, data, size);
	m->size = size;
	return 0;
}

EXPORT("shim_file_ptr") const unsigned char *shim_file_ptr(const char *name) { MemFile *m = mf_find(name); return m ? m->data : 0; }
EXPORT("shim_file_size") size_t shim_file_size(const char *name) { MemFile *m = mf_find(name); return m ? m->size : 0; }

EXPORT("shim_file_delete")
void shim_file_delete(const char *name)
{
	MemFile *m = mf_find(name);
	if (!m) return;
	free(m->data);
	m->data = 0; m->cap = m->size = 0; m->used = 0;
}

/* ------------------------------------------------------------------ */
/* printf family                                                      */
/* ------------------------------------------------------------------ */
typedef struct { char *buf; size_t cap, len; } Sink;

static void sink_put(Sink *s, char c)
{
	if (s->len + 1 < s->cap) s->buf[s->len] = c;
	s->len++;
}

static void pad(Sink *s, int n, char c) { while (n-- > 0) sink_put(s, c); }

static void emit_str(Sink *s, const char *p, int n, int width, int left)
{
	if (!left) pad(s, width - n, ' ');
	for (int i = 0; i < n; i++) sink_put(s, p[i]);
	if (left) pad(s, width - n, ' ');
}

static int fmt_uint(char *out, unsigned long long v, int base, int upper)
{
	char tmp[32];
	int n = 0;
	const char *dig = upper ? "0123456789ABCDEF" : "0123456789abcdef";
	if (!v) tmp[n++] = '0';
	while (v) { tmp[n++] = dig[v % base]; v /= base; }
	for (int i = 0; i < n; i++) out[i] = tmp[n - 1 - i];
	return n;
}

/* writes digits of |v| in fixed notation with prec decimals; returns length */
static int fmt_fixed(char *out, double v, int prec)
{
	double rnd = 0.5;
	for (int i = 0; i < prec; i++) rnd /= 10;
	v += rnd;
	unsigned long long ip = (unsigned long long)v;
	double fp = v - (double)ip;
	int n = fmt_uint(out, ip, 10, 0);
	if (prec > 0)
	{
		out[n++] = '.';
		for (int i = 0; i < prec; i++)
		{
			fp *= 10;
			int d = (int)fp;
			if (d > 9) d = 9;
			out[n++] = (char)('0' + d);
			fp -= d;
		}
	}
	return n;
}

static void norm_exp(double v, double *m, int *e)
{
	int x = 0;
	if (v != 0)
	{
		while (v >= 10.0) { v /= 10.0; x++; }
		while (v < 1.0) { v *= 10.0; x--; }
	}
	*m = v; *e = x;
}

static int fmt_float(char *out, double v, int prec, char conv, int alt)
{
	int n = 0;
	char c = conv | 0x20;     /* lower-case */
	if (c == 'f')
	{
		if (v >= 1e18) { c = 'e'; }
		else return fmt_fixed(out, v, prec);
	}
	double m; int e;
	norm_exp(v, &m, &e);
	if (c == 'g')
	{
		int P = prec == 0 ? 1 : prec;
		/* rounding may bump exponent; use e from normalization */
		if (e >= -4 && e < P)
		{
			n = fmt_fixed(out, v, P - 1 - e);
			if (!alt && strchr(out, '.'))
			{
				while (out[n - 1] == '0') n--;
				if (out[n - 1] == '.') n--;
			}
			return n;
		}
		prec = P - 1;
		n = fmt_fixed(out, m, prec);
		if (!alt && prec > 0)
		{
			while (out[n - 1] == '0') n--;
			if (out[n - 1] == '.') n--;
		}
	}
	else
		n = fmt_fixed(out, m, prec);
	if (out[0] == '1' && out[1] == '0' && out[2] != '.' ) { /* 9.9999 rounded up to 10 */ }
	out[n++] = (conv & 0x20) ? 'e' : 'E';
	if (e < 0) { out[n++] = '-'; e = -e; } else out[n++] = '+';
	if (e < 10) out[n++] = '0';
	n += fmt_uint(out + n, (unsigned long long)e, 10, 0);
	return n;
}

int vsnprintf(char *buf, size_t cap, const char *fmt, va_list ap)
{
	Sink s = { buf, cap, 0 };
	for (; *fmt; fmt++)
	{
		if (*fmt != '%') { sink_put(&s, *fmt); continue; }
		fmt++;
		int left = 0, zero = 0, plus = 0, space = 0, alt = 0;
		for (;; fmt++)
		{
			if (*fmt == '-') left = 1;
			else if (*fmt == '0') zero = 1;
			else if (*fmt == '+') plus = 1;
			else if (*fmt == ' ') space = 1;
			else if (*fmt == '#') alt = 1;
			else break;
		}
		int width = 0, prec = -1;
		if (*fmt == '*') { width = va_arg(ap, int); if (width < 0) { left = 1; width = -width; } fmt++; }
		else while (*fmt >= '0' && *fmt <= '9') width = width * 10 + (*fmt++ - '0');
		if (*fmt == '.')
		{
			fmt++; prec = 0;
			if (*fmt == '*') { prec = va_arg(ap, int); fmt++; }
			else while (*fmt >= '0' && *fmt <= '9') prec = prec * 10 + (*fmt++ - '0');
		}
		int lmod = 0;   /* 0 int, 1 long, 2 long long, 3 size_t/ptrdiff (32-bit here) */
		for (;; fmt++)
		{
			if (*fmt == 'l') lmod = lmod == 1 ? 2 : 1;
			else if (*fmt == 'z' || *fmt == 't' || *fmt == 'j') lmod = 3;
			else if (*fmt == 'h') {}
			else break;
		}
		char conv = *fmt;
		char tmp[400];
		switch (conv)
		{
		case '%': sink_put(&s, '%'); break;
		case 'c': { char c = (char)va_arg(ap, int); emit_str(&s, &c, 1, width, left); break; }
		case 's':
		{
			const char *p = va_arg(ap, const char *);
			if (!p) p = "(null)";
			int n = (int)strlen(p);
			if (prec >= 0 && n > prec) n = prec;
			emit_str(&s, p, n, width, left);
			break;
		}
		case 'd': case 'i':
		{
			long long v = lmod == 2 ? va_arg(ap, long long) : lmod == 1 ? va_arg(ap, long) : lmod == 3 ? (long long)va_arg(ap, long) : va_arg(ap, int);
			int neg = v < 0;
			unsigned long long u = neg ? (unsigned long long)(-v) : (unsigned long long)v;
			int n = fmt_uint(tmp + 1, u, 10, 0);
			char sign = neg ? '-' : plus ? '+' : space ? ' ' : 0;
			int total = n + (sign ? 1 : 0);
			if (prec >= 0 && n < prec) { /* precision zeros handled by shifting */ }
			if (zero && !left && prec < 0) { if (sign) sink_put(&s, sign); pad(&s, width - total, '0'); }
			else { if (!left) pad(&s, width - total, ' '); if (sign) sink_put(&s, sign); }
			for (int i = 0; i < n; i++) sink_put(&s, tmp[1 + i]);
			if (left) pad(&s, width - total, ' ');
			break;
		}
		case 'u': case 'x': case 'X': case 'o':
		{
			unsigned long long v = lmod == 2 ? va_arg(ap, unsigned long long) : lmod >= 1 ? va_arg(ap, unsigned long) : va_arg(ap, unsigned);
			int base = conv == 'u' ? 10 : conv == 'o' ? 8 : 16;
			int n = fmt_uint(tmp, v, base, conv == 'X');
			if (zero && !left) pad(&s, width - n, '0'); else if (!left) pad(&s, width - n, ' ');
			for (int i = 0; i < n; i++) sink_put(&s, tmp[i]);
			if (left) pad(&s, width - n, ' ');
			break;
		}
		case 'p':
		{
			unsigned long v = (unsigned long)va_arg(ap, void *);
			sink_put(&s, '0'); sink_put(&s, 'x');
			int n = fmt_uint(tmp, v, 16, 0);
			for (int i = 0; i < n; i++) sink_put(&s, tmp[i]);
			break;
		}
		case 'f': case 'F': case 'e': case 'E': case 'g': case 'G':
		{
			double v = va_arg(ap, double);
			if (prec < 0) prec = 6;
			int neg = 0;
			if (v != v) { emit_str(&s, "nan", 3, width, left); break; }
			if (v < 0 || (v == 0 && 1.0 / v < 0)) { neg = 1; v = -v; }
			if (v > 1.7976931348623157e308) { emit_str(&s, neg ? "-inf" : "inf", neg ? 4 : 3, width, left); break; }
			int n = fmt_float(tmp + 1, v, prec, conv, alt);
			char sign = neg ? '-' : plus ? '+' : space ? ' ' : 0;
			int total = n + (sign ? 1 : 0);
			if (zero && !left) { if (sign) sink_put(&s, sign); pad(&s, width - total, '0'); }
			else { if (!left) pad(&s, width - total, ' '); if (sign) sink_put(&s, sign); }
			for (int i = 0; i < n; i++) sink_put(&s, tmp[1 + i]);
			if (left) pad(&s, width - total, ' ');
			break;
		}
		default:
			sink_put(&s, '%'); if (conv) sink_put(&s, conv);
			break;
		}
		if (!*fmt) break;
	}
	if (cap) buf[s.len < cap ? s.len : cap - 1] = 0;
	return (int)s.len;
}

int vsprintf(char *buf, const char *fmt, va_list ap) { return vsnprintf(buf, (size_t)1 << 30, fmt, ap); }

int vfprintf(FILE *f, const char *fmt, va_list ap)
{
	char buf[1024];
	int n = vsnprintf(buf, sizeof buf, fmt, ap);
	int w = n < (int)sizeof buf ? n : (int)sizeof buf - 1;
	fwrite(buf, 1, (size_t)w, f);
	return n;
}

int vprintf(const char *fmt, va_list ap) { return vfprintf(stdout, fmt, ap); }

int fprintf(FILE *f, const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	int n = vfprintf(f, fmt, ap);
	va_end(ap);
	return n;
}

int printf(const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	int n = vfprintf(stdout, fmt, ap);
	va_end(ap);
	return n;
}

int sprintf(char *buf, const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	int n = vsprintf(buf, fmt, ap);
	va_end(ap);
	return n;
}

int snprintf(char *buf, size_t n, const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	int r = vsnprintf(buf, n, fmt, ap);
	va_end(ap);
	return r;
}

/* ------------------------------------------------------------------ */
/* scanf family (%d %u %f %lf %g %s and literals)                      */
/* ------------------------------------------------------------------ */
static int is_ws(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

static int scan_core(const char **pp, const char *end, const char *fmt, va_list ap)
{
	const char *p = *pp;
	int count = 0;
	for (; *fmt; fmt++)
	{
		if (is_ws(*fmt)) { while (p < end && is_ws(*p)) p++; continue; }
		if (*fmt != '%')
		{
			if (p >= end || *p != *fmt) break;
			p++;
			continue;
		}
		fmt++;
		int lng = 0;
		while (*fmt == 'l') { lng++; fmt++; }
		if (*fmt != 'c') while (p < end && is_ws(*p)) p++;
		if (p >= end) { if (!count) count = -1; break; }
		if (*fmt == 'd' || *fmt == 'i' || *fmt == 'u')
		{
			const char *q = p;
			int neg = 0;
			long v = 0;
			if (*q == '-') { neg = 1; q++; } else if (*q == '+') q++;
			if (!(q < end && *q >= '0' && *q <= '9')) break;
			while (q < end && *q >= '0' && *q <= '9') v = v * 10 + (*q++ - '0');
			*va_arg(ap, int *) = (int)(neg ? -v : v);
			p = q; count++;
		}
		else if (*fmt == 'f' || *fmt == 'g' || *fmt == 'e')
		{
			char *e;
			double v = strtod(p, &e);
			if (e == p) break;
			if (lng) *va_arg(ap, double *) = v; else *va_arg(ap, float *) = (float)v;
			p = e; count++;
		}
		else if (*fmt == 's')
		{
			char *o = va_arg(ap, char *);
			while (p < end && !is_ws(*p)) *o++ = *p++;
			*o = 0; count++;
		}
		else if (*fmt == 'c') { *va_arg(ap, char *) = *p++; count++; }
		else break;
	}
	*pp = p;
	return count;
}

int sscanf(const char *s, const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	const char *p = s;
	int n = scan_core(&p, s + strlen(s), fmt, ap);
	va_end(ap);
	return n;
}

int fscanf(FILE *f, const char *fmt, ...)
{
	if (!f || !f->mf) return EOF;
	va_list ap; va_start(ap, fmt);
	const char *start = (const char *)f->mf->data + f->pos;
	const char *p = start;
	const char *end = (const char *)f->mf->data + f->mf->size;
	int n = scan_core(&p, end, fmt, ap);
	va_end(ap);
	f->pos += (size_t)(p - start);
	return n;
}
