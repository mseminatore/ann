/* Freestanding <math.h>: sqrt/fabs/floor/ceil/fmin/fmax compile to native wasm
 * instructions. Transcendentals (exp, log, pow, tanh, sin, cos) are imported
 * from the JS host (see the "env" imports in the page loader). */
#ifndef SHIM_MATH_H
#define SHIM_MATH_H

#define M_PI 3.14159265358979323846
#define M_E  2.71828182845904523536
#define HUGE_VAL (__builtin_huge_val())
#define HUGE_VALF (__builtin_huge_valf())
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))

#define sqrt(x)   __builtin_sqrt(x)
#define sqrtf(x)  __builtin_sqrtf(x)
#define fabs(x)   __builtin_fabs(x)
#define fabsf(x)  __builtin_fabsf(x)
#define floor(x)  __builtin_floor(x)
#define floorf(x) __builtin_floorf(x)
#define ceil(x)   __builtin_ceil(x)
#define ceilf(x)  __builtin_ceilf(x)
#define isnan(x)  __builtin_isnan(x)
#define isinf(x)  __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)

double fmax(double, double); double fmin(double, double);
float fmaxf(float, float);   float fminf(float, float);

double exp(double);   float expf(float);
double log(double);   float logf(float);
double pow(double, double);  float powf(float, float);
double tanh(double);  float tanhf(float);
double sin(double);   float sinf(float);
double cos(double);   float cosf(float);

#endif
