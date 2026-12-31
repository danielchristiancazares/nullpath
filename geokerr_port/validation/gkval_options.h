#ifndef GKVAL_OPTIONS_H
#define GKVAL_OPTIONS_H

#include "gkval_core.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Apply the same numerical limits to command arguments and saved grids.
static inline int parse_count(const char* text, uint64_t limit, uint64_t* output) {
    if (!text[0] || text[strspn(text, "0123456789")]) return GKVAL_ERROR_INVALID_ARG;
    errno = 0;
    unsigned long long value = strtoull(text, NULL, 10);
    if (errno == ERANGE || value > limit) return GKVAL_ERROR_INVALID_ARG;
    *output = (uint64_t)value;
    return GKVAL_SUCCESS;
}

static inline int parse_magnitude(const char* text, double* output) {
    char* end;
    errno = 0;
    double value = strtod(text, &end);
    if (end == text || *end || !isfinite(value) || value < 0 || (errno == ERANGE && value == 0))
        return GKVAL_ERROR_INVALID_ARG;
    *output = value;
    return GKVAL_SUCCESS;
}

static inline int check_grid_parameters(const char* type, uint64_t count, double delta) {
    if (!count || count > INT_MAX || !isfinite(delta) || delta < 0)
        return GKVAL_ERROR_INVALID_ARG;
    if (!strcmp(type, "adaptive_lambda")) return GKVAL_SUCCESS;
    if (strcmp(type, "uniform_lambda") && strcmp(type, "uniform_affine"))
        return GKVAL_ERROR_INVALID_ARG;
    if (count > 1 && (delta == 0 || !isfinite((count - 1) * delta)))
        return GKVAL_ERROR_INVALID_ARG;
    return GKVAL_SUCCESS;
}

// A run name is one directory component and an unescaped JSON string.
static inline int check_run_id(const char* name) {
    if (!*name || strlen(name) >= sizeof(((gkval_manifest_t*)0)->run_id) ||
        !strcmp(name, ".") || !strcmp(name, "..") || strpbrk(name, "/\\\""))
        return GKVAL_ERROR_INVALID_ARG;
    for (const unsigned char* p = (const unsigned char*)name; *p; ++p)
        if (*p < 32) return GKVAL_ERROR_INVALID_ARG;
    return GKVAL_SUCCESS;
}

#endif
