/* Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AIR_REFLECTION_H
#define AIR_REFLECTION_H

#include "air_metal_reflection.h"
#include "air_module.h"

struct rwa_compute_reflection *
air_stage_reflection(void *mem_ctx, const struct air_module *module,
                     const struct air_function *function,
                     const struct air_md *inputs, const char **error);

struct rwa_compute_reflection *
air_compute_reflection(void *mem_ctx, const struct air_module *module,
                       const struct air_function *function,
                       const struct air_md *inputs, const char **error);

struct rwa_compute_reflection *
air_module_reflect(void *mem_ctx, const void *bitcode, size_t size,
                   const char *entry, const char **error);

struct rwa_compute_reflection *
air_reflection_clone(void *mem_ctx, const struct rwa_compute_reflection *src);

/* air_function_reflection.c: the arguments and return type of the air.visible
 * function NAME, from its air.stitching_info. Everything returned is allocated
 * under mem_ctx; on failure *error says why, also under mem_ctx.
 */
struct rwa_function_reflection *
air_function_reflect(void *mem_ctx, const void *bitcode, size_t size,
                     const char *name, const char **error);

#endif
