/* Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 */

#include "air_metal_reflection.h"

static void *compute_state_for_ib(struct rwa_compute *compute, const unsigned block[3],
                                  const struct rwa_yuv_key *yuv, const unsigned ib_dim[2],
                                  const struct rwa_grid_split *split, char *why, size_t why_size);
static void *compute_compile_variable_cso(struct rwa_compute *compute,
                                          const struct rwa_yuv_key *yuv,
                                          struct rwa_compute_info *out_caps,
                                          unsigned *out_var_max, char *why, size_t why_size);

static void *
compute_state_for(struct rwa_compute *compute, const unsigned block[3],
                  const struct rwa_yuv_key *yuv, char *why, size_t why_size)
{
   return compute_state_for_ib(compute, block, yuv, NULL, NULL, why, why_size);
}

static struct rwa_compute *
compute_create(struct rwa_device *device, const void *bitcode, size_t size,
                const char *entry, const struct rwa_stitched_kernel *kernel,
                bool deferred, struct rwa_compute_info *info, char *why,
                size_t why_size)
{
   if (!kernel && (!bitcode || size < 4)) {
      say(why, why_size, "%zu bytes is not a shader module", size);
      return NULL;
   }

   struct rwa_compute *compute = calloc(1, sizeof(*compute));
   if (!compute) {
      say(why, why_size, "out of memory compiling a shader");
      return NULL;
   }
   compute->device = device;
   compute->mem_ctx = ralloc_context(NULL);

   struct air_constant_value *constants = NULL;
   unsigned num_constants = kernel ? 0 :
      air_module_function_constants(compute->mem_ctx, bitcode, size, &constants);
   const struct air_to_nir_options options = {
      .constants = constants,
      .num_constants = num_constants,
      .kernel = (const struct air_stitched_kernel *)kernel,
   };
   const char *error;
   compute->nir = rwa_air_to_nir_cached(compute->mem_ctx, bitcode, size, entry, &options,
                                        device->nir_options, device->software, &compute->info, &error);
   if (!compute->nir) {
      /* The sentence the translator wrote, which is the one that matters: it begins
       * with its own category (reader, stage, interface, instruction, intrinsic) and
       * names what it met. 135 of the corpus's 456 modules are refused with one of
       * these, and a driver should repeat it to the application rather than swallow it.
       */
      say(why, why_size, "%s", error ? error : "the module could not be translated");
      goto fail;
   }

   if (compute->info.stage != MESA_SHADER_COMPUTE) {
      /* Nothing reaches the first branch as of now: the translator refuses an
       * air.visible function itself, with "stage: air.visible, a library function (not
       * yet)", and never returns info for one. It is here because that refusal is the
       * frontend's own wording about its own limit, and the day the frontend translates
       * these without a wrapper this is the sentence a driver should get instead.
       */
      if (compute->info.stage == MESA_SHADER_NONE)
         say(why, why_size, "%s is an air.visible library function and not an entry "
                            "point, so it is not a compute pipeline: Metal stitches "
                            "these into a caller at pipeline time",
             compute->info.entry_point ? compute->info.entry_point : "the function");
      else
         /* the stage in words and not as its enumerator's name: this sentence ends up
          * in an NSError that an application shows a person
          */
         say(why, why_size, "%s is a %s shader, and this makes compute pipelines",
             compute->info.entry_point ? compute->info.entry_point : "the function",
             compute->info.stage >= MESA_SHADER_VERTEX &&
             compute->info.stage < MESA_SHADER_STAGES
                ? _mesa_shader_stage_to_string(compute->info.stage) : "non-compute");
      goto fail;
   }

   /* What the shader expects to be bound, counted the way Metal counts it: by the
    * highest index plus one, because the indices are the binding numbers and a kernel
    * using [[buffer(14)]] alone still needs fifteen slots to be reachable.
    */
   for (unsigned i = 0; i < compute->info.num_resources; i++) {
      const struct air_resource *r = &compute->info.resources[i];
      if (r->unused)
         continue;
      switch (r->kind) {
      case AIR_RESOURCE_CONSTANT_BUFFER:
      case AIR_RESOURCE_DEVICE_BUFFER:
         compute->caps.buffers = MAX2(compute->caps.buffers, r->index + 1);
         break;
      case AIR_RESOURCE_THREADGROUP_BUFFER:
         /* Metal sizes this one at dispatch, with
          * -setThreadgroupMemoryLength:atIndex:, which rwa_dispatch_threadgroup takes.
          */
         compute->dynamic_threadgroup = true;
         break;
      case AIR_RESOURCE_TEXTURE:
         compute->caps.textures = MAX2(compute->caps.textures, r->index + 1);
         /* and which slot it is, so that a dispatch can bind a sampler view here and
          * an image view at the next index: Metal gives a sampled texture and a
          * written one the same [[texture(n)]] index space, and a driver told only
          * "textures: 2" cannot tell which of the two it has.
          */
         if (r->index < RWA_MAX_TEXTURES) {
            compute->slots[r->index].sampled = true;
            compute->slots[r->index].read |= r->read;
            compute->slots[r->index].write |= r->write;
            declare_slot_element(r->type_name, &compute->slots[r->index]);
         }
         break;
      case AIR_RESOURCE_IMAGE:
         /* A texture the kernel writes. Metal gives it a [[texture(n)]] index like any
          * other, so it counts in the same total a driver has to fill; what differs is
          * that Gallium wants it as an image view and not a sampler view
          * (air_to_nir.c), which is why the two are counted apart as well.
          */
         compute->caps.textures = MAX2(compute->caps.textures, r->index + 1);
         if (r->index < RWA_MAX_TEXTURES) {
            compute->slots[r->index].stored = true;
            compute->slots[r->index].read |= r->read;
            compute->slots[r->index].write |= r->write;
            declare_slot_element(r->type_name, &compute->slots[r->index]);
         }
         break;
      case AIR_RESOURCE_SAMPLER:
         /* Only the ones the API has to bind. A `constexpr sampler` the shader declares
          * itself is already decoded (air_resource.sampler) and is nothing for a driver
          * to create; counting it here would tell the driver to bind a slot it must
          * leave alone.
          */
         if (!r->inline_sampler)
            compute->caps.samplers = MAX2(compute->caps.samplers, r->index + 1);
         break;
      }
   }

   slot_shapes(compute->nir, compute->slots, compute->compare_sampler);

   compute->caps.static_shared_bytes = compute->info.threadgroup_bytes;
   compute->caps.group_free = compute->info.group_free;
   compute->caps.max_threads_per_group = device->max_threads_per_group;
   compute->caps.thread_execution_width = device->thread_execution_width;
   /* And which of those buffer indices are sets rather than arguments, so that a driver
    * knows which of its bound buffers to pass as rwa_dispatch_buffers' array.
    */
   if (argbuf_mask_of(&compute->info,
                      compute->info.entry_point ? compute->info.entry_point
                                                : "the function",
                      &compute->caps.argbuf_mask, why, why_size) != 0)
      goto fail;

   /* (kept for a translation of its own: an imageblock size, or a part of a split grid,
    * which only a kernel that reads its threadgroup needs) */
   if ((compute->info.imageblock_data_size > 0 || !compute->info.group_free) && bitcode && size >= 4) {
      compute->bitcode_copy = malloc(size);
      if (compute->bitcode_copy) {
         memcpy(compute->bitcode_copy, bitcode, size);
         compute->bitcode_size = size;
         compute->entry_copy = entry ? strdup(entry) : NULL;
      }
   }

   /* The hardware pipeline reports the limit of the same variable-workgroup
    * CSO that dispatch will use. Deferred pipelines compile their CSO on first
    * dispatch or materialization; softpipe always requires a fixed block at dispatch. */
   if (!device->software && !deferred) {
      RWA_CSO_CREATE_LOCKED;
      if (!compute_state_for(compute, NULL, &compute->yuv, why, why_size))
         goto fail;
   }
   if (info)
      *info = compute->caps;
   return compute;

fail:
   free(compute->bitcode_copy);
   free(compute->entry_copy);
   ralloc_free(compute->mem_ctx);
   free(compute);
   return NULL;
}

struct rwa_compute *
rwa_compute_create(struct rwa_device *device, const void *bitcode, size_t size,
                   const char *entry, struct rwa_compute_info *info,
                   char *why, size_t why_size)
{
   return compute_create(device, bitcode, size, entry, NULL, false, info, why,
                         why_size);
}

struct rwa_compute *
rwa_compute_create_deferred(struct rwa_device *device, const void *bitcode,
                            size_t size, const char *entry,
                            struct rwa_compute_info *info, char *why,
                            size_t why_size)
{
   return compute_create(device, bitcode, size, entry, NULL, true, info, why,
                         why_size);
}

int
rwa_compute_materialize(struct rwa_compute *compute, struct rwa_compute_info *info,
                        char *why, size_t why_size)
{
   if (!compute) {
      say(why, why_size, "compute materialize requires a pipeline");
      return -1;
   }
   if (compute->device->software) {
      RWA_LOCKED;
      if (info)
         *info = compute->caps;
      return 0;
   }

   struct rwa_yuv_key yuv;
   struct rwa_compute_info caps;
   {
      RWA_LOCKED;
      if (compute->cso) {
         if (info)
            *info = compute->caps;
         return 0;
      }
      yuv = compute->yuv;
      caps = compute->caps;
   }

   unsigned var_max = 0;
   void *cso = NULL;
   {
      RWA_CSO_CREATE_LOCKED;
      cso = compute_compile_variable_cso(compute, &yuv, &caps, &var_max, why, why_size);
   }
   if (!cso)
      return -1;

   void *dup_cso = NULL;
   {
      RWA_LOCKED;
      if (!compute->cso) {
         compute->cso = cso;
         compute->cso_fixed = false;
         compute->variable_max = var_max;
         compute->caps = caps;
         compute->yuv = yuv;
         compute->cso_ib_dim[0] = 0;
         compute->cso_ib_dim[1] = 0;
      } else {
         dup_cso = cso;
      }
      if (info)
         *info = compute->caps;
   }
   if (dup_cso)
      compute->device->pipe->delete_compute_state(compute->device->pipe, dup_cso);
   return 0;
}

_Static_assert(sizeof(struct rwa_stitched_kernel) == sizeof(struct air_stitched_kernel) &&
               sizeof(struct rwa_stitch_input) == sizeof(struct air_stitch_input) &&
               offsetof(struct rwa_stitched_kernel, inputs) ==
                  offsetof(struct air_stitched_kernel, inputs) &&
               offsetof(struct rwa_stitch_input, byte_offset) ==
                  offsetof(struct air_stitch_input, byte_offset), "stitch kernel ABI differs");

struct rwa_compute *
rwa_compute_create_stitched(struct rwa_device *device,
                            const struct rwa_stitched_kernel *kernel,
                            struct rwa_compute_info *info, char *why, size_t why_size)
{
   if (!kernel) {
      say(why, why_size, "missing stitched kernel graph");
      return NULL;
   }
   return compute_create(device, NULL, 0, NULL, kernel, false, info, why,
                         why_size);
}

int
rwa_compute_get_reflection(struct rwa_compute *compute,
                           const struct rwa_compute_reflection **out,
                           char *why, size_t why_size)
{
   if (out)
      *out = NULL;
   if (!compute || !out) {
      say(why, why_size, "compute reflection requires a pipeline and an output pointer");
      return -1;
   }
   if (!compute->info.reflection) {
      say(why, why_size, "%s", compute->info.reflection_error ?
                              compute->info.reflection_error :
                              "the pipeline has no compute argument metadata");
      return -1;
   }
   *out = compute->info.reflection;
   return 0;
}

unsigned
rwa_compute_imageblock_data_size(struct rwa_compute *compute)
{
   return compute ? compute->info.imageblock_data_size : 0;
}

int
rwa_function_get_reflection(const void *bitcode, size_t size, const char *name,
                            struct rwa_function_reflection **out,
                            char *why, size_t why_size)
{
   if (out)
      *out = NULL;
   if (!out) {
      say(why, why_size, "function reflection requires an output pointer");
      return -1;
   }
   void *ctx = ralloc_context(NULL);
   const char *error = NULL;
   struct rwa_function_reflection *reflection =
      ctx ? air_function_reflect(ctx, bitcode, size, name, &error) : NULL;
   if (!reflection) {
      say(why, why_size, "%s", error ? error : "out of memory");
      ralloc_free(ctx);
      return -1;
   }
   *out = reflection;
   return 0;
}

void
rwa_function_reflection_destroy(struct rwa_function_reflection *reflection)
{
   /* everything was allocated under the context made for it above */
   if (reflection)
      ralloc_free(ralloc_parent(reflection));
}

/* Unbound before it is deleted, always. A Gallium context keeps a pointer to the state
 * bound in it, and softpipe asserts that the one being deleted is not that pointer
 * (sp_state_shader.c, softpipe_delete_compute_state) -- rightly, since the alternative
 * is a context holding freed memory until something else is bound. air_run never meets
 * this because a harness that runs one kernel and exits never deletes anything; a
 * library whose caller makes and drops pipelines all day meets it at once.
 *
 * Unbinding another pipeline's state in passing costs nothing: the device has one
 * context, and rwa_dispatch binds the state it is about to launch every time rather than
 * trusting what was bound before.
 */
static void
delete_compute_state(struct rwa_device *device, void *cso)
{
   device->pipe->bind_compute_state(device->pipe, NULL);
   device->pipe->delete_compute_state(device->pipe, cso);
}

void
rwa_compute_destroy(struct rwa_compute *compute)
{
   RWA_LOCKED;
   if (!compute)
      return;
   if (compute->cso)
      delete_compute_state(compute->device, compute->cso);
   for (unsigned i = 0; i < ARRAY_SIZE(compute->split_states); i++)
      if (compute->split_states[i].cso)
         delete_compute_state(compute->device, compute->split_states[i].cso);
   /* and the states built for the samplers the shader declared itself. Nothing is
    * unbound first, for the reason rwa_sampler_destroy gives: a dispatch leaves
    * nothing of its own bound.
    */
   for (unsigned i = 0; i < RWA_MAX_TEXTURES; i++)
      if (compute->own_sampler[i])
         compute->device->pipe->delete_sampler_state(compute->device->pipe,
                                                     compute->own_sampler[i]);
   free(compute->bitcode_copy);
   free(compute->entry_copy);
   ralloc_free(compute->mem_ctx);
   free(compute);
}

/* Compile a fresh hardware variable-workgroup CSO into caller-owned locals without mutating
 * compute->cso/caps. Safe to invoke under rwa_cso_create_lock while rwa_dispatch holds rwa_lock. */
static void *
compute_compile_variable_cso(struct rwa_compute *compute, const struct rwa_yuv_key *yuv,
                             struct rwa_compute_info *out_caps, unsigned *out_var_max,
                             char *why, size_t why_size)
{
   struct rwa_device *device = compute->device;
   nir_shader *cs = nir_shader_clone(NULL, compute->nir);
   if (!cs) {
      say(why, why_size, "out of memory compiling the shader");
      return NULL;
   }
   if (!lower_yuv(cs, yuv, why, why_size) ||
       !lower_rgb2p_samples(cs, &compute->info, yuv, why, why_size) ||
       !lower_half_for_backend(cs, device, &compute->info, why, why_size)) {
      ralloc_free(cs);
      return NULL;
   }
   finalize_for_gallium(cs, device->screen, device->software);

   void *cso = device->pipe->create_compute_state(device->pipe,
      &(struct pipe_compute_state){
         .ir_type = PIPE_SHADER_IR_NIR, .prog = cs,
         .static_shared_mem = cs->info.shared_size });
   if (!cso) {
      say(why, why_size, "%s would not make a compute pipeline of %s",
          device->screen->get_name(device->screen),
          compute->info.entry_point ? compute->info.entry_point : "the shader");
      return NULL;
   }

   struct pipe_compute_state_object_info si = { 0 };
   if (device->pipe->get_compute_state_info)
      device->pipe->get_compute_state_info(device->pipe, cso, &si);
   if (!si.max_threads) {
      say(why, why_size, "the hardware driver did not report a compiled threadgroup limit");
      device->pipe->delete_compute_state(device->pipe, cso);
      return NULL;
   }
   if (out_var_max)
      *out_var_max = si.max_threads;
   if (out_caps) {
      out_caps->max_threads_per_group = MIN2(device->max_threads_per_group, si.max_threads);
      if (si.preferred_simd_size)
         out_caps->thread_execution_width = si.preferred_simd_size;
   }
   return cso;
}

/* Hardware keeps one variable-workgroup CSO for queries and dispatch.
 * Softpipe's TGSI path requires a fixed block, so it recompiles on size changes.
 * Compile a clone because the driver takes ownership of the input NIR. */
static void *
compute_state_for_ib(struct rwa_compute *compute, const unsigned block[3],
                     const struct rwa_yuv_key *yuv, const unsigned ib_dim[2],
                     const struct rwa_grid_split *split, char *why, size_t why_size)
{
   struct rwa_device *device = compute->device;
   if (device->software && yuv->mask) {
      say(why, why_size, "combined NV12 requires separate texture/sampler indices unavailable in softpipe");
      return NULL;
   }

   unsigned eff_ib[2] = { 0, 0 };
   if (compute->info.imageblock_data_size > 0 && ib_dim && (ib_dim[0] || ib_dim[1])) {
      unsigned w = ib_dim[0] ? ib_dim[0] : (block ? block[0] : 0);
      unsigned h = ib_dim[1] ? ib_dim[1] : (block ? block[1] : 0);
      if (!block || w != block[0] || h != block[1]) {
         eff_ib[0] = w;
         eff_ib[1] = h;
      }
   }

   /* (the variable state first: what its registers let in decides whether this threadgroup
    * needs a state of its own) */
   if (!device->software && block && !compute->variable_max &&
       !compute_state_for_ib(compute, NULL, yuv, ib_dim, NULL, why, why_size))
      return NULL;

   if (split) {
      for (unsigned i = 0; i < ARRAY_SIZE(compute->split_states); i++)
         if (compute->split_states[i].cso &&
             memcmp(&compute->split_states[i].split, split, sizeof(*split)) == 0 &&
             memcmp(compute->split_states[i].block, block, sizeof(compute->split_states[i].block)) == 0 &&
             compute->split_states[i].ib_dim[0] == eff_ib[0] && compute->split_states[i].ib_dim[1] == eff_ib[1] &&
             memcmp(&compute->split_states[i].yuv, yuv, sizeof(*yuv)) == 0)
            return compute->split_states[i].cso;
   }

   unsigned threads = block ? block[0] * block[1] * block[2] : 0;
   bool fixed = split || device->software ||
                (block && compute->variable_max && threads > compute->variable_max);

   if (!split && compute->cso && memcmp(&compute->yuv, yuv, sizeof(*yuv)) == 0 &&
       compute->cso_ib_dim[0] == eff_ib[0] && compute->cso_ib_dim[1] == eff_ib[1] &&
       compute->cso_fixed == fixed &&
       (!fixed ||
        (compute->cso_block[0] == block[0] && compute->cso_block[1] == block[1] &&
         compute->cso_block[2] == block[2])))
      return compute->cso;

   if (!split && compute->cso) {
      delete_compute_state(device, compute->cso);
      compute->cso = NULL;
   }

   nir_shader *cs = NULL;
   if (split && !compute->bitcode_copy) {
      say(why, why_size, "%s: no copy of the kernel's bitcode to translate a part of a split grid with",
          compute->info.entry_point ? compute->info.entry_point : "the shader");
      return NULL;
   }
   if ((eff_ib[0] || eff_ib[1] || split) && compute->bitcode_copy) {
      struct air_grid_split air_split;
      void *tmp_ctx = ralloc_context(NULL);
      struct air_constant_value *constants = NULL;
      unsigned num_constants =
         air_module_function_constants(tmp_ctx, compute->bitcode_copy,
                                       compute->bitcode_size, &constants);
      if (split)
         memcpy(&air_split, split, sizeof(air_split));
      const struct air_to_nir_options ib_opts = {
         .constants = constants,
         .num_constants = num_constants,
         .imageblock_width = eff_ib[0],
         .imageblock_height = eff_ib[1],
         .split = split ? &air_split : NULL,
      };
      struct air_shader_info ib_info;
      const char *ib_err = NULL;
      nir_shader *ib_nir = air_to_nir(tmp_ctx, compute->bitcode_copy, compute->bitcode_size,
                                      compute->entry_copy, &ib_opts, device->nir_options,
                                      &ib_info, &ib_err);
      if (!ib_nir) {
         say(why, why_size, "%s", ib_err ? ib_err : "imageblock re-translation failed");
         ralloc_free(tmp_ctx);
         return NULL;
      }
      cs = nir_shader_clone(NULL, ib_nir);
      ralloc_free(tmp_ctx);
   } else {
      cs = nir_shader_clone(NULL, compute->nir);
   }
   if (!cs) {
      say(why, why_size, "out of memory compiling the shader");
      return NULL;
   }
   if (fixed) {
      cs->info.workgroup_size[0] = block[0];
      cs->info.workgroup_size[1] = block[1];
      cs->info.workgroup_size[2] = block[2];
      cs->info.workgroup_size_variable = false;
   }

   if (!lower_yuv(cs, yuv, why, why_size) ||
       !lower_rgb2p_samples(cs, &compute->info, yuv, why, why_size) ||
       !lower_half_for_backend(cs, device, &compute->info, why, why_size)) {
      ralloc_free(cs);
      return NULL;
   }
   finalize_for_gallium(cs, device->screen, device->software);

   void *cso = device->pipe->create_compute_state(device->pipe,
      &(struct pipe_compute_state){
         .ir_type = PIPE_SHADER_IR_NIR, .prog = cs,
         .static_shared_mem = cs->info.shared_size });
   if (!cso) {
      /* The clone is not freed here: a driver that refused it may or may not have taken
       * it already, and neither of the two drivers in this build can reach this at all
       * (both return a state object and report a bad shader later, at launch).
       */
      say(why, why_size, "%s would not make a compute pipeline of %s",
          device->screen->get_name(device->screen),
          compute->info.entry_point ? compute->info.entry_point : "the shader");
      return NULL;
   }

   struct pipe_compute_state_object_info si = { 0 };
   if (device->pipe->get_compute_state_info)
      device->pipe->get_compute_state_info(device->pipe, cso, &si);
   if (!device->software) {
      if (!si.max_threads) {
         say(why, why_size, "the hardware driver did not report a compiled threadgroup limit");
         /* Brand-new CSO was never bound on device->pipe; delete directly without touching
          * bound compute state (caller may hold rwa_cso_create_lock rather than rwa_lock). */
         device->pipe->delete_compute_state(device->pipe, cso);
         return NULL;
      }
      if (fixed && threads > si.max_threads) {
         say(why, why_size, "%s: compiled for %ux%ux%u threads in a threadgroup, the shader "
                            "still takes at most %u", compute->info.entry_point ?
                            compute->info.entry_point : "the shader", block[0], block[1],
             block[2], si.max_threads);
         device->pipe->delete_compute_state(device->pipe, cso);
         return NULL;
      }
      if (!fixed)
         compute->variable_max = si.max_threads;
      if (!split) {
         compute->caps.max_threads_per_group = MIN2(device->max_threads_per_group, si.max_threads);
         if (si.preferred_simd_size)
            compute->caps.thread_execution_width = si.preferred_simd_size;
      }
   } else if (si.max_threads && block[0] * block[1] * block[2] > si.max_threads) {
      say(why, why_size, "this dispatch asks for %u threads in a threadgroup and the "
                         "compiled shader takes at most %u: it uses too many "
                         "registers for a group that large",
          block[0] * block[1] * block[2], si.max_threads);
      delete_compute_state(device, cso);
      return NULL;
   }

   if (split) {
      unsigned i = compute->split_next++ % ARRAY_SIZE(compute->split_states);

      if (compute->split_states[i].cso)
         delete_compute_state(device, compute->split_states[i].cso);
      compute->split_states[i].cso = cso;
      compute->split_states[i].split = *split;
      memcpy(compute->split_states[i].block, block, sizeof(compute->split_states[i].block));
      compute->split_states[i].ib_dim[0] = eff_ib[0];
      compute->split_states[i].ib_dim[1] = eff_ib[1];
      compute->split_states[i].yuv = *yuv;
      return cso;
   }
   compute->cso = cso;
   compute->cso_fixed = fixed;
   compute->yuv = *yuv;
   compute->cso_ib_dim[0] = eff_ib[0];
   compute->cso_ib_dim[1] = eff_ib[1];
   if (fixed) {
      compute->cso_block[0] = block[0];
      compute->cso_block[1] = block[1];
      compute->cso_block[2] = block[2];
   }
   return cso;
}

