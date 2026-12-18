/* A830 discards the fractional part of a 1/256 texel filter weight. On the
 * Apple reference the weight rounds to the nearest step. A half step in
 * normalized coordinates gives the same tap weights on level-zero samples.
 * Set the correction at draw time because both the sampler and the texture
 * dimensions can change without a different Metal render pipeline. */
static int
filter_resource(const struct air_shader_info *info, enum air_resource_kind kind, unsigned slot)
{
   for (unsigned i = 0; i < info->num_resources; i++)
      if (!info->resources[i].unused && info->resources[i].kind == kind && info->resources[i].index == slot)
         return i;
   return -1;
}

static bool
prepare_filter_offsets(struct rwa_render *render, nir_shader *fs, char *why, size_t why_size)
{
   if (render->device->software ||
       fs->info.num_ubos >= render->device->screen->shader_caps[MESA_SHADER_FRAGMENT].max_const_buffers)
      return true;
   render->filter_slot = fs->info.num_ubos;
   nir_foreach_function_impl(impl, fs) {
      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
                tex->is_array || tex->is_shadow || tex->coord_components != 2 ||
                nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
               continue;
            int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
            if (coord < 0 || tex->src[coord].src.ssa->bit_size != 32)
               continue;
            bool direct = true;
            for (unsigned i = 0; i < tex->num_srcs; i++)
               direct &= tex->src[i].src_type == nir_tex_src_coord ||
                         tex->src[i].src_type == nir_tex_src_offset;
            if (!direct)
               continue;
            int ti = filter_resource(&render->finfo, AIR_RESOURCE_TEXTURE, tex->texture_index);
            int si = filter_resource(&render->finfo, AIR_RESOURCE_SAMPLER, tex->sampler_index);
            if (ti < 0 || si < 0)
               continue;
            const struct air_resource *sampler = &render->finfo.resources[si];
            if (sampler->inline_sampler) {
               struct rwa_sampler_state state;
               if (!sampler_state_from_air(&sampler->sampler, sampler->index, &state, why, why_size))
                  return false;
               if (!uses_linear_base_level(&state))
                  continue;
            }
            unsigned index = 0;
            for (; index < render->filter_count; index++)
               if (render->filter_pairs[index].texture == (unsigned)ti &&
                   render->filter_pairs[index].sampler == (unsigned)si)
                  break;
            if (index == render->filter_count) {
               struct rwa_filter_pair *pairs = reralloc(render->mem_ctx, render->filter_pairs,
                                                        struct rwa_filter_pair, index + 1);
               if (!pairs) {
                  say(why, why_size, "could not allocate texture filter bindings");
                  return false;
               }
               render->filter_pairs = pairs;
               pairs[index] = (struct rwa_filter_pair){.texture = ti, .sampler = si};
               render->filter_count++;
            }
            b.cursor = nir_before_instr(instr);
            nir_def *bias = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, render->filter_slot),
                              nir_imm_int(&b, 8 * index), .align_mul = 8,
                              .range_base = 8 * index, .range = 8);
            nir_src_rewrite(&tex->src[coord].src, nir_fadd(&b, tex->src[coord].src.ssa, bias));
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   if (render->filter_count) {
      fs->info.num_ubos = render->filter_slot + 1;
      render->filter_data = rzalloc_array(render->mem_ctx, float, 2 * render->filter_count);
      if (!render->filter_data) {
         say(why, why_size, "could not allocate texture filter offsets");
         return false;
      }
   }
   return true;
}

static bool
bind_filter_offsets(struct rwa_render *render, const struct rwa_draw *draw, char *why, size_t why_size)
{
   for (unsigned i = 0; i < render->filter_count; i++) {
      const struct air_resource *tr = &render->finfo.resources[render->filter_pairs[i].texture];
      const struct air_resource *sr = &render->finfo.resources[render->filter_pairs[i].sampler];
      struct rwa_texture *t = NULL;
      if (tr->argbuf_set != ~0u) {
         if (argbuf_member(tr, draw->fragment_buffer_table, draw->fragment_buffer_table_count,
                           render->finfo.entry_point, NULL, NULL, &t, NULL, why, why_size))
            return false;
      } else if (tr->index < draw->fragment.texture_count) {
         t = draw->fragment.textures[tr->index];
      }
      bool linear = sr->inline_sampler;
      if (!linear) {
         struct rwa_sampler *sm = NULL;
         if (sr->argbuf_set != ~0u) {
            if (argbuf_member(sr, draw->fragment_buffer_table, draw->fragment_buffer_table_count,
                              render->finfo.entry_point, NULL, NULL, NULL, &sm, why, why_size))
               return false;
         } else if (sr->index < draw->fragment.sampler_count) {
            sm = draw->fragment.samplers[sr->index];
         }
         linear = sm && sm->linear_level_zero;
      }
      float *offset = &render->filter_data[2 * i];
      if (t && !t->chroma && t->shape.width && t->shape.height && linear) {
         offset[0] = (1.0f / 512.0f) / t->shape.width;
         offset[1] = (1.0f / 512.0f) / t->shape.height;
      } else {
         offset[0] = offset[1] = 0;
      }
   }
   struct pipe_context *pipe = render->device->pipe;
   pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, render->filter_slot,
                             &(struct pipe_constant_buffer){.user_buffer = render->filter_data,
                                                            .buffer_size = 8 * render->filter_count});
   return true;
}
