static int
resolve_color_attachments(struct pipe_context *pipe, const struct rwa_draw *draw,
                          char *why, size_t why_size)
{
   if (!draw->resolve) return 0;
   for (unsigned i = 0; i < draw->color_count; i++) {
      struct rwa_texture *into = draw->resolve[i];

      if (!into || !draw->color[i])
         continue;
      struct pipe_resource *from = draw->color[i]->res;
      /* CoreAnimation names a resolve texture on passes whose attachment is NOT
       * multisampled -- measured: 354 times in one 420 s run, all of them with
       * storeAction 2 on a one-sample target. The driver draws those straight into
       * the resolve texture and does not pass it here; the rest (a pass that loads,
       * storeAction 4, another pixel format) is skipped rather than refused. */
      if (from->nr_samples <= 1)
         continue;
      unsigned width = draw->color[i]->shape.width;
      unsigned height = draw->color[i]->shape.height;
      if (into->res->nr_samples > 1 || into->shape.width != width ||
          into->shape.height != height ||
          texture_format(into) != texture_format(draw->color[i])) {
         say(why, why_size, "the resolve texture of colour attachment %u is %ux%u of "
                            "format %u with %u samples, and the attachment is %ux%u "
                            "of format %u with %u", i, into->shape.width,
             into->shape.height, into->shape.pixel_format, into->res->nr_samples,
             width, height, draw->color[i]->shape.pixel_format, from->nr_samples);
         return -1;
      }
      /* GLD's yInvert resolve variant means the destination's row order is the source's
       * reverse. Gallium spells a flipped read as a negative source height whose y is the
       * one-past-end coordinate, the same form the state tracker emits for a reverse blit.
       */
      int src_y = 0;
      int src_height = (int)height;
      if ((draw->resolve_yinvert_mask & (1u << i)) != 0) {
         src_y = (int)height;
         src_height = -(int)height;
      }
      texture_written(into);
      pipe->blit(pipe, &(struct pipe_blit_info){
         .src = { .resource = from, .level = draw->color[i]->first_level,
                  .format = texture_format(draw->color[i]),
                  .box = { .x = 0, .y = src_y, .z = (int)draw->color[i]->first_layer,
                           .width = (int)width, .height = src_height, .depth = 1 } },
         .dst = { .resource = into->res, .level = into->first_level,
                  .format = texture_format(into),
                  .box = { .x = 0, .y = 0, .z = (int)into->first_layer,
                           .width = (int)width, .height = (int)height, .depth = 1 } },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      });
   }
   return 0;
}

/* Render-pass clears run without a pipeline or shader bindings. */
static void
clear_bound_attachments(struct pipe_context *pipe, const struct rwa_draw *draw)
{
   struct rwa_color_clear color_clears[RWA_MAX_COLOR_ATTACHMENTS];
   unsigned color_clear_count = rwa_color_clear_plan(draw->color_count, draw->discard,
                                                     draw->clear_color, color_clears);
   for (unsigned n = 0; n < color_clear_count; n++) {
      const struct rwa_color_clear *item = &color_clears[n];
      union pipe_color_union clear = { 0 };
      struct rwa_texture *target = draw->color[item->attachment];
      if (!target)
         continue;
      for (unsigned c = 0; c < 4; c++) {
         if (target && rgb2p_full(target->shape.pixel_format))
            clear.f[c] = c == 3 ? 1.0f : item->rgba[c];   /* 542 has no alpha to clear */
         else if (target && rgb2p_format(target->shape.pixel_format))
            clear.ui[c] = c == 3 ? 1 : rgb2p_clear_code(target->shape.pixel_format, item->rgba[c]);
         else
            clear.f[c] = item->rgba[c];
      }
      pipe->clear(pipe, PIPE_CLEAR_COLOR0 << item->attachment, item->write_mask, 0xff, NULL, &clear,
                  0.0, 0);
   }

   unsigned depth_stencil_mask = 0;
   if (draw->clear_depth && draw->depth && format_has_depth(draw->depth->res->format))
      depth_stencil_mask |= PIPE_CLEAR_DEPTH;
   if (draw->clear_stencil && draw->depth && format_has_stencil(draw->depth->res->format))
      depth_stencil_mask |= PIPE_CLEAR_STENCIL;
   union pipe_color_union unused = { 0 };
   if (depth_stencil_mask)
      pipe->clear(pipe, depth_stencil_mask, 0xf, 0xff, NULL, &unused,
                  draw->clear_depth ? (double)*draw->clear_depth : 0.0,
                  draw->clear_stencil ? *draw->clear_stencil & 0xff : 0);
}

int
rwa_render_clear(struct rwa_device *device, const struct rwa_draw *draw, char *why, size_t why_size)
{
   RWA_LOCKED;
   rwa_deferred_drain_locked(device);
   if (!device || !draw || draw->color_count > PIPE_MAX_COLOR_BUFS ||
       (draw->color_count && !draw->color)) {
      say(why, why_size, "invalid clear pass");
      return -1;
   }
   unsigned mask = draw->clear_color ? (draw->discard >> 8) & 0xffu : 0;
   if (draw->clear_color && !mask) mask = 1;
   for (unsigned i = 0; i < draw->color_count; i++) {
      if ((mask & (1u << i)) && !draw->color[i]) {
         say(why, why_size, "clear attachment is missing");
         return -1;
      }
   }
   struct pipe_context *pipe = device->pipe;
   struct pipe_framebuffer_state fb = { .nr_cbufs = draw->color_count };
   /* Validate all attachments before changing the context or acquiring references. */
   for (unsigned i = 0; i <= draw->color_count; i++) {
      struct rwa_texture *t = i == draw->color_count ? draw->depth : draw->color[i];
      if (!t) continue;
      if (rgb2p_format(t->shape.pixel_format) && !t->rgb2p_pass_open) {
         say(why, why_size, "RGB2P clear requires a begun pass");
         return -1;
      }
      if (t->device != device) {
         say(why, why_size, "clear attachment belongs to another device");
         return -1;
      }
      if (!texture_require_backing(t, "clear attachment", why, why_size)) return -1;
      unsigned samples = t->res->nr_samples ? t->res->nr_samples : 1;
      if (!attachment_shape_fits(t, samples, "clear attachment", why, why_size)) return -1;
      unsigned bind = i == draw->color_count ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET;
      if (!(t->res->bind & bind)) {
         say(why, why_size, "clear attachment lacks render-target binding");
         return -1;
      }
      if (fb.samples && fb.samples != samples) {
         say(why, why_size, "clear attachments have different sample counts");
         return -1;
      }
      fb.samples = samples;
      fb.width = fb.width ? MIN2(fb.width, t->shape.width) : t->shape.width;
      fb.height = fb.height ? MIN2(fb.height, t->shape.height) : t->shape.height;
   }
   for (unsigned i = 0; i <= draw->color_count; i++) {
      struct rwa_texture *t = i == draw->color_count ? draw->depth : draw->color[i];
      if (!t) continue;
      struct pipe_surface *surf = i == draw->color_count ? &fb.zsbuf : &fb.cbufs[i];
      pipe_surface_init(pipe, surf, t->res, t->first_level, t->first_layer);
      surf->format = i == draw->color_count ? t->res->format : texture_format(t);
   }
   state_framebuffer(device, &fb);
   clear_bound_attachments(pipe, draw);
   for (unsigned i = 0; i < draw->color_count; i++) {
      if (draw->color[i] && (mask & (1u << i))) texture_written(draw->color[i]);
      pipe_resource_reference(&fb.cbufs[i].texture, NULL);
   }
   if (draw->depth && ((draw->clear_depth && format_has_depth(draw->depth->res->format)) ||
                       (draw->clear_stencil && format_has_stencil(draw->depth->res->format))))
      texture_written(draw->depth);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
   return resolve_color_attachments(pipe, draw, why, why_size);
}
