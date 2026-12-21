/* Metal keeps cull mode, front winding, fill mode, depth bias, scissor, provoking vertex,
 * and GL clip volume on the render encoder. Gallium stores them in rasterizer CSOs, so
 * build those states lazily and keep an eight-entry LRU per render pipeline.
 *
 * The draw path uses a negative-Y viewport for Metal's top-left origin. MTLWindingClockwise
 * maps to front_ccw = 0 and MTLWindingCounterClockwise maps to front_ccw = 1, matching
 * freedreno's GRAS_SU_CNTL.front_cw polarity and the software Gallium rasterizers.
 */
#define RWA_RAST_STATE_CACHE 8

static_assert(ARRAY_SIZE(((struct rwa_render *)0)->rast_states) == RWA_RAST_STATE_CACHE,
              "struct rwa_render.rast_states size must match RWA_RAST_STATE_CACHE");

static float
rast_norm_float(float value, uint32_t *bits_out)
{
   /* Canonicalize signed zero and NaN so equivalent states share a cache entry and
    * non-finite values never reach polygon-offset state. */
   if (!(value == value) || value == 0.0f)
      value = 0.0f;
   memcpy(bits_out, &value, sizeof(*bits_out));
   return value;
}

static void
rast_delete_cso(struct rwa_device *device, void *cso)
{
   if (!cso)
      return;
   struct pipe_context *pipe = device->pipe;
   pipe->bind_rasterizer_state(pipe, NULL);
   state_forget(device);
   pipe->delete_rasterizer_state(pipe, cso);
}

static void *
rast_state_for_draw(struct rwa_render *render, const struct rwa_draw *draw,
                    bool clip_enabled, char *why, size_t why_size)
{
   struct rwa_device *device = render->device;
   unsigned cull_face;
   switch (draw->cull_mode) {
   case 0: cull_face = PIPE_FACE_NONE; break;
   case 1: cull_face = PIPE_FACE_FRONT; break;
   case 2: cull_face = PIPE_FACE_BACK; break;
   default:
      say(why, why_size, "cull_mode %u is not a Metal MTLCullMode", draw->cull_mode);
      return NULL;
   }

   unsigned front_ccw;
   switch (draw->front_facing_winding) {
   case 0: front_ccw = 0; break;
   case 1: front_ccw = 1; break;
   default:
      say(why, why_size, "front_facing_winding %u is not a Metal MTLWinding",
          draw->front_facing_winding);
      return NULL;
   }

   unsigned fill_mode;
   switch (draw->triangle_fill_mode) {
   case 0: fill_mode = PIPE_POLYGON_MODE_FILL; break;
   case 1: fill_mode = PIPE_POLYGON_MODE_LINE; break;
   default:
      say(why, why_size, "triangle_fill_mode %u is not a Metal MTLTriangleFillMode",
          draw->triangle_fill_mode);
      return NULL;
   }

   uint32_t bias_bits, slope_bits, clamp_bits;
   float bias = rast_norm_float(draw->depth_bias, &bias_bits);
   float slope = rast_norm_float(draw->depth_bias_slope_scale, &slope_bits);
   bool offset_en = bias != 0.0f || slope != 0.0f;
   float clamp = offset_en ? rast_norm_float(draw->depth_bias_clamp, &clamp_bits)
                           : rast_norm_float(0.0f, &clamp_bits);

   unsigned pass_gl = draw->pass_opengl_mode_enabled ? 1u : 0u;
   unsigned provoking_last = draw->provoking_vertex_mode == 1 ? 1u : 0u;
   unsigned scissor = clip_enabled ? 1u : 0u;
   uint32_t flags = pass_gl | (provoking_last << 1) | (scissor << 2) |
                    (draw->cull_mode << 3) | (front_ccw << 5) |
                    (draw->triangle_fill_mode << 6) | ((offset_en ? 1u : 0u) << 7);

   unsigned oldest = 0, empty = RWA_RAST_STATE_CACHE;
   for (unsigned i = 0; i < RWA_RAST_STATE_CACHE; i++) {
      struct rwa_rast_state_entry *entry = &render->rast_states[i];
      if (!entry->cso) {
         if (empty == RWA_RAST_STATE_CACHE)
            empty = i;
         continue;
      }
      if (entry->flags == flags && entry->bias_bits == bias_bits &&
          entry->slope_bits == slope_bits && entry->clamp_bits == clamp_bits) {
         entry->tick = ++render->rast_tick;
         return entry->cso;
      }
      if (entry->tick < render->rast_states[oldest].tick)
         oldest = i;
   }

   unsigned slot = empty != RWA_RAST_STATE_CACHE ? empty : oldest;
   struct rwa_rast_state_entry *entry = &render->rast_states[slot];
   if (entry->cso) {
      rast_delete_cso(device, entry->cso);
      entry->cso = NULL;
   }

   struct pipe_rasterizer_state state = {
      .cull_face = cull_face,
      .front_ccw = front_ccw,
      .fill_front = fill_mode,
      .fill_back = fill_mode,
      .offset_tri = offset_en,
      .offset_line = offset_en,
      .offset_units_unscaled = 0,
      .offset_units = bias,
      .offset_scale = slope,
      .offset_clamp = clamp,
      .half_pixel_center = 1,
      .bottom_edge_rule = 1,
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .clip_halfz = pass_gl ? 0 : 1,
      .clip_plane_enable = render->rast_clip_planes,
      .point_smooth = render->shape.point_smooth_enabled ? 1 : 0,
      .rasterizer_discard = render->shape.rasterization_disabled ? 1 : 0,
      .multisample = render->rast_multisample ? 1 : 0,
      .line_width = 1.0f,
      .flatshade_first = provoking_last ? 0 : 1,
      .scissor = scissor ? 1 : 0,
   };
   void *cso = device->pipe->create_rasterizer_state(device->pipe, &state);
   if (!cso) {
      say(why, why_size, "%s would not make the rasterizer state", rwa_device_name(device));
      return NULL;
   }
   *entry = (struct rwa_rast_state_entry){
      .tick = ++render->rast_tick,
      .flags = flags,
      .bias_bits = bias_bits,
      .slope_bits = slope_bits,
      .clamp_bits = clamp_bits,
      .cso = cso,
   };
   return cso;
}
