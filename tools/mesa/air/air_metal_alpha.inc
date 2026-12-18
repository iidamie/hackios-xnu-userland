/* Dynamic alpha-test state, included into air_metal_render_draw.inc. */

#define RWA_ALPHA_STATE_CACHE 8

static uint8_t
alpha_ref_quant(float ref)
{
   /* Measured on Apple silicon: the reference is clamped and rounded to the eight bits
    * the fixed alpha test carries. Alpha 0.47 with GreaterEqual passes 120/255 and
    * 0.4724, and fails at 120.5/255, so the boundary is rounding rather than truncation.
    */
   if (!(ref > 0.0f))
      return 0;
   if (ref >= 1.0f)
      return 255;
   return (uint8_t)(ref * 255.0f + 0.5f);
}

static void
alpha_delete_cso(struct rwa_device *device, void *cso)
{
   if (!cso)
      return;
   struct pipe_context *pipe = device->pipe;
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   state_forget(device);
   pipe->delete_depth_stencil_alpha_state(pipe, cso);
}

/* The depth/stencil object and the pipeline's alpha test are separate in Metal and one
 * state in Gallium. Build the merge beside the pipeline and keep a few reference values:
 * the reference arrives per draw, while creating a hardware state object builds the
 * command image for the depth, stencil and alpha state together.
 */
static void *
alpha_state_for_draw(struct rwa_render *render, const struct rwa_draw *draw,
                     char *why, size_t why_size)
{
   struct rwa_device *device = render->device;
   bool no_write = false;
   uint64_t source_serial = 0;
   const struct pipe_depth_stencil_alpha_state *base = &render->dsa_state;
   void *plain = render->dsa;

   if (draw->depth_stencil && draw->depth) {
      no_write = render->shape.depth_stencil_write_disabled != 0;
      source_serial = draw->depth_stencil->serial;
      base = no_write ? &draw->depth_stencil->state_no_write
                      : &draw->depth_stencil->state;
      plain = no_write ? draw->depth_stencil->cso_no_write
                       : draw->depth_stencil->cso;
   }
   if (!render->shape.alpha_test_enabled || render->alpha_func == PIPE_FUNC_ALWAYS)
      return plain;

   float ref = draw->alpha_test_reference;
   if (source_serial == 0 && ref == 0.0f)
      return plain;

   uint8_t quantized = alpha_ref_quant(ref);
   unsigned oldest = 0, empty = RWA_ALPHA_STATE_CACHE;
   for (unsigned i = 0; i < RWA_ALPHA_STATE_CACHE; i++) {
      struct rwa_alpha_state_entry *e = &render->alpha_states[i];
      if (!e->cso) {
         if (empty == RWA_ALPHA_STATE_CACHE)
            empty = i;
         continue;
      }
      if (e->source_serial == source_serial && e->no_write == no_write &&
          e->ref_bits == quantized) {
         e->tick = ++render->alpha_tick;
         return e->cso;
      }
      if (e->tick < render->alpha_states[oldest].tick)
         oldest = i;
   }

   unsigned slot = empty != RWA_ALPHA_STATE_CACHE ? empty : oldest;
   struct rwa_alpha_state_entry *e = &render->alpha_states[slot];
   if (e->cso) {
      alpha_delete_cso(device, e->cso);
      e->cso = NULL;
   }

   struct pipe_depth_stencil_alpha_state merged = *base;
   merged.alpha_enabled = 1;
   merged.alpha_func = render->alpha_func;
   merged.alpha_ref_value = quantized * (1.0f / 255.0f);
   void *cso = device->pipe->create_depth_stencil_alpha_state(device->pipe, &merged);
   if (!cso) {
      say(why, why_size, "%s would not make the alpha-test state for reference %.9g",
          rwa_device_name(device), (double)ref);
      return NULL;
   }
   *e = (struct rwa_alpha_state_entry){
      .source_serial = source_serial, .no_write = no_write, .ref_bits = quantized,
      .tick = ++render->alpha_tick, .cso = cso,
   };
   return cso;
}
