/* Multisample resolve orientation test, included into air_metal_test.c. */

#define RES_TEX 4
#define RES_SAMPLES 4

/* Print the probe coordinate each destination row holds, one column per pixel. */
static void
resolve_print_rows(const char *what, const float *pixels)
{
   printf("air_metal_test: resolve-yinvert: %s source rows:", what);
   for (unsigned y = 0; y < RES_TEX; y++) {
      printf("%s\nair_metal_test:   row %u:", y ? "" : " (one column per pixel)", y);
      for (unsigned x = 0; x < RES_TEX; x++) {
         const float *p = pixels + (y * RES_TEX + x) * 4;
         printf(" %.1f,%.1f", (double)p[0], (double)p[1]);
      }
   }
   printf("\n");
}

/* Every sample of one pixel receives the same centred position, so the multisample
 * resolve averages copies of one exact value. The half-pixel centres and 0/1 are exact
 * in binary floating point, which keeps this an equality test rather than a tolerance. */
static bool
resolve_matches(const float *pixels, bool inverted)
{
   bool ok = true;
   for (unsigned y = 0; y < RES_TEX; y++) {
      for (unsigned x = 0; x < RES_TEX; x++) {
         const float *p = pixels + (y * RES_TEX + x) * 4;
         /* Metal's viewport maps clip y = +1 towards memory row 0. The probe scales
          * the interpolated clip coordinate into texel units, so an ordinary resolve
          * holds H-y-0.5 in row y. A y-inverted resolve reads the source rows in the
          * opposite order and holds y+0.5 there.
          */
         const float want[4] = { x + 0.5f,
                                 inverted ? y + 0.5f : RES_TEX - y - 0.5f,
                                 0.0f, 1.0f };
         if (memcmp(p, want, sizeof(want)) != 0) {
            if (ok)
               printf("air_metal_test: resolve-yinvert: first mismatch at (%u,%u): "
                      "%.9g %.9g %.9g %.9g, want %.9g %.9g %.9g %.9g\n", x, y,
                      (double)p[0], (double)p[1], (double)p[2], (double)p[3],
                      (double)want[0], (double)want[1], (double)want[2], (double)want[3]);
            ok = false;
         }
      }
   }
   return ok;
}

/*
 * Fill a four-sample texture with an interpolated clip-space coordinate probe and
 * resolve it twice: once in Metal's ordinary row order and once with resolve_yinvert_mask
 * set. The probe modules are tools/air/resolve_probe_vertex.ll and
 * tools/air/resolve_probe_fragment.ll. Because the encoded y coordinate decreases down
 * memory rows in an ordinary render, a flipped resolve is visible as the row sequence
 * reversing. The normal resolve is the control: an implementation that never resolves,
 * always flips, or loses the coordinates fails both halves in different ways.
 *
 * softpipe cannot run this measurement because it refuses every multisample format.
 * llvmpipe is the host rasterizer here; the negative-height box and the blitter shader
 * coordinates it tests are Gallium's shared path, which is also the path freedreno
 * takes when its MSAA source cannot use the direct 2D blit.
 *
 *   air_metal_test --draw-resolve-yinvert VERTEX.bc FRAGMENT.bc
 */
static int
run_resolve_yinvert(const char *vpath, const char *fpath)
{
   struct metallib vlib = { 0 }, flib = { 0 };
   struct rwa_device *device = NULL;
   struct rwa_render *render = NULL;
   struct rwa_texture *ms = NULL, *normal = NULL, *inverted = NULL;
   int result = 1;

   if (!load_metallib(vpath, &vlib) || !load_metallib(fpath, &flib))
      goto out;
   char vname[256], fname[256];
   const uint8_t *vbitcode = NULL, *fbitcode = NULL;
   size_t vbitcode_size = 0, fbitcode_size = 0;
   if (!find_function(&vlib, "resolveProbeVertex", vname, sizeof(vname), &vbitcode,
                      &vbitcode_size) ||
       !find_function(&flib, "resolveProbeFragment", fname, sizeof(fname), &fbitcode,
                      &fbitcode_size))
      goto out;

   setenv("GALLIUM_DRIVER", "llvmpipe", 1);
   setenv("RWA_SOFTWARE", "1", 0);
   char why[WHY] = "";
   device = rwa_device_open(why, sizeof(why));
   if (!device) {
      printf("air_metal_test: resolve-yinvert: rwa_device_open: %s\n", why);
      goto out;
   }

   struct rwa_render_shape shape = {
      .color_count = 1, .sample_count = RES_SAMPLES,
   };
   shape.color_format[0] = MTL_RGBA32_FLOAT;
   struct rwa_render_info info = { 0 };
   render = rwa_render_create(device, vbitcode, vbitcode_size, "resolveProbeVertex",
                              fbitcode, fbitcode_size, "resolveProbeFragment",
                              &shape, &info, why, sizeof(why));
   if (!render) {
      printf("air_metal_test: resolve-yinvert: rwa_render_create: %s\n", why);
      goto out;
   }

   const struct rwa_texture_shape mts = {
      .pixel_format = MTL_RGBA32_FLOAT, .type = MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
      .width = RES_TEX, .height = RES_TEX, .depth = 1, .array_length = 1,
      .mip_levels = 1, .sample_count = RES_SAMPLES,
      .usage = MTL_USAGE_SHADER_READ | MTL_USAGE_RENDER_TARGET,
   };
   ms = rwa_texture_create(device, &mts, why, sizeof(why));
   if (!ms) {
      printf("air_metal_test: resolve-yinvert: multisample texture: %s\n", why);
      goto out;
   }

   const struct rwa_texture_shape dts = {
      .pixel_format = MTL_RGBA32_FLOAT, .type = MTL_TEXTURE_TYPE_2D,
      .width = RES_TEX, .height = RES_TEX, .depth = 1, .array_length = 1,
      .mip_levels = 1, .sample_count = 1,
      .usage = MTL_USAGE_SHADER_READ | MTL_USAGE_RENDER_TARGET,
   };
   normal = rwa_texture_create(device, &dts, why, sizeof(why));
   inverted = rwa_texture_create(device, &dts, why, sizeof(why));
   if (!normal || !inverted) {
      printf("air_metal_test: resolve-yinvert: resolve texture: %s\n", why);
      goto out;
   }

   const float clear[4] = { 0, 0, 0, 0 };
   struct rwa_texture *color[1] = { ms };
   struct rwa_texture *normal_resolve[1] = { normal };
   struct rwa_texture *inverted_resolve[1] = { inverted };
   struct rwa_draw draw = {
      .color = color, .color_count = 1, .clear_color = clear,
      .resolve = normal_resolve,
      .primitive = 4, .vertex_start = 0, .vertex_count = 4,
   };
   if (rwa_render_draw(render, &draw, why, sizeof(why)) != 0) {
      printf("air_metal_test: resolve-yinvert: normal draw: %s\n", why);
      goto out;
   }
   draw.resolve = inverted_resolve;
   draw.resolve_yinvert_mask = 1;
   if (rwa_render_draw(render, &draw, why, sizeof(why)) != 0) {
      printf("air_metal_test: resolve-yinvert: inverted draw: %s\n", why);
      goto out;
   }

   const unsigned origin[3] = { 0, 0, 0 }, extent[3] = { RES_TEX, RES_TEX, 1 };
   float normal_pixels[RES_TEX * RES_TEX * 4] = { 0 };
   float inverted_pixels[RES_TEX * RES_TEX * 4] = { 0 };
   if (rwa_texture_read(normal, 0, 0, origin, extent, normal_pixels, 0, why,
                        sizeof(why)) != 0 ||
       rwa_texture_read(inverted, 0, 0, origin, extent, inverted_pixels, 0, why,
                        sizeof(why)) != 0) {
      printf("air_metal_test: resolve-yinvert: readback: %s\n", why);
      goto out;
   }

   resolve_print_rows("normal resolve", normal_pixels);
   resolve_print_rows("y-inverted resolve", inverted_pixels);
   bool ok = resolve_matches(normal_pixels, false) &&
             resolve_matches(inverted_pixels, true);
   printf("air_metal_test: resolve-yinvert: %s\n", ok ? "PASS" : "FAIL");
   result = ok ? 0 : 1;

out:
   if (inverted)
      rwa_texture_destroy(inverted);
   if (normal)
      rwa_texture_destroy(normal);
   if (ms)
      rwa_texture_destroy(ms);
   if (render)
      rwa_render_destroy(render);
   if (device)
      rwa_device_close(device);
   free(flib.bytes);
   free(vlib.bytes);
   return result;
}
