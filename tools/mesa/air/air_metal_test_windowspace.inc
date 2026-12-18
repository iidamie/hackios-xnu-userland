/* Window-space vertex position test, included into air_metal_test.c. */

#define WS_TEX 64

/* Print the red channel as a coverage mask. The shader writes either exact red or the
 * black clear, so a threshold only chooses the character and is not a test tolerance. */
static void
windowspace_print_mask(const char *what, const float *pixels)
{
   printf("air_metal_test: %s coverage near the scissor, x=28..37, rows y=1..6:\n", what);
   for (unsigned y = 1; y <= 6; y++) {
      printf("air_metal_test:   ");
      for (unsigned x = 28; x <= 37; x++)
         putchar(pixels[(y * WS_TEX + x) * 4] >= 0.5f ? 'R' : '.');
      printf("\n");
   }
}

/* Compare the whole RGBA image with the same coverage mask. Covered pixels are exact
 * (1,0,0,1) and uncovered pixels exact zero, so equality is the comparison. */
static bool
windowspace_matches(const float *pixels, const bool covered[WS_TEX][WS_TEX])
{
   bool ok = true;
   for (unsigned y = 0; y < WS_TEX; y++) {
      for (unsigned x = 0; x < WS_TEX; x++) {
         const float *p = pixels + (y * WS_TEX + x) * 4;
         const float want[4] = { covered[y][x] ? 1.0f : 0.0f, 0.0f, 0.0f,
                                 covered[y][x] ? 1.0f : 0.0f };
         if (memcmp(p, want, sizeof(want)) != 0) {
            if (ok)
               printf("air_metal_test: first mismatch at (%u,%u): %.9g %.9g %.9g %.9g, "
                      "want %.9g %.9g %.9g %.9g\n", x, y,
                      (double)p[0], (double)p[1], (double)p[2], (double)p[3],
                      (double)want[0], (double)want[1], (double)want[2], (double)want[3]);
            ok = false;
         }
      }
   }
   return ok;
}

/*
 * Drive the same supplied vertex stage twice: once with Metal's ordinary viewport
 * transform and once with viewport_transform_disabled. The vertex positions are pixel
 * coordinates x=8..48, y=0..32 of a 64x64 attachment. With the ordinary transform they are
 * outside clip space and the control attachment stays black. With the transform
 * disabled they cover that rectangle in window space. Native Metal still clips x/y
 * to the viewport, so the 32-pixel viewport, intersected with scissor x=30,y=3,w=5,h=2,
 * leaves exactly x=30..31 of rows y=3..4 red.
 *
 *   air_metal_test --draw-windowspace VERTEX.bc FRAGMENT.bc
 */
static int
run_windowspace(const char *vpath, const char *fpath)
{
   struct metallib vlib = { 0 }, flib = { 0 };
   struct rwa_device *device = NULL;
   struct rwa_render *render = NULL;
   struct rwa_texture *control = NULL, *window = NULL;
   int result = 1;

   if (!load_metallib(vpath, &vlib) || !load_metallib(fpath, &flib))
      goto out;
   char vname[256], fname[256];
   const uint8_t *vbitcode = NULL, *fbitcode = NULL;
   size_t vbitcode_size = 0, fbitcode_size = 0;
   if (!find_function(&vlib, "windowspaceVertex", vname, sizeof(vname), &vbitcode,
                      &vbitcode_size) ||
       !find_function(&flib, "windowspaceRed", fname, sizeof(fname), &fbitcode,
                      &fbitcode_size))
      goto out;

   /* The reference rasterizer of this contract is softpipe. llvmpipe is the host
    * build's default otherwise, and its fixed-point triangle setup is a second variable
    * this measurement is not about. */
   setenv("GALLIUM_DRIVER", "softpipe", 1);
   setenv("RWA_SOFTWARE", "1", 0);
   char why[WHY] = "";
   device = rwa_device_open(why, sizeof(why));
   if (!device) {
      printf("air_metal_test: windowspace: rwa_device_open: %s\n", why);
      goto out;
   }

   struct rwa_render_shape shape = { .color_count = 1, .sample_count = 1 };
   shape.color_format[0] = MTL_RGBA32_FLOAT;
   struct rwa_render_info info = { 0 };
   render = rwa_render_create(device, vbitcode, vbitcode_size, "windowspaceVertex",
                              fbitcode, fbitcode_size, "windowspaceRed", &shape, &info,
                              why, sizeof(why));
   if (!render) {
      printf("air_metal_test: windowspace: rwa_render_create: %s\n", why);
      goto out;
   }

   const struct rwa_texture_shape ts = {
      .pixel_format = MTL_RGBA32_FLOAT, .type = MTL_TEXTURE_TYPE_2D,
      .width = WS_TEX, .height = WS_TEX, .depth = 1, .array_length = 1, .mip_levels = 1,
      .sample_count = 1, .usage = MTL_USAGE_SHADER_READ | MTL_USAGE_RENDER_TARGET,
   };
   control = rwa_texture_create(device, &ts, why, sizeof(why));
   window = rwa_texture_create(device, &ts, why, sizeof(why));
   if (!control || !window) {
      printf("air_metal_test: windowspace: rwa_texture_create: %s\n", why);
      goto out;
   }

   const float clear[4] = { 0, 0, 0, 0 };
   const float viewport[4] = { 0, 0, 32, WS_TEX };
   const unsigned scissor[4] = { 30, 3, 5, 2 };
   struct rwa_draw draw = {
      .color_count = 1, .clear_color = clear, .primitive = 4,
      .vertex_start = 0, .vertex_count = 4, .viewport = viewport,
      .scissor = scissor,
   };

   struct rwa_texture *target = control;
   draw.color = &target;
   draw.viewport_transform_disabled = 0;
   if (rwa_render_draw(render, &draw, why, sizeof(why)) != 0) {
      printf("air_metal_test: windowspace: control draw: %s\n", why);
      goto out;
   }
   target = window;
   draw.color = &target;
   draw.viewport_transform_disabled = 1;
   if (rwa_render_draw(render, &draw, why, sizeof(why)) != 0) {
      printf("air_metal_test: windowspace: disabled-transform draw: %s\n", why);
      goto out;
   }

   const unsigned origin[3] = { 0, 0, 0 }, extent[3] = { WS_TEX, WS_TEX, 1 };
   float control_pixels[WS_TEX * WS_TEX * 4] = { 0 }, window_pixels[WS_TEX * WS_TEX * 4] = { 0 };
   if (rwa_texture_read(control, 0, 0, origin, extent, control_pixels, 0, why,
                        sizeof(why)) != 0 ||
       rwa_texture_read(window, 0, 0, origin, extent, window_pixels, 0, why,
                        sizeof(why)) != 0) {
      printf("air_metal_test: windowspace: readback: %s\n", why);
      goto out;
   }

   windowspace_print_mask("control", control_pixels);
   windowspace_print_mask("viewport transform disabled", window_pixels);
   const bool none[WS_TEX][WS_TEX] = { 0 };
   bool expected[WS_TEX][WS_TEX] = { 0 };
   for (unsigned y = 3; y < 5; y++)
      for (unsigned x = 30; x < 32; x++)
         expected[y][x] = true;
   bool ok = windowspace_matches(control_pixels, none) &&
             windowspace_matches(window_pixels, expected);
   printf("air_metal_test: windowspace: %s\n", ok ? "PASS" : "FAIL");
   result = ok ? 0 : 1;

out:
   if (window)
      rwa_texture_destroy(window);
   if (control)
      rwa_texture_destroy(control);
   if (render)
      rwa_render_destroy(render);
   if (device)
      rwa_device_close(device);
   free(flib.bytes);
   free(vlib.bytes);
   return result;
}
