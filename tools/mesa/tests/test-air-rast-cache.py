#!/usr/bin/env python3
"""Host ASan+UBSan unit test for air_metal_rast.inc (dynamic rasterizer CSO cache).

Compiles air_metal_rast.inc directly with -Wall -Wextra -Werror -fsanitize=address,undefined
against mock pipe_context / rwa_device / rwa_render stubs, checking:
  1. MTLCullMode, MTLWinding, MTLTriangleFillMode mappings and invalid-enum rejections.
  2. Depth bias (bias, slopeScale, clamp), -0.0f / NaN normalization, and offset enable gating.
  3. Pipeline-fixed flags (clip_plane_enable, multisample, point_smooth, rasterizer_discard)
     and dynamic encoder flags (clip_halfz, flatshade_first, scissor).
  4. 8-slot LRU cache hits, recency refresh, eviction order, and bind(NULL)+state_forget+delete.
"""
import math
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
AIR_DIR = ROOT / "air"

HARNESS = r"""
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

enum {
   PIPE_FACE_NONE = 0,
   PIPE_FACE_FRONT = 1,
   PIPE_FACE_BACK = 2,
};

enum {
   PIPE_POLYGON_MODE_FILL = 0,
   PIPE_POLYGON_MODE_LINE = 1,
   PIPE_POLYGON_MODE_POINT = 2,
};

struct pipe_rasterizer_state {
   unsigned cull_face;
   unsigned front_ccw;
   unsigned fill_front;
   unsigned fill_back;
   unsigned offset_tri;
   unsigned offset_line;
   unsigned offset_units_unscaled;
   float offset_units;
   float offset_scale;
   float offset_clamp;
   unsigned half_pixel_center;
   unsigned bottom_edge_rule;
   unsigned depth_clip_near;
   unsigned depth_clip_far;
   unsigned clip_halfz;
   unsigned clip_plane_enable;
   unsigned point_smooth;
   unsigned rasterizer_discard;
   unsigned multisample;
   float line_width;
   unsigned flatshade_first;
   unsigned scissor;
};

struct mock_cso {
   unsigned id;
   struct pipe_rasterizer_state state;
   bool alive;
};

static unsigned g_creates = 0;
static unsigned g_deletes = 0;
static unsigned g_forgets = 0;
static unsigned g_unbinds = 0;
static void *g_bound = NULL;
static unsigned g_last_deleted_id = 0;
static bool g_fail_create = false;

struct pipe_context {
   void *(*create_rasterizer_state)(struct pipe_context *, const struct pipe_rasterizer_state *);
   void (*bind_rasterizer_state)(struct pipe_context *, void *);
   void (*delete_rasterizer_state)(struct pipe_context *, void *);
};

static void *
mock_create_rast(struct pipe_context *pipe, const struct pipe_rasterizer_state *st)
{
   (void)pipe;
   if (g_fail_create)
      return NULL;
   struct mock_cso *c = calloc(1, sizeof(*c));
   assert(c != NULL);
   c->id = ++g_creates;
   c->state = *st;
   c->alive = true;
   return c;
}

static void
mock_bind_rast(struct pipe_context *pipe, void *cso)
{
   (void)pipe;
   if (cso == NULL)
      g_unbinds++;
   g_bound = cso;
}

static void
mock_delete_rast(struct pipe_context *pipe, void *cso)
{
   (void)pipe;
   struct mock_cso *c = cso;
   assert(c != NULL && c->alive);
   /* Must never delete while still bound. */
   assert(g_bound != cso);
   c->alive = false;
   g_last_deleted_id = c->id;
   g_deletes++;
   free(c);
}

struct rwa_device {
   struct pipe_context *pipe;
};

static const char *
rwa_device_name(struct rwa_device *device)
{
   (void)device;
   return "mock-gpu";
}

static void
state_forget(struct rwa_device *device)
{
   (void)device;
   g_forgets++;
}

static void
say(char *buf, size_t size, const char *fmt, ...)
{
   if (!buf || !size)
      return;
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(buf, size, fmt, ap);
   va_end(ap);
}

struct rwa_render_shape {
   unsigned point_smooth_enabled;
   unsigned rasterization_disabled;
};

struct rwa_rast_state_entry {
   uint64_t tick;
   uint32_t flags;
   uint32_t bias_bits;
   uint32_t slope_bits;
   uint32_t clamp_bits;
   void *cso;
};

struct rwa_render {
   struct rwa_device *device;
   struct rwa_render_shape shape;
   unsigned rast_clip_planes;
   bool rast_multisample;
   uint64_t rast_tick;
   struct rwa_rast_state_entry rast_states[8];
};

struct rwa_draw {
   unsigned provoking_vertex_mode;
   unsigned pass_opengl_mode_enabled;
   unsigned cull_mode;
   unsigned front_facing_winding;
   unsigned triangle_fill_mode;
   float depth_bias;
   float depth_bias_slope_scale;
   float depth_bias_clamp;
};

#include "air_metal_rast.inc"

static void
cleanup_render(struct rwa_render *render)
{
   for (unsigned i = 0; i < RWA_RAST_STATE_CACHE; i++) {
      if (render->rast_states[i].cso) {
         rast_delete_cso(render->device, render->rast_states[i].cso);
         render->rast_states[i].cso = NULL;
      }
   }
}

int
main(void)
{
   struct pipe_context pipe = {
      .create_rasterizer_state = mock_create_rast,
      .bind_rasterizer_state = mock_bind_rast,
      .delete_rasterizer_state = mock_delete_rast,
   };
   struct rwa_device dev = { .pipe = &pipe };
   struct rwa_render render = {
      .device = &dev,
      .shape = { .point_smooth_enabled = 1, .rasterization_disabled = 0 },
      .rast_clip_planes = 0x5,
      .rast_multisample = true,
   };
   char why[256] = { 0 };

   /* 1. Default zero-initialized draw -> MTLCullModeNone, MTLWindingClockwise, Fill, no offset */
   struct rwa_draw d0 = { 0 };
   struct mock_cso *c0 = rast_state_for_draw(&render, &d0, false, why, sizeof(why));
   assert(c0 != NULL);
   assert(c0->state.cull_face == PIPE_FACE_NONE);
   assert(c0->state.front_ccw == 0);
   assert(c0->state.fill_front == PIPE_POLYGON_MODE_FILL);
   assert(c0->state.fill_back == PIPE_POLYGON_MODE_FILL);
   assert(c0->state.offset_tri == 0 && c0->state.offset_line == 0);
   assert(c0->state.offset_units == 0.0f && c0->state.offset_scale == 0.0f && c0->state.offset_clamp == 0.0f);
   assert(c0->state.clip_halfz == 1 && c0->state.flatshade_first == 1 && c0->state.scissor == 0);
   assert(c0->state.clip_plane_enable == 0x5 && c0->state.multisample == 1 && c0->state.point_smooth == 1);
   assert(g_creates == 1);

   /* 2. -0.0f, NaN, and ignored clamp when bias==0 && slope==0 must hit the SAME slot */
   struct rwa_draw d0_neg = { .depth_bias = -0.0f, .depth_bias_slope_scale = NAN, .depth_bias_clamp = 99.0f };
   void *c0_again = rast_state_for_draw(&render, &d0_neg, false, why, sizeof(why));
   assert(c0_again == c0);
   assert(g_creates == 1);

   /* 3. CullFront + CCW + Lines + depth bias + GL + provoking last + scissor */
   struct rwa_draw d1 = {
      .provoking_vertex_mode = 1,
      .pass_opengl_mode_enabled = 1,
      .cull_mode = 1,
      .front_facing_winding = 1,
      .triangle_fill_mode = 1,
      .depth_bias = -2.0f,
      .depth_bias_slope_scale = 1.5f,
      .depth_bias_clamp = 0.01f,
   };
   struct mock_cso *c1 = rast_state_for_draw(&render, &d1, true, why, sizeof(why));
   assert(c1 != NULL && c1 != c0);
   assert(c1->state.cull_face == PIPE_FACE_FRONT);
   assert(c1->state.front_ccw == 1);
   assert(c1->state.fill_front == PIPE_POLYGON_MODE_LINE);
   assert(c1->state.fill_back == PIPE_POLYGON_MODE_LINE);
   assert(c1->state.offset_tri == 1 && c1->state.offset_line == 1 && c1->state.offset_units_unscaled == 0);
   assert(c1->state.offset_units == -2.0f && c1->state.offset_scale == 1.5f && c1->state.offset_clamp == 0.01f);
   assert(c1->state.clip_halfz == 0 && c1->state.flatshade_first == 0 && c1->state.scissor == 1);
   assert(g_creates == 2);

   /* 4. CullBack */
   struct rwa_draw d2 = { .cull_mode = 2, .front_facing_winding = 0 };
   struct mock_cso *c2 = rast_state_for_draw(&render, &d2, false, why, sizeof(why));
   assert(c2 != NULL && c2->state.cull_face == PIPE_FACE_BACK && c2->state.front_ccw == 0);
   assert(g_creates == 3);

   /* 5. Invalid enum values are rejected without creating a CSO */
   struct rwa_draw bad_cull = { .cull_mode = 3 };
   assert(rast_state_for_draw(&render, &bad_cull, false, why, sizeof(why)) == NULL);
   assert(strstr(why, "cull_mode") != NULL);
   struct rwa_draw bad_wind = { .front_facing_winding = 2 };
   assert(rast_state_for_draw(&render, &bad_wind, false, why, sizeof(why)) == NULL);
   assert(strstr(why, "front_facing_winding") != NULL);
   struct rwa_draw bad_fill = { .triangle_fill_mode = 2 };
   assert(rast_state_for_draw(&render, &bad_fill, false, why, sizeof(why)) == NULL);
   assert(strstr(why, "triangle_fill_mode") != NULL);
   assert(g_creates == 3);

   /* 6. Fill remaining 5 slots (total 8), touch c0 to refresh LRU, then insert 9th -> evicts c1 */
   for (unsigned k = 0; k < 5; k++) {
      struct rwa_draw dk = { .depth_bias = (float)(k + 1) };
      void *ck = rast_state_for_draw(&render, &dk, false, why, sizeof(why));
      assert(ck != NULL);
   }
   assert(g_creates == 8 && g_deletes == 0);

   /* Refresh c0 (id=1), so c1 (id=2) is now the LRU victim */
   assert(rast_state_for_draw(&render, &d0, false, why, sizeof(why)) == c0);
   assert(g_creates == 8 && g_deletes == 0);

   /* Bind c1 to verify eviction unbinds + forgets before deleting */
   g_bound = c1;
   struct rwa_draw d9 = { .depth_bias = 100.0f };
   struct mock_cso *c9 = rast_state_for_draw(&render, &d9, false, why, sizeof(why));
   assert(c9 != NULL && g_creates == 9 && g_deletes == 1);
   assert(g_last_deleted_id == 2); /* c1 was evicted, NOT c0 */
   assert(g_unbinds >= 1 && g_forgets >= 1);

   /* c0 must still be cached */
   assert(rast_state_for_draw(&render, &d0, false, why, sizeof(why)) == c0);
   assert(g_creates == 9);

   /* 7. Create failure leaves slot clean (no UAF on subsequent cleanup) */
   g_fail_create = true;
   struct rwa_draw dfail = { .depth_bias = 200.0f };
   assert(rast_state_for_draw(&render, &dfail, false, why, sizeof(why)) == NULL);
   g_fail_create = false;

   cleanup_render(&render);
   assert(g_deletes == g_creates);
   printf("test-air-rast-cache: ALL PASS (%u creates, %u deletes)\n", g_creates, g_deletes);
   return 0;
}
"""


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="air-rast-cache-") as tmp:
        src = pathlib.Path(tmp) / "harness.c"
        exe = pathlib.Path(tmp) / "harness"
        src.write_text(HARNESS)
        subprocess.run(
            [
                os.environ.get("CC", "clang"), "-std=c11",
                "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-O1", "-g",
                f"-I{AIR_DIR}",
                str(src), "-o", str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
