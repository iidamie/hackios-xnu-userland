/*
 * Copyright (c) Imagination Technologies Limited.
 * Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

/*
 * PVRTC1 decoding for Metal's eight PVRTC formats (MTLPixelFormatPVRTC_RGB_2BPP, 160, to
 * MTLPixelFormatPVRTC_RGBA_4BPP_sRGB, 167). Every Apple GPU family samples them and the Adreno
 * has no PVRTC at all, so a PVRTC texture is RGBA8 here and its blocks are decoded on the
 * processor when they are uploaded.
 *
 * The block decoding (pvrtc_color_a down to pvrtc_decode_quad) is a C port of the PVRTC part of
 * PVRTDecompress.cpp in Imagination's PowerVR SDK (framework/PVRCore/texture/PVRTDecompress.cpp
 * of github.com/powervr-graphics/Native_SDK, MIT licence, notice above), with the arithmetic and
 * the order of operations unchanged. What is this port's own: reading the blocks into a row-major
 * grid first (pvrtc_decode_level), so that one decoder serves both block orders Metal hands over,
 * and the grid of a small level (pvrtc_level_grid).
 *
 * What the rest of the library relies on, measured on an Apple GPU (M5, macOS Metal, 2026-12-09:
 * random blocks in, texels read back with a compute kernel) unless it says otherwise:
 *   - a block is 8 bytes, a little-endian 32-bit word of modulation bits and then one of two
 *     colours; it covers 4x4 texels at 4 bits a texel and 8x4 at 2 bits a texel, the block sizes
 *     Metal's own pixel format table gives the formats (MTLPixelFormatGetInfoForDevice);
 *   - a texel is decoded from the four blocks whose centres surround it, wrapping around the
 *     edges of the level, so no block decodes on its own;
 *   - -replaceRegion: takes a level's blocks in Morton order with the y bit lowest
 *     (pvrtc_twiddle) and ignores bytesPerRow; the decoder below matched the GPU texel for texel
 *     on every level of all four non-sRGB formats;
 *   - a level holds Metal's own count of blocks, ceil(width / block width) by ceil(height / 4).
 *     The 2x2 minimum of PowerVR's decoder (and of IMG_texture_compression_pvrtc's image size)
 *     is not Apple's: a 4x4 level of a 4bpp texture is one block, read from the first 8 bytes and
 *     decoded wrapping around itself;
 *   - a blit from a buffer takes rows of blocks, sourceBytesPerRow apart, which is what
 *     MTLBlitOptionRowLinearPVRTC names (Apple's GPU reads the rows with or without the option).
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PVRTC_BLOCK_HEIGHT 4u
#define PVRTC_BLOCK_BYTES 8u

static inline bool
pvrtc_format(unsigned mtl)
{
   return mtl >= 160 && mtl <= 167;
}

/* PVRTC_RGB_2BPP(_sRGB) and PVRTC_RGBA_2BPP(_sRGB) */
static inline bool
pvrtc_two_bpp(unsigned mtl)
{
   return mtl == 160 || mtl == 161 || mtl == 164 || mtl == 165;
}

/* The four PVRTC_RGB formats, whose alpha is one whatever the blocks say. */
static inline bool
pvrtc_opaque(unsigned mtl)
{
   return mtl >= 160 && mtl <= 163;
}

static inline unsigned
pvrtc_block_width(unsigned mtl)
{
   return pvrtc_two_bpp(mtl) ? 8u : 4u;
}

static unsigned
pvrtc_pow2_ceil(unsigned n)
{
   unsigned p = 1;
   while (p < n)
      p <<= 1;
   return p;
}

/* The grid of blocks a level is stored and decoded as: Metal's own count, ceil(width / block
 * width) by ceil(height / 4), with no 2x2 minimum. Rounded up to powers of two so that the Morton
 * order is defined; Metal makes PVRTC textures square powers of two, so their levels are too and
 * the rounding never changes anything a caller made. */
static void
pvrtc_level_grid(unsigned mtl, unsigned width, unsigned height, unsigned *nx, unsigned *ny)
{
   unsigned bw = pvrtc_block_width(mtl);
   *nx = pvrtc_pow2_ceil((width + bw - 1) / bw);
   *ny = pvrtc_pow2_ceil((height + PVRTC_BLOCK_HEIGHT - 1) / PVRTC_BLOCK_HEIGHT);
}

/* Bytes of one level in the format's own order, which is what -replaceRegion: reads. */
static size_t
pvrtc_level_bytes(unsigned mtl, unsigned width, unsigned height)
{
   unsigned nx, ny;
   pvrtc_level_grid(mtl, width, height, &nx, &ny);
   return (size_t)nx * ny * PVRTC_BLOCK_BYTES;
}

struct pvrtc_word {
   uint32_t modulation, color;
};

struct pvrtc_px32 {
   uint8_t red, green, blue, alpha;
};

struct pvrtc_px128 {
   int32_t red, green, blue, alpha;
};

static struct pvrtc_px32
pvrtc_color_a(uint32_t color)
{
   struct pvrtc_px32 p;

   if (color & 0x8000) {
      /* Opaque colour mode: RGB 554 */
      p.red = (uint8_t)((color & 0x7c00) >> 10);
      p.green = (uint8_t)((color & 0x3e0) >> 5);
      p.blue = (uint8_t)((color & 0x1e) | ((color & 0x1e) >> 4));
      p.alpha = 0xf;
   } else {
      /* Translucent colour mode: ARGB 3443 */
      p.red = (uint8_t)(((color & 0xf00) >> 7) | ((color & 0xf00) >> 11));
      p.green = (uint8_t)(((color & 0xf0) >> 3) | ((color & 0xf0) >> 7));
      p.blue = (uint8_t)(((color & 0xe) << 1) | ((color & 0xe) >> 2));
      p.alpha = (uint8_t)((color & 0x7000) >> 11);
   }
   return p;
}

static struct pvrtc_px32
pvrtc_color_b(uint32_t color)
{
   struct pvrtc_px32 p;

   if (color & 0x80000000u) {
      /* Opaque colour mode: RGB 555 */
      p.red = (uint8_t)((color & 0x7c000000) >> 26);
      p.green = (uint8_t)((color & 0x3e00000) >> 21);
      p.blue = (uint8_t)((color & 0x1f0000) >> 16);
      p.alpha = 0xf;
   } else {
      /* Translucent colour mode: ARGB 3444 */
      p.red = (uint8_t)(((color & 0xf000000) >> 23) | ((color & 0xf000000) >> 27));
      p.green = (uint8_t)(((color & 0xf00000) >> 19) | ((color & 0xf00000) >> 23));
      p.blue = (uint8_t)(((color & 0xf0000) >> 15) | ((color & 0xf0000) >> 19));
      p.alpha = (uint8_t)((color & 0x70000000) >> 27);
   }
   return p;
}

static struct pvrtc_px128
pvrtc_widen(struct pvrtc_px32 p)
{
   return (struct pvrtc_px128){ p.red, p.green, p.blue, p.alpha };
}

/* Bilinear upscale of one colour of the four blocks to the texels between their centres. */
static void
pvrtc_interpolate(struct pvrtc_px32 p32, struct pvrtc_px32 q32, struct pvrtc_px32 r32,
                  struct pvrtc_px32 s32, struct pvrtc_px128 *out, bool two_bpp)
{
   const int32_t ww = two_bpp ? 8 : 4, wh = 4;
   struct pvrtc_px128 hp = pvrtc_widen(p32), hq = pvrtc_widen(q32);
   struct pvrtc_px128 hr = pvrtc_widen(r32), hs = pvrtc_widen(s32);
   struct pvrtc_px128 qp = { hq.red - hp.red, hq.green - hp.green, hq.blue - hp.blue,
                             hq.alpha - hp.alpha };
   struct pvrtc_px128 sr = { hs.red - hr.red, hs.green - hr.green, hs.blue - hr.blue,
                             hs.alpha - hr.alpha };

   hp.red *= ww; hp.green *= ww; hp.blue *= ww; hp.alpha *= ww;
   hr.red *= ww; hr.green *= ww; hr.blue *= ww; hr.alpha *= ww;

   if (two_bpp) {
      for (int32_t x = 0; x < ww; x++) {
         struct pvrtc_px128 result = { 4 * hp.red, 4 * hp.green, 4 * hp.blue, 4 * hp.alpha };
         struct pvrtc_px128 dy = { hr.red - hp.red, hr.green - hp.green, hr.blue - hp.blue,
                                   hr.alpha - hp.alpha };

         for (int32_t y = 0; y < wh; y++) {
            out[y * ww + x].red = (result.red >> 7) + (result.red >> 2);
            out[y * ww + x].green = (result.green >> 7) + (result.green >> 2);
            out[y * ww + x].blue = (result.blue >> 7) + (result.blue >> 2);
            out[y * ww + x].alpha = (result.alpha >> 5) + (result.alpha >> 1);
            result.red += dy.red;
            result.green += dy.green;
            result.blue += dy.blue;
            result.alpha += dy.alpha;
         }
         hp.red += qp.red; hp.green += qp.green; hp.blue += qp.blue; hp.alpha += qp.alpha;
         hr.red += sr.red; hr.green += sr.green; hr.blue += sr.blue; hr.alpha += sr.alpha;
      }
   } else {
      /* Transposed relative to the 2bpp loop, as in the original: the outer variable walks
       * towards Q and the inner one towards R, and pvrtc_decode_quad undoes it on output. */
      for (int32_t y = 0; y < wh; y++) {
         struct pvrtc_px128 result = { 4 * hp.red, 4 * hp.green, 4 * hp.blue, 4 * hp.alpha };
         struct pvrtc_px128 dy = { hr.red - hp.red, hr.green - hp.green, hr.blue - hp.blue,
                                   hr.alpha - hp.alpha };

         for (int32_t x = 0; x < ww; x++) {
            out[y * ww + x].red = (result.red >> 6) + (result.red >> 1);
            out[y * ww + x].green = (result.green >> 6) + (result.green >> 1);
            out[y * ww + x].blue = (result.blue >> 6) + (result.blue >> 1);
            out[y * ww + x].alpha = (result.alpha >> 4) + result.alpha;
            result.red += dy.red;
            result.green += dy.green;
            result.blue += dy.blue;
            result.alpha += dy.alpha;
         }
         hp.red += qp.red; hp.green += qp.green; hp.blue += qp.blue; hp.alpha += qp.alpha;
         hr.red += sr.red; hr.green += sr.green; hr.blue += sr.blue; hr.alpha += sr.alpha;
      }
   }
}

/* The modulation of one block into the 16x8 (2bpp) or 8x8 (4bpp) neighbourhood at
 * (offset_x, offset_y). The 4bpp arrays are indexed [y][x] and the 2bpp ones [x][y]. */
static void
pvrtc_unpack_modulations(struct pvrtc_word word, int32_t offset_x, int32_t offset_y,
                         int32_t values[16][8], int32_t modes[16][8], bool two_bpp)
{
   uint32_t mode = word.color & 0x1;
   uint32_t bits = word.modulation;

   if (two_bpp) {
      if (mode) {
         /* One of the three interpolated modes. In the H-only and V-only modes the
          * centre texel's low bit says which, and its high bit is its value. */
         if (bits & 0x1) {
            mode = (bits & (0x1u << 20)) ? 3 : 2;   /* V-only : H-only */
            if (bits & (0x1u << 21))
               bits |= 0x1u << 20;
            else
               bits &= ~(0x1u << 20);
         }
         if (bits & 0x2)
            bits |= 0x1;
         else
            bits &= ~0x1u;

         /* Every stored value now has two bits. */
         for (int32_t y = 0; y < 4; y++) {
            for (int32_t x = 0; x < 8; x++) {
               modes[x + offset_x][y + offset_y] = (int32_t)mode;
               if (((x ^ y) & 1) == 0) {
                  values[x + offset_x][y + offset_y] = (int32_t)(bits & 3);
                  bits >>= 2;
               }
            }
         }
      } else {
         /* Direct encoding, one bit a texel: 0 is 00 and 1 is 11. */
         for (int32_t y = 0; y < 4; y++) {
            for (int32_t x = 0; x < 8; x++) {
               modes[x + offset_x][y + offset_y] = (int32_t)mode;
               values[x + offset_x][y + offset_y] = (bits & 1) ? 0x3 : 0x0;
               bits >>= 1;
            }
         }
      }
   } else if (mode) {
      /* Punch-through: 0, 4/8 with alpha 0 (14 here, decoded in pvrtc_decode_quad), 4/8, 8/8 */
      for (int32_t y = 0; y < 4; y++) {
         for (int32_t x = 0; x < 4; x++) {
            int32_t v = (int32_t)(bits & 3);
            values[y + offset_y][x + offset_x] = v == 1 ? 4 : v == 2 ? 14 : v == 3 ? 8 : 0;
            bits >>= 2;
         }
      }
   } else {
      /* 0, 3/8, 5/8, 8/8 */
      for (int32_t y = 0; y < 4; y++) {
         for (int32_t x = 0; x < 4; x++) {
            int32_t v = (int32_t)(bits & 3) * 3;
            values[y + offset_y][x + offset_x] = v > 3 ? v - 1 : v;
            bits >>= 2;
         }
      }
   }
}

static int32_t
pvrtc_modulation(int32_t values[16][8], int32_t modes[16][8], uint32_t x, uint32_t y,
                 bool two_bpp)
{
   static const int32_t rep[4] = { 0, 3, 5, 8 };

   if (!two_bpp)
      return values[x][y];
   if (modes[x][y] == 0 || ((x ^ y) & 1) == 0)
      return rep[values[x][y]];
   if (modes[x][y] == 1)   /* H and V interpolation */
      return (rep[values[x][y - 1]] + rep[values[x][y + 1]] + rep[values[x - 1][y]] +
              rep[values[x + 1][y]] + 2) / 4;
   if (modes[x][y] == 2)   /* H only */
      return (rep[values[x - 1][y]] + rep[values[x + 1][y]] + 1) / 2;
   return (rep[values[x][y - 1]] + rep[values[x][y + 1]] + 1) / 2;   /* V only */
}

/* The texels between the centres of P (top left), Q (right of P), R (below P) and S, as
 * block-width x 4 RGBA8 texels in row-major order: texel (x, y) is (x, y) from P's centre. */
static void
pvrtc_decode_quad(struct pvrtc_word p, struct pvrtc_word q, struct pvrtc_word r,
                  struct pvrtc_word s, struct pvrtc_px32 *out, bool two_bpp)
{
   int32_t values[16][8] = { { 0 } };
   int32_t modes[16][8] = { { 0 } };
   struct pvrtc_px128 a[32], b[32];
   const uint32_t ww = two_bpp ? 8 : 4, wh = 4;

   pvrtc_unpack_modulations(p, 0, 0, values, modes, two_bpp);
   pvrtc_unpack_modulations(q, (int32_t)ww, 0, values, modes, two_bpp);
   pvrtc_unpack_modulations(r, 0, (int32_t)wh, values, modes, two_bpp);
   pvrtc_unpack_modulations(s, (int32_t)ww, (int32_t)wh, values, modes, two_bpp);

   pvrtc_interpolate(pvrtc_color_a(p.color), pvrtc_color_a(q.color), pvrtc_color_a(r.color),
                     pvrtc_color_a(s.color), a, two_bpp);
   pvrtc_interpolate(pvrtc_color_b(p.color), pvrtc_color_b(q.color), pvrtc_color_b(r.color),
                     pvrtc_color_b(s.color), b, two_bpp);

   for (uint32_t y = 0; y < wh; y++) {
      for (uint32_t x = 0; x < ww; x++) {
         int32_t mod = pvrtc_modulation(values, modes, x + ww / 2, y + wh / 2, two_bpp);
         bool punch = mod > 10;
         if (punch)
            mod -= 10;

         const struct pvrtc_px128 *ca = &a[y * ww + x], *cb = &b[y * ww + x];
         struct pvrtc_px32 texel = {
            .red = (uint8_t)((ca->red * (8 - mod) + cb->red * mod) / 8),
            .green = (uint8_t)((ca->green * (8 - mod) + cb->green * mod) / 8),
            .blue = (uint8_t)((ca->blue * (8 - mod) + cb->blue * mod) / 8),
            .alpha = punch ? 0 : (uint8_t)((ca->alpha * (8 - mod) + cb->alpha * mod) / 8),
         };
         /* The 4bpp half of the arithmetic ran transposed (pvrtc_interpolate). */
         out[two_bpp ? y * ww + x : y + x * wh] = texel;
      }
   }
}

/* Morton index of block (x, y) in an nx x ny grid of powers of two: y takes the low bit of
 * each pair, and the longer side's remaining bits go on top. */
static uint32_t
pvrtc_twiddle(uint32_t nx, uint32_t ny, uint32_t x, uint32_t y)
{
   uint32_t min_dim = nx, rest = y, twiddled = 0, src = 1, dst = 1;
   int shift = 0;

   if (ny < nx) {
      min_dim = ny;
      rest = x;
   }
   while (src < min_dim) {
      if (y & src)
         twiddled |= dst;
      if (x & src)
         twiddled |= dst << 1;
      src <<= 1;
      dst <<= 2;
      shift++;
   }
   return twiddled | ((rest >> shift) << (2 * shift));
}

static struct pvrtc_word
pvrtc_load(const uint8_t *block)
{
   return (struct pvrtc_word){
      .modulation = (uint32_t)block[0] | (uint32_t)block[1] << 8 | (uint32_t)block[2] << 16 |
                    (uint32_t)block[3] << 24,
      .color = (uint32_t)block[4] | (uint32_t)block[5] << 8 | (uint32_t)block[6] << 16 |
               (uint32_t)block[7] << 24,
   };
}

/*
 * Decodes one level of `width` x `height` texels of PVRTC format `mtl` into RGBA8 rows
 * `rgba_stride` bytes apart.
 *
 * `row_bytes` 0: `blocks` is the level as -replaceRegion: takes it, the grid of
 * pvrtc_level_grid in Morton order, pvrtc_level_bytes long.
 * `row_bytes` above 0: `blocks` is the rows of the same grid, row_bytes apart, as a blit from a
 * buffer takes them.
 *
 * An RGB format's alpha is 255. 0, or -1 when the grid cannot be allocated.
 */
static int
pvrtc_decode_level(unsigned mtl, unsigned width, unsigned height, const void *blocks,
                   size_t row_bytes, uint8_t *rgba, size_t rgba_stride)
{
   const bool two_bpp = pvrtc_two_bpp(mtl), opaque = pvrtc_opaque(mtl);
   const unsigned bw = pvrtc_block_width(mtl), bh = PVRTC_BLOCK_HEIGHT;
   const uint8_t *src = blocks;
   unsigned nx, ny;

   pvrtc_level_grid(mtl, width, height, &nx, &ny);
   struct pvrtc_word *grid = malloc((size_t)nx * ny * sizeof(*grid));
   if (!grid)
      return -1;

   for (unsigned y = 0; y < ny; y++) {
      for (unsigned x = 0; x < nx; x++) {
         size_t at = row_bytes ? (size_t)y * row_bytes + (size_t)x * PVRTC_BLOCK_BYTES
                               : (size_t)pvrtc_twiddle(nx, ny, x, y) * PVRTC_BLOCK_BYTES;
         grid[(size_t)y * nx + x] = pvrtc_load(src + at);
      }
   }

   const unsigned grid_w = nx * bw, grid_h = ny * bh;
   struct pvrtc_px32 quad[32];
   for (unsigned y = 0; y < ny; y++) {
      for (unsigned x = 0; x < nx; x++) {
         const unsigned x1 = (x + 1) % nx, y1 = (y + 1) % ny;
         pvrtc_decode_quad(grid[(size_t)y * nx + x], grid[(size_t)y * nx + x1],
                           grid[(size_t)y1 * nx + x], grid[(size_t)y1 * nx + x1], quad, two_bpp);
         for (unsigned ty = 0; ty < bh; ty++) {
            unsigned oy = (y * bh + bh / 2 + ty) % grid_h;
            if (oy >= height)
               continue;
            for (unsigned tx = 0; tx < bw; tx++) {
               unsigned ox = (x * bw + bw / 2 + tx) % grid_w;
               if (ox >= width)
                  continue;
               const struct pvrtc_px32 *t = &quad[ty * bw + tx];
               uint8_t *o = rgba + (size_t)oy * rgba_stride + (size_t)ox * 4;
               o[0] = t->red;
               o[1] = t->green;
               o[2] = t->blue;
               o[3] = opaque ? 255 : t->alpha;
            }
         }
      }
   }
   free(grid);
   return 0;
}
