/* Byte-preserving copies on the existing context; submission and fence behavior
 * match rwa_dispatch. Gallium may choose a CPU fallback, so hardware execution
 * must be checked separately from pixel correctness. */
int
rwa_buffer_fill(struct rwa_buffer *dst, size_t offset, size_t size, uint8_t value,
                char *why, size_t why_size)
{
   RWA_LOCKED;
   if (!dst || !dst->res || dst->res->target != PIPE_BUFFER ||
       offset > dst->size || size > dst->size - offset || offset > UINT_MAX || size > UINT_MAX) {
      say(why, why_size, "buffer fill range is out of bounds");
      return -1;
   }
   if (argbuf_has_encodings(dst)) {
      say(why, why_size, "filling buffers with argument-buffer encodings is unsupported");
      return -1;
   }
   if (!size) return 0;
   struct rwa_device *device = dst->device;
   struct pipe_context *pipe = device->pipe;
   if (!pipe->clear_buffer) {
      say(why, why_size, "the driver has no buffer fill operation");
      return -1;
   }
   /* Copied texture views may hold newer bytes from an earlier draw. Store those
    * bytes first so a later texture refresh cannot overwrite the filled range. */
   buffer_mirror_pull(dst);
   struct rwa_btex_pin stack[16], *pins = NULL;
   unsigned n = buffer_textures_collect(device, dst, false, stack, ARRAY_SIZE(stack), &pins);
   for (unsigned i = 0; i < n; i++)
      if (pins[i].b->written && buffer_texture_download(pins[i].b, why, why_size)) {
         buffer_textures_release(pins, n, stack);
         return -1;
      }
   pipe->clear_buffer(pipe, dst->res, (unsigned)offset, (unsigned)size, &value, 1);
   if (finish_or_say_why(device, true, "buffer fill", why, why_size)) {
      buffer_textures_release(pins, n, stack);
      return -1;
   }
   if (dst->mirror) {
      memset((char *)dst->mirror + offset, value, size);
      dst->mirror_hashed = false;
      buffer_mirror_pull(dst);
   }
   for (unsigned i = 0; i < n; i++)
      if (pins[i].b->source == dst && buffer_texture_upload(pins[i].b, why, why_size)) {
         buffer_textures_release(pins, n, stack);
         return -1;
      }
   buffer_textures_release(pins, n, stack);
   return 0;
}

int
rwa_buffer_fill_nowait(struct rwa_buffer *dst, size_t offset, size_t size, uint8_t value,
                       char *why, size_t why_size)
{
   RWA_LOCKED;
   if (!dst || !dst->res || dst->res->target != PIPE_BUFFER ||
       offset > dst->size || size > dst->size - offset || offset > UINT_MAX || size > UINT_MAX) {
      say(why, why_size, "buffer fill range is out of bounds");
      return -1;
   }
   if (argbuf_has_encodings(dst)) {
      say(why, why_size, "filling buffers with argument-buffer encodings is unsupported");
      return -1;
   }
   if (!size) return 0;
   struct rwa_device *device = dst->device;
   struct pipe_context *pipe = device->pipe;
   if (!pipe->clear_buffer) {
      say(why, why_size, "the driver has no buffer fill operation");
      return -1;
   }
   buffer_mirror_pull(dst);
   struct rwa_btex_pin stack[16], *pins = NULL;
   unsigned n = buffer_textures_collect(device, dst, false, stack, ARRAY_SIZE(stack), &pins);
   for (unsigned i = 0; i < n; i++)
      if (pins[i].b->written && buffer_texture_download(pins[i].b, why, why_size)) {
         buffer_textures_release(pins, n, stack);
         return -1;
      }
   pipe->clear_buffer(pipe, dst->res, (unsigned)offset, (unsigned)size, &value, 1);
   if (dst->mirror) {
      memset((char *)dst->mirror + offset, value, size);
      dst->mirror_hashed = false;
      buffer_mirror_pull(dst);
   }
   if (n > 0) {
      if (finish_or_say_why(device, true, "buffer fill nowait", why, why_size)) {
         buffer_textures_release(pins, n, stack);
         return -1;
      }
      for (unsigned i = 0; i < n; i++)
         if (pins[i].b->source == dst && buffer_texture_upload(pins[i].b, why, why_size)) {
            buffer_textures_release(pins, n, stack);
            return -1;
         }
   }
   buffer_textures_release(pins, n, stack);
   return 0;
}

int
rwa_buffer_copy(struct rwa_buffer *src, size_t src_offset,
                struct rwa_buffer *dst, size_t dst_offset, size_t size,
                char *why, size_t why_size)
{
   RWA_LOCKED;
   if (!src || !dst || src->device != dst->device) {
      say(why, why_size, "buffer copy requires two buffers from one device");
      return -1;
   }
   if (!size || src_offset > src->size || size > src->size - src_offset ||
       dst_offset > dst->size || size > dst->size - dst_offset ||
       src_offset > INT32_MAX || dst_offset > INT32_MAX ||
       size > (size_t)INT32_MAX - src_offset || size > (size_t)INT32_MAX - dst_offset) {
      say(why, why_size, "buffer copy range is empty, out of bounds or exceeds Gallium's signed coordinates");
      return -1;
   }
   if (argbuf_has_encodings(src) || argbuf_has_encodings(dst)) {
      say(why, why_size, "copying buffers with argument-buffer encodings is unsupported");
      return -1;
   }
   if (src->res == dst->res &&
       src_offset < dst_offset + size && dst_offset < src_offset + size) {
      say(why, why_size, "overlapping buffer copy ranges are unsupported");
      return -1;
   }
   struct pipe_context *pipe = src->device->pipe;
   if (!pipe->resource_copy_region) {
      say(why, why_size, "the driver has no resource copy operation");
      return -1;
   }
   struct pipe_box box = { .x = src_offset, .width = size, .height = 1, .depth = 1 };
   pipe->resource_copy_region(pipe, dst->res, 0, dst_offset, 0, 0, src->res, 0, &box);
   return finish_or_say_why(src->device, true, "buffer copy", why, why_size);
}

int
rwa_buffer_copy_nowait(struct rwa_buffer *src, size_t src_offset,
                       struct rwa_buffer *dst, size_t dst_offset, size_t size,
                       char *why, size_t why_size)
{
   RWA_LOCKED;
   if (!src || !dst || src->device != dst->device) {
      say(why, why_size, "buffer copy requires two buffers from one device");
      return -1;
   }
   if (!size || src_offset > src->size || size > src->size - src_offset ||
       dst_offset > dst->size || size > dst->size - dst_offset ||
       src_offset > INT32_MAX || dst_offset > INT32_MAX ||
       size > (size_t)INT32_MAX - src_offset || size > (size_t)INT32_MAX - dst_offset) {
      say(why, why_size, "buffer copy range is empty, out of bounds or exceeds Gallium's signed coordinates");
      return -1;
   }
   if (argbuf_has_encodings(src) || argbuf_has_encodings(dst)) {
      say(why, why_size, "copying buffers with argument-buffer encodings is unsupported");
      return -1;
   }
   if (src->res == dst->res &&
       src_offset < dst_offset + size && dst_offset < src_offset + size) {
      say(why, why_size, "overlapping buffer copy ranges are unsupported");
      return -1;
   }
   struct pipe_context *pipe = src->device->pipe;
   if (!pipe->resource_copy_region) {
      say(why, why_size, "the driver has no resource copy operation");
      return -1;
   }
   struct pipe_box box = { .x = src_offset, .width = size, .height = 1, .depth = 1 };
   pipe->resource_copy_region(pipe, dst->res, 0, dst_offset, 0, 0, src->res, 0, &box);
   struct rwa_device *device = src->device;
   struct rwa_btex_pin stack[16], *pins = NULL;
   unsigned n = buffer_textures_collect(device, dst, false, stack, ARRAY_SIZE(stack), &pins);
   if (n > 0) {
      if (finish_or_say_why(device, true, "buffer copy nowait", why, why_size)) {
         buffer_textures_release(pins, n, stack);
         return -1;
      }
      for (unsigned i = 0; i < n; i++)
         if (pins[i].b->source == dst && buffer_texture_upload(pins[i].b, why, why_size)) {
            buffer_textures_release(pins, n, stack);
            return -1;
         }
   }
   buffer_textures_release(pins, n, stack);
   return 0;
}

static bool
copy_texture_box(struct rwa_texture *texture, unsigned level, unsigned slice,
                 const unsigned origin[3], const unsigned size[3], struct pipe_box *box,
                 char *why, size_t why_size)
{
   const struct pipe_resource *res = texture->res;
   /* Compressed copies are Metal's own behavior, not an extension: the copy matrix measured
    * on an M5 (docs/analysis/2026-12-18-rca-g46-genshin-residual-rendering.md) copies ASTC to
    * the same ASTC format under the validation layer without a word. The region then has to
    * fall on whole blocks -- a part of a block is not a copyable unit anywhere, and Metal's
    * own validation says so. The copy below is in texels either way, which is the unit
    * pipe_box takes and the unit the formats are measured in. A cube is layers here, the way
    * the rest of this library counts it: six faces of array_size, and a slice is a face. */
   bool compressed = util_format_is_compressed(res->format);
   if ((res->target != PIPE_TEXTURE_2D && res->target != PIPE_TEXTURE_2D_ARRAY &&
        res->target != PIPE_TEXTURE_CUBE && res->target != PIPE_TEXTURE_CUBE_ARRAY) ||
       res->nr_samples > 1 || format_is_depth_stencil(res->format)) {
      say(why, why_size, "texture copy supports single-sample 2D and cube color textures");
      return false;
   }
   if (!origin || !size || level > res->last_level || slice >= texture->layers ||
       origin[2] || size[2] != 1 || !size[0] || !size[1]) {
      say(why, why_size, "invalid texture copy level, slice or region");
      return false;
   }
   unsigned abs_slice = texture->first_layer + slice;
   unsigned width = u_minify(res->width0, level), height = u_minify(res->height0, level);
   if (origin[0] > width || size[0] > width - origin[0] ||
       origin[1] > height || size[1] > height - origin[1] ||
       width > INT32_MAX || height > INT32_MAX || abs_slice > INT32_MAX) {
      say(why, why_size, "texture copy region is out of bounds");
      return false;
   }
   if (compressed) {
      unsigned bw = util_format_get_blockwidth(res->format);
      unsigned bh = util_format_get_blockheight(res->format);
      bool aligned = origin[0] % bw == 0 && origin[1] % bh == 0 &&
                     (size[0] % bw == 0 || origin[0] + size[0] == width) &&
                     (size[1] % bh == 0 || origin[1] + size[1] == height);
      if (!aligned) {
         say(why, why_size, "a copy of %ux%u texels at (%u, %u) of a %ux%u level of %s: copies "
                            "of a compressed format fall on whole %ux%u blocks",
             size[0], size[1], origin[0], origin[1], width, height, texture->format_name, bw, bh);
         return false;
      }
   }
   /* A PVRTC texture holds the RGBA8 its blocks decoded to (air_metal_pvrtc.inc), and a whole
    * level copied as texels is the same image the blocks would make. A part is not: its edge
    * texels decode from blocks around it in the destination. Metal copies PVRTC whole levels
    * only ("sourceOrigin.x must be 0 (full image) for %s", MetalTools' copy validation). */
   if (pvrtc_format(texture->shape.pixel_format) &&
       (origin[0] || origin[1] || size[0] != width || size[1] != height)) {
      say(why, why_size, "a copy of %ux%u texels at (%u, %u) of a %ux%u level of %s: Metal copies "
                         "a PVRTC level whole (\"sourceOrigin.x must be 0 (full image)\")",
          size[0], size[1], origin[0], origin[1], width, height, texture->format_name);
      return false;
   }
   *box = (struct pipe_box){ .x = origin[0], .y = origin[1], .z = abs_slice,
                            .width = size[0], .height = size[1], .depth = 1 };
   return true;
}

static int
do_texture_copy(struct rwa_texture *src, unsigned src_level, unsigned src_slice,
                const unsigned src_origin[3], struct rwa_texture *dst,
                unsigned dst_level, unsigned dst_slice, const unsigned dst_origin[3],
                const unsigned size[3], bool wait, char *why, size_t why_size)
{
   if (!src || !dst || src->device != dst->device) {
      say(why, why_size, "texture copy requires two textures from one device");
      return -1;
   }
   if ((src->chroma && rgb2p_format(src->shape.pixel_format)) ||
       (dst->chroma && rgb2p_format(dst->shape.pixel_format))) {
      say(why, why_size, "combined RGB2P copies require both planes");
      return -1;
   }
   if (!texture_require_backing(src, "texture copy source", why, why_size) ||
       !texture_require_backing(dst, "texture copy destination", why, why_size))
      return -1;
   if (src->res->format != dst->res->format || src->shape.pixel_format != dst->shape.pixel_format) {
      say(why, why_size, "texture copy requires identical pixel formats: the source is %s "
                         "(Metal %u, resource format %d) at level %u slice %u and the "
                         "destination is %s (Metal %u, resource format %d) at level %u slice %u",
          src->format_name, src->shape.pixel_format, (int)src->res->format, src_level, src_slice,
          dst->format_name, dst->shape.pixel_format, (int)dst->res->format, dst_level, dst_slice);
      return -1;
   }
   struct pipe_box from, to;
   if (!resource_level(src, &src_level, why, why_size) ||
       !resource_level(dst, &dst_level, why, why_size) ||
       !copy_texture_box(src, src_level, src_slice, src_origin, size, &from, why, why_size) ||
       !copy_texture_box(dst, dst_level, dst_slice, dst_origin, size, &to, why, why_size))
      return -1;
   struct pipe_context *pipe = src->device->pipe;
   if (!pipe->resource_copy_region) {
      say(why, why_size, "the driver has no resource copy operation");
      return -1;
   }
   if (buffer_texture_sync_aliases(src, why, why_size) != 0 ||
       buffer_texture_sync_aliases(dst, why, why_size) != 0)
      return -1;
   bool overlap = src->res == dst->res && src_level == dst_level && src_slice == dst_slice &&
                  from.x < to.x + to.width && to.x < from.x + from.width &&
                  from.y < to.y + to.height && to.y < from.y + from.height;
   if (overlap) {
      if (from.x == to.x && from.y == to.y) {
         texture_written(dst);
         return wait ? finish_or_say_why(src->device, false, "texture copy", why, why_size) : 0;
      }
      struct pipe_resource tmpl = {
         .target = PIPE_TEXTURE_2D,
         .format = src->res->format,
         .width0 = (unsigned)from.width,
         .height0 = (unsigned)from.height,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
         .usage = PIPE_USAGE_DEFAULT,
      };
      struct pipe_resource *stage = src->device->screen->resource_create(src->device->screen, &tmpl);
      if (!stage) {
         say(why, why_size, "out of memory staging an overlapping texture copy");
         return -1;
      }
      struct pipe_box stage_box = { .x = 0, .y = 0, .z = 0,
                                    .width = from.width, .height = from.height, .depth = 1 };
      pipe->resource_copy_region(pipe, stage, 0, 0, 0, 0, src->res, src_level, &from);
      pipe->resource_copy_region(pipe, dst->res, dst_level, to.x, to.y, to.z, stage, 0, &stage_box);
      pipe_resource_reference(&stage, NULL);
   } else {
      pipe->resource_copy_region(pipe, dst->res, dst_level, to.x, to.y, to.z,
                                 src->res, src_level, &from);
   }
   texture_written(dst);
   return wait ? finish_or_say_why(src->device, true, "texture copy", why, why_size) : 0;
}

int
rwa_texture_copy(struct rwa_texture *src, unsigned src_level, unsigned src_slice,
                 const unsigned src_origin[3], struct rwa_texture *dst,
                 unsigned dst_level, unsigned dst_slice, const unsigned dst_origin[3],
                 const unsigned size[3], char *why, size_t why_size)
{
   RWA_LOCKED;
   return do_texture_copy(src, src_level, src_slice, src_origin, dst, dst_level, dst_slice,
                          dst_origin, size, true, why, why_size);
}

int
rwa_texture_copy_nowait(struct rwa_texture *src, unsigned src_level, unsigned src_slice,
                        const unsigned src_origin[3], struct rwa_texture *dst,
                        unsigned dst_level, unsigned dst_slice, const unsigned dst_origin[3],
                        const unsigned size[3], char *why, size_t why_size)
{
   RWA_LOCKED;
   return do_texture_copy(src, src_level, src_slice, src_origin, dst, dst_level, dst_slice,
                          dst_origin, size, false, why, why_size);
}

/* Framebuffer-only Metal rotation 3. Dispatch in physical IOSurface coordinates so
 * the shader touches the physical pitch only through a correctly shaped image. */
static nir_shader *
rotation_shader(const struct nir_shader_compiler_options *options, bool load)
{
   enum pipe_format format = PIPE_FORMAT_B8G8R8A8_UNORM;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                  "IOSurface rotation %s", load ? "load" : "store");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_images = 2;
   nir_def *zero = nir_imm_int(&b, 0), *one = nir_imm_int(&b, 1);
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, id, 0), *y = nir_channel(&b, id, 1);
   nir_def *size = nir_image_size(&b, 2, 32, one, zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                                 .format = format);
   nir_def *width = nir_channel(&b, size, 0), *height = nir_channel(&b, size, 1);
   nir_push_if(&b, nir_iand(&b, nir_ult(&b, x, width), nir_ult(&b, y, height)));
   nir_def *physical = nir_vec4(&b, x, y, zero, zero);
   nir_def *logical = nir_vec4(&b, nir_isub(&b, nir_iadd_imm(&b, height, -1), y), x, zero, zero);
   nir_def *value = nir_image_load(&b, 4, 32, load ? one : zero, load ? physical : logical,
                                   zero, zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                                   .format = format, .dest_type = nir_type_float32);
   nir_image_store(&b, load ? zero : one, load ? logical : physical, zero, value, zero,
                   .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
                   .src_type = nir_type_float32);
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_validate_shader(b.shader, "IOSurface rotation");
   return b.shader;
}

int
rwa_texture_rotate(struct rwa_texture *logical, struct rwa_texture *storage,
                   bool load, char *why, size_t why_size)
{
   RWA_LOCKED;
   if (!logical || !storage || logical->device != storage->device ||
       !texture_require_backing(logical, "rotated framebuffer", why, why_size) ||
       !texture_require_backing(storage, "rotation backing surface", why, why_size))
      return -1;
   struct pipe_resource *l = logical->res, *s = storage->res;
   if (l == s || l->format != PIPE_FORMAT_B8G8R8A8_UNORM || s->format != l->format ||
       l->target != PIPE_TEXTURE_2D || s->target != PIPE_TEXTURE_2D ||
       l->nr_samples > 1 || s->nr_samples > 1 || l->last_level || s->last_level ||
       l->width0 != s->height0 || l->height0 != s->width0 ||
       !(l->bind & PIPE_BIND_SHADER_IMAGE) || !(s->bind & PIPE_BIND_SHADER_IMAGE)) {
      say(why, why_size, "rotation requires distinct, transposed BGRA8 2D storage images");
      return -1;
   }
   struct rwa_device *device = logical->device;
   struct pipe_context *pipe = device->pipe;
   void **cso = &device->rotation_csos[load];
   if (!*cso) {
      nir_shader *nir = rotation_shader(device->nir_options, load);
      finalize_for_gallium(nir, device->screen, device->software);
      struct pipe_compute_state state = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir};
      *cso = pipe->create_compute_state(pipe, &state);
      if (!*cso) {
         say(why, why_size, "the GPU would not compile IOSurface rotation");
         return -1;
      }
   }
   unsigned logical_access = load ? PIPE_IMAGE_ACCESS_WRITE : PIPE_IMAGE_ACCESS_READ;
   unsigned physical_access = load ? PIPE_IMAGE_ACCESS_READ : PIPE_IMAGE_ACCESS_WRITE;
   struct pipe_image_view images[] = {
      {.resource = l, .format = l->format, .access = logical_access, .shader_access = logical_access},
      {.resource = s, .format = s->format, .access = physical_access, .shader_access = physical_access},
   };
   unsigned barriers = PIPE_BARRIER_FRAMEBUFFER | PIPE_BARRIER_IMAGE | PIPE_BARRIER_TEXTURE;
   pipe->memory_barrier(pipe, barriers);
   pipe->bind_compute_state(pipe, *cso);
   pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 2, 0, images);
   struct pipe_grid_info grid = {.work_dim = 2, .block = {8, 8, 1},
      .grid = {DIV_ROUND_UP(s->width0, 8), DIV_ROUND_UP(s->height0, 8), 1}};
   pipe->launch_grid(pipe, &grid);
   pipe->memory_barrier(pipe, barriers);
   pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 0, 2, NULL);
   pipe->bind_compute_state(pipe, NULL);
   texture_written(load ? logical : storage);
   return 0;
}
