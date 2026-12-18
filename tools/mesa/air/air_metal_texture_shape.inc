/* Texture-type compatibility and zero-texture substitution, included into air_metal.c. */

/* The slot's kind as MTLTextureType, which is the number rwa_texture_shape.type takes.
 *
 * One table, read by the two callers that must agree: texture_fits, which judges a
 * bound texture against this number, and rwa_module_textures, which reports this number
 * so a caller can ask for a texture that fits. The mismatch the sweep in
 * userland/src/metal_drv_test.m measured came from a caller having no way to ask; two
 * tables pointing opposite ways would have been the next way to get it wrong.
 *
 * False when the dimension has no Metal spelling at all -- a kind no AIR module can
 * declare, which is refused by name rather than compared against.
 */
static bool
metal_texture_type(enum glsl_sampler_dim dim, bool is_array, unsigned *out)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      *out = is_array ? RWA_TYPE_1D_ARRAY : RWA_TYPE_1D;
      return true;
   case GLSL_SAMPLER_DIM_2D:
      *out = is_array ? RWA_TYPE_2D_ARRAY : RWA_TYPE_2D;
      return true;
   case GLSL_SAMPLER_DIM_3D:
      *out = RWA_TYPE_3D;
      return true;
   case GLSL_SAMPLER_DIM_CUBE:
      *out = is_array ? RWA_TYPE_CUBE_ARRAY : RWA_TYPE_CUBE;
      return true;
   case GLSL_SAMPLER_DIM_MS:
      *out = is_array ? RWA_TYPE_2D_MULTISAMPLE_ARRAY : RWA_TYPE_2D_MULTISAMPLE;
      return true;
   case GLSL_SAMPLER_DIM_BUF:
      *out = RWA_TYPE_TEXTURE_BUFFER;
      return true;
   default:
      return false;
   }
}

/* The native result of comparing two MTLTextureType numbers. Arrays cross inside the
 * 1D, 2D and cube families and sample the bound object; a pair outside those families
 * samples zero. A multisample declaration also reads every 2D-shaped binding. Only a
 * texture-buffer declaration keeps the old strict answer: this frontend does not bind
 * MTLTextureTypeTextureBuffer at all.
 */
enum rwa_texture_shape_match {
   RWA_TEXTURE_SHAPE_EXACT,
   RWA_TEXTURE_SHAPE_COMPATIBLE,
   RWA_TEXTURE_SHAPE_ZERO,
   RWA_TEXTURE_SHAPE_UNSUPPORTED,
};

static unsigned
texture_type_family(unsigned type)
{
   switch (type) {
   case RWA_TYPE_1D:
   case RWA_TYPE_1D_ARRAY:
      return 1;
   case RWA_TYPE_2D:
   case RWA_TYPE_2D_ARRAY:
      return 2;
   case RWA_TYPE_CUBE:
   case RWA_TYPE_CUBE_ARRAY:
      return 3;
   default:
      return 0;
   }
}

static bool
ms_read_compatible(unsigned declared, unsigned bound)
{
   if (declared != RWA_TYPE_2D_MULTISAMPLE && declared != RWA_TYPE_2D_MULTISAMPLE_ARRAY)
      return false;
   switch (bound) {
   case RWA_TYPE_2D:
   case RWA_TYPE_2D_ARRAY:
   case RWA_TYPE_2D_MULTISAMPLE:
   case RWA_TYPE_2D_MULTISAMPLE_ARRAY:
      return true;
   default:
      return false;
   }
}

static bool
null_texture_type_supported(unsigned type)
{
   switch (type) {
   case RWA_TYPE_1D:
   case RWA_TYPE_1D_ARRAY:
   case RWA_TYPE_2D:
   case RWA_TYPE_2D_ARRAY:
   case RWA_TYPE_CUBE:
   case RWA_TYPE_CUBE_ARRAY:
   case RWA_TYPE_3D:
   case RWA_TYPE_2D_MULTISAMPLE:
   case RWA_TYPE_2D_MULTISAMPLE_ARRAY:
      return true;
   default:
      return false;
   }
}

static enum rwa_texture_shape_match
texture_shape_match(const struct rwa_texture *t, const struct rwa_slot *s)
{
   unsigned declared;

   if (!s->shape_known)
      return RWA_TEXTURE_SHAPE_EXACT;
   if (!metal_texture_type(s->dim, s->is_array, &declared))
      return RWA_TEXTURE_SHAPE_UNSUPPORTED;
   if (declared == RWA_TYPE_TEXTURE_BUFFER)
      return RWA_TEXTURE_SHAPE_UNSUPPORTED;
   if (declared == t->shape.type)
      return RWA_TEXTURE_SHAPE_EXACT;
   if (ms_read_compatible(declared, t->shape.type))
      return RWA_TEXTURE_SHAPE_COMPATIBLE;
   unsigned declared_family = texture_type_family(declared);
   if (declared_family && declared_family == texture_type_family(t->shape.type))
      return RWA_TEXTURE_SHAPE_COMPATIBLE;
   return null_texture_type_supported(declared) ? RWA_TEXTURE_SHAPE_ZERO
                                                : RWA_TEXTURE_SHAPE_UNSUPPORTED;
}

static struct rwa_texture *
null_texture_for_type(struct rwa_device *device, unsigned type, char *why, size_t why_size)
{
   if (type >= ARRAY_SIZE(device->null_textures) || !null_texture_type_supported(type)) {
      say(why, why_size, "%s has no zero texture for %s", rwa_device_name(device),
          texture_type_name(type));
      return NULL;
   }
   if (device->null_textures[type])
      return device->null_textures[type];

   bool multisample = type == RWA_TYPE_2D_MULTISAMPLE ||
                      type == RWA_TYPE_2D_MULTISAMPLE_ARRAY;
   struct rwa_texture_shape shape = {
      .pixel_format = 70,   /* MTLPixelFormatRGBA8Unorm */
      .type = type,
      .width = 1, .height = 1, .depth = 1,
      .array_length = 1, .mip_levels = 1,
      .sample_count = multisample ? 4 : 1,
      .usage = RWA_USAGE_SHADER_READ |
               (multisample ? RWA_USAGE_RENDER_TARGET : 0),
   };
   char detail[256] = { 0 };
   struct rwa_texture *zero = rwa_texture_create(device, &shape, detail, sizeof(detail));

   if (!zero) {
      say(why, why_size, "%s could not allocate the zero texture for %s: %s",
          rwa_device_name(device), texture_type_name(type), detail);
      return NULL;
   }
   rwa_texture_set_swizzle(zero, 0, 0, 0, 0);
   if (multisample) {
      static const uint64_t zero_color[2];
      struct pipe_box box;

      if (!device->pipe->clear_texture) {
         say(why, why_size, "%s cannot clear the zero texture for %s",
             rwa_device_name(device), texture_type_name(type));
         rwa_texture_destroy(zero);
         return NULL;
      }
      u_box_3d(0, 0, 0, zero->res->width0, zero->res->height0,
               util_num_layers(zero->res, 0), &box);
      device->pipe->clear_texture(device->pipe, zero->res, 0, &box, zero_color);
   } else {
      static const uint8_t zeros[4];
      for (unsigned layer = 0; layer < zero->layers; layer++) {
         detail[0] = 0;
         if (rwa_texture_write(zero, 0, layer, NULL, NULL, zeros, 0, detail,
                               sizeof(detail)) != 0) {
            say(why, why_size, "%s could not clear the zero texture for %s: %s",
                rwa_device_name(device), texture_type_name(type), detail);
            rwa_texture_destroy(zero);
            return NULL;
         }
      }
   }
   device->null_textures[type] = zero;
   return zero;
}

