/* Metal's disabled viewport transform, as a NIR window-space variant, included into
 * air_metal.c. */

/* Metal's mode is the same position convention Gallium calls window-space: x, y and
 * z are used as framebuffer coordinates without a homogeneous divide or a viewport
 * transform, and the shader's fourth component is used directly as the interpolation
 * reciprocal. A native Metal probe with positions doubled and w=2 drew at the doubled
 * coordinates, and a varying weighted by per-vertex w matched w-as-reciprocal exactly.
 * The vertex values therefore pass through unchanged; the variant exists so the backend
 * can disable the fixed transform, clipping and perspective division for this draw.
 */
static void
windowspace_apply(nir_shader *vs)
{
   vs->info.vs.window_space_position = true;
}
