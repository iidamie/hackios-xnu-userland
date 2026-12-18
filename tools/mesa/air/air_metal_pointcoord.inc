/* Point-coordinate orientation variants, included into air_metal.c. */

static bool
fragment_reads_point_coord(nir_shader *fs)
{
   nir_foreach_function_impl(impl, fs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_point_coord)
               return true;
         }
      }
   }
   return false;
}

/* Rebuild every point coordinate as (x, 1 - y). This is the compensation needed when
 * Metal's pointCoordYFlipEnabled is false: once the input is lowered to
 * VARYING_SLOT_PNTC, ir3 always emits the replacement for gl_PointCoord in its
 * lower-left form (1-T), which matches Metal's pass-flag-enabled measurement. Metal's
 * flag is pass state, so the compensation runs on a clone selected for the draw rather
 * than on the pipeline's pristine shader.
 */
static void
pointcoord_apply_yflip(nir_shader *fs)
{
   nir_foreach_function_impl(impl, fs) {
      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_point_coord)
               continue;

            unsigned y_swizzle = 1;
            if (nir_intrinsic_has_component(in)) {
               unsigned component = nir_intrinsic_component(in);
               if (component + in->num_components == 1)
                  continue;
               y_swizzle -= component;
            }
            b.cursor = nir_after_instr(instr);
            nir_def *coord = &in->def;
            nir_def *y = nir_channel(&b, coord, y_swizzle);
            nir_def *flipped = nir_fsub(&b, nir_imm_floatN_t(&b, 1.0, y->bit_size), y);
            coord = nir_vector_insert_imm(&b, coord, flipped, y_swizzle);
            nir_def_rewrite_uses_after(&in->def, coord);
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_none);
   }
}
