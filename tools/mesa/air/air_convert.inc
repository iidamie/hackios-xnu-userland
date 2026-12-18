/*
 * Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 */

/* Exact bfloat16 and FP8 conversion helpers for air.convert, included by
 * air_intrinsics.c. These formats need integer rounding sequences rather
 * than NIR's ordinary float conversion opcodes.
 */

static const char *
scalar_type_part(const char *s)
{
   if (s[0] != 'v' || s[1] < '0' || s[1] > '9')
      return s;
   s++;
   while (*s >= '0' && *s <= '9')
      s++;
   return s;
}

/* 1 for E4M3FN, 2 for IEEE-like E4M3, 3 for E5M2, 0 for anything else.
 * Apple's compiler treats the two E4M3 spellings as different formats: plain
 * E4M3 keeps exponent 15 for infinity and NaN, so its finite range ends at
 * 240 and 248 rounds to infinity; E4M3FN has no infinity, uses exponent 15
 * for finite values through 448, and rounds above 464 to its NaN encoding.
 * Measured through air.convert in Metal 4.1 bitcode running on this host's
 * Apple GPU, including the positive canonical NaN produced by conversion.
 */
static unsigned
fp8_part(const char *s)
{
   s = scalar_type_part(s);
   if (!strcmp(s, "f8e4m3fn"))
      return 1;
   if (!strcmp(s, "f8e4m3"))
      return 2;
   if (!strcmp(s, "f8e5m2"))
      return 3;
   return 0;
}

static nir_def *
bf16_to_f32(nir_builder *b, nir_def *x)
{
   return nir_ishl_imm(b, nir_u2u32(b, x), 16);
}

static nir_def *
bf16_from_f32(nir_builder *b, nir_def *x)
{
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);
   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   nir_def *result = nir_ushr_imm(b, x, 16);
   nir_def *tail = nir_iand_imm(b, x, 0xffff);
   nir_def *round_up = nir_ult(b, nir_imm_int(b, 0x8000), tail);
   nir_def *tie = nir_iand(b, nir_ieq_imm(b, tail, 0x8000),
                           nir_ieq_imm(b, nir_iand_imm(b, result, 1), 1));
   round_up = nir_ior(b, round_up, tie);
   result = nir_iadd(b, result, nir_b2i32(b, round_up));
   result = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc0), result);
   return nir_u2u16(b, result);
}

static nir_def *
fp8_to_f32(nir_builder *b, nir_def *x, unsigned format)
{
   nir_def *u = nir_u2u32(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   nir_def *normal, *subnorm, *is_sub, *is_nan, *res;
   if (format == 1 || format == 2) {
      normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 20), 120u << 23);
      unsigned save = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 512.0f);
      b->fp_math_ctrl = save;
      is_sub = nir_ult(b, mag, nir_imm_int(b, 0x08));
      if (format == 1) {
         is_nan = nir_ieq_imm(b, mag, 0x7f);
         res = nir_bcsel(b, is_sub, subnorm, normal);
      } else {
         nir_def *is_inf = nir_ieq_imm(b, mag, 0x78);
         is_nan = nir_ult(b, nir_imm_int(b, 0x78), mag);
         res = nir_bcsel(b, is_inf, nir_imm_int(b, 0x7f800000),
                         nir_bcsel(b, is_sub, subnorm, normal));
      }
   } else {
      normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 21), 112u << 23);
      unsigned save = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 65536.0f);
      b->fp_math_ctrl = save;
      is_sub = nir_ult(b, mag, nir_imm_int(b, 0x04));
      nir_def *is_inf = nir_ieq_imm(b, mag, 0x7c);
      is_nan = nir_ult(b, nir_imm_int(b, 0x7c), mag);
      res = nir_bcsel(b, is_inf, nir_imm_int(b, 0x7f800000),
                      nir_bcsel(b, is_sub, subnorm, normal));
   }
   return nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000),
                    nir_ior(b, res, sign));
}

static nir_def *
fp8e4m3fn_from_f32(nir_builder *b, nir_def *x)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(120u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 20), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0x7ffff), lsb), 20);

   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 141), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x3a800000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x3c800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                            nir_bcsel(b, is_sub, sub_mag, normal_mag));
   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   nir_def *is_over = nir_ult(b, nir_imm_int(b, 0x43e80000), abs_u);
   nir_def *nan_or_over = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7f),
                                    nir_ior(b, sign, nir_imm_int(b, 0x7f)));
   nir_def *packed = nir_ior(b, sign, mag);
   packed = nir_bcsel(b, nir_ior(b, is_nan, is_over), nan_or_over, packed);
   return nir_u2u8(b, packed);
}

static nir_def *
fp8e4m3_from_f32(nir_builder *b, nir_def *x)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(120u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 20), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0x7ffff), lsb), 20);

   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 141), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x3a800000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x3c800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                            nir_bcsel(b, is_sub, sub_mag, normal_mag));
   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x43780000));
   mag = nir_bcsel(b, is_over, nir_imm_int(b, 0x78), mag);
   nir_def *packed = nir_ior(b, sign, mag);
   packed = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7c), packed);
   return nir_u2u8(b, packed);
}

static nir_def *
fp8e5m2_from_f32(nir_builder *b, nir_def *x)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(112u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 21), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0xfffff), lsb), 21);

   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 134), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x37000000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x38800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                            nir_bcsel(b, is_sub, sub_mag, normal_mag));

   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x47700000));
   mag = nir_bcsel(b, is_over, nir_imm_int(b, 0x7c), mag);
   nir_def *packed = nir_ior(b, sign, mag);
   packed = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7e), packed);
   return nir_u2u8(b, packed);
}

static nir_def *
fp8_from_f32(nir_builder *b, nir_def *x, unsigned format)
{
   return format == 1 ? fp8e4m3fn_from_f32(b, x) :
          format == 2 ? fp8e4m3_from_f32(b, x) : fp8e5m2_from_f32(b, x);
}

/* Integer to bfloat16, rounded once. Widening through float32 would round
 * twice; at 2^24 + 65537 the first rounding lands on a bfloat16 midpoint and
 * the second chooses the wrong neighbour.
 */
static nir_def *
bf16_from_int(nir_builder *b, nir_def *x, bool src_signed)
{
   unsigned src_bits = x->bit_size;
   unsigned bits = src_bits == 64 ? 64 : 32;
   nir_def *sign = nir_imm_intN_t(b, 0, bits);
   nir_def *ax = x;
   if (src_signed) {
      nir_def *negative = nir_ilt_imm(b, x, 0);
      sign = nir_bcsel(b, negative, nir_imm_intN_t(b, 0x8000, bits), sign);
      ax = nir_iabs(b, x);
   }
   ax = bits == 64 ? nir_u2u64(b, ax) : nir_u2u32(b, ax);

   nir_def *zero = nir_ieq_imm(b, ax, 0);
   nir_def *msb = nir_bcsel(b, zero, nir_imm_int(b, 0), nir_ufind_msb(b, ax));
   nir_def *shift_right = nir_imax(b, nir_iadd_imm(b, msb, -7), nir_imm_int(b, 0));
   nir_def *shift_left = nir_isub(b, nir_imm_int(b, 7), msb);
   shift_left = nir_imax(b, shift_left, nir_imm_int(b, 0));

   nir_def *truncated = nir_ushr(b, ax, shift_right);
   nir_def *q = nir_ishl(b, truncated, shift_left);
   nir_def *remainder = nir_isub(b, ax, nir_ishl(b, truncated, shift_right));
   nir_def *half_shift = nir_imax(b, nir_iadd_imm(b, shift_right, -1), nir_imm_int(b, 0));
   nir_def *half = nir_ishl(b, nir_imm_intN_t(b, 1, bits), half_shift);
   nir_def *round_up = nir_ult(b, half, remainder);
   nir_def *tie = nir_iand(b, nir_ieq(b, remainder, half),
                           nir_ieq_imm(b, nir_iand_imm(b, truncated, 1), 1));
   round_up = nir_ior(b, round_up, tie);
   q = nir_iadd(b, q, nir_bcsel(b, round_up, nir_imm_intN_t(b, 1, bits),
                                nir_imm_intN_t(b, 0, bits)));

   nir_def *carry = nir_ieq_imm(b, q, 256);
   q = nir_bcsel(b, carry, nir_ushr_imm(b, q, 1), q);
   nir_def *msb_wide = bits == 64 ? nir_u2u64(b, msb) : nir_u2u32(b, msb);
   nir_def *exponent = nir_iadd(b, msb_wide,
                                nir_bcsel(b, carry, nir_imm_intN_t(b, 1, bits),
                                          nir_imm_intN_t(b, 0, bits)));
   exponent = nir_iadd_imm(b, exponent, 127);
   nir_def *out = nir_ior(b, sign,
                          nir_ior(b, nir_ishl_imm(b, exponent, 7),
                                  nir_iand_imm(b, q, 0x7f)));
   out = nir_bcsel(b, zero, nir_imm_intN_t(b, 0, bits), out);
   return nir_u2u16(b, out);
}

