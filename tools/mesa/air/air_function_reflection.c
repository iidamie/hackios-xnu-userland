/* Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 */

/* Reflection of an air.visible function -- [[stitchable]] or [[visible]] --
 * read from the module's own air.stitching_info.
 *
 * On iOS the arguments and return type of such a function come from a
 * reflection-only compile through -[MTLDevice compiler]
 * (-[_MTLFunctionInternal initializeStitchableFunctionMetadata], Metal 23G90),
 * and the compiler is the GPU driver's. CoreImage compiles every CIKL kernel to
 * a [[stitchable]] function and reads that reflection before it builds the
 * kernel (+[CIKernel kernelsWithString:andCIKernelLibrary:messageLog:]). This
 * port's device has no compiler, so the Metal driver answers from the module.
 *
 * air.stitching_info holds the return value's air.stitching_type (null for a
 * void function) and then one air.stitching_argument per parameter, in order.
 * Each stitching type names the type the Metal frontend wrote:
 *
 *   !{"air.float_type", i32 size, i32 align, attrs}  (half, int, uint, short,
 *                                                     ushort, char, uchar,
 *                                                     long, ulong, bool alike)
 *   !{"air.vector_type", i32 size, i32 align, attrs, !scalar, i32 count}
 *   !{"air.matrix_type", i32 size, i32 align, attrs, !scalar, i32 columns, i32 rows}
 *   !{"air.array_type", i32 size, i32 align, attrs, !element, i32 length}
 *   !{"air.struct_type", i32 size, i32 align, attrs, !"name", !{fields}}
 *   !{"air.record_field", i32 offset, i32 size, !type, !"name", null}
 *   !{"air.pointer_type", i32 size, i32 align, attrs, !pointee}  (and
 *     air.lvalue_reference_type; the pointee's attrs carry air.address_space)
 *   !{"air.sampler_type", i32 size, i32 align, attrs}
 *   !{"air.texture_2d_type", i32 size, i32 align, attrs, !scalar, !"access"}
 *     (the other texture and depth kinds alike)
 *
 * The grammar was read from CoreImage's stitchable libraries and from a probe
 * function compiled with Xcode's metal for each kind; matrix operands are
 * columns then rows (float2x3 is 2, 3).
 */

#include "air_reflection.h"

#include <limits.h>
#include <stdarg.h>
#include <string.h>

#include "util/macros.h"
#include "util/ralloc.h"

#define MAX_TYPE_DEPTH 16

struct function_ctx {
   void *mem_ctx;
   const char *error;
};

static bool
function_error(struct function_ctx *c, const char *fmt, ...)
{
   if (!c->error) {
      va_list ap;
      va_start(ap, fmt);
      c->error = ralloc_vasprintf(c->mem_ctx, fmt, ap);
      va_end(ap);
   }
   return false;
}

static const char *
op_string(const struct air_md *md, unsigned i)
{
   return md && md->kind == AIR_MD_NODE && i < md->num_ops ? air_md_string(md->ops[i]) : NULL;
}

static const struct air_md *
op_node(const struct air_md *md, unsigned i)
{
   const struct air_md *op = md && md->kind == AIR_MD_NODE && i < md->num_ops ? md->ops[i] : NULL;
   return op && op->kind == AIR_MD_NODE ? op : NULL;
}

static bool
op_uint(const struct air_md *md, unsigned i, unsigned *out)
{
   uint64_t value;
   if (!md || md->kind != AIR_MD_NODE || i >= md->num_ops || !md->ops[i] ||
       md->ops[i]->kind != AIR_MD_VALUE || !air_const_uint(md->ops[i]->value, &value) ||
       value > UINT_MAX)
      return false;
   *out = value;
   return true;
}

/* MTLDataType of each scalar, and the name Metal gives it */
static const struct {
   const char *kind;
   const char *name;
   unsigned data_type;
} scalars[] = {
   { "air.float_type", "float", 3 },   { "air.half_type", "half", 16 },
   { "air.int_type", "int", 29 },      { "air.uint_type", "uint", 33 },
   { "air.short_type", "short", 37 },  { "air.ushort_type", "ushort", 41 },
   { "air.char_type", "char", 45 },    { "air.uchar_type", "uchar", 49 },
   { "air.bool_type", "bool", 53 },    { "air.long_type", "long", 81 },
   { "air.ulong_type", "ulong", 85 },
};

/* MTLTextureType of each texture kind; the depth kinds also set depth_texture */
static const struct {
   const char *kind;
   unsigned texture_type;
   bool depth;
} textures[] = {
   { "air.texture_1d_type", 0, false },          { "air.texture_1d_array_type", 1, false },
   { "air.texture_2d_type", 2, false },          { "air.texture_2d_array_type", 3, false },
   { "air.texture_2d_ms_type", 4, false },       { "air.texture_cube_type", 5, false },
   { "air.texture_cube_array_type", 6, false },  { "air.texture_3d_type", 7, false },
   { "air.texture_2d_ms_array_type", 8, false }, { "air.texture_buffer_type", 9, false },
   { "air.depth_2d_type", 2, true },             { "air.depth_2d_array_type", 3, true },
   { "air.depth_2d_ms_type", 4, true },          { "air.depth_cube_type", 5, true },
   { "air.depth_cube_array_type", 6, true },     { "air.depth_2d_ms_array_type", 8, true },
};

/* the address space an attrs list (operand 3 of a type) names, or ~0u */
static unsigned
address_space(const struct air_md *type)
{
   const struct air_md *attrs = op_node(type, 3);
   for (unsigned i = 0; i < (attrs ? attrs->num_ops : 0); i++) {
      const struct air_md *a = op_node(attrs, i);
      unsigned space;
      if (a && op_string(a, 0) && !strcmp(op_string(a, 0), "air.address_space") &&
          op_uint(a, 1, &space))
         return space;
   }
   return ~0u;
}

static struct rwa_reflection_type *
reflect(struct function_ctx *c, const struct air_md *node, unsigned depth);

static struct rwa_reflection_type *
reflect_struct(struct function_ctx *c, const struct air_md *node,
               struct rwa_reflection_type *out, unsigned depth)
{
   const char *name = op_string(node, 4);
   const struct air_md *fields = op_node(node, 5);
   if (!name || !fields) {
      function_error(c, "reflection: an air.struct_type has no name or no field list");
      return NULL;
   }
   struct rwa_reflection_member *members =
      rzalloc_array(c->mem_ctx, struct rwa_reflection_member, MAX2(fields->num_ops, 1));
   for (unsigned i = 0; i < fields->num_ops; i++) {
      const struct air_md *field = op_node(fields, i);
      const char *kind = op_string(field, 0);
      const char *field_name = op_string(field, 4);
      unsigned offset;
      if (!kind || strcmp(kind, "air.record_field") || !op_uint(field, 1, &offset) ||
          !field_name) {
         function_error(c, "reflection: field %u of %s is not an air.record_field", i, name);
         return NULL;
      }
      members[i] = (struct rwa_reflection_member) {
         .name = ralloc_strdup(c->mem_ctx, field_name),
         .offset = offset,
         .type = reflect(c, op_node(field, 3), depth + 1),
      };
      if (!members[i].type)
         return NULL;
   }
   out->data_type = 1; /* MTLDataTypeStruct */
   out->name = ralloc_strdup(c->mem_ctx, name);
   out->member_count = fields->num_ops;
   out->members = members;
   return out;
}

static struct rwa_reflection_type *
reflect(struct function_ctx *c, const struct air_md *node, unsigned depth)
{
   const char *kind = op_string(node, 0);
   unsigned size, align;
   if (depth > MAX_TYPE_DEPTH) {
      function_error(c, "reflection: a type nests more than %u deep", MAX_TYPE_DEPTH);
      return NULL;
   }
   if (!kind || !op_uint(node, 1, &size) || !op_uint(node, 2, &align)) {
      function_error(c, "reflection: a stitching type has no kind, size or alignment");
      return NULL;
   }
   struct rwa_reflection_type *out = rzalloc(c->mem_ctx, struct rwa_reflection_type);
   out->data_size = size;
   out->alignment = align;

   for (unsigned i = 0; i < ARRAY_SIZE(scalars); i++) {
      if (!strcmp(kind, scalars[i].kind)) {
         out->data_type = scalars[i].data_type;
         out->name = scalars[i].name;
         return out;
      }
   }
   if (!strcmp(kind, "air.vector_type") || !strcmp(kind, "air.matrix_type")) {
      bool matrix = kind[4] == 'm';
      const struct rwa_reflection_type *scalar = reflect(c, op_node(node, 4), depth + 1);
      unsigned a, b = 0;
      if (!scalar || !op_uint(node, 5, &a) || (matrix && !op_uint(node, 6, &b)))
         return scalar ? (function_error(c, "reflection: %s has no element count", kind), NULL) : NULL;
      if (a < 2 || a > 4 || (matrix && (b < 2 || b > 4)) || scalar->member_count ||
          scalar->data_type == 1 || (matrix && scalar->data_type != 3 && scalar->data_type != 16)) {
         function_error(c, "reflection: %s of %s by %u is not a Metal vector or matrix",
                        kind, scalar->name ? scalar->name : "?", a);
         return NULL;
      }
      /* Float2x2 is Float + 4; columns step by 3 and rows by 1, as in MTLDataType */
      out->data_type = matrix ? scalar->data_type + 4 + (a - 2) * 3 + (b - 2)
                              : scalar->data_type + a - 1;
      out->name = matrix ? ralloc_asprintf(c->mem_ctx, "%s%ux%u", scalar->name, a, b)
                         : ralloc_asprintf(c->mem_ctx, "%s%u", scalar->name, a);
      return out;
   }
   if (!strcmp(kind, "air.array_type")) {
      unsigned length;
      out->element = reflect(c, op_node(node, 4), depth + 1);
      if (!out->element)
         return NULL;
      if (!op_uint(node, 5, &length) || !length) {
         function_error(c, "reflection: an air.array_type has no length");
         return NULL;
      }
      out->data_type = 2; /* MTLDataTypeArray */
      out->array_length = length;
      out->array_stride = size / length;
      return out;
   }
   if (!strcmp(kind, "air.struct_type"))
      return reflect_struct(c, node, out, depth);
   if (!strcmp(kind, "air.pointer_type") || !strcmp(kind, "air.lvalue_reference_type")) {
      const struct air_md *pointee = op_node(node, 4);
      out->element = reflect(c, pointee, depth + 1);
      if (!out->element)
         return NULL;
      unsigned space = address_space(pointee);
      out->data_type = 60; /* MTLDataTypePointer */
      out->constant_buffer = space == 2;
      out->access = space == 2 ? 0 : 1; /* MTLBindingAccessReadOnly or ReadWrite */
      return out;
   }
   if (!strcmp(kind, "air.sampler_type")) {
      out->data_type = 59; /* MTLDataTypeSampler */
      return out;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(textures); i++) {
      if (strcmp(kind, textures[i].kind))
         continue;
      const struct rwa_reflection_type *scalar = reflect(c, op_node(node, 4), depth + 1);
      const char *access = op_string(node, 5);
      if (!scalar || !access)
         return scalar ? (function_error(c, "reflection: %s has no access", kind), NULL) : NULL;
      out->data_type = 58; /* MTLDataTypeTexture */
      out->texture_type = textures[i].texture_type;
      out->depth_texture = textures[i].depth;
      out->texture_data_type = scalar->data_type;
      /* MTLBindingAccess: sample and read are read-only */
      out->access = !strcmp(access, "read_write") ? 1 : !strcmp(access, "write") ? 2 : 0;
      return out;
   }
   function_error(c, "reflection: %s is not a type this reader knows", kind);
   return NULL;
}

/* The type a stitching_type or stitching_argument node carries */
static const struct air_md *
stitching_type(const struct air_md *node, const char *expect)
{
   const char *kind = op_string(node, 0);
   if (!kind || strcmp(kind, expect))
      return NULL;
   if (!strcmp(expect, "air.stitching_argument"))
      return stitching_type(op_node(node, 1), "air.stitching_type");
   return op_node(node, 1);
}

static const struct air_md *
find_stitching_info(const struct air_module *m, const char *name)
{
   for (unsigned i = 0; i < m->num_named_md; i++) {
      if (strcmp(m->named_md[i].name, "air.visible"))
         continue;
      for (unsigned k = 0; k < m->named_md[i].num_ops; k++) {
         const struct air_md *e = m->named_md[i].ops[k];
         if (!e || e->kind != AIR_MD_NODE || e->num_ops < 1 || !e->ops[0] ||
             e->ops[0]->kind != AIR_MD_VALUE || e->ops[0]->value->kind != AIR_VALUE_FUNCTION)
            continue;
         const struct air_function *fn = (const struct air_function *)e->ops[0]->value;
         if (strcmp(name, fn->base.name ? fn->base.name : ""))
            continue;
         for (unsigned j = 1; j < e->num_ops; j++) {
            const char *kind = op_string(op_node(e, j), 0);
            if (kind && !strcmp(kind, "air.stitching_info"))
               return op_node(e, j);
         }
      }
   }
   return NULL;
}

struct rwa_function_reflection *
air_function_reflect(void *mem_ctx, const void *bitcode, size_t size, const char *name,
                     const char **error)
{
   struct function_ctx c = { .mem_ctx = mem_ctx };
   struct rwa_function_reflection *out = NULL;
   void *scratch = ralloc_context(NULL);
   const char *read_error = NULL;
   const struct air_module *m = bitcode && size >= 4 && name
      ? air_module_read(scratch, bitcode, size, &read_error) : NULL;
   const struct air_md *info = m ? find_stitching_info(m, name) : NULL;

   if (!m) {
      function_error(&c, "reflection: %s", read_error ? read_error : "no bitcode or no name");
   } else if (!info) {
      function_error(&c, "reflection: %s has no air.visible entry with air.stitching_info", name);
   } else {
      out = rzalloc(mem_ctx, struct rwa_function_reflection);
      /* operand 1 is the return type's stitching_type, or null for void */
      if (op_node(info, 1)) {
         const struct air_md *ret = stitching_type(op_node(info, 1), "air.stitching_type");
         out->return_type = ret ? reflect(&c, ret, 0) : NULL;
         if (!out->return_type)
            function_error(&c, "reflection: the return value of %s has no stitching type", name);
      }
      unsigned count = info->num_ops > 2 ? info->num_ops - 2 : 0;
      const char **names = rzalloc_array(mem_ctx, const char *, MAX2(count, 1));
      const struct rwa_reflection_type **types =
         rzalloc_array(mem_ctx, const struct rwa_reflection_type *, MAX2(count, 1));
      for (unsigned i = 0; i < count && !c.error; i++) {
         const struct air_md *arg = op_node(info, i + 2);
         const struct air_md *type = stitching_type(arg, "air.stitching_argument");
         const char *arg_name = op_string(arg, 2);
         if (!type || !arg_name) {
            function_error(&c, "reflection: argument %u of %s is not an air.stitching_argument",
                           i, name);
            break;
         }
         names[i] = ralloc_strdup(mem_ctx, arg_name);
         types[i] = reflect(&c, type, 0);
      }
      out->argument_count = count;
      out->argument_names = names;
      out->argument_types = types;
   }
   ralloc_free(scratch);
   if (c.error) {
      if (error)
         *error = c.error;
      return NULL;
   }
   if (error)
      *error = NULL;
   return out;
}
