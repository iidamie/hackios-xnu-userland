/* Copyright © 2026 Darwin on annibale contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * The arguments and return type of a [[stitchable]] function; included into
 * annibalemetal.m after annibalemetal_reflection.inc.
 *
 * -[_MTLFunctionInternal arguments] and -returnType of a function whose type is
 * MTLFunctionTypeVisible (5) are filled once, by -initializeStitchableFunctionMetadata
 * (Metal 23G90, 0x186245788): on the function's _functionQueue it sends
 * [[device compiler] reflectionWithFunction:self options:0x20000000 sync:YES
 * completionHandler:], a reflection-only compile, and sets
 * _stitchableFunctionMetadataInitialized. -compiler is the GPU driver's: _MTLDevice's own
 * answers nil (0x1861fb994), and so does this driver's device, so the message goes to nil,
 * the handler never runs, and the function reports no arguments and no return type.
 *
 * CoreImage reads both for every CIKL kernel. +[CIKernel kernelsWithString:] compiles the
 * kernel to a [[stitchable]] function (CIKernelLibrary, -newLibraryWithSource:) and merges
 * the function's argument list with its own parse of the kernel
 * (CIKernelReflection::consolidate, CoreImage 23G90 0x19e01d09c), which copies the
 * kernel's arguments into the function's array and faults writing through the empty one.
 * The Photos wallpaper extension (PhotoImaging's hue/chroma analysis) died there on every
 * photo picked.
 *
 * The module holds what that compile would have reported: air.stitching_info lists the
 * return type and each argument with its Metal type (air_function_reflection.c). This
 * builds the objects Metal's own reader builds for a function's public arguments
 * (readFunctionPublicOrPrivateMetadata, 0x1860f6c80): one MTLBindingInternal per argument
 * with binding type 18, access 0, index 0, active and array length 1, carrying the type
 * description; and the type description of the return value. Struct types keep their
 * Metal name (coreimage::Sampler, coreimage::Destination): CoreImage tells its own
 * argument kinds apart by it.
 *
 * Replaced for every _MTLFunctionInternal of the process, as the argument encoder is
 * (annibalemetal_compute_argencoder.inc): the implementation it replaces fills nothing on
 * this device, so nothing is lost. A function whose module cannot be read keeps the empty
 * answer it had.
 */

/* The binding type Metal's reader gives a function's arguments (0x1860f7798); private. */
#define RW_BINDING_TYPE_FUNCTION_ARGUMENT 18

static Ivar rw_stitchable_initialized;
static Ivar rw_function_queue;

/* A type description for an argument or a return value: what rw_reflection_type makes for
 * structs, arrays, textures and pointers, and Metal's plain MTLType for the rest
 * (scalars, vectors, matrices, samplers), as its reader makes them (0x18623ce50). */
static id
rw_function_type(const struct rwa_reflection_type *type, NSString **why)
{
	id result = rw_reflection_type(type, why);

	if (result != nil || *why != nil) {
		return result;
	}
	result = rw_reflection_alloc("MTLTypeInternal", sel_getUid("initWithDataType:"), why);
	return result ? ((id (*)(id, SEL, NSUInteger))objc_msgSend)(
				result, sel_getUid("initWithDataType:"), type->data_type)
		      : nil;
}

static NSArray *
rw_function_arguments(const struct rwa_function_reflection *r, NSString **why)
{
	SEL init = sel_getUid("initWithName:type:access:index:active:arrayLength:typeDescription:");
	NSMutableArray *arguments = [NSMutableArray arrayWithCapacity:r->argument_count];

	for (unsigned i = 0; i < r->argument_count; i++) {
		NSString *name = rw_reflection_name(r->argument_names[i], why);
		id type = name ? rw_function_type(r->argument_types[i], why) : nil;
		id binding = type ? rw_reflection_alloc("MTLBindingInternal", init, why) : nil;

		if (binding != nil) {
			binding = ((id (*)(id, SEL, NSString *, NSUInteger, NSUInteger, NSUInteger,
					   BOOL, NSUInteger, id))objc_msgSend)(
			    binding, init, name, RW_BINDING_TYPE_FUNCTION_ARGUMENT, 0, 0, YES, 1, type);
		}
		[type release];
		if (binding == nil) {
			if (*why == nil) {
				*why = [NSString stringWithFormat:@"Metal could not construct argument %u", i];
			}
			return nil;
		}
		[arguments addObject:binding];
		[binding release];
	}
	return arguments;
}

static void
rw_function_fill_stitchable(id self)
{
	NSData *module = [self respondsToSelector:sel_getUid("bitcodeData")]
	    ? ((id (*)(id, SEL))objc_msgSend)(self, sel_getUid("bitcodeData")) : nil;
	NSString *name = [self name];
	struct rwa_function_reflection *r = NULL;
	NSString *why = nil;
	char reason[256] = "";

	if (!mesa_available() || mesa.function_get_reflection == NULL ||
	    mesa.function_reflection_destroy == NULL) {
		RW_ONCE("[[stitchable]] functions report no arguments: libannibaleair has no "
			"rwa_function_get_reflection\n");
		return;
	}
	if (module == nil || name == nil ||
	    mesa.function_get_reflection(module.bytes, module.length, name.UTF8String, &r,
					 reason, sizeof(reason)) != 0) {
		rw_print("stitchable %s: no arguments: %s\n", name ? name.UTF8String : "(unnamed)",
			 module ? reason : "the function has no bitcodeData");
		return;
	}
	NSArray *arguments = rw_function_arguments(r, &why);
	id ret = r->return_type && arguments ? rw_function_type(r->return_type, &why) : nil;

	if (arguments != nil && why == nil) {
		((void (*)(id, SEL, id))objc_msgSend)(self, sel_getUid("setArguments:"), arguments);
		if (ret != nil) {
			((void (*)(id, SEL, id))objc_msgSend)(self, sel_getUid("setReturnType:"), ret);
		}
	} else {
		rw_print("stitchable %s: no arguments: %s\n", name.UTF8String,
			 why ? why.UTF8String : "unknown");
	}
	[ret release];
	mesa.function_reflection_destroy(r);
}

/* The replacement: the same queue and the same flag as Metal's, so the getters (which
 * check the flag first) and a concurrent first caller see one fill. */
static void
rw_function_initialize_stitchable(id self, SEL cmd)
{
	dispatch_queue_t queue = object_getIvar(self, rw_function_queue);
	BOOL *done = (BOOL *)((char *)self + ivar_getOffset(rw_stitchable_initialized));

	(void)cmd;
	if (queue == nil) {
		return;
	}
	dispatch_sync(queue, ^{
		if (!*done) {
			@autoreleasepool {
				rw_function_fill_stitchable(self);
			}
			*done = YES;
		}
	});
}

/* Installed once per process, beside ensure_function_encoder. Every piece is looked up by
 * name and checked, so a Metal without one of them keeps its own behaviour. */
static void
ensure_function_reflection(void)
{
	static BOOL installed;
	Class fn = objc_lookUpClass("_MTLFunctionInternal");
	SEL sel = sel_getUid("initializeStitchableFunctionMetadata");

	if (installed || fn == Nil) {
		return;
	}
	installed = YES;
	rw_stitchable_initialized = class_getInstanceVariable(fn, "_stitchableFunctionMetadataInitialized");
	rw_function_queue = class_getInstanceVariable(fn, "_functionQueue");
	if (rw_stitchable_initialized == NULL || rw_function_queue == NULL ||
	    class_getInstanceMethod(fn, sel) == NULL ||
	    class_getInstanceMethod(fn, sel_getUid("setArguments:")) == NULL ||
	    class_getInstanceMethod(fn, sel_getUid("setReturnType:")) == NULL) {
		rw_print("_MTLFunctionInternal lacks the stitchable metadata ivars or setters; "
			 "[[stitchable]] functions keep Metal's own reflection\n");
		return;
	}
	class_replaceMethod(fn, sel, (IMP)rw_function_initialize_stitchable, "v@:");
}
