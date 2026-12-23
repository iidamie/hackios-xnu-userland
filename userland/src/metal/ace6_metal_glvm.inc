/*
 * OpenGL shader modules, decoded with the decoder iOS already ships.
 *
 * GLD does not hand this driver LLVM bitcode for a GLSL shader. -[_MTLFunction
 * bitcodeData] then carries the compiler stream of libGLProgrammability: on this
 * system a little-endian dword 3, an opcode count, and one byte per LLVM builder
 * operation. oglCodeGenServiceGenerateIR in OpenGLES.framework's libGLVMPlugin is
 * the decoder Apple put beside that format, and libLLVM's writer turns the module
 * it makes back into ordinary bitcode -- the form the compiler library already
 * reads. The decoding chain and validation boundary are recorded in the top-level
 * G40 analysis.
 *
 * This uses the system decoder rather than copying its opcode table into the
 * compiler library. The stream is versioned by its first dword and the opcode
 * table is LLVM's own builder API; reproducing those hundred-plus cases here
 * would make a second decoder to keep aligned with exactly the system that ships
 * the first one. Only tag 3 is intercepted. Real bitcode, wrapped or raw, keeps
 * going unchanged.
 */

typedef void *(*rw_glvm_void_fn)(void);
typedef void (*rw_glvm_dispose_fn)(void *);
typedef void *(*rw_glvm_generate_fn)(void *, const void *, size_t);
typedef void *(*rw_glvm_write_fn)(void *);
typedef const void *(*rw_glvm_bytes_fn)(void *);
typedef size_t (*rw_glvm_size_fn)(void *);

struct rw_glvm_api {
	void *llvm, *plugin;
	rw_glvm_void_fn context_create;
	rw_glvm_dispose_fn context_dispose;
	rw_glvm_dispose_fn dispose_module;
	rw_glvm_generate_fn generate_ir;
	rw_glvm_write_fn write_bitcode;
	rw_glvm_bytes_fn buffer_start;
	rw_glvm_size_fn buffer_size;
	rw_glvm_dispose_fn dispose_buffer;
	bool ready;
};

static struct rw_glvm_api rw_glvm;

static bool
rw_glvm_open(void)
{
	static dispatch_once_t once;

	dispatch_once(&once, ^{
		rw_glvm.llvm = dlopen("/usr/lib/libLLVM.dylib", RTLD_NOW | RTLD_LOCAL);
		rw_glvm.plugin = dlopen("/System/Library/Frameworks/OpenGLES.framework/libGLVMPlugin.dylib",
		                        RTLD_NOW | RTLD_LOCAL);
		if (rw_glvm.llvm == NULL || rw_glvm.plugin == NULL) {
			return;
		}
		*(void **)&rw_glvm.context_create = dlsym(rw_glvm.llvm, "LLVMContextCreate");
		*(void **)&rw_glvm.context_dispose = dlsym(rw_glvm.llvm, "LLVMContextDispose");
		*(void **)&rw_glvm.dispose_module = dlsym(rw_glvm.llvm, "LLVMDisposeModule");
		*(void **)&rw_glvm.generate_ir = dlsym(rw_glvm.plugin, "oglCodeGenServiceGenerateIR");
		*(void **)&rw_glvm.write_bitcode = dlsym(rw_glvm.llvm, "LLVMWriteBitcodeToMemoryBuffer");
		*(void **)&rw_glvm.buffer_start = dlsym(rw_glvm.llvm, "LLVMGetBufferStart");
		*(void **)&rw_glvm.buffer_size = dlsym(rw_glvm.llvm, "LLVMGetBufferSize");
		*(void **)&rw_glvm.dispose_buffer = dlsym(rw_glvm.llvm, "LLVMDisposeMemoryBuffer");
		rw_glvm.ready = rw_glvm.context_create != NULL && rw_glvm.context_dispose != NULL &&
		    rw_glvm.dispose_module != NULL && rw_glvm.generate_ir != NULL &&
		    rw_glvm.write_bitcode != NULL && rw_glvm.buffer_start != NULL &&
		    rw_glvm.buffer_size != NULL && rw_glvm.dispose_buffer != NULL;
	});
	return rw_glvm.ready;
}

/* Return AIR unchanged unless it is the tag-3 GLSL compiler stream. nil is a
 * failure to decode that stream, with WHY naming which half failed; callers fail
 * the pipeline rather than passing the undecoded stream down to be misread as a
 * damaged LLVM module. */
static NSData *
rw_glvm_air(NSData *air, char *why, size_t why_size)
{
	const unsigned char *bytes;
	size_t size;
	uint32_t tag;
	void *context = NULL, *module = NULL, *buffer = NULL;
	NSData *decoded = nil;

	if (air == nil) {
		return nil;
	}
	bytes = [air bytes];
	size = [air length];
	if (size < sizeof(tag)) {
		return air;
	}
	memcpy(&tag, bytes, sizeof(tag));
	if (tag != 3) {
		return air;
	}
	if (!rw_glvm_open()) {
		snprintf(why, why_size, "the GL shader stream could not be decoded: this system's "
			 "libGLVMPlugin or libLLVM is unavailable");
		return nil;
	}

	context = rw_glvm.context_create();
	if (context == NULL) {
		snprintf(why, why_size, "the GL shader stream could not be decoded: LLVM made no context");
		return nil;
	}
	module = rw_glvm.generate_ir(context, bytes, size);
	if (module == NULL) {
		snprintf(why, why_size, "the GL shader stream could not be decoded: "
			 "oglCodeGenServiceGenerateIR returned no module");
		goto out;
	}
	buffer = rw_glvm.write_bitcode(module);
	if (buffer == NULL || rw_glvm.buffer_start(buffer) == NULL || rw_glvm.buffer_size(buffer) == 0) {
		snprintf(why, why_size, "the GL shader stream decoded but LLVM would not write it "
			 "back as bitcode");
		goto out;
	}
	decoded = [NSData dataWithBytes:rw_glvm.buffer_start(buffer)
	                         length:rw_glvm.buffer_size(buffer)];
	if (decoded == nil) {
		snprintf(why, why_size, "out of memory copying a decoded GL shader module");
	}

out:
	if (buffer != NULL) {
		rw_glvm.dispose_buffer(buffer);
	}
	if (module != NULL) {
		rw_glvm.dispose_module(module);
	}
	rw_glvm.context_dispose(context);
	return decoded;
}
