/* 23G90 SpringBoard main display. Let ScreenshotServices own preview and saving. */
#include <CoreGraphics/CGGeometry.h>

static id (*ace6_screenshot_capture)(id, SEL);

static IOSurfaceRef
ace6_snapshot_surface(int width, int height)
{
	/* A830 imports linear render targets at a pitch of whole 64-byte units. */
	int stride = (width * 4 + 63) & ~63;
	int values[] = { width, height, 4, stride, 'BGRA' };
	const CFStringRef keys[] = { kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement,
	    kIOSurfaceBytesPerRow, kIOSurfacePixelFormat };
	CFMutableDictionaryRef props = CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
	    &kCFTypeDictionaryValueCallBacks);
	if (!props) {
		return NULL;
	}
	for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
		CFNumberRef number = CFNumberCreate(NULL, kCFNumberIntType, &values[i]);
		if (!number) {
			CFRelease(props);
			return NULL;
		}
		CFDictionarySetValue(props, keys[i], number);
		CFRelease(number);
	}
	IOSurfaceRef surface = IOSurfaceCreate(props);
	CFRelease(props);
	return surface;
}

static id
ace6_capture_main_screen(id self, SEL cmd)
{
	id image = ace6_screenshot_capture(self, cmd);
	if (image) {
		return image;
	}
	typedef bool (*RenderDisplay)(mach_port_t, CFStringRef, IOSurfaceRef, int, int);
	RenderDisplay render = (RenderDisplay)dlsym(RTLD_DEFAULT, "CARenderServerRenderDisplay");
	Class imageClass = objc_getClass("UIImage");
	SEL init = sel_registerName("_initWithIOSurface:scale:orientation:");
	id (*send)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
	id screen = send((id)objc_getClass("UIScreen"), sel_registerName("mainScreen"));
	if (!screen || !render || !class_getInstanceMethod(imageClass, init)) {
		return nil;
	}
	CGRect bounds = ((CGRect (*)(id, SEL))objc_msgSend)(screen, sel_registerName("nativeBounds"));
	double scale = ((double (*)(id, SEL))objc_msgSend)(screen, sel_registerName("nativeScale"));
	if (!(bounds.size.width >= 1 && bounds.size.width <= 8192 &&
	    bounds.size.height >= 1 && bounds.size.height <= 8192 && scale > 0)) {
		return nil;
	}
	IOSurfaceRef surface = ace6_snapshot_surface((int)bounds.size.width, (int)bounds.size.height);
	if (!surface) {
		return nil;
	}
	if (render(MACH_PORT_NULL, CFSTR("LCD"), surface, 0, 0)) {
		id allocated = send((id)imageClass, sel_registerName("alloc"));
		image = ((id (*)(id, SEL, IOSurfaceRef, double, long))objc_msgSend)(allocated, init, surface, scale, 0);
		image = send(image, sel_registerName("autorelease"));
	}
	say("ace6-screenshot: aligned render %zux%zu stride=%zu result=%s\n",
	    IOSurfaceGetWidth(surface), IOSurfaceGetHeight(surface), IOSurfaceGetBytesPerRow(surface),
	    image ? object_getClassName(image) : "nil");
	CFRelease(surface);
	return image;
}

static void
ace6_install_screenshot(void)
{
	swizzle("SSMainScreenSnapshotter", "takeScreenshot", (IMP)ace6_capture_main_screen,
	    (IMP *)&ace6_screenshot_capture);
}
