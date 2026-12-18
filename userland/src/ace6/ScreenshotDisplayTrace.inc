/* Included by the diagnostic os_log bridge. Query the registered backboardd displays. */
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <objc/message.h>
#include <objc/runtime.h>

static id
ace6_display_object(id receiver, const char *selector)
{
	if (!receiver) {
		return nil;
	}
	SEL sel = sel_registerName(selector);
	Method method = class_getInstanceMethod(object_getClass(receiver), sel);
	char type[8];
	if (!method || method_getNumberOfArguments(method) != 2) {
		return nil;
	}
	method_getReturnType(method, type, sizeof(type));
	if (type[0] != '@') {
		return nil;
	}
	return ((id (*)(id, SEL))objc_msgSend)(receiver, sel);
}

__attribute__((constructor))
static void
ace6_trace_display_registry(void)
{
	if (strcmp(getprogname(), "backboardd") != 0) {
		return;
	}
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 40 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
		id server = ace6_display_object((id)objc_getClass("CAWindowServer"), "serverIfRunning");
		CFTypeRef displays = (CFTypeRef)ace6_display_object(server, "displays");
		if (!displays || CFGetTypeID(displays) != CFArrayGetTypeID()) {
			say("display registry unavailable");
			return;
		}
		CFIndex count = CFArrayGetCount(displays);
		for (CFIndex i = 0; i < count && i < 4; i++) {
			id display = (id)CFArrayGetValueAtIndex(displays, i);
			CFStringRef description = CFStringCreateWithFormat(kCFAllocatorDefault, NULL,
			    CFSTR("registered display name=%@ uniqueId=%@ systemIdentifiers=%@"),
			    ace6_display_object(display, "name"), ace6_display_object(display, "uniqueId"),
			    ace6_display_object(display, "systemIdentifiers"));
			char output[320];
			if (description && CFStringGetCString(description, output, sizeof(output), kCFStringEncodingUTF8)) {
				say(output);
			}
			if (description) {
				CFRelease(description);
			}
		}
	});
}
