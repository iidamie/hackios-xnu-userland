/* Built-in AA605 automatic-brightness configuration for CoreBrightness 23G90. */
#include <CoreFoundation/CoreFoundation.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <ptrauth.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern const void *_dyld_get_shared_cache_range(size_t *length);

typedef void (*notification_fn)(id, SEL, CFStringRef, CFTypeRef, id);
typedef CFTypeRef (*copy_property_fn)(id, SEL, CFStringRef);
typedef bool (*set_property_fn)(id, SEL, CFTypeRef, CFStringRef);
static notification_fn original_notification;
static Ivar built_in_ivar, ready_ivar, display_ivar, auto_ivar;
static SEL copy_display_property, set_auto_property, copy_als_setting;

static bool
read_flag(id object, Ivar flag)
{
	bool value;
	memcpy(&value, (const char *)object + ivar_getOffset(flag), sizeof(value));
	return value;
}

static void
seed_display_factor(id container, id aabc)
{
	id display = object_getIvar(container, display_ivar);
	if (!display) return;

	/* AABC can register after the initial display state was delivered. Seed
	 * this receiver before CoreBrightness reapplies DisplayBrightnessAuto. */
	CFStringRef key = CFSTR("DisplayBrightnessFactor");
	CFTypeRef factor = ((copy_property_fn)objc_msgSend)(display, copy_display_property, key);
	if (factor) {
		double scalar;
		if (CFGetTypeID(factor) == CFNumberGetTypeID() &&
		    CFNumberGetValue(factor, kCFNumberDoubleType, &scalar) &&
		    isfinite(scalar) && scalar >= 0.0 && scalar <= 1.0) {
			((set_property_fn)objc_msgSend)(aabc, set_auto_property, factor, key);
		}
		CFRelease(factor);
	}
}

static double
als_dim_duration(id aabc)
{
	CFTypeRef settings = ((copy_property_fn)objc_msgSend)(aabc, copy_als_setting,
	    CFSTR("ALSInternalSettings"));
	double duration = NAN;
	if (settings) {
		if (CFGetTypeID(settings) == CFDictionaryGetTypeID()) {
			CFTypeRef value = CFDictionaryGetValue(settings, CFSTR("ALSMaxDimDuration"));
			double seconds;
			if (value && CFGetTypeID(value) == CFNumberGetTypeID() &&
			    CFNumberGetValue(value, kCFNumberDoubleType, &seconds) && isfinite(seconds)) {
				duration = seconds;
			}
		}
		CFRelease(settings);
	}
	return duration;
}

static void
configure_als_dim_duration(id aabc)
{
	/* Keep an existing non-default profile. The native setter rebuilds the
	 * perceptual duration table and owns all subsequent fades and cancellation. */
	if (als_dim_duration(aabc) != 60.0) return;
	const double seconds = 16.0; /* environment-13, fitted to PLQ110 sequences 5–9. */
	CFNumberRef duration = CFNumberCreate(NULL, kCFNumberDoubleType, &seconds);
	if (!duration) return;
	const void *keys[] = { CFSTR("ALSMaxDimDuration") };
	const void *values[] = { duration };
	CFDictionaryRef settings = CFDictionaryCreate(NULL, keys, values, 1,
	    &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
	CFRelease(duration);
	if (!settings) return;
	((set_property_fn)objc_msgSend)(aabc, set_auto_property, settings, CFSTR("ALSInternalSettings"));
	CFRelease(settings);
	if (als_dim_duration(aabc) != seconds) {
		fprintf(stderr, "ace6-als: CoreBrightness did not apply the AA605 dim duration\n");
	}
}

static void
handle_notification(id container, SEL selector, CFStringRef key, CFTypeRef value, id from)
{
	const bool first_ready = key && CFEqual(key, CFSTR("ALSServiceReady")) && value &&
	    read_flag(container, built_in_ivar) && !read_flag(container, ready_ivar);
	if (first_ready) {
		id aabc = object_getIvar(container, auto_ivar);
		if (aabc) seed_display_factor(container, aabc);
	}
	original_notification(container, selector, key, value, from);
	if (first_ready && copy_als_setting && read_flag(container, ready_ivar)) {
		id aabc = object_getIvar(container, auto_ivar);
		if (aabc) configure_als_dim_duration(aabc);
	}
}

static bool
matches_method(Method method, uintptr_t address, const char *encoding)
{
	const char *type = method ? method_getTypeEncoding(method) : NULL;
	return type && !strcmp(type, encoding) &&
	    (uintptr_t)ptrauth_strip(method_getImplementation(method), ptrauth_key_function_pointer) == address;
}

static bool
matches_ivar(Ivar ivar, char type)
{
	const char *encoding = ivar ? ivar_getTypeEncoding(ivar) : NULL;
	return encoding && encoding[0] == type;
}

__attribute__((constructor)) static void
ace6_install_ambient_brightness(void)
{
	const char *process = getprogname();
	if (!process || strcmp(process, "backboardd") || access("/hakios/etc/ace6-environment", F_OK)) return;
	size_t cache_size;
	const void *cache = _dyld_get_shared_cache_range(&cache_size);
	if (!cache || cache_size <= 0x62627524) return;
	const uintptr_t slide = (uintptr_t)cache - 0x180000000ULL;
	Class container = objc_getClass("CBDisplayContaineriOS");
	Class display = objc_getClass("CBDisplayModuleiOS");
	Class aabc = objc_getClass("CBABModuleiOS");
	if (!container || !display || !aabc) return;

	Method notification = class_getInstanceMethod(container,
	    sel_registerName("handleNotificationForKey:withProperty:from:"));
	copy_display_property = sel_registerName("copyPropertyForKey:");
	set_auto_property = sel_registerName("setProperty:forKey:");
	SEL copy_settings = sel_registerName("copyPropertyInternalForKey:");
	if (!matches_method(notification, slide + 0x1e261d874ULL, "v40@0:8@16@24@32") ||
	    !matches_method(class_getInstanceMethod(display, copy_display_property),
	        slide + 0x1e26274ecULL, "@24@0:8@16") ||
	    !matches_method(class_getInstanceMethod(aabc, set_auto_property),
	        slide + 0x1e25ec60cULL, "B32@0:8@16@24") ||
	    !matches_method(class_getInstanceMethod(aabc, copy_settings),
	        slide + 0x1e26065f8ULL, "@24@0:8@16")) return;

	built_in_ivar = class_getInstanceVariable(container, "_builtIn");
	ready_ivar = class_getInstanceVariable(container, "_alsServiceReady");
	display_ivar = class_getInstanceVariable(container, "_displayControlModule");
	auto_ivar = class_getInstanceVariable(container, "_autoBrightnessModule");
	if (!matches_ivar(built_in_ivar, 'B') || !matches_ivar(ready_ivar, 'B') ||
	    !matches_ivar(display_ivar, '@') || !matches_ivar(auto_ivar, '@')) return;
	copy_als_setting = copy_settings;
	original_notification = (notification_fn)method_getImplementation(notification);
	method_setImplementation(notification, (IMP)handle_notification);
}
