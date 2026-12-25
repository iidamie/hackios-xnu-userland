#!/usr/bin/env python3
"""Exercise the production AA605 registration callback with mocked native modules."""
from pathlib import Path
import subprocess
import tempfile


FIXTURE = r'''
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef void *id;
typedef const char *SEL;
typedef const char *CFStringRef;
typedef const void *CFTypeRef;
typedef CFTypeRef CFNumberRef;
typedef CFTypeRef CFDictionaryRef;
typedef size_t Ivar;
typedef void (*notification_fn)(id, SEL, CFStringRef, CFTypeRef, id);
struct display_container { bool built_in, ready; id display, aabc; };
static struct display_container container;
static int display, aabc, sender, current_settings, request, wrong_type;
static int kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks;
static const Ivar built_in_ivar = offsetof(struct display_container, built_in);
static const Ivar ready_ivar = offsetof(struct display_container, ready);
static const Ivar display_ivar = offsetof(struct display_container, display);
static const Ivar auto_ivar = offsetof(struct display_container, aabc);
static const SEL copy_display_property = "display";
static const SEL set_auto_property = "set";
static SEL copy_als_setting = "settings";
static double factor, default_duration, requested;
static unsigned factor_reads, factor_writes, reads, writes, notifications, released;
static bool missing_factor, invalid_factor, missing_settings, reject, no_allocation, no_ready;
#define CFSTR(value) value
#define kCFNumberDoubleType 1

static bool CFEqual(CFStringRef a, CFStringRef b) { return !strcmp(a, b); }
static size_t ivar_getOffset(Ivar field) { return field; }
static id object_getIvar(id object, Ivar field) {
    id value;
    memcpy(&value, (char *)object + field, sizeof(value));
    return value;
}
static unsigned CFNumberGetTypeID(void) { return 1; }
static unsigned CFDictionaryGetTypeID(void) { return 2; }
static unsigned CFGetTypeID(CFTypeRef value) {
    if (value == &current_settings) return CFDictionaryGetTypeID();
    return value == &wrong_type ? 3 : CFNumberGetTypeID();
}
static bool CFNumberGetValue(CFTypeRef value, int type, double *out) {
    assert(type == kCFNumberDoubleType && (value == &factor || value == &default_duration));
    *out = *(const double *)value;
    return true;
}
static CFNumberRef CFNumberCreate(id allocator, int type, const double *value) {
    assert(!allocator && type == kCFNumberDoubleType);
    if (no_allocation) return NULL;
    requested = *value;
    return &requested;
}
static CFTypeRef CFDictionaryGetValue(CFDictionaryRef dict, CFStringRef key) {
    assert(dict == &current_settings && CFEqual(key, "ALSMaxDimDuration"));
    return &default_duration;
}
static CFDictionaryRef CFDictionaryCreate(id allocator, const void *const *keys,
        const void *const *values, size_t count, int *key_type, int *value_type) {
    assert(!allocator && count == 1 && CFEqual(keys[0], "ALSMaxDimDuration"));
    assert(values[0] == &requested && key_type == &kCFTypeDictionaryKeyCallBacks &&
           value_type == &kCFTypeDictionaryValueCallBacks);
    return &request;
}
static void CFRelease(CFTypeRef value) {
    assert(value == &request || value == &requested || value == &current_settings ||
           value == &factor || value == &wrong_type);
    ++released;
}
static CFTypeRef copy_property(id object, SEL selector, CFStringRef key) {
    if (selector == copy_display_property) {
        assert(object == &display && CFEqual(key, "DisplayBrightnessFactor") && !notifications);
        ++factor_reads;
        return missing_factor ? NULL : invalid_factor ? (CFTypeRef)&wrong_type : &factor;
    }
    assert(object == &aabc && selector == copy_als_setting && CFEqual(key, "ALSInternalSettings"));
    assert(container.ready && container.built_in && notifications);
    ++reads;
    return missing_settings ? NULL : &current_settings;
}
static bool set_property(id object, SEL selector, CFTypeRef value, CFStringRef key) {
    assert(object == &aabc && selector == set_auto_property);
    if (CFEqual(key, "DisplayBrightnessFactor")) {
        assert(value == &factor && !container.ready && !notifications);
        ++factor_writes;
        return true;
    }
    assert(container.ready && notifications && CFEqual(key, "ALSInternalSettings") && value == &request);
    ++writes;
    if (reject) return false;
    default_duration = requested;
    return true;
}
static void native_notification(id object, SEL selector, CFStringRef key, CFTypeRef value, id from) {
    assert(object == &container && CFEqual(selector, "notification") && from == &sender);
    if (key && CFEqual(key, "ALSServiceReady") && value && !no_ready) container.ready = true;
    ++notifications;
}
static notification_fn original_notification = native_notification;
'''

CASES = r'''
static void reset(void) {
    container = (struct display_container){true, false, &display, &aabc};
    factor = 1.0;
    default_duration = 60.0;
    factor_reads = factor_writes = reads = writes = notifications = released = 0;
    missing_factor = invalid_factor = missing_settings = reject = no_allocation = no_ready = false;
    copy_als_setting = "settings";
}
static void ready(void) {
    handle_notification(&container, "notification", "ALSServiceReady", &sender, &sender);
}
int main(void) {
    const double factors[] = {1, 0.05, 0, NAN, 2};
    for (unsigned i = 0; i < sizeof(factors) / sizeof(factors[0]); ++i) {
        reset();
        factor = factors[i];
        ready();
        ready();
        assert(factor_reads == 1 && factor_writes == (i < 3) && notifications == 2);
        assert(reads == 2 && writes == 1 && default_duration == 16 && released == 5);
    }
    reset(); container.built_in = false;
    ready(); assert(!factor_reads && !reads && !writes && notifications == 1);
    reset(); container.aabc = NULL;
    ready(); assert(!factor_reads && !reads && !writes && notifications == 1);
    reset(); no_ready = true;
    ready(); assert(factor_writes == 1 && !reads && !writes && notifications == 1);
    reset(); copy_als_setting = NULL;
    ready(); assert(factor_writes == 1 && !reads && !writes && notifications == 1);
    reset(); missing_factor = true;
    ready(); assert(factor_reads == 1 && !factor_writes && writes == 1 && released == 4);
    reset(); invalid_factor = true;
    ready(); assert(factor_reads == 1 && !factor_writes && writes == 1);
    reset(); default_duration = 10;
    ready(); assert(reads == 1 && !writes && default_duration == 10);
    reset(); missing_settings = true;
    ready(); assert(reads == 1 && !writes);
    reset(); no_allocation = true;
    ready(); assert(reads == 1 && !writes);
    reset(); reject = true;
    ready(); assert(reads == 2 && writes == 1 && default_duration == 60);
    reset();
    handle_notification(&container, "notification", "DisplayMode", &sender, &sender);
    assert(!factor_reads && !reads && !writes && notifications == 1);
    puts("AA605 registration, display state, dim profile and native notification tests passed");
}
'''

SOURCE = Path(__file__).resolve().parents[1] / 'userland/src/ace6/ambient-brightness.c'
code = SOURCE.read_text(encoding='utf-8')
code = code[code.index('static bool\nread_flag'):code.index('static bool\nmatches_method')]
code = code.replace('((copy_property_fn)objc_msgSend)', 'copy_property')
code = code.replace('((set_property_fn)objc_msgSend)', 'set_property')
with tempfile.TemporaryDirectory(prefix='ace6-brightness-host-') as temp:
    test = Path(temp) / 'test.c'
    binary = test.with_suffix('')
    test.write_text(FIXTURE + code + CASES)
    for compiler in ('clang', 'gcc'):
        subprocess.run([compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-no-pie',
                        '-fsanitize=address,undefined', str(test), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
