#!/usr/bin/env python3
"""Check the environmental HID event payloads with a mock IOKit."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ABI = ROOT.parent / 'hackios-xnu-kernel/xnu26/files/bsd/sys'
SOURCE = ROOT / 'userland/src/ace6/EnvironmentHID.inc'

MOCKS = r'''
#include <assert.h>
#include <stdint.h>
#include <stdatomic.h>
#include <errno.h>
#include <string.h>
#include "ace6_sensors.h"
#define FIELD_IS_BUILT_IN 4
typedef void *CFAllocatorRef;
typedef const void *CFTypeRef;
typedef void *IOHIDEventSystemClientRef;
typedef void *IOHIDServiceClientRef;
typedef void *CFMutableDictionaryRef;
typedef unsigned io_service_t;
#define CFSTR(value) value
#define ACE6_HID_AMBIENT_LIGHT 12
static unsigned registrations, deliveries;
static bool has_provider, can_register, can_dispatch;
static int service_id;
static int64_t hid_id;
static int bind_error;
static unsigned bindings;
struct service { _Atomic uint64_t als_registry_id; bool als_retired; };
static struct service service_state;

typedef int os_unfair_lock;
#define OS_UNFAIR_LOCK_INIT 0
#define kCFNumberSInt64Type 0
static void os_unfair_lock_lock(os_unfair_lock *lock) { assert(!(*lock)++); }
static void os_unfair_lock_unlock(os_unfair_lock *lock) { assert((*lock)-- == 1); }
static unsigned CFGetTypeID(CFTypeRef value) { return value == &hid_id; }
static unsigned CFNumberGetTypeID(void) { return 1; }
static bool CFNumberGetValue(CFTypeRef value, int type, int64_t *out) {
    assert(type == kCFNumberSInt64Type && value == &hid_id);
    *out = hid_id;
    return true;
}
static CFTypeRef IOHIDServiceClientGetRegistryID(IOHIDServiceClientRef service) {
    assert(service == &service_id);
    return &hid_id;
}
static int bind_ioctl(int fd, unsigned long request, const int64_t *id) {
    assert(fd == 42 && request == ACE6_SENSORS_BIND_ALS_HID && *id == hid_id);
    bindings++;
    errno = bind_error;
    return errno ? -1 : 0;
}
#define ioctl bind_ioctl

#define kIOMainPortDefault 0
static CFMutableDictionaryRef IOServiceMatching(const char *name) {
    assert(!strcmp(name, "Ace6AmbientLight"));
    return &service_state;
}
static io_service_t IOServiceGetMatchingService(int port, CFMutableDictionaryRef match) {
    assert(port == 0 && match == &service_state);
    return has_provider;
}
static void IOObjectRelease(io_service_t service) { assert(service == 1); }

static IOHIDServiceClientRef make_input_service(IOHIDEventSystemClientRef client, const char *name,
    int page, int usage, bool integrated, bool require_open, uint32_t event_type, const char *transport,
    struct service **kept) {
    assert(client == &service_id && name && page == 0xff00 && usage == 4 && integrated);
    assert(!require_open && event_type == 12 && !strcmp(transport, "I2C") && kept);
    registrations++;
    *kept = can_register ? &service_state : NULL;
    return can_register ? &service_id : NULL;
}

static bool environment_hid_dispatch(IOHIDServiceClientRef service, unsigned channel,
    const struct ace6_environment_reading *reading) {
    assert(service == &service_id && channel == ACE6_ENV_ALS && reading->received_at && reading->status);
    deliveries++;
    return can_dispatch;
}

static void say(const char *message, ...) { assert(message); }

struct event {
    uint64_t stamp;
    uint32_t value, float_field;
    double lux;
    bool builtin;
};
typedef struct event *IOHIDEventRef;
static struct event event;

static IOHIDEventRef make_event(CFAllocatorRef allocator, uint64_t stamp, uint32_t value, uint32_t options) {
    assert(!allocator && !options);
    event = (struct event){ .stamp = stamp, .value = value };
    return &event;
}
#define IOHIDEventCreateAmbientLightSensorEvent make_event
#define IOHIDEventCreateProximtyEvent make_event

static void IOHIDEventSetFloatValue(IOHIDEventRef target, uint32_t field, double value) {
    target->float_field = field;
    target->lux = value;
}

static void IOHIDEventSetIntegerValue(IOHIDEventRef target, uint32_t field, int value) {
    assert(field == FIELD_IS_BUILT_IN && value == 1);
    target->builtin = true;
}
'''

CHECKS = r'''
int main(void) {
    struct ace6_environment_reading reading = { .status = 3 };
    assert(environment_hid_event(ACE6_ENV_ALS, &reading) == NULL);
    reading.received_at = 45;
    assert(environment_hid_event(ACE6_ENV_ALS, &reading) == &event);
    assert(event.stamp == 45 && event.value == 0 && event.lux == 0);
    assert(event.float_field == 0xc000b && event.builtin);
    reading.value = 0x42460000u;
    assert(environment_hid_event(ACE6_ENV_ALS, &reading) == &event);
    assert(event.value == 49 && event.lux == 49.5);
    reading.value = 0x7f7fffffu;
    assert(environment_hid_event(ACE6_ENV_ALS, &reading) == &event);
    assert(event.value == UINT32_MAX);
    reading.value = 0;
    assert(environment_hid_event(ACE6_ENV_PROXIMITY, &reading) == &event);
    assert(event.value == 0 && event.builtin && !event.float_field);
    reading.value = 1;
    assert(environment_hid_event(ACE6_ENV_PROXIMITY, &reading) == &event);
    assert(event.value == 0x440 && event.builtin);
    reading.status = 0;
    assert(environment_hid_event(ACE6_ENV_PROXIMITY, &reading) == NULL);

    IOHIDServiceClientRef service = NULL;
    struct service *state = NULL;
    uint64_t delivered = 0;
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(!service && !registrations && !deliveries);
    reading.status = 3;
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(!service && !registrations && !deliveries);
    has_provider = true;
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(!service && registrations == 1 && !deliveries);
    can_register = true;
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(service && state && registrations == 2 && !deliveries && !delivered);
    assert(!environment_hid_bind(state, service) && !bindings);
    hid_id = 0x1016fdc000003;
    assert(!environment_hid_bind(state, service) && !bindings);
    environment_fd = 42;
    bind_error = EBUSY;
    assert(!environment_hid_bind(state, service) && bindings == 1);
    bind_error = 0;
    assert(environment_hid_bind(state, service) && bindings == 2);
    assert(environment_hid_bind(state, service) && bindings == 2);
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(service && registrations == 2 && deliveries == 1 && !delivered);
    can_dispatch = true;
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    environment_hid_update_light(&service_id, &service, &state, &delivered, &reading);
    assert(registrations == 2 && deliveries == 2 && delivered == reading.received_at);
    atomic_store(&state->als_registry_id, 0);
    state->als_retired = true;
    assert(!environment_hid_bind(state, service) && bindings == 2);
}
'''

with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    (work / 'sys').mkdir()
    (work / 'sys/ioccom.h').write_text('#include <sys/ioctl.h>\n')
    source = SOURCE.read_text()
    fields = source[source.index('#define ACE6_HID_FIELD_ILLUMINANCE'):source.index('static int\nenvironment_hid_ioctl')]
    functions = source[source.index('static IOHIDEventRef\nenvironment_hid_event'):
                       source.index('static IOHIDEventRef\nenvironment_hid_copy_event')]
    registration = source[source.index('static void\nenvironment_hid_update_light'):
                          source.index('static void *\nenvironment_hid_run')]
    fixture = work / 'environment.c'
    fixture.write_text('#include <stdbool.h>\n' + MOCKS + fields + functions + registration + CHECKS)
    executable = work / 'environment'
    subprocess.run(['clang', '-std=c11', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                    '-I', str(work), '-I', str(ABI), str(fixture), '-o', str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
    print('Environmental HID payloads, first-sample registration, retry and duplicate suppression passed')
