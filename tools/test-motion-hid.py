#!/usr/bin/env python3
"""Check the production raw-motion cache and HID dispatch with a mock clock."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ABI = ROOT.parent / 'hackios-xnu-kernel/xnu26/files/bsd/sys'
SOURCE = ROOT / 'userland/src/ace6/MotionHID.inc'

FIXTURE = r'''
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "ace6_sensors.h"
#define __unused __attribute__((unused))
#define FIELD_IS_BUILT_IN 4
#define OS_UNFAIR_LOCK_INIT 0
#define os_unfair_lock_lock(lock) ((void)(lock))
#define os_unfair_lock_unlock(lock) ((void)(lock))
#define CFSTR(s) (s)
typedef int os_unfair_lock;
typedef const void *CFAllocatorRef;
typedef long CFIndex;
typedef void *IOHIDServiceClientRef;
typedef void *IOHIDEventSystemClientRef;
struct service { atomic_llong report_interval; uint32_t motion_type; };
struct event { uint64_t stamp; double xyz[3]; unsigned type; bool builtin, accel_field; };
typedef struct event *IOHIDEventRef;
static struct event made;
static uint8_t vendor_report[52];
static struct service fusion_properties;
static uint64_t clock_us = 1000000;
static unsigned dispatched;
static bool accept = true;
static bool v2_supported = true;
static unsigned v2_requests;
static bool orientation_ready;
static unsigned orientation_notifications;
static int reported_orientation;
static bool motion_orientation_notify(int orientation) {
    if (!orientation_ready) return false;
    reported_orientation = orientation;
    orientation_notifications++;
    return true;
}
static int mock_ioctl(int fd, unsigned long request, void *update) {
    assert(fd == 10);
    if (request == ACE6_SENSORS_WAIT_BATCH) { errno = ENOTTY; return -1; }
    if (request == ACE6_SENSORS_WAIT_MOTION_V2) {
        v2_requests++;
        if (!v2_supported) { errno = ENOTTY; return -1; }
        struct ace6_motion_update_v2 *motion = update;
        motion->revision++;
        motion->streams[ACE6_MOTION_MAG].sample.sequence++;
        return 0;
    }
    assert(request == ACE6_SENSORS_WAIT_MOTION);
    struct ace6_motion_update *motion = update;
    motion->revision++;
    motion->streams[ACE6_MOTION_GYRO].sample.sequence++;
    return 0;
}
#define ioctl mock_ioctl
static uint64_t mach_absolute_time(void) { return clock_us; }
static uint64_t micros(uint64_t stamp) { return stamp; }
static void say(const char *format, ...) { (void)format; }
static void CFRelease(void *object) { assert(object == &made || object == &fusion_properties); }
static IOHIDEventRef IOHIDEventCreateAccelerometerEvent(CFAllocatorRef a, uint64_t stamp,
    double x, double y, double z, uint32_t options) {
    assert(a == NULL && options == 0);
    made = (struct event){ .stamp = stamp, .xyz = {x, y, z}, .type = 13 };
    return &made;
}
static IOHIDEventRef IOHIDEventCreateGyroEvent(CFAllocatorRef a, uint64_t stamp,
    double x, double y, double z, uint32_t options) {
    IOHIDEventCreateAccelerometerEvent(a, stamp, x, y, z, options);
    made.type = 20;
    return &made;
}
static IOHIDEventRef IOHIDEventCreateCompassEvent(CFAllocatorRef a, uint64_t stamp,
    double x, double y, double z, uint32_t options) {
    IOHIDEventCreateAccelerometerEvent(a, stamp, x, y, z, options);
    made.type = 21;
    return &made;
}
static IOHIDEventRef IOHIDEventCreateVendorDefinedEvent(CFAllocatorRef a, uint64_t stamp, uint32_t page,
    uint32_t usage, uint32_t version, const uint8_t *report, CFIndex length, uint32_t options) {
    assert(a == NULL && page == 0xff0c && usage == 5 && !version && !options && length == (CFIndex)sizeof(vendor_report));
    memcpy(vendor_report, report, sizeof(vendor_report));
    made = (struct event){ .stamp = stamp, .type = 1 };
    return &made;
}
static IOHIDServiceClientRef make_input_service(IOHIDEventSystemClientRef client, const char *product, int page,
    int usage, bool display, bool require_open, uint32_t type, const char *transport, struct service **state) {
    (void)client;
    assert(product && page == 0xff0c && usage == 5 && !display && !require_open && type == 1);
    assert(strcmp(transport, "SSC") == 0);
    fusion_properties.motion_type = type;
    atomic_init(&fusion_properties.report_interval, 1);
    *state = &fusion_properties;
    return *state;
}
static void IOHIDVirtualServiceClientRemove(IOHIDServiceClientRef service) { assert(service == &fusion_properties); }
static void IOHIDEventSetIntegerValue(IOHIDEventRef event, unsigned field, long value) {
    if (field == FIELD_IS_BUILT_IN) event->builtin = value == 1;
    else { assert(field == 0xd0003 && value == 0); event->accel_field = true; }
}
static bool IOHIDVirtualServiceClientDispatchEvent(IOHIDServiceClientRef service, IOHIDEventRef event) {
    assert(service && event->builtin);
    dispatched++;
    return accept;
}
'''

CHECKS = r'''
static struct ace6_motion_frame frame(uint64_t ticks, uint64_t stamp, int x, int y, int z) {
    return (struct ace6_motion_frame){ .sampled_at = stamp, .snapshot = {
        .ssc_ticks = ticks, .flags = ACE6_MOTION_HAS_SSC_TICKS,
        .sample = { .received_at = stamp + 5000, .sensor_xyz_milli = { x, y, z } },
    } };
}

static void check_fusion(void) {
    clock_us = 150000;
    motion_fusion_register(NULL);
    struct ace6_motion_batch ab = {0}, gb = {0};
    struct ace6_motion_batch_stream *accel = &ab.streams[ACE6_MOTION_ACCEL];
    struct ace6_motion_batch_stream *gyro = &gb.streams[ACE6_MOTION_GYRO];
    const uint64_t period = ACE6_FUSION_SSC_HZ / 100;
    accel->frames[0] = frame(period, 100000, 0, 0, 9807);
    accel->count = 1;
    motion_fusion_drain(&ab);
    gyro->frames[0] = frame(2 * period, 110000, 0, 0, 0);
    gyro->frames[1] = frame(3 * period, 120000, 0, 0, 0);
    gyro->count = 2;
    const unsigned before = dispatched;
    motion_fusion_drain(&gb);
    assert(dispatched == before && motion_fusion.gyro.count == 2);
    accel->frames[0] = frame(4 * period, 130000, 0, 0, 9807);
    motion_fusion_drain(&ab);
    assert(dispatched == before + 1 && made.stamp == 120000 && made.type == 1);
    assert(motion_hid_copy_event(NULL, &fusion_properties, NULL, 1, NULL, 0) == &made);
    struct ace6_fusion_report report;
    memcpy(&report, vendor_report, sizeof(report));
    assert(report.type == 3 && report.status == 0x0100 && report.sequence == 1);
    assert(fabsf(report.quaternion[3] - 1.0f) < 0.001f && fabsf(report.user_acceleration[2]) < 0.001f);

    atomic_store(&fusion_properties.report_interval, 100000);
    gyro->frames[0] = frame(4 * period, 130000, 0, 0, 10);
    gyro->count = 1;
    motion_fusion_drain(&gb);
    assert(dispatched == before + 1);
    assert(motion_hid_copy_event(NULL, &fusion_properties, NULL, 1, NULL, 0)->stamp == 130000);
    atomic_store(&fusion_properties.report_interval, 0);
    motion_fusion_drain(&gb);
    assert(!motion_hid_copy_event(NULL, &fusion_properties, NULL, 1, NULL, 0) && motion_fusion.gyro_ticks == 0);
    motion_fusion_remove();

    struct ace6_motion_fusion state = {0};
    float measured[3] = {0, 0, -1};
    struct ace6_fusion_sample rotation = { .ticks = period, .stamp = 1, .axes = { 0, 0, 1571 } };
    assert(!ace6_fusion_step(&state, measured, &rotation, &report));
    for (unsigned i = 0; i < 100; i++) {
        rotation.ticks += period;
        rotation.stamp++;
        assert(ace6_fusion_step(&state, measured, &rotation, &report));
    }
    assert(fabsf(report.quaternion[2] - sqrtf(0.5f)) < 0.001f);
    assert(fabsf(report.quaternion[3] - sqrtf(0.5f)) < 0.001f && report.sequence == 100);
    assert(!ace6_fusion_step(&state, measured, &rotation, &report));
    rotation.ticks += ACE6_FUSION_MAX_GAP + period;
    rotation.stamp++;
    assert(!ace6_fusion_step(&state, measured, &rotation, &report));
    rotation.ticks += period;
    rotation.stamp++;
    assert(ace6_fusion_step(&state, measured, &rotation, &report) && report.sequence == 101);
    ace6_fusion_reset(&state);
    assert(!state.gyro_ticks && state.sequence == 101 && state.last_stamp == rotation.stamp);
}

static void check_orientation(void) {
    struct ace6_motion_batch batch = {0};
    struct ace6_motion_batch_stream *accel = &batch.streams[ACE6_MOTION_ACCEL];
    bool mag_attempted = true;
    motion_hid_streams[ACE6_MOTION_ACCEL] = (struct motion_hid_stream){0};
    clock_us = 6000000;
    accel->count = 1;
    accel->discontinuity = 1;
    accel->frames[0] = frame(1, clock_us, 0, 9807, 0);
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(!orientation_notifications && motion_orientation.current == ORIENT_PORTRAIT);

    orientation_ready = true;
    accel->discontinuity = 0;
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(orientation_notifications == 1 && reported_orientation == ORIENT_PORTRAIT);
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(orientation_notifications == 1);

    for (int sign = 1; sign >= -1; sign -= 2) {
        for (unsigned i = 0; i < 12; i++) {
            clock_us += 100000;
            accel->frames[0] = frame(i + 2, clock_us, sign * 9807, 0, 0);
            motion_hid_drain(NULL, &batch, &mag_attempted);
        }
        assert(reported_orientation == (sign > 0 ? ORIENT_LANDSCAPE_LEFT : ORIENT_LANDSCAPE_RIGHT));
    }

    unsigned before = orientation_notifications;
    accel->discontinuity = 1;
    clock_us += 3000000;
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(orientation_notifications == before && motion_orientation.current == ORIENT_UNKNOWN);
    accel->discontinuity = 0;
    accel->frames[0] = frame(1, clock_us, 0, 0, 0);
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(orientation_notifications == before);
    clock_us += 100000;
    accel->frames[0] = frame(2, clock_us, 0, 9807, 0);
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(orientation_notifications == before + 1 && reported_orientation == ORIENT_PORTRAIT);
}

int main(void) {
    struct service accel = { .report_interval = 100000, .motion_type = ACE6_HID_ACCEL };
    struct motion_hid_stream *stream = &motion_hid_streams[ACE6_MOTION_ACCEL];
    stream->service = stream;
    stream->properties = &accel;
    struct ace6_motion_snapshot_v2 sample = { .sample = { .received_at = 800000, .sequence = 1,
        .sensor_xyz_milli = {9807, 0, -4903} } };
    motion_hid_update(stream, &sample);
    assert(dispatched == 1 && made.stamp == 800000 && made.accel_field);
    assert(fabs(made.xyz[0] + 1) < 0.001 && fabs(made.xyz[2] - 0.5) < 0.001);
    motion_hid_update(stream, &sample);
    assert(dispatched == 1);
    sample.sample.received_at = 850000;
    sample.sample.sequence++;
    motion_hid_update(stream, &sample);
    assert(dispatched == 1 && motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_ACCEL, NULL, 0)->stamp == 850000);
    assert(!motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_GYRO, NULL, 0));
    atomic_store(&accel.report_interval, 0);
    sample.sample.received_at = 900000;
    motion_hid_update(stream, &sample);
    assert(dispatched == 1);
    atomic_store(&accel.report_interval, -1);
    sample.sample.received_at = 950000;
    accept = false;
    motion_hid_update(stream, &sample);
    assert(dispatched == 2 && stream->last_sent == 800000);
    clock_us += 3000000;
    assert(!motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_ACCEL, NULL, 0));
    motion_hid_update(stream, &(struct ace6_motion_snapshot_v2){0});
    assert(stream->last_sent == 800000 && !motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_ACCEL, NULL, 0));
    sample.sample.received_at = 940000;
    accept = true;
    motion_hid_update(stream, &sample);
    assert(dispatched == 2 && !motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_ACCEL, NULL, 0));
    sample.sample.received_at = clock_us;
    sample.sample.sensor_xyz_milli[0] = -1250;
    IOHIDEventRef gyro = motion_hid_event(ACE6_MOTION_GYRO, &sample);
    assert(gyro->type == 20 && gyro->stamp == clock_us && gyro->builtin && !gyro->accel_field);
    assert(gyro->xyz[0] == -1.25);

    struct service mag = { .report_interval = -1, .motion_type = ACE6_HID_MAG };
    stream = &motion_hid_streams[ACE6_MOTION_MAG];
    stream->service = stream;
    stream->properties = &mag;
    sample.sample.sensor_xyz_milli[0] = -29140;
    accept = true;
    motion_hid_update(stream, &sample);
    assert(dispatched == 3 && made.type == 21 && made.builtin && !made.accel_field);
    assert(fabs(made.xyz[0] + 29.14) < 0.001);
    assert(motion_hid_copy_event(NULL, &mag, NULL, ACE6_HID_MAG, NULL, 0) == &made);
    sample.sample.received_at--;
    motion_hid_update(stream, &sample);
    assert(dispatched == 3);
    assert(motion_hid_copy_event(NULL, &mag, NULL, ACE6_HID_MAG, NULL, 0)->stamp == clock_us);

    _Static_assert(sizeof(struct ace6_motion_update) == 104, "motion-06 ABI must remain stable");
    bool legacy = false;
    struct ace6_motion_batch batch = {0};
    struct ace6_motion_batch_stream *channel = &batch.streams[ACE6_MOTION_ACCEL];
    channel->discontinuity = 1;
    channel->count = 2;
    for (unsigned i = 0; i < channel->count; i++) {
        channel->frames[i].snapshot.sample.received_at = clock_us;
        channel->frames[i].snapshot.sample.sequence = 10 + i;
        channel->frames[i].sampled_at = clock_us - 30000 + 10000 * i;
    }
    atomic_store(&accel.report_interval, 5000);
    bool mag_attempted = true;
    motion_hid_drain(NULL, &batch, &mag_attempted);
    assert(dispatched == 5 && made.stamp == clock_us - 20000);
    assert(motion_hid_copy_event(NULL, &accel, NULL, ACE6_HID_ACCEL, NULL, 0)->stamp == clock_us - 20000);
    assert(motion_hid_read_batch(10, &batch) != 0 && errno == ENOTTY);
    struct ace6_motion_update_v2 update = {0};
    assert(motion_hid_wait(10, &update, &legacy) == 0 && !legacy && update.revision == 1);
    assert(update.streams[ACE6_MOTION_MAG].sample.sequence == 1);
    v2_supported = false;
    update = (struct ace6_motion_update_v2){0};
    assert(motion_hid_wait(10, &update, &legacy) == 0 && legacy && update.revision == 1);
    assert(motion_hid_wait(10, &update, &legacy) == 0 && v2_requests == 2 && update.revision == 2);
    assert(update.streams[ACE6_MOTION_GYRO].sample.sequence == 1 && !update.streams[ACE6_MOTION_MAG].sample.sequence);
    check_fusion();
    check_orientation();
    puts("Motion HID units, timestamps, report intervals, invalidation, and legacy ioctl fallback passed");
    puts("Motion fusion SSC pairing, type-3 reports, 90-degree integration, gap reset and report control passed");
    puts("SSC rotation delivery, initial readiness, both landscape directions and discontinuity passed");
}
'''

with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    (directory / 'sys').mkdir()
    (directory / 'sys/ioccom.h').write_text('#include <sys/ioctl.h>\n')
    motion = SOURCE.read_text()
    first = motion.index('enum { ACE6_HID_ACCEL')
    last = motion.index('static void\nmotion_hid_register')
    path = directory / 'motion.c'
    publish = motion.index('static void' + chr(10) + 'motion_hid_publish')
    register_stub = '''static void motion_hid_register(IOHIDEventSystemClientRef client, unsigned index) {
    (void)client;
    (void)index;
    assert(false);
}
'''
    run = motion.index('static bool motion_fusion_requested;', publish)
    path.write_text(FIXTURE + motion[first:last] + register_stub + motion[publish:run] + CHECKS)
    exe = directory / 'motion'
    subprocess.run(['clang', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                    '-I', str(directory), '-I', str(ABI), '-I', str(SOURCE.parent),
                    '-iquote', str(ABI.parents[3] / 'common/drivers/board'), str(path), '-lm', '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
