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
typedef int os_unfair_lock;
typedef const void *CFAllocatorRef;
typedef void *IOHIDServiceClientRef;
typedef void *IOHIDEventSystemClientRef;
struct service { atomic_llong report_interval; uint32_t motion_type; };
struct event { uint64_t stamp; double xyz[3]; unsigned type; bool builtin, accel_field; };
typedef struct event *IOHIDEventRef;
static struct event made;
static uint64_t clock_us = 1000000;
static unsigned dispatched;
static bool accept = true;
static bool v2_supported = true;
static unsigned v2_requests;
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
static void CFRelease(IOHIDEventRef event) { assert(event == &made); }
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
    puts("Motion HID units, timestamps, report intervals, invalidation, and legacy ioctl fallback passed");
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
    run = motion.index('static void *' + chr(10) + 'motion_hid_run')
    register_stub = '''static void motion_hid_register(IOHIDEventSystemClientRef client, unsigned index) {
    (void)client;
    (void)index;
    assert(false);
}
'''
    path.write_text(FIXTURE + motion[first:last] + register_stub + motion[publish:run] + CHECKS)
    exe = directory / 'motion'
    subprocess.run(['clang', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                    '-I', str(directory), '-I', str(ABI), str(path), '-lm', '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
