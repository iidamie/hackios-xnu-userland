#!/usr/bin/env python3
"""Exercise the production Ace 6 HID reader with queued input and mock services."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT.parent / 'hackios-xnu-kernel'
SOURCE = ROOT / 'userland/src/ace6/InputThread.inc'
HEADER = KERNEL / 'common/userland/userland/src'

fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <vector>
#include <sys/types.h>
#define _Static_assert static_assert
#include "board/input.h"
#define __unused __attribute__((unused))
using IOHIDEventSystemClientRef = void *;
using IOHIDServiceClientRef = void *;
enum { HID_CLIENT_SIMPLE, HID_CLIENT_RATE_CONTROLLED, HID_PAGE_DIGITIZER,
    HID_USAGE_TOUCH_SCREEN, HID_PAGE_CONSUMER, HID_USAGE_CONSUMER_CONTROL };
enum { TOUCH_MODE_WAKE = 3 };
static bool touch_latency;
static unsigned touch_mode, input_services_made;
static uint64_t clock_us;
struct { unsigned numer, denom; } timebase;
struct Read {
    std::vector<hakios_touch> samples;
    ssize_t bytes = -2;
    int error = 0;
    unsigned mode = 0;
};
struct Done {};
static std::vector<Read> reads;
static std::vector<hakios_touch> sent;
static size_t next_read;
static unsigned read_calls, releases, opens, closes, scripts, signals;
static bool missing_buttons, missing_screen, fail_open;
static bool use_motion_hid, orientation_called, motion_called, gyro_called;
static void say(const char *, ...) {}
static unsigned micros(uint64_t t) { return (unsigned)t; }
static int pthread_setname_np(const char *) { return 0; }
static int sysctlbyname(const char *, void *dst, size_t *, void *, size_t) {
    std::strcpy((char *)dst, "touch_lat=1"); return 0;
}
static void mach_timebase_info(decltype(timebase) *) {}
static uint64_t mach_absolute_time() { return ++clock_us; }
static unsigned sleep(unsigned) { return 0; }
static int open_touch_device() { ++opens; return fail_open ? -1 : 7; }
static void close(int fd) { assert(fd == 7); ++closes; }
static IOHIDEventSystemClientRef IOHIDEventSystemClientCreateWithType(void *, int, void *) {
    return (void *)1;
}
static void *dispatch_queue_create(const char *, void *) { return nullptr; }
static void IOHIDEventSystemClientScheduleWithDispatchQueue(void *, void *) {}
static IOHIDServiceClientRef make_service(void *, const char *, int, int, bool screen) {
    return screen ? (missing_screen ? nullptr : (void *)2) :
        (missing_buttons ? nullptr : (void *)3);
}
static void orientation_start(void *) { orientation_called = true; }
static void motion_start(void *) { motion_called = true; }
static void gyro_start(void *) { gyro_called = true; }
static bool motion_hid_start(void *) { return use_motion_hid; }
static void environment_hid_start(void *) {}
static void dispatch_semaphore_signal(unsigned) { ++signals; }
static void script_start(void *, void *) { ++scripts; }
static void release_all(void *, void *) { ++releases; }
static void send_button(void *service, const hakios_touch *t) {
    assert(service == (void *)3); sent.push_back(*t);
}
static void send_touch(void *service, const hakios_touch *t) {
    assert(service == (void *)2); sent.push_back(*t);
}
static ssize_t read(int fd, void *dst, size_t size) {
    assert(fd == 7 && size == 64 * sizeof(hakios_touch));
    if (next_read == reads.size()) throw Done{};
    ++read_calls;
    const auto &r = reads[next_read++];
    touch_mode = r.mode;
    assert(r.samples.size() <= 64);
    if (!r.samples.empty()) {
        std::memcpy(dst, r.samples.data(), r.samples.size() * sizeof(hakios_touch));
    }
    errno = r.error;
    return r.bytes == -2 ? (ssize_t)(r.samples.size() * sizeof(hakios_touch)) : r.bytes;
}
'''

checks = r'''
static hakios_touch sample(unsigned type, unsigned finger, unsigned stamp) {
    return {stamp, type, finger, stamp, stamp + 1};
}
static void run() {
    next_read = read_calls = releases = opens = closes = scripts = signals = 0;
    orientation_called = motion_called = gyro_called = false;
    clock_us = 1000; sent.clear();
    try { input_thread(nullptr); } catch (const Done &) {}
}
static void expect(std::initializer_list<unsigned> times) {
    assert(sent.size() == times.size());
    unsigned i = 0;
    for (unsigned t : times) {
        assert(sent[i].time == t);
        if (sent[i].type <= HAKIOS_TOUCH_UP) {
            assert(sent[i].x == t && sent[i].y == t + 1);
        }
        ++i;
    }
}
int main() {
    /* The SSC reader owns rotation along with its raw motion streams. */
    use_motion_hid = true;
    reads = {{{sample(1,0,1)}}};
    run();
    assert(!orientation_called && !motion_called && !gyro_called);
    use_motion_hid = false;
    reads = {{{sample(1,0,1)}}};
    run();
    assert(orientation_called && motion_called && gyro_called);

    /* Interleaved fingers retain their last moves before each up/down.
     * Button transitions and the screenshot chord keep their ordering. */
    reads = {{{sample(1,0,1), sample(1,1,2), sample(2,0,3), sample(2,1,4),
        sample(2,0,5), sample(4,1,6), sample(2,1,7), sample(5,1,8),
        sample(3,0,9), sample(1,0,10), sample(2,0,11), sample(2,0,12),
        sample(3,0,13), sample(3,1,14)}}};
    run(); expect({1,2,5,6,7,8,9,10,12,13,14});
    assert(read_calls == 1 && releases == 0 && opens == 1 && scripts == 1 && signals == 1);

    /* A move before a release remains valid even if that finger starts
     * another contact later in the same read. No merge across reads. */
    reads = {{{sample(1,0,1),sample(2,0,2),sample(3,0,3),
        sample(1,0,4),sample(2,0,5)}}, {{sample(2,0,6),sample(3,0,7)}}};
    run(); expect({1,2,3,4,5,6,7});

    /* Steady-state single-record reads preserve all samples verbatim. */
    reads = {{{sample(1,0,1)}},{{sample(2,0,2)}},{{sample(2,0,3)}},{{sample(3,0,4)}}};
    run(); expect({1,2,3,4});

    /* Every supported finger keeps its own contact boundaries and final
     * position, including simultaneous five-finger and ten-finger input. */
    Read fingers;
    std::vector<unsigned> expected;
    for (unsigned finger = 0; finger < 10; ++finger) {
        fingers.samples.push_back(sample(1,finger,1+finger));
        expected.push_back(1+finger);
    }
    for (unsigned step = 0; step < 3; ++step) {
        for (unsigned finger = 0; finger < 10; ++finger) {
            fingers.samples.push_back(sample(2,finger,11+step*10+finger));
        }
    }
    for (unsigned finger = 0; finger < 10; ++finger) {
        expected.push_back(31+finger);
        fingers.samples.push_back(sample(3,finger,41+finger));
    }
    for (unsigned finger = 0; finger < 10; ++finger) expected.push_back(41+finger);
    reads = {fingers}; run();
    assert(sent.size() == expected.size());
    for (size_t i = 0; i < sent.size(); ++i) assert(sent[i].time == expected[i]);

    /* A 256-record backlog drains in four reads and six HID dispatches. */
    reads.clear();
    for (unsigned n = 0; n < 4; ++n) {
        Read r;
        for (unsigned j = 0; j < 64; ++j) {
            unsigned t = 64 * n + j;
            r.samples.push_back(sample(t == 0 ? 1 : t == 255 ? 3 : 2, 0, t));
        }
        reads.push_back(r);
    }
    run(); expect({0,63,127,191,254,255}); assert(read_calls == 4);

    /* A signal consumes no records and must not release active contacts. */
    reads = {{{sample(1,0,1)}}, {{},-1,EINTR}, {{sample(2,0,2),sample(3,0,3)}}};
    run(); expect({1,2,3}); assert(releases == 0 && opens == 1);

    /* Partial records, EOF and I/O errors release state and reopen. */
    for (ssize_t bytes : {ssize_t(sizeof(hakios_touch)-1), ssize_t(0), ssize_t(-1)}) {
        reads = {{{sample(1,0,1)}}, {{},bytes,EIO}, {{sample(1,1,2),sample(3,1,3)}}};
        run(); expect({1,2,3}); assert(releases == 1 && opens == 2 && closes == 1);
    }

    /* Wake consumes the whole contact, including its coalesced moves. */
    reads = {{{sample(1,0,1),sample(2,0,2),sample(2,0,3),sample(3,0,4)},-2,0,TOUCH_MODE_WAKE},
        {{sample(1,0,5),sample(2,0,6),sample(3,0,7)}}};
    run(); expect({1,1,5,6,7});
    assert(sent[0].type == HAKIOS_BUTTON_DOWN && sent[1].type == HAKIOS_BUTTON_UP);

    /* Recovery clears the wake mask before further events are delivered. */
    reads = {{{sample(1,0,1)},-2,0,TOUCH_MODE_WAKE}, {{},-1,EIO}, {{sample(2,0,2)}}};
    run(); expect({1,1,2}); assert(releases == 1);

    missing_buttons = true;
    reads = {{{sample(1,0,1),sample(4,1,2),sample(5,1,3),sample(3,0,4)},-2,0,TOUCH_MODE_WAKE}};
    run(); expect({1,4}); missing_buttons = false;
    missing_screen = true; run(); assert(read_calls == 0 && signals == 1 && scripts == 0);
    missing_screen = false; fail_open = true; run(); assert(opens == 1 && signals == 0);
    puts("Production HID batching, contact boundaries, buttons, wake and reader recovery passed");
}
'''

with tempfile.TemporaryDirectory() as temp:
    output = Path(temp) / 'input-test'
    command = [os.environ.get('CXX', 'clang++'), '-std=gnu++20', '-Wall', '-Wextra',
               '-Werror', '-Wno-missing-field-initializers', '-fsanitize=address,undefined',
               '-fno-omit-frame-pointer', '-I', str(HEADER), '-x', 'c++', '-', '-o', str(output)]
    subprocess.run(command, input=fixture + SOURCE.read_text(encoding='utf8') + checks,
                   text=True, check=True)
    subprocess.run([output], check=True)
