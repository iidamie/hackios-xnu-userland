#!/usr/bin/env python3
"""Exercise the Metal IOSurface write table with host-side reference counts."""
import os
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] /
          'userland/src/metal/annibalemetal_completion.inc').read_text(encoding='utf8')
table = source[source.index('#define RW_SURFACE_WRITES_INITIAL'):source.index('static dispatch_queue_t')]
adapter = table.rindex('static bool', 0, table.index('rw_surface_commit_mark'))
table = table[:adapter] + table[table.index('/* Called under rw_completion_lock', adapter):]
table = table.replace('[device retain]', 'CFRetain(device)').replace('[write.device release]', 'CFRelease(write.device)')

fixture = r'''
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct object { uint32_t sid; unsigned refs; };
typedef struct object *IOSurfaceRef;
typedef struct object *id;
static pthread_mutex_t rw_completion_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rw_completion_done = PTHREAD_COND_INITIALIZER;
static pthread_cond_t waiting = PTHREAD_COND_INITIALIZER;
static pthread_t rw_completion_tid;
static unsigned waits;
static bool alloc_fail;

static struct object *CFRetain(struct object *obj) { ++obj->refs; return obj; }
static void CFRelease(struct object *obj) { assert(obj->refs); --obj->refs; }
static uint32_t ann_surface_id(IOSurfaceRef surface) { return surface->sid; }
static int observe_wait(pthread_cond_t *cond, pthread_mutex_t *lock, const struct timespec *deadline)
{
    ++waits;
    pthread_cond_signal(&waiting);
    return pthread_cond_timedwait(cond, lock, deadline);
}
static void *test_malloc(size_t size) { return alloc_fail ? NULL : malloc(size); }
#define rw_print printf
#define pthread_cond_timedwait observe_wait
#define malloc test_malloc
'''

checks = r'''
static void *wait_for_surface(void *surface)
{
    annibale_surface_writes_wait_surface(surface);
    return NULL;
}

int main(void)
{
    struct object first = {1, 1}, reused = {1, 1}, device = {0, 1}, other_device = {0, 1};
    assert(rw_surface_commit_record(&first, &device, 10));
    assert(rw_surface_commit_record(&first, &device, 10));
    assert(rw_surface_commit_record(&first, &device, 11));
    assert(rw_surface_commit_record(&first, &other_device, 10));
    assert(rw_surface_writes_count == 3 && first.refs == 4);
    assert(rw_surface_pending_write(1, NULL) && !rw_surface_pending_write(0, &reused));

    pthread_t worker;
    assert(!pthread_create(&worker, NULL, wait_for_surface, &first));
    pthread_mutex_lock(&rw_completion_lock);
    while (!waits) pthread_cond_wait(&waiting, &rw_completion_lock);
    rw_surface_commit_retire(&device, 11);
    pthread_cond_broadcast(&rw_completion_done);
    while (waits < 2) pthread_cond_wait(&waiting, &rw_completion_lock);
    assert(rw_surface_writes_count == 2 && first.refs == 3);
    rw_surface_commit_retire(&device, 10);
    assert(rw_surface_pending_write(0, &first)->device == &other_device);
    rw_surface_commit_retire(&other_device, 10);
    pthread_cond_broadcast(&rw_completion_done);
    pthread_mutex_unlock(&rw_completion_lock);
    assert(!pthread_join(worker, NULL));
    assert(!rw_surface_writes_count && first.refs == 1 && device.refs == 1 && other_device.refs == 1);
    assert(rw_surface_commit_record(&reused, &device, 12));
    assert(rw_surface_pending_write(1, NULL)->surface == &reused && !rw_surface_pending_write(0, &first));
    rw_surface_commit_retire(&device, 12);

    struct object surfaces[RW_SURFACE_WRITES_INITIAL + 1] = {0};
    for (unsigned i = 0; i < RW_SURFACE_WRITES_INITIAL; i++) {
        assert(rw_surface_commit_record(&surfaces[i], &device, 13));
    }
    alloc_fail = true;
    assert(!rw_surface_commit_record(&surfaces[RW_SURFACE_WRITES_INITIAL], &device, 13));
    assert(rw_surface_writes_count == RW_SURFACE_WRITES_INITIAL);
    alloc_fail = false;
    assert(rw_surface_commit_record(&surfaces[RW_SURFACE_WRITES_INITIAL], &device, 13));
    assert(rw_surface_pending_write(0, &surfaces[0]) && rw_surface_writes_count == RW_SURFACE_WRITES_INITIAL + 1);
    rw_surface_commit_retire(&device, 13);
    assert(!rw_surface_writes_count && device.refs == 1);
    for (unsigned i = 0; i <= RW_SURFACE_WRITES_INITIAL; i++) assert(!surfaces[i].refs);
    free(rw_surface_writes);
    puts("IOSurface duplicates, concurrent waits, out-of-order retirement, ID reuse and growth passed");
}
'''

with tempfile.TemporaryDirectory(prefix='ace6-surface-writes-') as tmp:
    executable = Path(tmp) / 'surface-writes'
    subprocess.run([os.environ.get('CC', 'cc'), '-std=gnu11', '-Wall', '-Wextra', '-Werror',
                    '-O2', '-pthread', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                    '-no-pie', '-x', 'c', '-', '-o', executable], input=fixture + table + checks,
                   text=True, check=True)
    subprocess.run([executable], timeout=15, check=True)
