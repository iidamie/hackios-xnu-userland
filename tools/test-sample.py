#!/usr/bin/env python3
"""Exercise production stack symbol reporting with a modeled debug pointer API."""
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / 'userland/src/ace6/inject26.c'
source = SOURCE.read_text(encoding='utf8')
start = source.index('static void\nrw_say_pc(')
end = source.index('static void\nrw_sample(', start)
assert '!rw_in_image(pcs, got, "libannibaleair.dylib")' in source
fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstring>
static constexpr uintptr_t base = 0x100000000ULL;
static char line[1024];
static unsigned strips;
static void say(const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof(line), format, args);
    va_end(args);
}
struct Dl_info { const char *dli_fname; void *dli_fbase; const char *dli_sname; };
static int dladdr(void *address, Dl_info *info) {
    auto value = (uintptr_t)address;
    if (value < base || value >= base + 0x10000) return 0;
    *info = {"/hakios/lib/libannibaleair.dylib", (void *)base, "worker"};
    return 1;
}
// The host models the established API. Native arm64e builds check the real intrinsic.
static constexpr unsigned ptrauth_key_return_address = 1;
static void *ptrauth_strip(void *address, unsigned key) {
    assert(key == ptrauth_key_return_address);
    strips++;
    return (void *)((uintptr_t)address & ((1ULL << 38) - 1));
}
'''
checks = r'''
int main() {
    rw_sample_period = 1;
    for (uintptr_t tag : {0ULL, 1ULL << 38, 1ULL << 40, 1ULL << 48, 0xff00004000000000ULL}) {
        uintptr_t pc = base + 0x1234;
        rw_say_pc("backboardd", 0, "fr", pc | tag);
        assert(strstr(line, "libannibaleair.dylib+0x1234 worker"));
        uintptr_t frames[] = {0x1000, pc | tag};
        assert(rw_in_image(frames, 2, "libannibaleair.dylib"));
        assert(!rw_in_image(frames, 2, "libhakios-air"));
        assert(!rw_in_image(frames, 1, "libannibaleair.dylib"));
    }
    rw_say_pc("backboardd", 0, "fr", 0);
    assert(strstr(line, "fr 0"));
    rw_say_pc("backboardd", 0, "fr", 0x1000);
    assert(strstr(line, "fr 0x1000"));
    assert(strips > 20);
    puts("Production stack offsets, unmapped PCs and current AIR image filtering passed");
}
'''
with tempfile.TemporaryDirectory() as temp:
    output = Path(temp) / 'sample-test'
    subprocess.run([os.environ.get('CXX', 'clang++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-include', 'initializer_list', '-fsanitize=address,undefined',
                    '-fno-sanitize-recover=all', '-no-pie', '-x', 'c++', '-', '-o', str(output)],
                   input=fixture + source[start:end] + checks, text=True, check=True)
    subprocess.run([output], check=True)
