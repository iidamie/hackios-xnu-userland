#!/usr/bin/env python3
"""Exercise the Ace 6 display-server environment setup on the host."""
import os
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'userland/src/ace6/inject26.c').read_text()
begin = source.index('static unsigned long\nca_boot_refresh_rate(')
end = source.index('/* ---- SpringBoard:', begin)
fixture = r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define say(...) ((void)0)
static const char *bootargs;

static int sysctlbyname(const char *name, char *out, size_t *size, void *value, size_t length)
{
    assert(strcmp(name, "kern.bootargs") == 0 && value == NULL && length == 0);
    if (bootargs == NULL || strlen(bootargs) >= *size) return -1;
    strcpy(out, bootargs);
    return 0;
}
'''
checks = r'''
static void check(const char *args, bool display_server, const char *inherited, const char *expected)
{
    bootargs = args;
    assert(unsetenv("CA_HEARTBEAT_RATE") == 0);
    if (inherited != NULL) assert(setenv("CA_HEARTBEAT_RATE", inherited, 1) == 0);
    caenv_from_bootargs(display_server);
    const char *actual = getenv("CA_HEARTBEAT_RATE");
    assert(expected == NULL ? actual == NULL : actual != NULL && strcmp(actual, expected) == 0);
}

int main(void)
{
    check(NULL, true, NULL, NULL);
    check("", true, NULL, NULL);
    check("gpu=0 fb_hz=120 fb_ca_hz=120", true, NULL, "120");
    check("fb_hz=120", false, NULL, NULL);
    check("fb_hz=60", true, NULL, NULL);
    check("fb_hz=241", true, NULL, NULL);
    check("x_fb_hz=90 fb_hz=120oops", true, NULL, NULL);
    check("fb_hz= fbwidth=1272", true, NULL, NULL);
    check("fb_hz=999999999999999999999999", true, NULL, NULL);
    check("fb_hz=120 fb_ca_hz=90", true, NULL, "90");
    check("fb_hz=120 fb_ca_hz=60", true, NULL, NULL);
    check("fb_hz=120 fb_ca_hz=480", true, NULL, NULL);
    check("fb_hz=120 fb_ca_hz=1", true, NULL, "120");
    check("fb_hz=120", true, "90", "90");
    check("fb_hz=120 caenv=CA_HEARTBEAT_RATE=80", true, "90", "80");
    check("fb_hz=120 caenv=CA_HEARTBEAT_RATE=80", false, NULL, "80");
    puts("Display heartbeat defaults, validation, scope and overrides passed");
}
'''

with tempfile.TemporaryDirectory() as temp:
    output = Path(temp) / 'heartbeat-test'
    subprocess.run([os.environ.get('CC', 'cc'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                    '-x', 'c', '-', '-o', output], input=fixture + source[begin:end] + checks,
                   text=True, check=True)
    subprocess.run([output], check=True)
