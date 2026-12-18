/* Post-gesture workload for the combined PLQ110 RAM qualification. */
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

enum { MIB = 1024 * 1024, IO_CHUNK = 256 * 1024, DATA_BYTES = 32 * MIB };
static const char system_file[] =
    "/private/preboot/Cryptexes/OS/System/Library/Caches/com.apple.dyld/dyld_shared_cache_arm64e";

struct system_reader {
    unsigned lane;
    unsigned bytes;
    int error;
};

static void *
read_system(void *context)
{
    struct system_reader *reader = context;
    char input[MAXPATHLEN];
    /* 23G90's index file is 608 KiB. Each odd-numbered code subcache
     * used here has over 32 MiB and its own vnode and read-ahead state. */
    snprintf(input, sizeof(input), "%s.%02u", system_file, 2 * reader->lane + 1);
    int fd = open(input, O_RDONLY);
    if (fd < 0) {
        reader->error = errno;
        return NULL;
    }
    char path[MAXPATHLEN];
    struct stat info;
    uint8_t *data = malloc(IO_CHUNK);
    if (!data || fcntl(fd, F_GETPATH, path) < 0 || fstat(fd, &info) ||
        fcntl(fd, F_NOCACHE, 1) < 0) {
        reader->error = data ? errno : ENOMEM;
    } else if (info.st_size < DATA_BYTES || strcmp(path, input) != 0) {
        reader->error = EIO;
    } else {
        printf("ace6-qual: System lane=%u getpath=1\n", reader->lane);
        while (reader->bytes < DATA_BYTES) {
            unsigned remaining = DATA_BYTES - reader->bytes;
            ssize_t n;
            do {
                n = pread(fd, data, remaining < IO_CHUNK ? remaining : IO_CHUNK, reader->bytes);
            } while (n < 0 && errno == EINTR);
            if (n <= 0) {
                reader->error = n < 0 ? errno : EIO;
                break;
            }
            reader->bytes += (unsigned)n;
        }
    }
    free(data);
    close(fd);
    return NULL;
}

static uint32_t
page_word(unsigned page)
{
    return 0x41636536u ^ (page * 1013904223u);
}

static int
qualify_data(void)
{
    char path[] = "/private/var/tmp/ace6-perf.XXXXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return errno;
    const size_t page = (size_t)getpagesize();
    int error = 0;
    uint8_t *map = MAP_FAILED;
    if (ftruncate(fd, DATA_BYTES) == 0)
        map = mmap(NULL, DATA_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        error = errno;
    } else {
        for (unsigned n = 0; n < DATA_BYTES / page; ++n) {
            uint32_t *block = (uint32_t *)(map + n * page);
            for (unsigned w = 0; w < page / sizeof(*block); ++w) block[w] = page_word(n);
        }
        if (msync(map, DATA_BYTES, MS_SYNC) != 0) error = errno;
        if (munmap(map, DATA_BYTES) != 0 && !error) error = errno;
        if (fsync(fd) != 0 && !error) error = errno;
    }
    if (close(fd) != 0 && !error) error = errno;
    if (!error) {
        fd = open(path, O_RDONLY | O_NOFOLLOW);
        if (fd < 0) {
            error = errno;
        } else {
            uint32_t *block = malloc(IO_CHUNK);
            char resolved[MAXPATHLEN];
            if (!block || fcntl(fd, F_GETPATH, resolved) < 0 || fcntl(fd, F_NOCACHE, 1) < 0) {
                error = block ? errno : ENOMEM;
            } else {
                printf("ace6-qual: Data getpath=%d\n", strcmp(path, resolved) == 0);
                for (unsigned off = 0; off < DATA_BYTES && !error; off += IO_CHUNK) {
                    ssize_t n = pread(fd, block, IO_CHUNK, off);
                    if (n != IO_CHUNK) {
                        error = n < 0 ? errno : EIO;
                        break;
                    }
                    for (unsigned w = 0; w < IO_CHUNK / sizeof(*block); ++w) {
                        if (block[w] != page_word((off + w * sizeof(*block)) / page)) {
                            error = EIO;
                            break;
                        }
                    }
                }
            }
            free(block);
            close(fd);
        }
    }
    if (unlink(path) != 0 && !error) error = errno;
    return error;
}

static uint64_t
read_sysctl(const char *name)
{
    uint64_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, NULL, 0) != 0) {
        printf("ace6-qual: sysctl %s errno=%d\n", name, errno);
        return 0;
    }
    return value;
}

static unsigned
memory_sample(const char *phase)
{
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t rc = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (rc != KERN_SUCCESS) {
        printf("ace6-qual: VM %s host_statistics=%d\n", phase, rc);
        return 0;
    }
    unsigned available = (unsigned)(((uint64_t)vm.free_count + vm.external_page_count) * getpagesize() / MIB);
    printf("ace6-qual: VM %s avail_mib=%u pool_mib=%llu compressed=%llu stored=%llu comp=%llu decomp=%llu\n",
        phase, available, read_sysctl("vm.compressor_bytes_used") / MIB,
        (uint64_t)vm.compressor_page_count, vm.total_uncompressed_pages_in_compressor,
        vm.compressions, vm.decompressions);
    return available;
}

static int
memory_child(void)
{
    size_t bytes = 256 * MIB;
    size_t page = getpagesize();
    uint8_t *map = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) return 1;
    for (size_t off = 0; off < bytes; off += page) memset(map + off, (unsigned char)(1 + off / page % 251), page);
    sleep(18);
    unsigned char sampled = ((volatile uint8_t *)map)[bytes - 1];
    return munmap(map, bytes) != 0 || sampled != (uint8_t)(1 + (bytes / page - 1) % 251);
}

static unsigned
qualify_memory(const char *program)
{
    /* K90's child workload capped for Ace 6's smaller physical window. */
    pid_t children[24];
    unsigned available = memory_sample("before");
    unsigned want = available > 1280 ? (available - 1280) / 256 : 0;
    if (want > sizeof(children) / sizeof(children[0])) want = sizeof(children) / sizeof(children[0]);
    unsigned started = 0;
    for (; started < want; ++started) {
        char *const args[] = {(char *)program, "memory-child", NULL};
        int err = posix_spawn(&children[started], program, NULL, NULL, args, environ);
        if (err != 0) {
            printf("ace6-qual: VM spawn error=%d\n", err);
            break;
        }
        usleep(120000);
    }
    for (unsigned n = 0; started && n < 4; ++n) {
        sleep(3);
        (void)memory_sample("loaded");
    }
    unsigned passed = 0;
    for (unsigned n = 0; n < started; ++n) {
        int status;
        pid_t result;
        do {
            result = waitpid(children[n], &status, 0);
        } while (result < 0 && errno == EINTR);
        if (result == children[n] && WIFEXITED(status) && WEXITSTATUS(status) == 0) ++passed;
    }
    (void)memory_sample("released");
    printf("ace6-qual: VM children=%u/%u mib=%u\n", passed, want, started * 256);
    return !want || passed != want;
}

int
main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "memory-child") == 0) return memory_child();
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("ace6-qual: begin vnode=%llu pool_size=%llu\n",
        read_sysctl("kern.maxvnodes"), read_sysctl("vm.compressor_pool_size"));
    pthread_t threads[4];
    struct system_reader readers[4] = {0};
    unsigned started = 0;
    uint64_t start = mach_continuous_time();
    for (; started < 4; ++started) {
        readers[started].lane = started;
        if (pthread_create(&threads[started], NULL, read_system, &readers[started]) != 0) break;
    }
    int data = qualify_data();
    unsigned bytes = 0, failures = 4 - started;
    for (unsigned n = 0; n < started; ++n) {
        pthread_join(threads[n], NULL);
        bytes += readers[n].bytes;
        if (readers[n].error) {
            printf("ace6-qual: System lane=%u errno=%d\n", n, readers[n].error);
            ++failures;
        }
    }
    mach_timebase_info_data_t timebase;
    mach_timebase_info(&timebase);
    printf("ace6-qual: I/O System_bytes=%u System_failures=%u Data_errno=%d elapsed_ms=%llu\n",
        bytes, failures, data, (mach_continuous_time() - start) * timebase.numer / timebase.denom / 1000000);
    unsigned memory = qualify_memory(argv[0]);
    printf("ace6-qual: done io=%u vm=%u\n", !failures && !data, !memory);
    return failures || data || memory;
}
