#include <sys/stat.h>
#include <unistd.h>
#include "ShaderCachePaths.h"

static void
ace6_select_shader_cache(const char *process)
{
    struct stat st;
    uid_t uid = geteuid();
    char root[sizeof(ACE6_CACHE_ROOT) + 12];
    char path[sizeof(root) + 8];
    snprintf(root, sizeof(root), "%s/%u", ACE6_CACHE_ROOT, (unsigned)uid);
    if (lstat(root, &st) || !S_ISDIR(st.st_mode) || st.st_uid != uid || (st.st_mode & 0777) != 0700)
        return;

    snprintf(path, sizeof(path), "%s/nir", root);
    int nir = setenv("RWA_NIR_CACHE_DIR", path, 1) == 0;
    snprintf(path, sizeof(path), "%s/ir3", root);
    int ir3 = setenv("MESA_SHADER_CACHE_DIR", path, 1) == 0;
    setenv("MESA_SHADER_CACHE_MAX_SIZE", "128M", 0);
    char line[160];
#ifdef ACE6_PRIVATE_PIPELINE_CACHE
    int pipeline = setenv("ACE6_PIPELINE_CACHE_DIR", root, 1) == 0;
#endif
#ifdef ACE6_PRIVATE_AIR_CACHE
    snprintf(path, sizeof(path), "%s/air-v2", root);
    int air = setenv("ACE6_STITCHED_AIR_CACHE_DIR", path, 1) == 0;
#ifdef ACE6_PRIVATE_PIPELINE_CACHE
    snprintf(line, sizeof(line), "ace6-cache: %s uid=%u nir=%d ir3=%d air=%d pipeline=%d\n",
        process, (unsigned)uid, nir, ir3, air, pipeline);
#else
    snprintf(line, sizeof(line), "ace6-cache: %s uid=%u nir=%d ir3=%d air=%d\n",
        process, (unsigned)uid, nir, ir3, air);
#endif
#else
    snprintf(line, sizeof(line), "ace6-cache: %s uid=%u nir=%d ir3=%d\n", process, (unsigned)uid, nir, ir3);
#endif
    sysctlbyname("kern.annibale.say", NULL, NULL, line, strlen(line) + 1);
}
