#include "ShaderCachePaths.h"

/* Data has been restored. Reserve separate roots for the system, mobile,
 * and iconservices UIDs used by the K90 Metal processes. */
static void
ace6_prepare_shader_cache(void)
{
	static const struct { const char *path; unsigned uid; } dirs[] = {
		{ ACE6_CACHE_ROOT "/0", 0 },
		{ ACE6_CACHE_ROOT "/254", 254 },
#ifdef ACE6_EXTENDED_SHADER_CACHE
		{ ACE6_CACHE_ROOT "/276", 276 },
#endif
		{ ACE6_CACHE_ROOT "/501", 501 },
	};
	struct stat st;
	if (lstat("/private/var/db", &st) || (st.st_mode & S_IFMT) != S_IFDIR || st.st_uid != 0)
		return;
	mkdir(ACE6_CACHE_ROOT, 0755);
	if (lstat(ACE6_CACHE_ROOT, &st) || (st.st_mode & S_IFMT) != S_IFDIR ||
	    st.st_uid != 0 || (st.st_mode & 0022))
		return;
	for (unsigned i = 0; i < sizeof(dirs) / sizeof(dirs[0]); ++i) {
		const char *path = dirs[i].path;
		unsigned uid = dirs[i].uid;
		mkdir(path, 0700);
		int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW, 0);
		if (fd < 0) continue;
		int ready = !fstat(fd, &st) && (st.st_mode & 0777) == 0700 &&
		    (st.st_uid == uid || (st.st_uid == 0 && !fchown(fd, uid, 0)));
		close(fd);
		printf("ace6-cache: uid=%u root_ready=%d\n", uid, ready);
	}
}
