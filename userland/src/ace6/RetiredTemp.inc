/* launchd moves old temporary trees into /private/var/dirs_cleaner.
 * var_store excludes them from its archive. With persistent APFS, PID 1
 * can retire the old batches before launchd starts the next generation. */
enum {
	TEMP_OPENAT = 463, TEMP_UNLINKAT = 472, /* XNU bsd/kern/syscalls.master */
	TEMP_REMOVEDIR = 0x80,                 /* Darwin AT_REMOVEDIR */
	TEMP_ENOENT = 2, TEMP_EIO = 5, TEMP_EINVAL = 22,
};

struct retired_temp {
	int root;
	int32_t device;
	unsigned batches, removed;
};

static int
retired_batch(const char *name)
{
	if (strlen(name) != 2) return 0;
	for (unsigned i = 0; i < 2; i++) {
		char c = name[i];
		if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return 0;
	}
	return 1;
}

static int reclaim_directory(struct retired_temp *run, int fd, unsigned depth);

static int
reclaim_entry(struct retired_temp *run, int fd, unsigned depth, const struct dirent *de)
{
	const char *name = de->d_name;
	if (!strcmp(name, ".") || !strcmp(name, "..")) return 0;
	int directory = de->d_type == DT_DIR;
	if (!depth && (!directory || !retired_batch(name))) return 0;
	if (directory) {
		int child = (int)mini_syscall(TEMP_OPENAT, fd, (long)name,
		    O_RDONLY | O_DIRECTORY | O_NOFOLLOW, 0, 0, 0);
		if (child < 0) return errno;
		int error = reclaim_directory(run, child, depth + 1);
		close(child);
		if (error) return error;
	}
	/* unlinkat removes a symlink itself, including dangling ones. */
	if (mini_syscall(TEMP_UNLINKAT, fd, (long)name, directory ? TEMP_REMOVEDIR : 0, 0, 0, 0) < 0)
		return errno;
	if (!depth) run->batches++;
	/* Bound the initial migration's transaction size. A partial batch
	 * remains under the same name for the next boot to finish. */
	if (++run->removed % 512 == 0 && fsync(run->root) < 0) return errno;
	return 0;
}

static int
reclaim_directory(struct retired_temp *run, int fd, unsigned depth)
{
	uint64_t buffer[256];
	struct stat st;
	if (fstat(fd, &st) < 0) return errno;
	if (st.st_dev != run->device || depth > 32) return TEMP_EINVAL;
	if (depth == 0 && (st.st_uid != 0 || (st.st_mode & 0022))) return TEMP_EINVAL;
	off_t pos = 0;
	ssize_t n;
	while ((n = getdirentries(fd, buffer, sizeof(buffer), &pos)) > 0) {
		unsigned before = run->removed;
		for (size_t at = 0; at < (size_t)n;) {
			const struct dirent *de = (const void *)((const char *)buffer + at);
			size_t header = offsetof(struct dirent, d_name);
			if ((size_t)n - at < header || de->d_reclen > (size_t)n - at ||
			    de->d_reclen <= header + de->d_namlen || de->d_namlen >= sizeof(de->d_name)) return TEMP_EIO;
			at += de->d_reclen;
			if (!de->d_namlen || de->d_name[de->d_namlen] || strlen(de->d_name) != de->d_namlen ||
			    strchr(de->d_name, '/')) return TEMP_EIO;
			int error = reclaim_entry(run, fd, depth, de);
			if (error) return error;
		}
		/* APFS cookies include a hash collision index. Restart after a
		 * page of removals so a shorter run cannot skip a name. */
		if (before != run->removed && lseek(fd, 0, SEEK_SET) < 0) return errno;
	}
	return n < 0 ? errno : 0;
}

static void
ace6_reclaim_retired_temp(int32_t device)
{
	int fd = open("/private/var/dirs_cleaner", O_RDONLY | O_DIRECTORY | O_NOFOLLOW, 0);
	if (fd < 0) {
		if (errno != TEMP_ENOENT) printf("ace6-ufs: retired temp open error=%d\n", errno);
		return;
	}
	struct retired_temp run = { .root = fd, .device = device };
	int error = reclaim_directory(&run, fd, 0);
	if (run.removed && fsync(fd) < 0 && !error) error = errno;
	close(fd);
	printf("ace6-ufs: retired temp batches=%u removed=%u error=%d\n", run.batches, run.removed, error);
}
