/* SSC raw motion bridge. HID usages, event fields and units follow K90
 * input26_service.c (9b525ef), Copyright (c) 2026 OOSEX GANG, MIT.
 */
#include "ace6_sensors.h"
#include <sys/ioctl.h>

extern IOHIDEventRef IOHIDEventCreateAccelerometerEvent(CFAllocatorRef, uint64_t, double, double, double, uint32_t);
extern IOHIDEventRef IOHIDEventCreateGyroEvent(CFAllocatorRef, uint64_t, double, double, double, uint32_t);

enum { ACE6_HID_ACCEL = 13, ACE6_HID_GYRO = 20 };

static struct motion_hid_stream {
	struct ace6_motion_snapshot_v2 sample;
	IOHIDServiceClientRef service;
	struct service *properties;
	uint64_t last_sent;
	unsigned sent;
} motion_hid_streams[ACE6_MOTION_STREAMS];
static os_unfair_lock motion_hid_lock = OS_UNFAIR_LOCK_INIT;

static bool
motion_hid_fresh(uint64_t timestamp, uint64_t now)
{
	return timestamp != 0 && timestamp <= now && micros(now - timestamp) <= 2000000;
}

static IOHIDEventRef
motion_hid_event(uint32_t type, const struct ace6_motion_snapshot_v2 *sample)
{
	const bool accel = type == ACE6_HID_ACCEL;
	const double scale = accel ? -1.0 / 9806.65 : 1.0 / 1000.0;
	const int32_t *xyz = sample->sample.sensor_xyz_milli;
	IOHIDEventRef event = (accel ? IOHIDEventCreateAccelerometerEvent : IOHIDEventCreateGyroEvent)(
	    NULL, sample->sample.received_at, xyz[0] * scale, xyz[1] * scale, xyz[2] * scale, 0);
	if (event != NULL) {
		IOHIDEventSetIntegerValue(event, FIELD_IS_BUILT_IN, 1);
		if (accel) IOHIDEventSetIntegerValue(event, 0xd0003, 0);
	}
	return event;
}

static IOHIDEventRef
motion_hid_copy_event(__unused void *target, void *refcon, __unused IOHIDServiceClientRef service,
    uint32_t type, __unused IOHIDEventRef matching, __unused uint32_t options)
{
	const struct service *state = refcon;
	if (type != state->motion_type) return NULL;
	unsigned index = type == ACE6_HID_ACCEL ? ACE6_MOTION_ACCEL : ACE6_MOTION_GYRO;
	os_unfair_lock_lock(&motion_hid_lock);
	struct ace6_motion_snapshot_v2 sample = motion_hid_streams[index].sample;
	os_unfair_lock_unlock(&motion_hid_lock);
	return motion_hid_fresh(sample.sample.received_at, mach_absolute_time()) ? motion_hid_event(type, &sample) : NULL;
}

static void
motion_hid_update(struct motion_hid_stream *stream, const struct ace6_motion_snapshot_v2 *sample)
{
	os_unfair_lock_lock(&motion_hid_lock);
	const uint64_t previous = stream->sample.sample.received_at;
	const uint32_t sequence = stream->sample.sample.sequence;
	stream->sample = *sample;
	os_unfair_lock_unlock(&motion_hid_lock);

	const uint64_t stamp = sample->sample.received_at;
	if (stamp == 0) stream->last_sent = 0;
	if (stream->service == NULL || (stamp == previous && sample->sample.sequence == sequence) ||
	    !motion_hid_fresh(stamp, mach_absolute_time())) return;
	const long long interval = atomic_load_explicit(&stream->properties->report_interval, memory_order_relaxed);
	if (interval == 0 || (stream->last_sent && stamp <= stream->last_sent) ||
	    (interval > 0 && stream->last_sent && micros(stamp - stream->last_sent) < (uint64_t)interval)) return;
	IOHIDEventRef event = motion_hid_event(stream->properties->motion_type, sample);
	if (event == NULL) return;
	bool sent = IOHIDVirtualServiceClientDispatchEvent(stream->service, event);
	CFRelease(event);
	if (sent) {
		stream->last_sent = stamp;
		if (++stream->sent == 1) {
			say("ace6-motion-hid: first %s event sent\n", stream->properties->motion_type == ACE6_HID_ACCEL ? "accel" : "gyro");
		}
	}
}

static int
motion_hid_wait(int fd, struct ace6_motion_update *update)
{
	int error;
	do {
		error = ioctl(fd, ACE6_SENSORS_WAIT_MOTION, update);
	} while (error != 0 && errno == EINTR);
	return error;
}

static void *
motion_hid_run(void *context)
{
	IOHIDEventSystemClientRef client = context;
	pthread_setname_np("ace6 motion HID");
	int fd = -1;
	for (unsigned attempt = 0; attempt < 60; attempt++) {
		fd = open(ACE6_SENSORS_DEVICE, O_RDONLY | O_CLOEXEC);
		if (fd >= 0 || (errno != ENOENT && errno != EINTR)) break;
		sleep(1);
	}
	if (fd < 0) {
		say("ace6-motion-hid: cannot open sensor device: %s\n", strerror(errno));
		return NULL;
	}

	struct ace6_motion_update update = { 0 };
	if (motion_hid_wait(fd, &update) != 0) {
		say("ace6-motion-hid: cannot read sensor interface: %s\n", strerror(errno));
		close(fd);
		return NULL;
	}

	static const struct {
		const char *name;
		int usage;
		uint32_t type;
	} sensors[ACE6_MOTION_STREAMS] = {
		[ACE6_MOTION_ACCEL] = { "Ace 6 accelerometer", 3, ACE6_HID_ACCEL },
		[ACE6_MOTION_GYRO] = { "Ace 6 gyroscope", 9, ACE6_HID_GYRO },
	};
	bool registered = false;
	for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
		struct motion_hid_stream *stream = &motion_hid_streams[i];
		stream->service = make_input_service(client, sensors[i].name, 0xff00, sensors[i].usage,
		    false, sensors[i].type, &stream->properties);
		registered |= stream->service != NULL;
		if (stream->service == NULL) say("ace6-motion-hid: could not register %s\n", sensors[i].name);
	}
	if (registered) {
		do {
			for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
				motion_hid_update(&motion_hid_streams[i], &update.streams[i]);
			}
		} while (motion_hid_wait(fd, &update) == 0);
	}
	for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
		struct motion_hid_stream *stream = &motion_hid_streams[i];
		if (stream->service != NULL) {
			const struct ace6_motion_snapshot_v2 empty = { 0 };
			motion_hid_update(stream, &empty);
			IOHIDVirtualServiceClientRemove(stream->service);
			CFRelease(stream->service);
		}
	}
	close(fd);
	return NULL;
}

static bool
motion_hid_start(IOHIDEventSystemClientRef client)
{
	char bootargs[4096] = { 0 };
	size_t size = sizeof(bootargs) - 1;
	if (sysctlbyname("kern.bootargs", bootargs, &size, NULL, 0) != 0) return false;
	char *next = NULL;
	for (const char *arg = strtok_r(bootargs, " \t", &next); arg != NULL; arg = strtok_r(NULL, " \t", &next)) {
		if (strcmp(arg, "ace6_motion=1") == 0) {
			pthread_t thread;
			const int error = pthread_create(&thread, NULL, motion_hid_run, (void *)client);
			if (error == 0) pthread_detach(thread);
			else say("ace6-motion-hid: cannot start reader: %s\n", strerror(error));
			return true;
		}
	}
	return false;
}
