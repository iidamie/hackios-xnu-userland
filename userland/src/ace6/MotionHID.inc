/* SSC raw motion bridge. HID usages, event fields and units follow K90
 * input26_service.c and input26_mag.c (9b525ef), Copyright (c) 2026 OOSEX GANG, MIT.
 */
#include "ace6_sensors.h"
#include <sys/ioctl.h>

extern IOHIDEventRef IOHIDEventCreateAccelerometerEvent(CFAllocatorRef, uint64_t, double, double, double, uint32_t);
extern IOHIDEventRef IOHIDEventCreateGyroEvent(CFAllocatorRef, uint64_t, double, double, double, uint32_t);
extern IOHIDEventRef IOHIDEventCreateCompassEvent(CFAllocatorRef, uint64_t, double, double, double, uint32_t);

enum { ACE6_HID_ACCEL = 13, ACE6_HID_GYRO = 20, ACE6_HID_MAG = 21 };

static const struct {
	const char *name, *log_name;
	int usage;
	uint32_t type;
	double scale;
	IOHIDEventRef (*create)(CFAllocatorRef, uint64_t, double, double, double, uint32_t);
} motion_sensors[ACE6_MOTION_STREAMS] = {
	[ACE6_MOTION_ACCEL] = { "Ace 6 accelerometer", "accel", 3, ACE6_HID_ACCEL, -1.0 / 9806.65, IOHIDEventCreateAccelerometerEvent },
	[ACE6_MOTION_GYRO] = { "Ace 6 gyroscope", "gyro", 9, ACE6_HID_GYRO, 1.0 / 1000.0, IOHIDEventCreateGyroEvent },
	[ACE6_MOTION_MAG] = { "Ace 6 magnetometer", "mag", 10, ACE6_HID_MAG, 1.0 / 1000.0, IOHIDEventCreateCompassEvent },
};

static struct motion_hid_stream {
	struct ace6_motion_snapshot_v2 sample;
	IOHIDServiceClientRef service;
	struct service *properties;
	uint64_t last_sample;
	uint64_t last_sent;
	unsigned sent;
} motion_hid_streams[ACE6_MOTION_STREAMS];
static os_unfair_lock motion_hid_lock = OS_UNFAIR_LOCK_INIT;

static bool
motion_hid_fresh(uint64_t timestamp, uint64_t now)
{
	return timestamp != 0 && timestamp <= now && micros(now - timestamp) <= 2000000;
}

#include "MotionFusionHID.inc"
#include "MotionCompassHID.inc"
#include "MotionOrientation.inc"

static IOHIDEventRef
motion_hid_event(unsigned index, const struct ace6_motion_snapshot_v2 *sample)
{
	const double scale = motion_sensors[index].scale;
	const int32_t *xyz = sample->sample.sensor_xyz_milli;
	IOHIDEventRef event = motion_sensors[index].create(
	    NULL, sample->sample.received_at, xyz[0] * scale, xyz[1] * scale, xyz[2] * scale, 0);
	if (event != NULL) {
		IOHIDEventSetIntegerValue(event, FIELD_IS_BUILT_IN, 1);
		if (index == ACE6_MOTION_ACCEL) IOHIDEventSetIntegerValue(event, 0xd0003, 0);
	}
	return event;
}

static IOHIDEventRef
motion_hid_copy_event(__unused void *target, void *refcon, __unused IOHIDServiceClientRef service,
    uint32_t type, __unused IOHIDEventRef matching, __unused uint32_t options)
{
	const struct service *state = refcon;
	if (type != state->motion_type) return NULL;
	if (type == ACE6_HID_FUSION) {
		return state->motion_usage == ACE6_COMPASS_USAGE ? motion_compass_copy_event(state) : motion_fusion_copy_event();
	}
	for (unsigned index = 0; index < ACE6_MOTION_STREAMS; index++) {
		if (type != motion_sensors[index].type) continue;
		os_unfair_lock_lock(&motion_hid_lock);
		struct ace6_motion_snapshot_v2 sample = motion_hid_streams[index].sample;
		os_unfair_lock_unlock(&motion_hid_lock);
		return motion_hid_fresh(sample.sample.received_at, mach_absolute_time()) ? motion_hid_event(index, &sample) : NULL;
	}
	return NULL;
}

static void
motion_hid_update(struct motion_hid_stream *stream, const struct ace6_motion_snapshot_v2 *sample)
{
	os_unfair_lock_lock(&motion_hid_lock);
	const uint64_t previous = stream->sample.sample.received_at;
	const uint32_t sequence = stream->sample.sample.sequence;
	const uint64_t stamp = sample->sample.received_at;
	if (stamp && stamp < stream->last_sample) {
		os_unfair_lock_unlock(&motion_hid_lock);
		return;
	}
	stream->sample = *sample;
	if (stamp) stream->last_sample = stamp;
	os_unfair_lock_unlock(&motion_hid_lock);

	const bool fresh = motion_hid_fresh(stamp, mach_absolute_time());
	unsigned index = (unsigned)(stream - motion_hid_streams);
	if (index == ACE6_MOTION_ACCEL && (!stamp || fresh)) motion_orientation_update(&sample->sample);
	if (stream->service == NULL || (stamp == previous && sample->sample.sequence == sequence) || !fresh) return;
	const long long interval = atomic_load_explicit(&stream->properties->report_interval, memory_order_relaxed);
	if (interval == 0 || (stream->last_sent && stamp <= stream->last_sent) ||
	    (interval > 0 && stream->last_sent && micros(stamp - stream->last_sent) < (uint64_t)interval)) return;
	IOHIDEventRef event = motion_hid_event(index, sample);
	if (event == NULL) return;
	bool sent = IOHIDVirtualServiceClientDispatchEvent(stream->service, event);
	CFRelease(event);
	if (sent) {
		stream->last_sent = stamp;
		if (++stream->sent == 1) {
			say("ace6-motion-hid: first %s event sent\n", motion_sensors[index].log_name);
		}
	}
}

static int
motion_hid_wait(int fd, struct ace6_motion_update_v2 *update, bool *legacy)
{
	int error;
	if (!*legacy) {
		do {
			error = ioctl(fd, ACE6_SENSORS_WAIT_MOTION_V2, update);
		} while (error != 0 && errno == EINTR);
		if (error == 0 || errno != ENOTTY) return error;
		*legacy = true;
	}
	struct ace6_motion_update old = { .revision = update->revision };
	do {
		error = ioctl(fd, ACE6_SENSORS_WAIT_MOTION, &old);
	} while (error != 0 && errno == EINTR);
	if (error == 0) {
		update->revision = old.revision;
		memcpy(update->streams, old.streams, sizeof(old.streams));
	}
	return error;
}

static int
motion_hid_read_batch(int fd, struct ace6_motion_batch *batch)
{
	int error;
	do {
		error = ioctl(fd, ACE6_SENSORS_WAIT_BATCH, batch);
	} while (error != 0 && errno == EINTR);
	return error;
}

static void
motion_hid_register(IOHIDEventSystemClientRef client, unsigned index)
{
	struct motion_hid_stream *stream = &motion_hid_streams[index];
	stream->service = make_input_service(client, motion_sensors[index].name, 0xff00, motion_sensors[index].usage,
	    false, index != ACE6_MOTION_MAG, motion_sensors[index].type, CFSTR("SPI"), &stream->properties);
	if (stream->service == NULL) say("ace6-motion-hid: could not register %s\n", motion_sensors[index].name);
}

static void
motion_hid_publish(IOHIDEventSystemClientRef client, unsigned index, const struct ace6_motion_snapshot_v2 *sample,
    bool *mag_attempted)
{
	if (index == ACE6_MOTION_MAG && !*mag_attempted && motion_hid_fresh(sample->sample.received_at, mach_absolute_time())) {
		motion_hid_register(client, index);
		*mag_attempted = true;
	}
	motion_hid_update(&motion_hid_streams[index], sample);
}

static void
motion_hid_drain(IOHIDEventSystemClientRef client, const struct ace6_motion_batch *batch, bool *mag_attempted)
{
	for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
		const struct ace6_motion_batch_stream *channel = &batch->streams[i];
		if (channel->discontinuity) {
			motion_hid_update(&motion_hid_streams[i], &(struct ace6_motion_snapshot_v2){ 0 });
		}
		for (unsigned j = 0; j < channel->count && j < ACE6_MOTION_BATCH_SIZE; j++) {
			const struct ace6_motion_frame *frame = &channel->frames[j];
			struct ace6_motion_snapshot_v2 sample = frame->snapshot;
			if (frame->sampled_at) sample.sample.received_at = frame->sampled_at;
			motion_hid_publish(client, i, &sample, mag_attempted);
		}
	}
	motion_orientation_publish();
}

static bool motion_fusion_requested;
static bool motion_compass_requested;

static int
motion_hid_read_compass(int fd, struct ace6_motion_compass_batch_v1 *batch)
{
	int error;
	do {
		error = ioctl(fd, ACE6_SENSORS_WAIT_COMPASS_BATCH_V1, batch);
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

	struct ace6_motion_update_v2 update = { 0 };
	struct ace6_motion_compass_batch_v1 capture = { 0 };
	struct ace6_motion_batch *batch = &capture.motion;
	for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
		batch->streams[i].cursor = ACE6_MOTION_CURSOR_LATEST;
	}
	bool using_compass = motion_compass_requested;
	int error = using_compass ? motion_hid_read_compass(fd, &capture) : motion_hid_read_batch(fd, batch);
	if (using_compass && error != 0 && errno == ENOTTY) {
		using_compass = false;
		error = motion_hid_read_batch(fd, batch);
	}
	const bool using_batch = error == 0;
	bool legacy = false;
	if (!using_batch && (errno != ENOTTY || motion_hid_wait(fd, &update, &legacy) != 0)) {
		say("ace6-motion-hid: cannot read sensor interface: %s\n", strerror(errno));
		close(fd);
		return NULL;
	}

	for (unsigned i = 0; i < ACE6_MOTION_INERTIAL_STREAMS; i++) {
		motion_hid_register(client, i);
	}
	bool mag_attempted = false;
	if (using_batch) {
		if (motion_fusion_requested) motion_fusion_register(client);
		if (using_compass) motion_compass_register(client);
		do {
			motion_hid_drain(client, batch, &mag_attempted);
			motion_fusion_drain(batch);
			if (using_compass) motion_compass_drain(&capture.compass);
		} while ((using_compass ? motion_hid_read_compass(fd, &capture) : motion_hid_read_batch(fd, batch)) == 0);
		motion_compass_remove();
		motion_fusion_remove();
	} else {
		do {
			for (unsigned i = 0; i < ACE6_MOTION_STREAMS; i++) {
				motion_hid_publish(client, i, &update.streams[i], &mag_attempted);
			}
			motion_orientation_publish();
		} while (motion_hid_wait(fd, &update, &legacy) == 0);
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
	bool enabled = false;
	for (const char *arg = strtok_r(bootargs, " \t", &next); arg != NULL; arg = strtok_r(NULL, " \t", &next)) {
		if (strcmp(arg, "ace6_motion=1") == 0) enabled = true;
	}
	if (!enabled) return false;
	/* Resident boots leave little room in XNU's command line. The auxiliary
	 * volume opts in independently of the validated hardware arguments. */
	motion_fusion_requested = access("/hakios/etc/ace6-motion-fusion", F_OK) == 0;
	motion_compass_requested = access("/hakios/etc/ace6-motion-compass", F_OK) == 0;
	pthread_t thread;
	const int error = pthread_create(&thread, NULL, motion_hid_run, (void *)client);
	if (error == 0) pthread_detach(thread);
	else say("ace6-motion-hid: cannot start reader: %s\n", strerror(error));
	return true;
}
