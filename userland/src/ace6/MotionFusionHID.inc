/* Opt-in 23G90 fusion reports on the SSC-backed virtual HID service. */
#include "MotionFusion.h"

extern IOHIDEventRef IOHIDEventCreateVendorDefinedEvent(CFAllocatorRef, uint64_t, uint32_t, uint32_t,
    uint32_t, const uint8_t *, CFIndex, uint32_t);

enum { ACE6_HID_FUSION = 1 }; /* kIOHIDEventTypeVendorDefined */

static struct ace6_motion_fusion motion_fusion;
static IOHIDServiceClientRef motion_fusion_service;
static struct service *motion_fusion_properties;
static struct ace6_fusion_report motion_fusion_latest;
static uint64_t motion_fusion_stamp;
static uint64_t motion_fusion_last_sent;

static IOHIDEventRef
motion_fusion_event(const struct ace6_fusion_report *report, uint64_t stamp)
{
	IOHIDEventRef event = IOHIDEventCreateVendorDefinedEvent(NULL, stamp, ACE6_FUSION_USAGE_PAGE,
	    ACE6_FUSION_USAGE, 0, (const uint8_t *)report, sizeof(*report), 0);
	if (event != NULL) IOHIDEventSetIntegerValue(event, FIELD_IS_BUILT_IN, 1);
	return event;
}

static IOHIDEventRef
motion_fusion_copy_event(void)
{
	os_unfair_lock_lock(&motion_hid_lock);
	const uint64_t stamp = motion_fusion_stamp;
	const struct ace6_fusion_report report = motion_fusion_latest;
	os_unfair_lock_unlock(&motion_hid_lock);
	return motion_hid_fresh(stamp, mach_absolute_time()) ? motion_fusion_event(&report, stamp) : NULL;
}

static void
motion_fusion_clear(void)
{
	ace6_fusion_reset(&motion_fusion);
	os_unfair_lock_lock(&motion_hid_lock);
	motion_fusion_stamp = 0;
	os_unfair_lock_unlock(&motion_hid_lock);
}

static void
motion_fusion_publish(const struct ace6_fusion_report *report, uint64_t stamp, long long interval)
{
	if (!motion_hid_fresh(stamp, mach_absolute_time())) return;
	os_unfair_lock_lock(&motion_hid_lock);
	motion_fusion_latest = *report;
	motion_fusion_stamp = stamp;
	os_unfair_lock_unlock(&motion_hid_lock);
	if (interval > 0 && motion_fusion_last_sent && micros(stamp - motion_fusion_last_sent) < (uint64_t)interval) return;
	IOHIDEventRef event = motion_fusion_event(report, stamp);
	if (event == NULL) return;
	if (IOHIDVirtualServiceClientDispatchEvent(motion_fusion_service, event)) {
		if (!motion_fusion_last_sent) say("ace6-motion-hid: first fusion event sent\n");
		motion_fusion_last_sent = stamp;
	}
	CFRelease(event);
}

static void
motion_fusion_drain(const struct ace6_motion_batch *batch)
{
	if (motion_fusion_service == NULL) return;
	const long long interval = atomic_load_explicit(&motion_fusion_properties->report_interval, memory_order_relaxed);
	if (interval == 0 || batch->streams[ACE6_MOTION_ACCEL].discontinuity ||
	    batch->streams[ACE6_MOTION_GYRO].discontinuity) motion_fusion_clear();
	if (interval == 0) return;
	struct ace6_fusion_queue *queues[] = { &motion_fusion.accel, &motion_fusion.gyro };
	for (unsigned i = 0; i < ACE6_MOTION_INERTIAL_STREAMS; i++) {
		const struct ace6_motion_batch_stream *channel = &batch->streams[i];
		for (unsigned j = 0; j < channel->count && j < ACE6_MOTION_BATCH_SIZE; j++) {
			ace6_fusion_push(&motion_fusion, queues[i], &channel->frames[j]);
		}
	}
	struct ace6_fusion_report report;
	uint64_t stamp;
	while (ace6_fusion_next(&motion_fusion, &report, &stamp)) motion_fusion_publish(&report, stamp, interval);
}

static void
motion_fusion_register(IOHIDEventSystemClientRef client)
{
	motion_fusion_service = make_input_service(client, "Ace 6 device motion", ACE6_FUSION_USAGE_PAGE,
	    ACE6_FUSION_USAGE, false, false, ACE6_HID_FUSION, CFSTR("SSC"), &motion_fusion_properties);
	if (motion_fusion_service == NULL) say("ace6-motion-hid: could not register device motion\n");
}

static void
motion_fusion_remove(void)
{
	if (motion_fusion_service == NULL) return;
	motion_fusion_clear();
	IOHIDVirtualServiceClientRemove(motion_fusion_service);
	CFRelease(motion_fusion_service);
	motion_fusion_service = NULL;
}
