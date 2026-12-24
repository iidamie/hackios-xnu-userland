/* Off until motion-15 native acceptance. Uses the same raw sensor reader. */
#include "MotionCompass.h"

static IOHIDServiceClientRef motion_compass_service;
static struct service *motion_compass_properties;
static struct ace6_compass_report motion_compass_report;
static uint64_t motion_compass_stamp, motion_compass_last_sent;

static bool
motion_compass_fresh(uint64_t stamp, uint64_t now)
{
	return stamp != 0 && stamp <= now && micros(now - stamp) <= 500000;
}

static IOHIDEventRef
motion_compass_event(const struct ace6_compass_report *report, uint64_t stamp)
{
	IOHIDEventRef event = IOHIDEventCreateVendorDefinedEvent(NULL, stamp, ACE6_COMPASS_USAGE_PAGE,
	    ACE6_COMPASS_USAGE, 0, (const uint8_t *)report, sizeof(*report), 0);
	if (event) IOHIDEventSetIntegerValue(event, FIELD_IS_BUILT_IN, 1);
	return event;
}

static IOHIDEventRef
motion_compass_copy_event(const struct service *state)
{
	if (atomic_load_explicit(&state->report_interval, memory_order_relaxed) == 0) return NULL;
	os_unfair_lock_lock(&motion_hid_lock);
	const uint64_t stamp = motion_compass_stamp;
	const struct ace6_compass_report report = motion_compass_report;
	os_unfair_lock_unlock(&motion_hid_lock);
	return motion_compass_fresh(stamp, mach_absolute_time()) ? motion_compass_event(&report, stamp) : NULL;
}

static void
motion_compass_clear(void)
{
	os_unfair_lock_lock(&motion_hid_lock);
	motion_compass_stamp = 0;
	os_unfair_lock_unlock(&motion_hid_lock);
}

static void
motion_compass_drain(const struct ace6_compass_snapshot_v1 *sample)
{
	if (!motion_compass_service) return;
	const uint64_t stamp = sample->rotation.sampled_at;
	const long long interval = atomic_load_explicit(&motion_compass_properties->report_interval, memory_order_relaxed);
	if (interval == 0 || !motion_compass_fresh(stamp, mach_absolute_time()) || stamp < motion_compass_last_sent) {
		motion_compass_clear();
		return;
	}
	if (stamp != motion_compass_stamp) {
		struct ace6_compass_report report;
		if (!ace6_compass_encode(sample, &report)) {
			motion_compass_clear();
			return;
		}
		os_unfair_lock_lock(&motion_hid_lock);
		motion_compass_report = report;
		motion_compass_stamp = stamp;
		os_unfair_lock_unlock(&motion_hid_lock);
	}
	if (stamp == motion_compass_last_sent || (interval > 0 && motion_compass_last_sent &&
	    micros(stamp - motion_compass_last_sent) < (uint64_t)interval)) return;
	IOHIDEventRef event = motion_compass_event(&motion_compass_report, stamp);
	if (!event) return;
	if (IOHIDVirtualServiceClientDispatchEvent(motion_compass_service, event)) {
		if (!motion_compass_last_sent) say("ace6-motion-hid: first compass event sent\n");
		motion_compass_last_sent = stamp;
	}
	CFRelease(event);
}

static void
motion_compass_register(IOHIDEventSystemClientRef client)
{
	motion_compass_service = make_input_service(client, "Ace 6 device compass", ACE6_COMPASS_USAGE_PAGE,
	    ACE6_COMPASS_USAGE, false, false, ACE6_HID_FUSION, CFSTR("SSC"), &motion_compass_properties);
	if (!motion_compass_service) say("ace6-motion-hid: could not register device compass\n");
}

static void
motion_compass_remove(void)
{
	if (!motion_compass_service) return;
	motion_compass_clear();
	IOHIDVirtualServiceClientRemove(motion_compass_service);
	CFRelease(motion_compass_service);
	motion_compass_service = NULL;
}
