/* The SSC reader owns this detector, including across batch discontinuities. */
#include "orientation_core.h"

static struct orient_detector motion_orientation;
static uint64_t motion_orientation_stamp;
static int motion_orientation_sent;

static void
motion_orientation_update(const ace6_motion_snapshot_v1 *sample)
{
	const uint64_t stamp = sample->received_at;
	if (!stamp) {
		orient_reset(&motion_orientation);
		motion_orientation_stamp = 0;
		motion_orientation_sent = ORIENT_UNKNOWN;
		return;
	}
	if (stamp <= motion_orientation_stamp) return;
	if (micros(stamp - motion_orientation_stamp) > 1000000) orient_reset(&motion_orientation);
	motion_orientation_stamp = stamp;
	const int32_t *xyz = sample->sensor_xyz_milli;
	/* SSC reports reaction in milli-m/s². The common detector takes gravity in milli-g. */
	const double scale = motion_sensors[ACE6_MOTION_ACCEL].scale * 1000.0;
	orient_update(&motion_orientation, (int32_t)(xyz[0] * scale), (int32_t)(xyz[1] * scale),
	    (int32_t)(xyz[2] * scale));
}

static void
motion_orientation_publish(void)
{
	const int orientation = motion_orientation.current;
	const uint64_t now = mach_absolute_time();
	if (orientation == ORIENT_UNKNOWN || orientation == motion_orientation_sent ||
	    motion_orientation_stamp > now || micros(now - motion_orientation_stamp) > 500000) return;
	if (motion_orientation_notify(orientation)) {
		motion_orientation_sent = orientation;
		say("ace6-motion-hid: device orientation=%d\n", orientation);
	}
}
