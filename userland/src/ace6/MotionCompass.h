/* Native 23G90 CLCompass7 type-2 vendor report on ff0c/8. */
#ifndef ACE6_MOTION_COMPASS_H
#define ACE6_MOTION_COMPASS_H

#define ACE6_COMPASS_USAGE_PAGE 0xff0c
#define ACE6_COMPASS_USAGE 8

struct __attribute__((packed)) ace6_compass_report {
	uint8_t type;
	int8_t level;
	uint16_t status;
	uint64_t session;
	uint32_t reserved;
	float field[3];
	float attitude[4];
	float angular_rate[3];
	float acceleration[3];
	float heading;
	float accuracy;
	float bias[3];
	float bias_variance[3];
};

_Static_assert(sizeof(struct ace6_compass_report) == 100 &&
    offsetof(struct ace6_compass_report, field) == 0x10 &&
    offsetof(struct ace6_compass_report, attitude) == 0x1c &&
    offsetof(struct ace6_compass_report, heading) == 0x44 &&
    offsetof(struct ace6_compass_report, bias_variance) == 0x58, "23G90 compass report layout");

static float
ace6_compass_float(uint32_t bits)
{
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

static bool
ace6_compass_encode(const struct ace6_compass_snapshot_v1 *sample, struct ace6_compass_report *report)
{
	const struct ace6_mag_calibration_v1 *cal = &sample->calibration;
	float enu[4];
	memcpy(enu, sample->rotation.xyzw, sizeof(enu));
	const float norm = sqrtf(enu[0] * enu[0] + enu[1] * enu[1] + enu[2] * enu[2] + enu[3] * enu[3]);
	if (!isfinite(norm) || fabsf(norm - 1.0f) > 0.01f || !(cal->flags & (ACE6_MAG_CAL_BIAS | ACE6_MAG_CAL_SCALE | ACE6_MAG_CAL_MATRIX))) return false;
	ace6_fusion_normalize(enu);

	/* Apply the same linear correction to the field and to its offset,
	 * since locationd subtracts the offset in the report's device axes. */
	float field[3], bias[3];
	for (unsigned i = 0; i < 3; i++) {
		const float raw = sample->raw[ACE6_MOTION_MAG].sample.sensor_xyz_milli[i] * 0.001f;
		field[i] = cal->flags & ACE6_MAG_CAL_SCALE ? raw * ace6_compass_float(cal->scale[i]) : raw;
		bias[i] = cal->flags & ACE6_MAG_CAL_BIAS ? ace6_compass_float(cal->bias[i]) : 0.0f;
	}
	*report = (struct ace6_compass_report){
		.type = 2, .level = (int8_t)cal->status, .status = ACE6_FUSION_INITIALIZED,
		/* SSC 0–3 reliability carries no heading error in degrees. */
		.heading = -1.0f, .accuracy = -1.0f,
	};
	float corrected[3];
	for (unsigned i = 0; i < 3; i++) {
		float raw = field[i], offset = bias[i];
		if (cal->flags & ACE6_MAG_CAL_MATRIX) {
			raw = offset = 0;
			for (unsigned j = 0; j < 3; j++) {
				const float k = ace6_compass_float(cal->matrix[3 * i + j]);
				raw += k * field[j];
				offset += k * bias[j];
			}
		}
		if (!isfinite(raw) || !isfinite(offset)) return false;
		report->field[i] = raw;
		report->bias[i] = offset;
		corrected[i] = raw - offset;
	}
	const float field_norm = hypotf(hypotf(corrected[0], corrected[1]), corrected[2]);
	if (!isfinite(field_norm) || field_norm <= 0.0f) return false;

	/* Rotate the handset's top edge (+Y) into ENU for clockwise azimuth. */
	const float x = enu[0], y = enu[1], z = enu[2], w = enu[3];
	const float east = 2.0f * (x * y - z * w);
	const float north = 1.0f - 2.0f * (x * x + z * z);
	if (hypotf(east, north) > 0.01f) {
		const float bearing = atan2f(east, north) * (180.0f / (float)M_PI);
		const float wrapped = bearing < 0.0f ? bearing + 360.0f : bearing;
		report->heading = wrapped >= 360.0f ? 0.0f : wrapped;
	}

	/* CoreMotion's magnetic-north frame is X north, Y west, Z up. */
	const float half = 0.7071067811865475f;
	const float attitude[4] = { half * (x + y), half * (y - x), half * (z - w), half * (z + w) };
	memcpy(report->attitude, attitude, sizeof(attitude));
	float gravity[3];
	ace6_fusion_gravity(enu, gravity);
	for (unsigned i = 0; i < 3; i++) {
		report->angular_rate[i] = sample->raw[ACE6_MOTION_GYRO].sample.sensor_xyz_milli[i] * 0.001f;
		report->acceleration[i] = sample->raw[ACE6_MOTION_ACCEL].sample.sensor_xyz_milli[i] / -9806.65f - gravity[i];
	}
	return true;
}

#endif
