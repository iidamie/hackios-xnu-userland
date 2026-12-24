/* K90 input26_motion_fusion.c (9b525ef), Copyright (c) 2026 OOSEX GANG.
 * SPDX-License-Identifier: MIT
 * Ace 6 pairs accelerometer and gyro samples on their shared SSC QTimer.
 */
#ifndef ACE6_MOTION_FUSION_H
#define ACE6_MOTION_FUSION_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "ace6_sensors.h"

#define ACE6_FUSION_QUEUE 32
#define ACE6_FUSION_SSC_HZ UINT64_C(19200000)
#define ACE6_FUSION_MAX_GAP (ACE6_FUSION_SSC_HZ / 4)
#define ACE6_FUSION_USAGE_PAGE 0xff0c
#define ACE6_FUSION_USAGE 5

enum { ACE6_FUSION_INITIALIZED = 0x0100 };

struct __attribute__((packed)) ace6_fusion_report {
	uint8_t type;
	uint16_t status;
	uint8_t reserved;
	uint64_t sequence;
	float quaternion[4];
	float rate[3];
	float user_acceleration[3];
};

_Static_assert(sizeof(struct ace6_fusion_report) == 52 &&
    offsetof(struct ace6_fusion_report, quaternion) == 12 &&
    offsetof(struct ace6_fusion_report, user_acceleration) == 40, "23G90 SPU type-3 layout");

struct ace6_fusion_sample {
	uint64_t ticks, stamp;
	int32_t axes[3];
};

struct ace6_fusion_queue {
	struct ace6_fusion_sample samples[ACE6_FUSION_QUEUE];
	unsigned first, count;
};

struct ace6_motion_fusion {
	struct ace6_fusion_queue accel, gyro;
	uint64_t gyro_ticks, sequence, last_stamp;
	float quaternion[4], bias[3];
};

static void
ace6_fusion_reset(struct ace6_motion_fusion *fusion)
{
	fusion->accel.first = fusion->accel.count = 0;
	fusion->gyro.first = fusion->gyro.count = 0;
	fusion->gyro_ticks = 0;
	memset(fusion->bias, 0, sizeof(fusion->bias));
	/* Keep report IDs and AP timestamps monotonic across SSC resets. */
}

static struct ace6_fusion_sample *
ace6_fusion_at(struct ace6_fusion_queue *queue, unsigned offset)
{
	return &queue->samples[(queue->first + offset) % ACE6_FUSION_QUEUE];
}

static void
ace6_fusion_pop(struct ace6_fusion_queue *queue)
{
	queue->first = (queue->first + 1) % ACE6_FUSION_QUEUE;
	queue->count--;
}

static void
ace6_fusion_push(struct ace6_motion_fusion *fusion, struct ace6_fusion_queue *queue,
    const struct ace6_motion_frame *frame)
{
	const struct ace6_motion_snapshot_v2 *sample = &frame->snapshot;
	if (!(sample->flags & ACE6_MOTION_HAS_SSC_TICKS) || !sample->ssc_ticks || !frame->sampled_at) return;
	if (queue->count && sample->ssc_ticks <= ace6_fusion_at(queue, queue->count - 1)->ticks) return;
	if (queue->count == ACE6_FUSION_QUEUE) {
		if (queue == &fusion->gyro) ace6_fusion_reset(fusion);
		else ace6_fusion_pop(queue);
	}
	struct ace6_fusion_sample *slot = ace6_fusion_at(queue, queue->count++);
	slot->ticks = sample->ssc_ticks;
	slot->stamp = frame->sampled_at;
	memcpy(slot->axes, sample->sample.sensor_xyz_milli, sizeof(slot->axes));
}

static void
ace6_fusion_gravity(const float q[4], float gravity[3])
{
	gravity[0] = 2 * (q[1] * q[3] - q[0] * q[2]);
	gravity[1] = -2 * (q[0] * q[3] + q[1] * q[2]);
	gravity[2] = 2 * (q[0] * q[0] + q[1] * q[1]) - 1;
}

static void
ace6_fusion_normalize(float q[4])
{
	const float scale = 1.0f / sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	for (unsigned i = 0; i < 4; i++) q[i] *= scale;
}

static void
ace6_fusion_integrate(float q[4], const float rate[3], float half_dt)
{
	const float x = q[0], y = q[1], z = q[2], w = q[3];
	const float rx = rate[0], ry = rate[1], rz = rate[2];
	q[0] += half_dt * (w * rx + y * rz - z * ry);
	q[1] += half_dt * (w * ry + z * rx - x * rz);
	q[2] += half_dt * (w * rz + x * ry - y * rx);
	q[3] -= half_dt * (x * rx + y * ry + z * rz);
	ace6_fusion_normalize(q);
}

static bool
ace6_fusion_step(struct ace6_motion_fusion *fusion, const float measured[3],
    const struct ace6_fusion_sample *gyro, struct ace6_fusion_report *report)
{
	const uint64_t ticks = gyro->ticks;
	if (ticks <= fusion->gyro_ticks || gyro->stamp <= fusion->last_stamp) return false;
	const float magnitude = sqrtf(measured[0] * measured[0] + measured[1] * measured[1] + measured[2] * measured[2]);
	const uint64_t elapsed = ticks - fusion->gyro_ticks;
	float *q = fusion->quaternion;
	if (!fusion->gyro_ticks || elapsed > ACE6_FUSION_MAX_GAP) {
		/* Never integrate across a stream gap. Seed from plausible gravity. */
		fusion->gyro_ticks = 0;
		if (magnitude < 0.85f || magnitude > 1.15f) return false;
		q[3] = 1.0f - measured[2] / magnitude;
		q[0] = q[3] < 1e-6f ? 1.0f : -measured[1] / magnitude;
		q[1] = q[3] < 1e-6f ? 0.0f : measured[0] / magnitude;
		q[2] = 0.0f;
		ace6_fusion_normalize(q);
		memset(fusion->bias, 0, sizeof(fusion->bias));
		fusion->gyro_ticks = ticks;
		return false;
	}

	float predicted[3], corrected[3], error[3] = { 0 };
	const float dt = (float)elapsed / ACE6_FUSION_SSC_HZ;
	ace6_fusion_gravity(q, predicted);
	if (fabsf(magnitude - 1.0f) < 0.15f) {
		error[0] = (measured[1] * predicted[2] - measured[2] * predicted[1]) / magnitude;
		error[1] = (measured[2] * predicted[0] - measured[0] * predicted[2]) / magnitude;
		error[2] = (measured[0] * predicted[1] - measured[1] * predicted[0]) / magnitude;
	}
	*report = (struct ace6_fusion_report){ .type = 3, .status = ACE6_FUSION_INITIALIZED, .sequence = ++fusion->sequence };
	for (unsigned i = 0; i < 3; i++) {
		fusion->bias[i] = fmaxf(-0.1f, fminf(0.1f, fusion->bias[i] - 0.02f * error[i] * dt));
		report->rate[i] = gyro->axes[i] * 0.001f - fusion->bias[i];
		corrected[i] = report->rate[i] + error[i];
	}
	ace6_fusion_integrate(q, corrected, 0.5f * dt);
	ace6_fusion_gravity(q, predicted);
	memcpy(report->quaternion, q, sizeof(report->quaternion));
	for (unsigned i = 0; i < 3; i++) report->user_acceleration[i] = measured[i] - predicted[i];
	fusion->gyro_ticks = ticks;
	fusion->last_stamp = gyro->stamp;
	return true;
}

static bool
ace6_fusion_next(struct ace6_motion_fusion *fusion, struct ace6_fusion_report *report, uint64_t *stamp)
{
	struct ace6_fusion_queue *accel = &fusion->accel, *gyro = &fusion->gyro;
	while (accel->count && gyro->count) {
		const struct ace6_fusion_sample *sample = ace6_fusion_at(gyro, 0);
		if (sample->ticks > ace6_fusion_at(accel, accel->count - 1)->ticks) return false;
		while (accel->count > 1 && ace6_fusion_at(accel, 1)->ticks <= sample->ticks) ace6_fusion_pop(accel);
		const struct ace6_fusion_sample *before = ace6_fusion_at(accel, 0);
		const struct ace6_fusion_sample *after = accel->count > 1 ? ace6_fusion_at(accel, 1) : before;
		ace6_fusion_pop(gyro);
		if (sample->ticks < before->ticks) continue;
		const uint64_t width = after->ticks - before->ticks;
		const uint64_t offset = sample->ticks - before->ticks;
		if (offset && (width == 0 || width > ACE6_FUSION_MAX_GAP)) continue;
		const float weight = offset ? (float)offset / (float)width : 0;
		float measured[3];
		for (unsigned i = 0; i < 3; i++) {
			const float a = before->axes[i], b = after->axes[i];
			measured[i] = -(a + (b - a) * weight) / 9806.65f;
		}
		if (ace6_fusion_step(fusion, measured, sample, report)) {
			*stamp = sample->stamp;
			return true;
		}
	}
	return false;
}

#endif
