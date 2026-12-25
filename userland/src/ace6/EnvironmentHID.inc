/* K90 ambient-light and proximity HID formats, fed by the PLQ110 SSC streams. */
extern IOHIDEventRef IOHIDEventCreateAmbientLightSensorEvent(CFAllocatorRef, uint64_t, uint32_t, uint32_t);
extern IOHIDEventRef IOHIDEventCreateProximtyEvent(CFAllocatorRef, uint64_t, uint32_t, uint32_t);
extern void IOHIDEventSetFloatValue(IOHIDEventRef, uint32_t, double);
extern CFTypeRef IOHIDServiceClientGetRegistryID(IOHIDServiceClientRef);

#define ACE6_HID_FIELD_ILLUMINANCE 0xc000bu
#define ACE6_HID_PROXIMITY_NEAR 0x440u

static os_unfair_lock environment_fd_lock = OS_UNFAIR_LOCK_INIT;
static int environment_fd = -1;

static bool
environment_hid_bind(struct service *state, IOHIDServiceClientRef service)
{
	if (atomic_load(&state->als_registry_id)) return true;
	CFTypeRef value = IOHIDServiceClientGetRegistryID(service);
	int64_t id;
	if (!value || CFGetTypeID(value) != CFNumberGetTypeID() ||
	    !CFNumberGetValue(value, kCFNumberSInt64Type, &id) || id <= 0) return false;
	os_unfair_lock_lock(&environment_fd_lock);
	/* IOKit reads properties during enumeration. Publish the matching kernel
	 * node before returning the usage, using this service's assigned ID. */
	int error = 0;
	if (!state->als_retired && !atomic_load(&state->als_registry_id) && environment_fd >= 0) {
		if (ioctl(environment_fd, ACE6_SENSORS_BIND_ALS_HID, &id) == 0) {
			atomic_store(&state->als_registry_id, (uint64_t)id);
		} else {
			error = errno;
		}
	}
	bool bound = atomic_load(&state->als_registry_id) != 0;
	os_unfair_lock_unlock(&environment_fd_lock);
	if (error) say("ace6-env-hid: ALS registry binding failed: %s\n", strerror(error));
	return bound;
}

static int
environment_hid_ioctl(unsigned long command, void *argument)
{
	os_unfair_lock_lock(&environment_fd_lock);
	int result = environment_fd < 0 ? -1 : ioctl(environment_fd, command, argument);
	os_unfair_lock_unlock(&environment_fd_lock);
	return result;
}

static bool
environment_hid_set_mode(CFTypeRef value)
{
	int mode;
	if (value == NULL || CFGetTypeID(value) != CFNumberGetTypeID() ||
	    !CFNumberGetValue(value, kCFNumberIntType, &mode) || mode < 0) return false;
	uint32_t enable = mode != 0;
	return environment_hid_ioctl(ACE6_SENSORS_ENABLE_PROXIMITY, &enable) == 0;
}

static IOHIDEventRef
environment_hid_event(unsigned channel, const struct ace6_environment_reading *reading)
{
	if (!reading->received_at || !reading->status) return NULL;
	IOHIDEventRef event;
	if (channel == ACE6_ENV_ALS) {
		float illuminance;
		memcpy(&illuminance, &reading->value, sizeof(illuminance));
		double lux = illuminance;
		uint32_t level = lux >= UINT32_MAX ? UINT32_MAX : (uint32_t)lux;
		event = IOHIDEventCreateAmbientLightSensorEvent(NULL, reading->received_at, level, 0);
		if (event != NULL) IOHIDEventSetFloatValue(event, ACE6_HID_FIELD_ILLUMINANCE, lux);
	} else {
		uint32_t mask = reading->value ? ACE6_HID_PROXIMITY_NEAR : 0;
		event = IOHIDEventCreateProximtyEvent(NULL, reading->received_at, mask, 0);
	}
	if (event != NULL) IOHIDEventSetIntegerValue(event, FIELD_IS_BUILT_IN, 1);
	return event;
}

static IOHIDEventRef
environment_hid_copy_event(__unused void *target, void *refcon, __unused IOHIDServiceClientRef service,
    uint32_t type, __unused IOHIDEventRef matching, __unused uint32_t options)
{
	const struct service *state = refcon;
	if (type != state->motion_type) return NULL;
	if (type == ACE6_HID_AMBIENT_LIGHT && !atomic_load(&state->als_registry_id)) return NULL;
	struct ace6_environment_update update;
	if (environment_hid_ioctl(ACE6_SENSORS_GET_ENVIRONMENT_V2, &update) != 0) return NULL;
	unsigned channel = type == ACE6_HID_AMBIENT_LIGHT ? ACE6_ENV_ALS : ACE6_ENV_PROXIMITY;
	return environment_hid_event(channel, &update.channels[channel]);
}

static bool
environment_hid_dispatch(IOHIDServiceClientRef service, unsigned channel, const struct ace6_environment_reading *reading)
{
	IOHIDEventRef event = environment_hid_event(channel, reading);
	if (event == NULL) return false;
	bool delivered = IOHIDVirtualServiceClientDispatchEvent(service, event);
	CFRelease(event);
	return delivered;
}

static void
environment_hid_update_light(IOHIDEventSystemClientRef client, IOHIDServiceClientRef *service,
    struct service **state, uint64_t *stamp, const struct ace6_environment_reading *light)
{
	if (!light->received_at || !light->status) return;
	if (*service == NULL) {
		CFMutableDictionaryRef match = IOServiceMatching("Ace6AmbientLight");
		io_service_t provider = match ? IOServiceGetMatchingService(kIOMainPortDefault, match) : 0;
		if (!provider) return;
		IOObjectRelease(provider);
		*service = make_input_service(client, "Ace 6 ambient light", HID_PAGE_APPLE_VENDOR, HID_USAGE_APPLE_ALS,
		    true, false, ACE6_HID_AMBIENT_LIGHT, CFSTR("I2C"), state);
		if (*service != NULL) say("ace6-env-hid: ambient light service registered\n");
	}
	if (*service && atomic_load(&(*state)->als_registry_id) && light->received_at != *stamp &&
	    environment_hid_dispatch(*service, ACE6_ENV_ALS, light)) {
		if (!*stamp) say("ace6-env-hid: first ambient light event sent\n");
		*stamp = light->received_at;
	}
}

static void *
environment_hid_run(void *context)
{
	IOHIDEventSystemClientRef client = context;
	pthread_setname_np("ace6 environment HID");
	int fd = -1;
	for (unsigned attempt = 0; attempt < 60; attempt++) {
		fd = open(ACE6_SENSORS_DEVICE, O_RDONLY | O_CLOEXEC);
		if (fd >= 0 || (errno != ENOENT && errno != EINTR)) break;
		sleep(1);
	}
	if (fd < 0) {
		say("ace6-env-hid: cannot open SSC sensor device: %s\n", strerror(errno));
		return NULL;
	}

	uint32_t off = 0;
	struct ace6_environment_update update;
	if (ioctl(fd, ACE6_SENSORS_ENABLE_PROXIMITY, &off) != 0 ||
	    ioctl(fd, ACE6_SENSORS_GET_ENVIRONMENT_V2, &update) != 0) {
		say("ace6-env-hid: cannot access environment interface: %s\n", strerror(errno));
		close(fd);
		return NULL;
	}
	os_unfair_lock_lock(&environment_fd_lock);
	environment_fd = fd;
	os_unfair_lock_unlock(&environment_fd_lock);

	IOHIDServiceClientRef als = NULL, proximity = NULL;
	struct service *als_state = NULL;
	bool proximity_attempted = false, proximity_sent = false;
	uint64_t als_stamp = 0;
	for (;;) {
		environment_hid_update_light(client, &als, &als_state, &als_stamp, &update.channels[ACE6_ENV_ALS]);
		if (!proximity_attempted && (update.available & (1u << ACE6_ENV_PROXIMITY))) {
			proximity_attempted = true;
			proximity = make_input_service(client, "Ace 6 proximity", HID_PAGE_APPLE_VENDOR, HID_USAGE_APPLE_PROXIMITY,
			    false, false, ACE6_HID_PROXIMITY, CFSTR("I2C"), NULL);
			if (proximity == NULL) say("ace6-env-hid: proximity service registration failed\n");
		}
		if (proximity && update.proximity_count) {
			struct ace6_environment_update current;
			if (environment_hid_ioctl(ACE6_SENSORS_GET_ENVIRONMENT_V2, &current) == 0 &&
			    current.proximity_generation == update.proximity_generation) {
				for (unsigned i = 0; i < update.proximity_count; i++) {
					if (environment_hid_dispatch(proximity, ACE6_ENV_PROXIMITY, &update.proximity_edges[i]) &&
					    !proximity_sent) {
						say("ace6-env-hid: first proximity event sent\n");
						proximity_sent = true;
					}
				}
			}
		}
		int result;
		do {
			result = ioctl(fd, ACE6_SENSORS_WAIT_ENVIRONMENT_V2, &update);
		} while (result != 0 && errno == EINTR);
		if (result != 0) break;
	}

	os_unfair_lock_lock(&environment_fd_lock);
	uint64_t als_id = 0;
	if (als_state) {
		als_state->als_retired = true;
		als_id = atomic_exchange(&als_state->als_registry_id, 0);
	}
	environment_fd = -1;
	os_unfair_lock_unlock(&environment_fd_lock);
	if (als != NULL) {
		IOHIDVirtualServiceClientRemove(als);
		CFRelease(als);
	}
	if (als_id) ioctl(fd, ACE6_SENSORS_UNBIND_ALS_HID, &als_id);
	ioctl(fd, ACE6_SENSORS_ENABLE_PROXIMITY, &off);
	close(fd);
	if (proximity != NULL) {
		IOHIDVirtualServiceClientRemove(proximity);
		CFRelease(proximity);
	}
	return NULL;
}

static void
environment_hid_start(IOHIDEventSystemClientRef client)
{
	if (access("/hakios/etc/ace6-environment", F_OK) != 0) return;
	pthread_t thread;
	int error = pthread_create(&thread, NULL, environment_hid_run, (void *)client);
	if (error == 0) pthread_detach(thread);
	else say("ace6-env-hid: cannot start reader: %s\n", strerror(error));
}
