/* Input service initialization and event delivery, included by inject26.c.
 * Batch reading and per-finger move coalescing follow the common HakiOS
 * userland/src/inject.c implementation imported in kernel commit 8163af27.
 * The production loop is also exercised by test-input.py with mocked HID IO.
 */
static void
input_phase(const char *phase)
{
	if (touch_latency) {
		say("tl: input phase %s at %llu\n", phase, micros(mach_absolute_time()));
	}
}

static void *
input_thread(__unused void *arg)
{
	static const int types[] = { HID_CLIENT_SIMPLE, HID_CLIENT_RATE_CONTROLLED };
	IOHIDEventSystemClientRef client = NULL;
	IOHIDServiceClientRef screen = NULL, buttons = NULL;
	struct hakios_touch t;
	unsigned count = 0, skipped_moves = 0, waking = 0;         /* waking: the fingers whose touch went into waking the display */
	int device;

	pthread_setname_np("hakios input");
	{
		char arguments[1024] = "";
		size_t size = sizeof(arguments) - 1;

		if (sysctlbyname("kern.bootargs", arguments, &size, NULL, 0) == 0) {
			touch_latency = strstr(arguments, "touch_lat=1") != NULL;
		}
		mach_timebase_info(&timebase);
	}
	input_phase("thread-start");
	device = open_touch_device();
	if (device < 0) {
		return NULL;
	}
	input_phase("device-open");
	sleep(3);                       /* let backboardd get as far as starting its event server */
	input_phase("server-delay-end");
	for (unsigned i = 0; screen == NULL && i < sizeof(types) / sizeof(types[0]); i++) {
		/* this waits until the server (this very program) answers */
		input_phase("client-begin");
		client = IOHIDEventSystemClientCreateWithType(NULL, types[i], NULL);
		input_phase("client-end");
		if (client == NULL) {
			say("hakios: input: no HID client of type %d\n", types[i]);
			continue;
		}
		IOHIDEventSystemClientScheduleWithDispatchQueue(client, dispatch_queue_create("hakios.input", NULL));
		screen = make_service(client, "HakiOS touch screen", HID_PAGE_DIGITIZER, HID_USAGE_TOUCH_SCREEN, true);
		input_phase("screen-end");
		if (screen == NULL) {
			say("hakios: input: a HID client of type %d may not create services\n", types[i]);
		}
	}
	if (screen != NULL) {
		buttons = make_service(client, "HakiOS buttons", HID_PAGE_CONSUMER, HID_USAGE_CONSUMER_CONTROL, false);
		input_phase("buttons-end");
		orientation_start(client);      /* (the phone's orientation, when the kernel follows it: hid_orientation.h) */
		motion_start(client);           /* (the accelerometer's samples, when the kernel gives them: hid_motion.h) */
		gyro_start(client);             /* (the gyroscope's rates, when the kernel gives them: hid_gyro.h) */
	}
	say("hakios: input: touch screen service %p, buttons %p\n", (void *)screen, (void *)buttons);
	dispatch_semaphore_signal(input_services_made); /* see wait_for_als_arrival() */
	if (screen == NULL) {
		return NULL;
	}
	script_start(screen, buttons);
	input_phase("reader-ready");

	/* Keep the common HakiOS input reader's batching semantics. A stalled
	 * HID dispatch can leave newer positions queued. Preserve every contact
	 * boundary and button, and send only the last consecutive move for each
	 * finger before its next non-move sample in this batch. */
	static struct hakios_touch batch[64];
	unsigned batches = 0;
	uint64_t samples = 0;

	for (;;) {
		ssize_t got = read(device, batch, sizeof(batch));
		uint64_t read_at = mach_absolute_time();

		if (got < (ssize_t)sizeof(t) || got % (ssize_t)sizeof(t) != 0) {
			/*
			 * A signal (EINTR) took nothing: read again. Anything else may have taken samples with it: what is
			 * held is let go, and the device opened again -- the thread that ended here left the phone with no
			 * touch screen and no buttons until backboardd was started again, and with a finger held, if one was.
			 */
			if (got < 0 && errno == EINTR) {
				continue;
			}
			say("hakios: input: %s: %s: opening it again\n", HAKIOS_TOUCH_DEVICE, got < 0 ? strerror(errno) :
			    "not whole samples");
			release_all(screen, buttons);
			waking = 0;
			close(device);
			sleep(1);
			if ((device = open_touch_device()) < 0) {
				return NULL;
			}
			continue;
		}

		const unsigned n = (unsigned)((size_t)got / sizeof(t));
		unsigned skipped_before = skipped_moves;

		for (unsigned k = 0; k < n; k++) {
			bool later = false;

			t = batch[k];
			if (t.type == HAKIOS_TOUCH_MOVE) {
				for (unsigned j = k + 1; j < n; j++) {
					if (batch[j].type <= HAKIOS_TOUCH_UP && batch[j].finger == t.finger) {
						later = batch[j].type == HAKIOS_TOUCH_MOVE;
						break;
					}
				}
				if (later) {
					skipped_moves++;
					continue;
				}
			}

			if (t.type == HAKIOS_TOUCH_DOWN || t.type == HAKIOS_TOUCH_UP || count++ < 4) {
				say("hakios: input: %s finger %u at %u %u (%.0f%% %.0f%%)\n",
				    t.type == HAKIOS_TOUCH_DOWN ? "DOWN" : t.type == HAKIOS_TOUCH_UP ? "UP  " : "move",
				    t.finger, t.x, t.y, t.x * 100.0 / 65535, t.y * 100.0 / 65535);
			}
			if (t.type > HAKIOS_TOUCH_UP) {
				if (buttons != NULL) {
					send_button(buttons, &t);
				}
			} else if (t.type == HAKIOS_TOUCH_DOWN && (touch_mode & 0xff) == TOUCH_MODE_WAKE && buttons != NULL) {
				/*
				 * The display is off and a tap is to wake it. The lock button is what wakes it here:
				 * press it for the finger, and keep the rest of this touch to ourselves.
				 */
				struct hakios_touch press = { .time = t.time, .type = HAKIOS_BUTTON_DOWN, .finger = HAKIOS_BUTTON_LOCK };

				send_button(buttons, &press);
				press.type = HAKIOS_BUTTON_UP;
				send_button(buttons, &press);
				waking |= 1u << (t.finger & 31);
			} else if (waking & (1u << (t.finger & 31))) {
				if (t.type == HAKIOS_TOUCH_UP) {
					waking &= ~(1u << (t.finger & 31));
				}
			} else {
				send_touch(screen, &t);
				if (touch_latency) {
					say("tl: i %u posted %llu read %llu sent %llu (%u of %u read, %u moves skipped so far)\n", t.type, micros(t.time), micros(read_at),
					    micros(mach_absolute_time()), k + 1, n, skipped_moves);
				}
			}
		}
		samples += n;
		if (touch_latency && (++batches == 1 || n > 1 || batches % 128 == 0)) {
			say("tl: input batch at %llu read %llu count %u skipped %u batches %u samples %llu\n",
			    micros(mach_absolute_time()), micros(read_at), n, skipped_moves - skipped_before, batches, samples);
		}
	}
}
