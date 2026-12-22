/*
 * Completion on a thread of its own, as Metal does it: -commit hands the work to the GPU and
 * returns, and the command buffer completes when the GPU has done it.
 *
 * -commit used to wait for the GPU itself whenever a completed handler was attached, and every
 * buffer CoreAnimation and RenderBox commit carries one, so encoding and the GPU never overlapped;
 * and a handler with no completion queue ran on the committing thread inside -commit, before the
 * caller had finished its own bookkeeping for the buffer.
 *
 * Now -commit takes the fence of its submission (rwa_fence_take) and queues the buffer here. One
 * thread per process waits for the fences in queue order, without the library's lock, writes back
 * the textures laid over buffers by copy, marks the buffer completed and wakes -waitUntilCompleted.
 * Handlers run on the queue the caller named (-[MTLCommandQueueSPI setCompletionQueue:]) or on one
 * serial queue of this driver's, never on the completion thread: a handler that waits for a later
 * buffer would otherwise wait for itself. Scheduled handlers go to the same queue at -commit, so
 * every buffer's scheduled handlers come before its completed ones.
 */

struct rw_completion {
	struct rw_completion *next;
	AnnibaleMetalCommandBuffer *buffer;      /* retained until it has completed */
	struct rwa_fence *fence;                /* NULL: no retained asynchronous fence */
	unsigned commit;
	uint64_t queued_us;
};

static pthread_mutex_t rw_completion_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rw_completion_more = PTHREAD_COND_INITIALIZER;   /* a buffer was queued */
static pthread_cond_t rw_completion_done = PTHREAD_COND_INITIALIZER;   /* a buffer completed */
static struct rw_completion *rw_completion_head, **rw_completion_tail = &rw_completion_head;
static pthread_t rw_completion_tid;

/* Only an explicit resource wait sleeps. Reuse the command completion
 * broadcast and check the predicate under its lock to avoid lost wakeups. */
static void
rw_wait_buffer_uses(unsigned *uses)
{
	if (!__atomic_load_n(uses, __ATOMIC_ACQUIRE)) return;
	pthread_mutex_lock(&rw_completion_lock);
	while (__atomic_load_n(uses, __ATOMIC_ACQUIRE))
		pthread_cond_wait(&rw_completion_done, &rw_completion_lock);
	pthread_mutex_unlock(&rw_completion_lock);
}

/* Keep one entry for each surface, device and pending commit. The retained
 * IOSurface keeps its identity valid while a CPU reader waits. */
#define RW_SURFACE_WRITES_INITIAL 256u
struct rw_surface_write {
	uint32_t sid;
	IOSurfaceRef surface;
	id device;
	unsigned commit;
};
static struct rw_surface_write rw_surface_writes_initial[RW_SURFACE_WRITES_INITIAL];
static struct rw_surface_write *rw_surface_writes = rw_surface_writes_initial;
static size_t rw_surface_writes_capacity = RW_SURFACE_WRITES_INITIAL;
static size_t rw_surface_writes_count;

static bool
rw_surface_writes_grow(void)
{
	if (rw_surface_writes_capacity > SIZE_MAX / sizeof(*rw_surface_writes) / 2u) {
		return false;
	}
	size_t capacity = rw_surface_writes_capacity * 2u;
	struct rw_surface_write *writes = malloc(capacity * sizeof(*writes));
	if (writes == NULL) {
		return false;
	}
	memcpy(writes, rw_surface_writes, rw_surface_writes_count * sizeof(*writes));
	if (rw_surface_writes != rw_surface_writes_initial) {
		free(rw_surface_writes);
	}
	rw_surface_writes = writes;
	rw_surface_writes_capacity = capacity;
	return true;
}

static bool
rw_surface_commit_record(IOSurfaceRef surface, id device, unsigned commit)
{
	pthread_mutex_lock(&rw_completion_lock);
	for (size_t i = rw_surface_writes_count; i != 0; i--) {
		const struct rw_surface_write *write = &rw_surface_writes[i - 1];
		if (write->surface == surface && write->device == device && write->commit == commit) {
			pthread_mutex_unlock(&rw_completion_lock);
			return true;
		}
	}
	if (rw_surface_writes_count == rw_surface_writes_capacity && !rw_surface_writes_grow()) {
		pthread_mutex_unlock(&rw_completion_lock);
		return false;
	}
	rw_surface_writes[rw_surface_writes_count++] = (struct rw_surface_write) {
		.sid = ann_surface_id(surface), .surface = (IOSurfaceRef)CFRetain(surface),
		.device = [device retain], .commit = commit,
	};
	pthread_mutex_unlock(&rw_completion_lock);
	return true;
}

static bool
rw_surface_commit_mark(id texture, id device, unsigned commit)
{
	SEL selector = @selector(iosurface);
	IOSurfaceRef surface = [texture respondsToSelector:selector] ?
	    ((IOSurfaceRef (*)(id, SEL))objc_msgSend)(texture, selector) : NULL;
	return surface == NULL || rw_surface_commit_record(surface, device, commit);
}

/* Called under rw_completion_lock only after this commit's writes are safe
 * to read. Later writes to the same IOSurface have their own records. */
static void
rw_surface_commit_retire(id device, unsigned commit)
{
	size_t live = 0;
	for (size_t i = 0; i < rw_surface_writes_count; i++) {
		struct rw_surface_write write = rw_surface_writes[i];
		if (write.device == device && write.commit == commit) {
			CFRelease(write.surface);
			[write.device release];
		} else {
			if (live != i) rw_surface_writes[live] = write;
			live++;
		}
	}
	rw_surface_writes_count = live;
}

static const struct rw_surface_write *
rw_surface_pending_write(uint32_t sid, IOSurfaceRef surface)
{
	for (size_t i = 0; i < rw_surface_writes_count; i++) {
		const struct rw_surface_write *write = &rw_surface_writes[i];
		if (surface != NULL ? write->surface == surface : write->sid == sid) {
			return write;
		}
	}
	return NULL;
}

static void
rw_surface_writes_wait(uint32_t sid, IOSurfaceRef surface)
{
	pthread_mutex_lock(&rw_completion_lock);
	if (rw_surface_pending_write(sid, surface) == NULL ||
	    (rw_completion_tid && pthread_equal(pthread_self(), rw_completion_tid))) {
		pthread_mutex_unlock(&rw_completion_lock);
		return;
	}
	struct timespec deadline;
	clock_gettime(CLOCK_REALTIME, &deadline);
	deadline.tv_sec += 4;
	while (rw_surface_pending_write(sid, surface) != NULL) {
		if (pthread_cond_timedwait(&rw_completion_done, &rw_completion_lock, &deadline) != 0) {
			/* The table may have moved while the mutex was released. */
			const struct rw_surface_write *write = rw_surface_pending_write(sid, surface);
			if (write != NULL) {
				rw_print("surface %u is still waiting for writer commit %u\n", write->sid, write->commit);
			}
			clock_gettime(CLOCK_REALTIME, &deadline);
			deadline.tv_sec += 4;
		}
	}
	pthread_mutex_unlock(&rw_completion_lock);
}

void
annibale_surface_writes_wait(uint32_t sid)
{
	rw_surface_writes_wait(sid, NULL);
}

void
annibale_surface_writes_wait_surface(IOSurfaceRef surface)
{
	if (surface != NULL) {
		rw_surface_writes_wait(0, surface);
	}
}

static dispatch_queue_t
rw_handler_queue(void)
{
	static dispatch_queue_t queue;
	static dispatch_once_t once;

	dispatch_once(&once, ^{ queue = dispatch_queue_create("annibale.metal.handlers", DISPATCH_QUEUE_SERIAL); });
	return queue;
}

static void *rw_completion_main(void *unused);

@implementation AnnibaleMetalCommandBuffer (Completion)

- (void)annibaleDeliverLater:(NSArray *)handlers
{
	dispatch_queue_t queue = [_queue annibaleCompletionQueue];

	if ([handlers count] == 0) {
		return;
	}
	dispatch_async(queue != nil ? queue : rw_handler_queue(), ^{
		for (id handler in handlers) {
			((void (^)(id))handler)(self);
		}
	});
}

/* Takes the retained submission fence from -commit. Handlers remain asynchronous. */
- (void)annibaleCompleteLater:(unsigned)commit fence:(struct rwa_fence *)fence
{
	static dispatch_once_t once;
	static BOOL worker_ready;
	struct rw_completion *item = calloc(1, sizeof(*item));
	NSArray *scheduled;

	dispatch_once(&once, ^{
		pthread_t thread;
		if (pthread_create(&thread, NULL, rw_completion_main, NULL) == 0) {
			pthread_detach(thread);
			worker_ready = YES;
		}
	});
	pthread_mutex_lock(&rw_completion_lock);
	if (__atomic_load_n(&_status, __ATOMIC_ACQUIRE) < RW_CB_SCHEDULED) {
		__atomic_store_n(&_status, RW_CB_SCHEDULED, __ATOMIC_RELEASE);
	}
	scheduled = _scheduled;
	_scheduled = nil;
	__atomic_store_n(&_phase, RW_CB_PHASE_SCHEDULED, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&rw_completion_lock);
	[self annibaleDeliverLater:scheduled];
	[scheduled release];
	if (item == NULL || !worker_ready) {
		AnnibaleMetalCommandBuffer *buffer = [self retain];

		rw_print("cannot queue a command buffer for completion; waiting for its submission\n");
		free(item);
		[buffer annibaleCompleteWithFence:fence commit:commit queued:rw_now_us()];
		[buffer release];
		return;
	}
	item->buffer = [self retain];
	item->commit = commit;
	item->queued_us = rw_now_us();
	item->fence = fence;
	pthread_mutex_lock(&rw_completion_lock);
	*rw_completion_tail = item;
	rw_completion_tail = &item->next;
	pthread_cond_signal(&rw_completion_more);
	pthread_mutex_unlock(&rw_completion_lock);
}

/* On the completion thread. */
- (void)annibaleCompleteWithFence:(struct rwa_fence *)fence commit:(unsigned)commit queued:(uint64_t)queued_us
{
	struct rwa_device *device = [[_queue device] mesaDevice];
	NSArray *completed;
	uint64_t began_us = rw_now_us(), fence_us, writeback_us = 0;

	char why[256] = { 0 };
	BOOL wait_failed = NO;
	bool waiting_gpu = (fence == NULL && mesa.fence_take == NULL && mesa.finish != NULL) ||
	    fence != NULL;

	if (waiting_gpu) {
		unsigned slot = __atomic_add_fetch(&fence_waits, 1, __ATOMIC_ACQ_REL);
		__atomic_add_fetch(&hb_wait, 1, __ATOMIC_RELAXED);
		fence_frame = commit;
		fence_owner = (const void *)self;
		fence_tid = (unsigned)pthread_mach_thread_np(pthread_self());
		fence_began_us = began_us;
		__atomic_store_n(&fence_wait, slot, __ATOMIC_RELEASE);
	}
	/* A compiler library without the fence calls: wait for everything, as -commit used to. */
	if (fence == NULL && mesa.fence_take == NULL && mesa.finish != NULL &&
	    mesa.finish(device, why, sizeof(why)) != 0) {
		rw_print("THE GPU DID NOT FINISH: %s\n", why);
		wait_failed = YES;
	}
	if (fence != NULL && mesa.fence_wait(device, fence) != 0) {
		rw_print("THE GPU DID NOT FINISH: a command buffer's fence did not signal in time\n");
		wait_failed = YES;
	}
	if (wait_failed) {
		if (_error == nil) {
			_error = [[NSError errorWithDomain:MTLCommandBufferErrorDomain code:MTLCommandBufferErrorTimeout
					  userInfo:@{ NSLocalizedDescriptionKey:
						      @"the GPU did not finish this command buffer in time" }] retain];
		}
		_failed = YES;
	}
	if (waiting_gpu) {
		__atomic_store_n(&fence_wait, 0, __ATOMIC_RELEASE);
	}
	fence_us = rw_now_us() - began_us;
	if (fence != NULL) {
		mesa.fence_release(device, fence);
	}
	/* The submitter has already checked its copy-backed writes. A second
	 * device-wide pass on this thread could drain a newer command buffer. */
	if (!_failed && mesa.buffer_textures_writeback != NULL &&
	    (mesa.buffer_textures_writeback_checked == NULL || mesa.flush == NULL)) {
		uint64_t writeback_began = rw_now_us();

		mesa.buffer_textures_writeback(device);
		writeback_us = rw_now_us() - writeback_began;
	}
	/* The fence and any CPU writeback have finished. Retire bindings on
	 * error too, before waking clients or delivering completion handlers. */
	Class bufferClass = [AnnibaleMetalBuffer class];
	for (AnnibaleMetalWork *work in _work)
		rw_work_buffer_uses(work, bufferClass, false);
	if (!_failed) {
		for (AnnibaleMetalWork *work in _work) {
			if (work->copyKind == RW_COPY_SIGNAL_EVENT &&
			    [work->sharedEvent respondsToSelector:@selector(setSignaledValue:)]) {
				[(id<AnnibaleSharedEventSPI>)work->sharedEvent
				    setSignaledValue:work->sharedEventValue];
			}
		}
	}
	pthread_mutex_lock(&rw_completion_lock);
	__atomic_store_n(&_status, _failed ? RW_CB_ERROR : RW_CB_COMPLETED, __ATOMIC_RELEASE);
	completed = _completed;
	_completed = nil;
	__atomic_store_n(&_phase, RW_CB_PHASE_FINISHED, __ATOMIC_RELEASE);
	if (!wait_failed) {
		rw_surface_commit_retire([_queue device], commit);
	}
	pthread_cond_broadcast(&rw_completion_done);
	pthread_mutex_unlock(&rw_completion_lock);
	rw_timing_completion(commit, began_us - queued_us, fence_us, writeback_us, !_failed);
	[self annibaleDeliverLater:completed];
	[completed release];
}

/* -addScheduledHandler:. Kept until -commit finishes encoding; delivered at once afterwards. */
- (void)annibaleAddScheduled:(void (^)(id))handler
{
	pthread_mutex_lock(&rw_completion_lock);
	if (__atomic_load_n(&_phase, __ATOMIC_ACQUIRE) < RW_CB_PHASE_SCHEDULED) {
		if (_scheduled == nil) {
			_scheduled = [[NSMutableArray alloc] init];
		}
		[_scheduled addObject:[[handler copy] autorelease]];
		handler = nil;
	}
	pthread_mutex_unlock(&rw_completion_lock);
	if (handler != nil) {
		[self annibaleDeliverLater:@[ [[handler copy] autorelease] ]];
	}
}

/* -addCompletedHandler:. Kept until completion; delivered at once to a buffer already complete. */
- (void)annibaleAddCompleted:(void (^)(id))handler
{
	pthread_mutex_lock(&rw_completion_lock);
	if (__atomic_load_n(&_phase, __ATOMIC_ACQUIRE) < RW_CB_PHASE_FINISHED) {
		if (_completed == nil) {
			_completed = [[NSMutableArray alloc] init];
		}
		[_completed addObject:[[handler copy] autorelease]];
		handler = nil;
	}
	pthread_mutex_unlock(&rw_completion_lock);
	if (handler != nil) {
		[self annibaleDeliverLater:@[ [[handler copy] autorelease] ]];
	}
}

/* -waitUntilCompleted for a committed buffer: YES once it has completed or failed. NO for one
 * never committed, which the caller waits for the old way. */
- (BOOL)annibaleAwaitCompletion
{
	pthread_mutex_lock(&rw_completion_lock);
	if (__atomic_load_n(&_phase, __ATOMIC_ACQUIRE) < RW_CB_PHASE_COMMITTED) {
		pthread_mutex_unlock(&rw_completion_lock);
		return NO;
	}
	uint64_t began = 0;
	while (__atomic_load_n(&_phase, __ATOMIC_ACQUIRE) < RW_CB_PHASE_FINISHED) {
		if (!began) began = mach_absolute_time();
		pthread_cond_wait(&rw_completion_done, &rw_completion_lock);
	}
	uint64_t ended = began ? mach_absolute_time() : 0;
	pthread_mutex_unlock(&rw_completion_lock);
	if (began) rw_log_slow_wait("completion", began, ended);
	return YES;
}

@end

static void *
rw_completion_main(void *unused)
{
	(void)unused;
	pthread_setname_np("annibale.metal.completion");
	pthread_mutex_lock(&rw_completion_lock);
	rw_completion_tid = pthread_self();
	pthread_mutex_unlock(&rw_completion_lock);
	for (;;) {
		struct rw_completion *item;

		pthread_mutex_lock(&rw_completion_lock);
		while (rw_completion_head == NULL) {
			pthread_cond_wait(&rw_completion_more, &rw_completion_lock);
		}
		item = rw_completion_head;
		pthread_mutex_unlock(&rw_completion_lock);
		@autoreleasepool {
			[item->buffer annibaleCompleteWithFence:item->fence commit:item->commit queued:item->queued_us];
		}
		pthread_mutex_lock(&rw_completion_lock);
		rw_completion_head = item->next;
		if (rw_completion_head == NULL) {
			rw_completion_tail = &rw_completion_head;
		}
		pthread_mutex_unlock(&rw_completion_lock);
		[item->buffer release];
		free(item);
	}
	return NULL;
}
