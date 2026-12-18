/* Diagnostic observers for the 23G90 SpringBoard screenshot path. */
static void (*ace6_screenshot_request)(id, SEL, id, id);
static id (*ace6_observed_capture)(id, SEL);
static void (*ace6_screenshot_window)(id, SEL);
static void (*ace6_screenshot_save)(id, SEL, id, id);

static void
ace6_log_screenshot_request(id self, SEL cmd, id options, id presentation)
{
	say("ace6-screenshot: SpringBoard requested capture\n");
	ace6_screenshot_request(self, cmd, options, presentation);
}

static id
ace6_log_screenshot_capture(id self, SEL cmd)
{
	id result = ace6_observed_capture(self, cmd);
	say("ace6-screenshot: main screen snapshot result=%s\n", result ? object_getClassName(result) : "nil");
	return result;
}

static void
ace6_log_screenshot_window(id self, SEL cmd)
{
	say("ace6-screenshot: displaying preview\n");
	ace6_screenshot_window(self, cmd);
}

static void
ace6_log_screenshot_save(id self, SEL cmd, id image, id completion)
{
	say("ace6-screenshot: submitting image to photo library\n");
	ace6_screenshot_save(self, cmd, image, completion);
}

static void
ace6_trace_screenshot(void)
{
	int request = swizzle("SpringBoard", "_takeScreenshotWithOptionsCollection:presentationOptions:",
	    (IMP)ace6_log_screenshot_request, (IMP *)&ace6_screenshot_request);
	int capture = swizzle("SSMainScreenSnapshotter", "takeScreenshot",
	    (IMP)ace6_log_screenshot_capture, (IMP *)&ace6_observed_capture);
	int window = swizzle("SpringBoard", "_screenshotWindowWillBeDisplayed",
	    (IMP)ace6_log_screenshot_window, (IMP *)&ace6_screenshot_window);
	int save = swizzle("_SBScreenshotPersistenceCoordinator", "saveScreenshot:withCompletion:",
	    (IMP)ace6_log_screenshot_save, (IMP *)&ace6_screenshot_save);
	say("ace6-screenshot: observers request=%d capture=%d preview=%d save=%d\n", request, capture, window, save);
}
