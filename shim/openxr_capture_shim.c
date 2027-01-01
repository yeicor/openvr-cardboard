/*
 * OpenVR Cardboard OpenXR capture shim.
 *
 * A small LD_PRELOAD library that observes a real OpenXR application and
 * forwards what it renders and what it does to the OpenVR Cardboard desktop
 * app. It is test/demo tooling: it exists so the recorded end-to-end test can
 * show the actual eye textures, the grab action and the haptic feedback of an
 * unmodified OpenXR application (the Monado openxr-simple-example).
 *
 * Captured side-by-side JPEG frames are streamed over a loopback TCP socket to
 * the desktop app. The wire format is deliberately tiny and local-only:
 *
 *   magic "OVXS" | type:u8 | reserved:u8[3] | payload_length:u32le | payload
 *
 * Frame payload: sequence:u32 | timestamp:f64 | width:u32 | height:u32 | JPEG
 * Event payload: UTF-8 JSON.
 *
 * Environment:
 *   OVRC_CAPTURE_HOST      desktop host (default 127.0.0.1)
 *   OVRC_CAPTURE_PORT      desktop TCP port (default 39102)
 *   OVRC_CAPTURE_EYE_WIDTH per-eye capture width (default 640)
 *   OVRC_CAPTURE_EYE_HEIGHT per-eye capture height (default 720)
 *   OVRC_CAPTURE_FPS       maximum captured frames per second (default 120)
 *   OVRC_CAPTURE_QUALITY   JPEG quality 20..95 (default 80)
 *   OVRC_CAPTURE_GAMMA     sRGB encode exponent, 0 disables (default 2.2)
 *   OVRC_CAPTURE_DEBUG     set to 1 to log per-eye capture diagnostics
 */

#define _GNU_SOURCE
#define XR_USE_GRAPHICS_API_OPENGL 1
#define XR_USE_GRAPHICS_API_VULKAN 1

#include <openxr/openxr.h>
#include <vulkan/vulkan.h>
#include <openxr/openxr_platform.h>
#include <openxr/openxr_loader_negotiation.h>

#include <arpa/inet.h>
#include <endian.h>
#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <jpeglib.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define OVRC_EXPORT __attribute__((visibility("default")))

/* Minimal GL types/constants so the shim only needs libGL at runtime. */
typedef unsigned int GLuint;
typedef unsigned int GLenum;
typedef int GLint;
typedef int GLsizei;

#define GL_TEXTURE_2D 0x0DE1
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_TEXTURE_BINDING_2D 0x8069
#define GL_PACK_ALIGNMENT 0x0D05
#define GL_PACK_ROW_LENGTH 0x0D02
#define GL_PACK_SKIP_ROWS 0x0D03
#define GL_PACK_SKIP_PIXELS 0x0D04
#define GL_PIXEL_PACK_BUFFER 0x88EB
#define GL_PIXEL_PACK_BUFFER_BINDING 0x88ED

#define MAX_SWAPCHAINS 16
#define MAX_SESSIONS 8
#define MAX_ACTIONS 128
#define MAX_PATHS 512
#define MAX_FRAMES 3
#define MAX_EVENTS 128
#define FRAME_MAGIC "OVXS"
#define FRAME_HEADER_SIZE 12
#define FRAME_PAYLOAD_HEADER 20

struct vk_context
{
	VkDevice device;
	VkQueue queue;
	uint32_t queue_family;
	VkCommandPool command_pool;
	VkCommandBuffer command_buffer;
	VkFence fence;
	VkBuffer buffer;
	VkDeviceMemory memory;
	VkDeviceSize capacity;
	int ready;
};

struct session_info
{
	XrSession handle;
	int graphics_api; /* 0 unknown, 1 OpenGL, 2 Vulkan */
	VkInstance instance;
	VkPhysicalDevice physical_device;
	VkDevice device;
	uint32_t queue_family;
	uint32_t queue_index;
	struct vk_context vk;
};

struct swapchain_info
{
	XrSwapchain handle;
	XrSession session;
	uint32_t width;
	uint32_t height;
	uint32_t count;
	uint32_t last_index;
	uint32_t format;
	GLuint *textures;
	VkImage *images;
	int is_vulkan;
	int last_valid;
};

struct action_info
{
	XrAction handle;
	char name[XR_MAX_ACTION_NAME_SIZE];
	char hand[8];
	double last_debug_time;
	float last_debug_value;
};

struct path_info
{
	XrPath path;
	char str[XR_MAX_PATH_LENGTH];
};

struct frame_job
{
	uint32_t sequence;
	double timestamp;
	uint32_t width;
	uint32_t height;
	uint8_t *rgb;
};

struct event_job
{
	char *json;
	struct event_job *next;
};

typedef void (*PFN_glGetTexImage)(GLenum, GLint, GLenum, GLenum, void *);
typedef void (*PFN_glGetIntegerv)(GLenum, GLint *);
typedef void (*PFN_glPixelStorei)(GLenum, GLint);
typedef void (*PFN_glBindTexture)(GLenum, GLuint);
typedef void (*PFN_glBindBuffer)(GLenum, GLuint);

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cond = PTHREAD_COND_INITIALIZER;

static char g_host[256] = "127.0.0.1";
static int g_port = 39102;
static int g_eye_width = 640;
static int g_eye_height = 720;
static int g_fps = 120;
static int g_quality = 80;
static double g_gamma = 2.2;
static uint8_t g_gamma_lut[256];
static int g_debug;

static struct swapchain_info g_swapchains[MAX_SWAPCHAINS];
static int g_swapchain_count;

static struct session_info g_sessions[MAX_SESSIONS];
static int g_session_count;
static pthread_mutex_t g_vk_lock = PTHREAD_MUTEX_INITIALIZER;

static struct action_info g_actions[MAX_ACTIONS];
static int g_action_count;

static struct path_info g_paths[MAX_PATHS];
static int g_path_count;

static struct frame_job g_frames[MAX_FRAMES];
static int g_frame_head;
static int g_frame_count;

static struct event_job *g_event_head;
static struct event_job *g_event_tail;
static int g_event_count;

static int g_socket = -1;
static int g_initialized;
static uint32_t g_sequence;
static double g_started_at;
static double g_last_capture;
static double g_last_haptic[2] = {-1.0, -1.0};
static double g_last_grab[2] = {-1.0, -1.0};
static float g_last_grab_value[2] = {-1.0f, -1.0f};

static PFN_glGetTexImage p_glGetTexImage;
static PFN_glGetIntegerv p_glGetIntegerv;
static PFN_glPixelStorei p_glPixelStorei;
static PFN_glBindTexture p_glBindTexture;
static PFN_glBindBuffer p_glBindBuffer;

struct vk_api
{
	void *lib;
	PFN_vkGetDeviceQueue get_device_queue;
	PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties;
	PFN_vkCreateCommandPool create_command_pool;
	PFN_vkDestroyCommandPool destroy_command_pool;
	PFN_vkAllocateCommandBuffers allocate_command_buffers;
	PFN_vkResetCommandBuffer reset_command_buffer;
	PFN_vkBeginCommandBuffer begin_command_buffer;
	PFN_vkEndCommandBuffer end_command_buffer;
	PFN_vkCmdPipelineBarrier cmd_pipeline_barrier;
	PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer;
	PFN_vkCreateBuffer create_buffer;
	PFN_vkDestroyBuffer destroy_buffer;
	PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements;
	PFN_vkAllocateMemory allocate_memory;
	PFN_vkFreeMemory free_memory;
	PFN_vkMapMemory map_memory;
	PFN_vkUnmapMemory unmap_memory;
	PFN_vkBindBufferMemory bind_buffer_memory;
	PFN_vkCreateFence create_fence;
	PFN_vkDestroyFence destroy_fence;
	PFN_vkWaitForFences wait_for_fences;
	PFN_vkResetFences reset_fences;
	PFN_vkQueueSubmit queue_submit;
	PFN_vkQueueWaitIdle queue_wait_idle;
};

static struct vk_api g_vk;
static int g_vk_attempted;
static int g_vk_available;

static void *g_real_runtime_lib;
static int g_real_runtime_attempted;
static PFN_xrGetInstanceProcAddr g_negotiated_runtime_gipa;
static int g_negotiated_symbols_loaded;
static XrResult (*real_xrGetInstanceProcAddr)(XrInstance, const char *, PFN_xrVoidFunction *);
static XrResult (*real_xrCreateSession)(XrInstance, const XrSessionCreateInfo *, XrSession *);
static XrResult (*real_xrDestroySession)(XrSession);
static XrResult (*real_xrCreateSwapchain)(XrSession, const XrSwapchainCreateInfo *, XrSwapchain *);
static XrResult (*real_xrDestroySwapchain)(XrSwapchain);
static XrResult (*real_xrEnumerateSwapchainImages)(XrSwapchain, uint32_t, uint32_t *,
                                                   XrSwapchainImageBaseHeader *);
static XrResult (*real_xrAcquireSwapchainImage)(XrSwapchain, const XrSwapchainImageAcquireInfo *,
                                                uint32_t *);
static XrResult (*real_xrEndFrame)(XrSession, const XrFrameEndInfo *);
static XrResult (*real_xrCreateAction)(XrActionSet, const XrActionCreateInfo *, XrAction *);
static XrResult (*real_xrStringToPath)(XrInstance, const char *, XrPath *);
static XrResult (*real_xrGetActionStateFloat)(XrSession, const XrActionStateGetInfo *,
                                              XrActionStateFloat *);
static XrResult (*real_xrApplyHapticFeedback)(XrSession, const XrHapticActionInfo *,
                                              const XrHapticBaseHeader *);
static XrResult (*real_xrSuggestInteractionProfileBindings)(
    XrInstance, const XrInteractionProfileSuggestedBinding *);
static XrResult (*real_xrGetCurrentInteractionProfile)(
    XrSession, XrPath, XrInteractionProfileState *);
static XrResult (*real_xrGetActionStateBoolean)(
    XrSession, const XrActionStateGetInfo *, XrActionStateBoolean *);
static XrResult (*real_xrGetActionStateVector2f)(
    XrSession, const XrActionStateGetInfo *, XrActionStateVector2f *);

static double
now_seconds(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void
shim_log(const char *message)
{
	fprintf(stderr, "[ovrc-shim] %s\n", message);
	fflush(stderr);
}

static int
ensure_real_runtime_library(void)
{
	if (g_real_runtime_attempted) {
		return g_real_runtime_lib != NULL;
	}
	g_real_runtime_attempted = 1;
	Dl_info info;
	if (dladdr((void *)&ensure_real_runtime_library, &info) == 0 || info.dli_fname == NULL) {
		return 0;
	}
	char resolved[PATH_MAX];
	const char *source = info.dli_fname;
	if (realpath(info.dli_fname, resolved) != NULL) {
		source = resolved;
	}
	char path[PATH_MAX];
	snprintf(path, sizeof(path), "%s", source);
	char *slash = strrchr(path, '/');
	if (slash == NULL) {
		return 0;
	}
	*slash = '\0';
	size_t length = strlen(path);
	const char *suffix = "/libopenxr_monado.so";
	if (length + strlen(suffix) + 1 >= sizeof(path)) {
		return 0;
	}
	strcat(path, suffix);
	g_real_runtime_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (g_real_runtime_lib == NULL) {
		char buffer[PATH_MAX + 128];
		snprintf(buffer, sizeof(buffer), "could not load OpenXR runtime %s: %s", path,
		         dlerror() != NULL ? dlerror() : "unknown error");
		shim_log(buffer);
	}
	return g_real_runtime_lib != NULL;
}

static void *
load_next_symbol(const char *name)
{
	void *symbol = NULL;
	if (ensure_real_runtime_library()) {
		symbol = dlsym(g_real_runtime_lib, name);
	}
	if (symbol == NULL) {
		symbol = dlsym(RTLD_NEXT, name);
	}
	if (symbol == NULL) {
		void *loader = dlopen("libopenxr_loader.so.1", RTLD_LAZY | RTLD_NOLOAD);
		if (loader == NULL) {
			loader = dlopen("libopenxr_loader.so.1", RTLD_LAZY);
		}
		if (loader != NULL) {
			symbol = dlsym(loader, name);
		}
	}
	if (symbol == NULL) {
		char buffer[256];
		snprintf(buffer, sizeof(buffer), "missing OpenXR symbol %s", name);
		shim_log(buffer);
	}
	return symbol;
}

static void
load_gl_symbols(void)
{
	if (p_glGetTexImage != NULL) {
		return;
	}
	void *lib = dlopen("libGL.so.1", RTLD_LAZY | RTLD_NOLOAD);
	if (lib == NULL) {
		lib = dlopen("libGL.so.1", RTLD_LAZY);
	}
	if (lib == NULL) {
		shim_log("could not open libGL.so.1; texture capture disabled");
		return;
	}
	p_glGetTexImage = (PFN_glGetTexImage)dlsym(lib, "glGetTexImage");
	p_glGetIntegerv = (PFN_glGetIntegerv)dlsym(lib, "glGetIntegerv");
	p_glPixelStorei = (PFN_glPixelStorei)dlsym(lib, "glPixelStorei");
	p_glBindTexture = (PFN_glBindTexture)dlsym(lib, "glBindTexture");
	p_glBindBuffer = (PFN_glBindBuffer)dlsym(lib, "glBindBuffer");
	if (p_glBindBuffer == NULL) {
		p_glBindBuffer = (PFN_glBindBuffer)dlsym(RTLD_DEFAULT, "glBindBuffer");
	}
	if (p_glGetTexImage == NULL || p_glGetIntegerv == NULL || p_glPixelStorei == NULL ||
	    p_glBindTexture == NULL) {
		shim_log("libGL is missing texture readback entry points");
		p_glGetTexImage = NULL;
	}
}

static int
load_vulkan_symbols(void)
{
	if (g_vk_attempted) {
		return g_vk_available;
	}
	g_vk_attempted = 1;
	g_vk.lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_NOLOAD);
	if (g_vk.lib == NULL) {
		g_vk.lib = dlopen("libvulkan.so.1", RTLD_LAZY);
	}
	if (g_vk.lib == NULL) {
		if (g_debug) {
			shim_log("could not open libvulkan.so.1; Vulkan capture disabled");
		}
		return 0;
	}
	int ok = 1;
#define LOAD_VK(name, field, type)                                                  \
	do {                                                                         \
		g_vk.field = (type)dlsym(g_vk.lib, name);                              \
		if (g_vk.field == NULL) {                                              \
			if (g_debug) {                                                    \
				fprintf(stderr, "[ovrc-shim] missing Vulkan symbol %s\n", name); \
			}                                                                 \
			ok = 0;                                                             \
		}                                                                      \
	} while (0)
	LOAD_VK("vkGetDeviceQueue", get_device_queue, PFN_vkGetDeviceQueue);
	LOAD_VK("vkGetPhysicalDeviceMemoryProperties", get_physical_device_memory_properties,
	        PFN_vkGetPhysicalDeviceMemoryProperties);
	LOAD_VK("vkCreateCommandPool", create_command_pool, PFN_vkCreateCommandPool);
	LOAD_VK("vkDestroyCommandPool", destroy_command_pool, PFN_vkDestroyCommandPool);
	LOAD_VK("vkAllocateCommandBuffers", allocate_command_buffers, PFN_vkAllocateCommandBuffers);
	LOAD_VK("vkResetCommandBuffer", reset_command_buffer, PFN_vkResetCommandBuffer);
	LOAD_VK("vkBeginCommandBuffer", begin_command_buffer, PFN_vkBeginCommandBuffer);
	LOAD_VK("vkEndCommandBuffer", end_command_buffer, PFN_vkEndCommandBuffer);
	LOAD_VK("vkCmdPipelineBarrier", cmd_pipeline_barrier, PFN_vkCmdPipelineBarrier);
	LOAD_VK("vkCmdCopyImageToBuffer", cmd_copy_image_to_buffer, PFN_vkCmdCopyImageToBuffer);
	LOAD_VK("vkCreateBuffer", create_buffer, PFN_vkCreateBuffer);
	LOAD_VK("vkDestroyBuffer", destroy_buffer, PFN_vkDestroyBuffer);
	LOAD_VK("vkGetBufferMemoryRequirements", get_buffer_memory_requirements,
	        PFN_vkGetBufferMemoryRequirements);
	LOAD_VK("vkAllocateMemory", allocate_memory, PFN_vkAllocateMemory);
	LOAD_VK("vkFreeMemory", free_memory, PFN_vkFreeMemory);
	LOAD_VK("vkMapMemory", map_memory, PFN_vkMapMemory);
	LOAD_VK("vkUnmapMemory", unmap_memory, PFN_vkUnmapMemory);
	LOAD_VK("vkBindBufferMemory", bind_buffer_memory, PFN_vkBindBufferMemory);
	LOAD_VK("vkCreateFence", create_fence, PFN_vkCreateFence);
	LOAD_VK("vkDestroyFence", destroy_fence, PFN_vkDestroyFence);
	LOAD_VK("vkWaitForFences", wait_for_fences, PFN_vkWaitForFences);
	LOAD_VK("vkResetFences", reset_fences, PFN_vkResetFences);
	LOAD_VK("vkQueueSubmit", queue_submit, PFN_vkQueueSubmit);
	LOAD_VK("vkQueueWaitIdle", queue_wait_idle, PFN_vkQueueWaitIdle);
#undef LOAD_VK
	g_vk_available = ok;
	if (!ok) {
		shim_log("Vulkan capture disabled: Vulkan loader entry points are incomplete");
	}
	return g_vk_available;
}

static void
read_environment(void)
{
	const char *value;
	if ((value = getenv("OVRC_CAPTURE_HOST")) != NULL && value[0] != '\0') {
		snprintf(g_host, sizeof(g_host), "%s", value);
	}
	if ((value = getenv("OVRC_CAPTURE_PORT")) != NULL) {
		g_port = atoi(value);
	}
	if ((value = getenv("OVRC_CAPTURE_EYE_WIDTH")) != NULL) {
		g_eye_width = atoi(value);
	}
	if ((value = getenv("OVRC_CAPTURE_EYE_HEIGHT")) != NULL) {
		g_eye_height = atoi(value);
	}
	if ((value = getenv("OVRC_CAPTURE_FPS")) != NULL) {
		g_fps = atoi(value);
	}
	if ((value = getenv("OVRC_CAPTURE_QUALITY")) != NULL) {
		g_quality = atoi(value);
	}
	if ((value = getenv("OVRC_CAPTURE_GAMMA")) != NULL) {
		g_gamma = atof(value);
	}
	if ((value = getenv("OVRC_CAPTURE_DEBUG")) != NULL) {
		g_debug = atoi(value) != 0;
	}
	if (g_eye_width < 64) {
		g_eye_width = 64;
	}
	if (g_eye_height < 64) {
		g_eye_height = 64;
	}
	if (g_eye_width > 4096) {
		g_eye_width = 4096;
	}
	if (g_eye_height > 4096) {
		g_eye_height = 4096;
	}
	if (g_fps < 1) {
		g_fps = 1;
	}
	if (g_quality < 20) {
		g_quality = 20;
	}
	if (g_quality > 95) {
		g_quality = 95;
	}
	if (g_gamma < 0.0 || g_gamma > 4.0) {
		g_gamma = 2.2;
	}
	for (int i = 0; i < 256; i++) {
		if (g_gamma > 0.0) {
			double value = 255.0 * pow((double)i / 255.0, 1.0 / g_gamma);
			if (value < 0.0) {
				value = 0.0;
			}
			if (value > 255.0) {
				value = 255.0;
			}
			g_gamma_lut[i] = (uint8_t)(value + 0.5);
		} else {
			g_gamma_lut[i] = (uint8_t)i;
		}
	}
}

static void
enqueue_event_locked(const char *json)
{
	if (g_event_count >= MAX_EVENTS) {
		/* Keep the newest events; drop the oldest. */
		struct event_job *old = g_event_head;
		if (old != NULL) {
			g_event_head = old->next;
			if (g_event_head == NULL) {
				g_event_tail = NULL;
			}
			g_event_count--;
			free(old->json);
			free(old);
		}
	}
	struct event_job *job = (struct event_job *)calloc(1, sizeof(*job));
	if (job == NULL) {
		return;
	}
	job->json = strdup(json);
	if (job->json == NULL) {
		free(job);
		return;
	}
	if (g_event_tail != NULL) {
		g_event_tail->next = job;
	} else {
		g_event_head = job;
	}
	g_event_tail = job;
	g_event_count++;
	pthread_cond_broadcast(&g_cond);
}

static int
connect_to_desktop(void)
{
	char service[16];
	snprintf(service, sizeof(service), "%d", g_port);

	struct addrinfo hints;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family = AF_INET;
	hints.ai_socktype = SOCK_STREAM;

	struct addrinfo *result = NULL;
	if (getaddrinfo(g_host, service, &hints, &result) != 0) {
		return -1;
	}
	int fd = -1;
	for (struct addrinfo *entry = result; entry != NULL; entry = entry->ai_next) {
		fd = socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
		if (fd < 0) {
			continue;
		}
		if (connect(fd, entry->ai_addr, entry->ai_addrlen) == 0) {
			break;
		}
		close(fd);
		fd = -1;
	}
	freeaddrinfo(result);
	if (fd >= 0) {
		int flags = 1;
		setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flags, sizeof(flags));
	}
	return fd;
}

static int
send_all(int fd, const void *data, size_t size)
{
	const uint8_t *cursor = (const uint8_t *)data;
	while (size > 0) {
		ssize_t written = send(fd, cursor, size, MSG_NOSIGNAL);
		if (written <= 0) {
			return -1;
		}
		cursor += written;
		size -= (size_t)written;
	}
	return 0;
}

static int
send_message(int fd, uint8_t type, const void *payload, uint32_t length)
{
	uint8_t header[FRAME_HEADER_SIZE];
	memcpy(header, FRAME_MAGIC, 4);
	header[4] = type;
	header[5] = 0;
	header[6] = 0;
	header[7] = 0;
	uint32_t wire_length = htole32(length);
	memcpy(header + 8, &wire_length, 4);
	if (send_all(fd, header, sizeof(header)) != 0) {
		return -1;
	}
	if (length > 0 && send_all(fd, payload, length) != 0) {
		return -1;
	}
	return 0;
}

static int
send_event(int fd, const char *json)
{
	return send_message(fd, 2, json, (uint32_t)strlen(json));
}

static int
encode_jpeg(const struct frame_job *frame, uint8_t **out_data, size_t *out_size)
{
	struct jpeg_compress_struct cinfo;
	struct jpeg_error_mgr jerr;
	cinfo.err = jpeg_std_error(&jerr);
	jpeg_create_compress(&cinfo);

	unsigned char *memory = NULL;
	unsigned long memory_size = 0;
	jpeg_mem_dest(&cinfo, &memory, &memory_size);

	cinfo.image_width = frame->width;
	cinfo.image_height = frame->height;
	cinfo.input_components = 3;
	cinfo.in_color_space = JCS_RGB;
	jpeg_set_defaults(&cinfo);
	jpeg_set_quality(&cinfo, g_quality, TRUE);
	jpeg_start_compress(&cinfo, TRUE);

	JSAMPROW rows[1];
	while (cinfo.next_scanline < cinfo.image_height) {
		rows[0] = (JSAMPROW)(frame->rgb + (size_t)cinfo.next_scanline * frame->width * 3);
		jpeg_write_scanlines(&cinfo, rows, 1);
	}
	jpeg_finish_compress(&cinfo);
	jpeg_destroy_compress(&cinfo);

	*out_data = (uint8_t *)memory;
	*out_size = (size_t)memory_size;
	return 0;
}

static int
send_frame(int fd, const struct frame_job *frame)
{
	uint8_t *jpeg = NULL;
	size_t jpeg_size = 0;
	if (encode_jpeg(frame, &jpeg, &jpeg_size) != 0 || jpeg == NULL) {
		return -1;
	}
	if (jpeg_size > 8 * 1024 * 1024) {
		free(jpeg);
		return -1;
	}
	uint32_t payload_length = (uint32_t)(FRAME_PAYLOAD_HEADER + jpeg_size);
	uint8_t *payload = (uint8_t *)malloc(payload_length);
	if (payload == NULL) {
		free(jpeg);
		return -1;
	}
	uint32_t sequence = htole32(frame->sequence);
	uint32_t width = htole32(frame->width);
	uint32_t height = htole32(frame->height);
	uint64_t stamp;
	memcpy(&stamp, &frame->timestamp, sizeof(stamp));
	memcpy(payload, &sequence, 4);
	memcpy(payload + 4, &stamp, 8);
	memcpy(payload + 12, &width, 4);
	memcpy(payload + 16, &height, 4);
	memcpy(payload + FRAME_PAYLOAD_HEADER, jpeg, jpeg_size);
	int result = send_message(fd, 1, payload, payload_length);
	free(payload);
	free(jpeg);
	return result;
}

static void *
sender_main(void *unused)
{
	(void)unused;
	while (1) {
		if (g_socket < 0) {
			g_socket = connect_to_desktop();
			if (g_socket < 0) {
				usleep(500 * 1000);
				continue;
			}
			char ready[256];
			snprintf(ready, sizeof(ready),
			         "{\"type\":\"ready\",\"width\":%d,\"height\":%d,\"fps\":%d}",
			         g_eye_width * 2, g_eye_height, g_fps);
			if (send_event(g_socket, ready) != 0) {
				close(g_socket);
				g_socket = -1;
				continue;
			}
			shim_log("connected to the desktop capture server");
		}

		char *event = NULL;
		struct frame_job frame;
		int have_frame = 0;

		pthread_mutex_lock(&g_lock);
		while (g_event_head == NULL && g_frame_count == 0) {
			pthread_cond_wait(&g_cond, &g_lock);
		}
		if (g_event_head != NULL) {
			struct event_job *job = g_event_head;
			g_event_head = job->next;
			if (g_event_head == NULL) {
				g_event_tail = NULL;
			}
			g_event_count--;
			event = job->json;
			free(job);
		} else {
			frame = g_frames[g_frame_head];
			g_frame_head = (g_frame_head + 1) % MAX_FRAMES;
			g_frame_count--;
			have_frame = 1;
		}
		pthread_mutex_unlock(&g_lock);

		int failed = 0;
		if (event != NULL) {
			failed = send_event(g_socket, event);
			free(event);
		} else if (have_frame) {
			failed = send_frame(g_socket, &frame);
			free(frame.rgb);
		}
		if (failed != 0) {
			close(g_socket);
			g_socket = -1;
			if (have_frame) {
				/* Nothing else to do; the next frame will reconnect. */
			}
		}
	}
	return NULL;
}

static void
initialize_once(void)
{
	if (g_initialized) {
		return;
	}
	g_initialized = 1;
	read_environment();
	g_started_at = now_seconds();

	if (g_negotiated_runtime_gipa != NULL) {
		/* Loaded as the negotiated runtime: resolve instance functions from
		 * the real runtime's proc-address callback instead of the loader
		 * (which would recurse back into this shim). */
		real_xrGetInstanceProcAddr = g_negotiated_runtime_gipa;
	} else {
		real_xrGetInstanceProcAddr =
		    (XrResult(*)(XrInstance, const char *, PFN_xrVoidFunction *))
		        load_next_symbol("xrGetInstanceProcAddr");
		real_xrCreateSession =
		    (XrResult(*)(XrInstance, const XrSessionCreateInfo *, XrSession *))
		        load_next_symbol("xrCreateSession");
		real_xrDestroySession = (XrResult(*)(XrSession))load_next_symbol("xrDestroySession");
		real_xrCreateSwapchain = (XrResult(*)(XrSession, const XrSwapchainCreateInfo *, XrSwapchain *))
		    load_next_symbol("xrCreateSwapchain");
		real_xrDestroySwapchain = (XrResult(*)(XrSwapchain))load_next_symbol("xrDestroySwapchain");
		real_xrEnumerateSwapchainImages =
		    (XrResult(*)(XrSwapchain, uint32_t, uint32_t *, XrSwapchainImageBaseHeader *))
		        load_next_symbol("xrEnumerateSwapchainImages");
		real_xrAcquireSwapchainImage =
		    (XrResult(*)(XrSwapchain, const XrSwapchainImageAcquireInfo *, uint32_t *))
		        load_next_symbol("xrAcquireSwapchainImage");
		real_xrEndFrame = (XrResult(*)(XrSession, const XrFrameEndInfo *))load_next_symbol("xrEndFrame");
		real_xrCreateAction =
		    (XrResult(*)(XrActionSet, const XrActionCreateInfo *, XrAction *))
		        load_next_symbol("xrCreateAction");
		real_xrStringToPath =
		    (XrResult(*)(XrInstance, const char *, XrPath *))load_next_symbol("xrStringToPath");
		real_xrGetActionStateFloat =
		    (XrResult(*)(XrSession, const XrActionStateGetInfo *, XrActionStateFloat *))
		        load_next_symbol("xrGetActionStateFloat");
		real_xrApplyHapticFeedback =
		    (XrResult(*)(XrSession, const XrHapticActionInfo *, const XrHapticBaseHeader *))
		        load_next_symbol("xrApplyHapticFeedback");
		real_xrSuggestInteractionProfileBindings =
		    (XrResult(*)(XrInstance, const XrInteractionProfileSuggestedBinding *))
		        load_next_symbol("xrSuggestInteractionProfileBindings");
		real_xrGetCurrentInteractionProfile =
		    (XrResult(*)(XrSession, XrPath, XrInteractionProfileState *))
		        load_next_symbol("xrGetCurrentInteractionProfile");
		real_xrGetActionStateBoolean =
		    (XrResult(*)(XrSession, const XrActionStateGetInfo *, XrActionStateBoolean *))
		        load_next_symbol("xrGetActionStateBoolean");
		real_xrGetActionStateVector2f =
		    (XrResult(*)(XrSession, const XrActionStateGetInfo *, XrActionStateVector2f *))
		        load_next_symbol("xrGetActionStateVector2f");
	}

	load_gl_symbols();
	load_vulkan_symbols();

	pthread_t thread;
	if (pthread_create(&thread, NULL, sender_main, NULL) == 0) {
		pthread_detach(thread);
	}
	shim_log("OpenXR capture shim active");
}

static struct session_info *
find_session_locked(XrSession handle)
{
	for (int i = 0; i < g_session_count; i++) {
		if (g_sessions[i].handle == handle) {
			return &g_sessions[i];
		}
	}
	return NULL;
}

static struct session_info *
add_session_locked(XrSession handle)
{
	struct session_info *info = find_session_locked(handle);
	if (info != NULL) {
		return info;
	}
	if (g_session_count >= MAX_SESSIONS) {
		return NULL;
	}
	info = &g_sessions[g_session_count++];
	memset(info, 0, sizeof(*info));
	info->handle = handle;
	return info;
}

static void
destroy_vk_context_locked(struct vk_context *ctx);

static void
remove_session_locked(XrSession handle)
{
	for (int i = 0; i < g_session_count; i++) {
		if (g_sessions[i].handle != handle) {
			continue;
		}
		destroy_vk_context_locked(&g_sessions[i].vk);
		g_sessions[i] = g_sessions[g_session_count - 1];
		g_session_count--;
		return;
	}
}

static void
destroy_vk_context_locked(struct vk_context *ctx)
{
	if (!ctx->ready) {
		memset(ctx, 0, sizeof(*ctx));
		return;
	}
	if (g_vk_available) {
		if (ctx->fence != VK_NULL_HANDLE) {
			g_vk.destroy_fence(ctx->device, ctx->fence, NULL);
		}
		if (ctx->buffer != VK_NULL_HANDLE) {
			g_vk.destroy_buffer(ctx->device, ctx->buffer, NULL);
		}
		if (ctx->memory != VK_NULL_HANDLE) {
			g_vk.free_memory(ctx->device, ctx->memory, NULL);
		}
		if (ctx->command_pool != VK_NULL_HANDLE) {
			g_vk.destroy_command_pool(ctx->device, ctx->command_pool, NULL);
		}
	}
	memset(ctx, 0, sizeof(*ctx));
}

static struct swapchain_info *
find_swapchain(XrSwapchain handle)
{
	for (int i = 0; i < g_swapchain_count; i++) {
		if (g_swapchains[i].handle == handle) {
			return &g_swapchains[i];
		}
	}
	return NULL;
}

static struct swapchain_info *
add_swapchain(XrSwapchain handle, XrSession session, uint32_t width, uint32_t height,
              uint32_t format, int is_vulkan)
{
	struct swapchain_info *info = find_swapchain(handle);
	if (info != NULL) {
		info->session = session;
		info->width = width;
		info->height = height;
		info->format = format;
		info->is_vulkan = is_vulkan;
		return info;
	}
	if (g_swapchain_count >= MAX_SWAPCHAINS) {
		return NULL;
	}
	info = &g_swapchains[g_swapchain_count++];
	memset(info, 0, sizeof(*info));
	info->handle = handle;
	info->session = session;
	info->width = width;
	info->height = height;
	info->format = format;
	info->is_vulkan = is_vulkan;
	return info;
}

static void
remove_swapchain(XrSwapchain handle)
{
	for (int i = 0; i < g_swapchain_count; i++) {
		if (g_swapchains[i].handle != handle) {
			continue;
		}
		free(g_swapchains[i].textures);
		free(g_swapchains[i].images);
		g_swapchains[i] = g_swapchains[g_swapchain_count - 1];
		g_swapchain_count--;
		return;
	}
}

static struct action_info *
find_action(XrAction handle)
{
	for (int i = 0; i < g_action_count; i++) {
		if (g_actions[i].handle == handle) {
			return &g_actions[i];
		}
	}
	return NULL;
}

static const char *
hand_for_path(XrPath path)
{
	if (path == XR_NULL_PATH) {
		return "unknown";
	}
	for (int i = 0; i < g_path_count; i++) {
		if (g_paths[i].path != path) {
			continue;
		}
		if (strstr(g_paths[i].str, "/left") != NULL) {
			return "left";
		}
		if (strstr(g_paths[i].str, "/right") != NULL) {
			return "right";
		}
		return "unknown";
	}
	return "unknown";
}

static int
name_mentions(const char *name, const char *token)
{
	if (name == NULL || token == NULL) {
		return 0;
	}
	size_t length = strlen(token);
	for (const char *cursor = name; *cursor != '\0'; cursor++) {
		int matched = 1;
		for (size_t i = 0; i < length; i++) {
			unsigned char left = (unsigned char)cursor[i];
			if (left == '\0') {
				matched = 0;
				break;
			}
			if (left >= 'A' && left <= 'Z') {
				left = (unsigned char)(left - 'A' + 'a');
			}
			unsigned char right = (unsigned char)token[i];
			if (right >= 'A' && right <= 'Z') {
				right = (unsigned char)(right - 'A' + 'a');
			}
			if (left != right) {
				matched = 0;
				break;
			}
		}
		if (matched) {
			return 1;
		}
	}
	return 0;
}

/* Resolve which hand an action targets. OpenXR apps commonly call
 * xrApplyHapticFeedback with XR_NULL_PATH while each controller has its own
 * vibration action, or rely on the action's suggested output binding. Check
 * the explicit subaction path, the recorded binding path, and finally the
 * action name so all of those patterns reach the right haptic device. */
static const char *
hand_for_action_locked(XrAction action)
{
	struct action_info *info = find_action(action);
	if (info == NULL) {
		return "unknown";
	}
	if (strcmp(info->hand, "left") == 0 || strcmp(info->hand, "right") == 0) {
		return info->hand;
	}
	if (name_mentions(info->name, "left")) {
		return "left";
	}
	if (name_mentions(info->name, "right")) {
		return "right";
	}
	return "unknown";
}

static int
hand_index(const char *hand)
{
	if (strcmp(hand, "left") == 0) {
		return 0;
	}
	if (strcmp(hand, "right") == 0) {
		return 1;
	}
	return -1;
}

static const XrCompositionLayerProjection *
find_projection_layer(const XrFrameEndInfo *info)
{
	if (info == NULL) {
		return NULL;
	}
	for (uint32_t i = 0; i < info->layerCount; i++) {
		const XrCompositionLayerBaseHeader *layer = info->layers[i];
		if (layer == NULL || layer->type != XR_TYPE_COMPOSITION_LAYER_PROJECTION) {
			continue;
		}
		const XrCompositionLayerProjection *projection =
		    (const XrCompositionLayerProjection *)layer;
		if (projection->viewCount > 0) {
			return projection;
		}
	}
	return NULL;
}

/*
 * Read one swapchain texture into a tightly packed RGB buffer, flipping the GL
 * bottom-left origin and scaling to the configured per-eye size.
 */
static int
read_texture_rgb(GLuint texture,
                 uint32_t source_width,
                 uint32_t source_height,
                 uint8_t *out_rgb,
                 int out_width,
                 int out_height)
{
	if (p_glGetTexImage == NULL) {
		return -1;
	}
	if (source_width == 0 || source_height == 0) {
		return -1;
	}
	size_t source_size = (size_t)source_width * source_height * 4;
	uint8_t *source = (uint8_t *)malloc(source_size);
	if (source == NULL) {
		return -1;
	}

	GLint previous_texture = 0;
	GLint previous_alignment = 4;
	GLint previous_row_length = 0;
	GLint previous_skip_rows = 0;
	GLint previous_skip_pixels = 0;
	GLint previous_pack_buffer = 0;
	p_glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous_texture);
	p_glGetIntegerv(GL_PACK_ALIGNMENT, &previous_alignment);
	p_glGetIntegerv(GL_PACK_ROW_LENGTH, &previous_row_length);
	p_glGetIntegerv(GL_PACK_SKIP_ROWS, &previous_skip_rows);
	p_glGetIntegerv(GL_PACK_SKIP_PIXELS, &previous_skip_pixels);
	p_glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &previous_pack_buffer);
	if (previous_pack_buffer != 0) {
		/* A pixel pack buffer would redirect glGetTexImage; unbind it. */
		if (p_glBindBuffer == NULL) {
			free(source);
			return -1;
		}
		p_glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
	}
	p_glPixelStorei(GL_PACK_ALIGNMENT, 1);
	p_glPixelStorei(GL_PACK_ROW_LENGTH, 0);
	p_glPixelStorei(GL_PACK_SKIP_ROWS, 0);
	p_glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
	p_glBindTexture(GL_TEXTURE_2D, texture);
	p_glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, source);

	p_glBindTexture(GL_TEXTURE_2D, (GLuint)previous_texture);
	p_glPixelStorei(GL_PACK_ALIGNMENT, previous_alignment);
	p_glPixelStorei(GL_PACK_ROW_LENGTH, previous_row_length);
	p_glPixelStorei(GL_PACK_SKIP_ROWS, previous_skip_rows);
	p_glPixelStorei(GL_PACK_SKIP_PIXELS, previous_skip_pixels);
	if (previous_pack_buffer != 0) {
		p_glBindBuffer(GL_PIXEL_PACK_BUFFER, (GLuint)previous_pack_buffer);
	}

	/* Native-size capture is the path used for high-refresh streaming. Avoid
	 * the scaling arithmetic entirely and just flip rows while applying the
	 * gamma lookup table; the JPEG encoder then sees tightly packed RGB. */
	if ((int)source_width == out_width && (int)source_height == out_height) {
		for (int y = 0; y < out_height; y++) {
			const uint8_t *src =
			    source + (size_t)(source_height - 1 - (uint32_t)y) * source_width * 4;
			uint8_t *dst = out_rgb + (size_t)y * out_width * 3;
			for (int x = 0; x < out_width; x++) {
				dst[x * 3 + 0] = g_gamma_lut[src[x * 4 + 0]];
				dst[x * 3 + 1] = g_gamma_lut[src[x * 4 + 1]];
				dst[x * 3 + 2] = g_gamma_lut[src[x * 4 + 2]];
			}
		}
		free(source);
		return 0;
	}

	for (int y = 0; y < out_height; y++) {
		/* GL rows start at the bottom; flip into image order. */
		float sy = ((float)(out_height - 1 - y) + 0.5f) * source_height / out_height - 0.5f;
		if (sy < 0.0f) {
			sy = 0.0f;
		}
		if (sy > source_height - 1.0f) {
			sy = source_height - 1.0f;
		}
		int y0 = (int)sy;
		int y1 = y0 + 1 < (int)source_height ? y0 + 1 : y0;
		float fy = sy - y0;

		uint8_t *row = out_rgb + (size_t)y * out_width * 3;
		for (int x = 0; x < out_width; x++) {
			float sx = ((float)x + 0.5f) * source_width / out_width - 0.5f;
			if (sx < 0.0f) {
				sx = 0.0f;
			}
			if (sx > source_width - 1.0f) {
				sx = source_width - 1.0f;
			}
			int x0 = (int)sx;
			int x1 = x0 + 1 < (int)source_width ? x0 + 1 : x0;
			float fx = sx - x0;

			float rgb[3] = {0.0f, 0.0f, 0.0f};
			for (int dy = 0; dy < 2; dy++) {
				int yy = dy == 0 ? y0 : y1;
				float wy = dy == 0 ? 1.0f - fy : fy;
				for (int dx = 0; dx < 2; dx++) {
					int xx = dx == 0 ? x0 : x1;
					float wx = dx == 0 ? 1.0f - fx : fx;
					float weight = wx * wy;
					const uint8_t *pixel =
					    source + ((size_t)yy * source_width + xx) * 4;
					for (int c = 0; c < 3; c++) {
						rgb[c] += weight * (float)pixel[c];
					}
				}
			}
			for (int c = 0; c < 3; c++) {
				int value = (int)(rgb[c] + 0.5f);
				if (value < 0) {
					value = 0;
				}
				if (value > 255) {
					value = 255;
				}
				row[x * 3 + c] = g_gamma_lut[value];
			}
		}
	}

	free(source);
	return 0;
}

static float
vk_half_to_float(uint16_t value)
{
	uint32_t sign = (uint32_t)(value >> 15) << 31;
	uint32_t exponent = (uint32_t)(value >> 10) & 0x1f;
	uint32_t mantissa = (uint32_t)value & 0x03ff;
	uint32_t bits;
	if (exponent == 0) {
		if (mantissa == 0) {
			bits = sign;
		} else {
			exponent = 127 - 14;
			while ((mantissa & 0x0400) == 0) {
				mantissa <<= 1;
				exponent--;
			}
			mantissa &= 0x03ff;
			bits = sign | (exponent << 23) | (mantissa << 13);
		}
	} else if (exponent == 31) {
		bits = sign | 0x7f800000u | (mantissa << 13);
	} else {
		bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
	}
	float result;
	memcpy(&result, &bits, sizeof(result));
	if (!isfinite(result)) {
		return 0.0f;
	}
	return result;
}

static int
vk_format_info(uint32_t format, int *bytes_per_pixel, int *is_bgra, int *is_srgb,
               int *is_float)
{
	*is_bgra = 0;
	*is_srgb = 0;
	*is_float = 0;
	switch (format) {
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SNORM:
	case VK_FORMAT_R8G8B8A8_USCALED:
	case VK_FORMAT_R8G8B8A8_SSCALED:
	case VK_FORMAT_R8G8B8A8_UINT:
	case VK_FORMAT_R8G8B8A8_SINT:
		*bytes_per_pixel = 4;
		return 0;
	case VK_FORMAT_R8G8B8A8_SRGB:
		*bytes_per_pixel = 4;
		*is_srgb = 1;
		return 0;
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SNORM:
	case VK_FORMAT_B8G8R8A8_USCALED:
	case VK_FORMAT_B8G8R8A8_SSCALED:
	case VK_FORMAT_B8G8R8A8_UINT:
	case VK_FORMAT_B8G8R8A8_SINT:
		*bytes_per_pixel = 4;
		*is_bgra = 1;
		return 0;
	case VK_FORMAT_B8G8R8A8_SRGB:
		*bytes_per_pixel = 4;
		*is_bgra = 1;
		*is_srgb = 1;
		return 0;
	case VK_FORMAT_R16G16B16A16_SFLOAT:
		*bytes_per_pixel = 8;
		*is_float = 1;
		return 0;
	case VK_FORMAT_R16G16B16A16_UNORM:
	case VK_FORMAT_R16G16B16A16_SNORM:
	case VK_FORMAT_R16G16B16A16_USCALED:
	case VK_FORMAT_R16G16B16A16_SSCALED:
	case VK_FORMAT_R16G16B16A16_UINT:
	case VK_FORMAT_R16G16B16A16_SINT:
		*bytes_per_pixel = 8;
		return 0;
	default:
		return -1;
	}
}

static void
vk_decode_pixel(const uint8_t *src, int bytes_per_pixel, int is_bgra, int is_float,
                float rgb[3])
{
	if (is_float) {
		uint16_t half[4];
		memcpy(half, src, sizeof(half));
		float r = vk_half_to_float(half[0]);
		float g = vk_half_to_float(half[1]);
		float b = vk_half_to_float(half[2]);
		rgb[0] = r;
		rgb[1] = g;
		rgb[2] = b;
		return;
	}
	if (bytes_per_pixel == 8) {
		uint16_t channels[4];
		memcpy(channels, src, sizeof(channels));
		float r = (float)channels[0] / 65535.0f;
		float g = (float)channels[1] / 65535.0f;
		float b = (float)channels[2] / 65535.0f;
		rgb[0] = r;
		rgb[1] = g;
		rgb[2] = b;
		return;
	}
	if (is_bgra) {
		rgb[0] = (float)src[2] / 255.0f;
		rgb[1] = (float)src[1] / 255.0f;
		rgb[2] = (float)src[0] / 255.0f;
	} else {
		rgb[0] = (float)src[0] / 255.0f;
		rgb[1] = (float)src[1] / 255.0f;
		rgb[2] = (float)src[2] / 255.0f;
	}
}

static uint8_t
vk_encode_channel(float value, int is_srgb, int is_float)
{
	if (!isfinite(value)) {
		value = 0.0f;
	}
	if (value < 0.0f) {
		value = 0.0f;
	}
	if (value > 1.0f) {
		value = 1.0f;
	}
	if (is_srgb || !is_float) {
		int index = (int)(value * 255.0f + 0.5f);
		if (index < 0) {
			index = 0;
		}
		if (index > 255) {
			index = 255;
		}
		return is_srgb ? (uint8_t)index : g_gamma_lut[index];
	}
	float encoded = g_gamma > 0.0 ? powf(value, (float)(1.0 / g_gamma)) : value;
	int index = (int)(encoded * 255.0f + 0.5f);
	if (index < 0) {
		index = 0;
	}
	if (index > 255) {
		index = 255;
	}
	return (uint8_t)index;
}

static int
ensure_vk_context_locked(struct session_info *session)
{
	struct vk_context *ctx = &session->vk;
	if (ctx->ready) {
		return 0;
	}
	if (session->graphics_api != 2 || session->device == VK_NULL_HANDLE) {
		return -1;
	}
	if (!load_vulkan_symbols()) {
		return -1;
	}
	ctx->device = session->device;
	ctx->queue_family = session->queue_family;
	g_vk.get_device_queue(ctx->device, session->queue_family, session->queue_index,
	                      &ctx->queue);
	if (ctx->queue == VK_NULL_HANDLE) {
		shim_log("could not resolve the application's Vulkan queue");
		memset(ctx, 0, sizeof(*ctx));
		return -1;
	}
	VkCommandPoolCreateInfo pool_info = {0};
	pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	pool_info.queueFamilyIndex = session->queue_family;
	VkResult result =
	    g_vk.create_command_pool(ctx->device, &pool_info, NULL, &ctx->command_pool);
	if (result != VK_SUCCESS) {
		shim_log("could not create Vulkan command pool for capture");
		memset(ctx, 0, sizeof(*ctx));
		return -1;
	}
	VkCommandBufferAllocateInfo buffer_info = {0};
	buffer_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	buffer_info.commandPool = ctx->command_pool;
	buffer_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	buffer_info.commandBufferCount = 1;
	result = g_vk.allocate_command_buffers(ctx->device, &buffer_info, &ctx->command_buffer);
	if (result != VK_SUCCESS) {
		shim_log("could not allocate Vulkan command buffer for capture");
		g_vk.destroy_command_pool(ctx->device, ctx->command_pool, NULL);
		memset(ctx, 0, sizeof(*ctx));
		return -1;
	}
	VkFenceCreateInfo fence_info = {0};
	fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	result = g_vk.create_fence(ctx->device, &fence_info, NULL, &ctx->fence);
	if (result != VK_SUCCESS) {
		shim_log("could not create Vulkan fence for capture");
		g_vk.destroy_command_pool(ctx->device, ctx->command_pool, NULL);
		memset(ctx, 0, sizeof(*ctx));
		return -1;
	}
	ctx->ready = 1;
	return 0;
}

static int
ensure_vk_buffer_locked(struct session_info *session, VkDeviceSize size)
{
	struct vk_context *ctx = &session->vk;
	if (ctx->buffer != VK_NULL_HANDLE && ctx->capacity >= size) {
		return 0;
	}
	if (ctx->buffer != VK_NULL_HANDLE) {
		g_vk.destroy_buffer(ctx->device, ctx->buffer, NULL);
		ctx->buffer = VK_NULL_HANDLE;
	}
	if (ctx->memory != VK_NULL_HANDLE) {
		g_vk.free_memory(ctx->device, ctx->memory, NULL);
		ctx->memory = VK_NULL_HANDLE;
	}
	ctx->capacity = 0;
	VkBufferCreateInfo buffer_info = {0};
	buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buffer_info.size = size;
	buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VkResult result = g_vk.create_buffer(ctx->device, &buffer_info, NULL, &ctx->buffer);
	if (result != VK_SUCCESS) {
		shim_log("could not create Vulkan staging buffer for capture");
		ctx->buffer = VK_NULL_HANDLE;
		return -1;
	}
	VkMemoryRequirements requirements;
	g_vk.get_buffer_memory_requirements(ctx->device, ctx->buffer, &requirements);
	VkPhysicalDeviceMemoryProperties properties;
	g_vk.get_physical_device_memory_properties(session->physical_device, &properties);
	uint32_t memory_index = UINT32_MAX;
	for (uint32_t i = 0; i < properties.memoryTypeCount; i++) {
		if ((requirements.memoryTypeBits & (1u << i)) != 0 &&
		    (properties.memoryTypes[i].propertyFlags &
		     (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
		        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
			memory_index = i;
			break;
		}
	}
	if (memory_index == UINT32_MAX) {
		shim_log("no host-visible coherent Vulkan memory type for capture");
		g_vk.destroy_buffer(ctx->device, ctx->buffer, NULL);
		ctx->buffer = VK_NULL_HANDLE;
		return -1;
	}
	VkMemoryAllocateInfo allocate_info = {0};
	allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocate_info.allocationSize = requirements.size;
	allocate_info.memoryTypeIndex = memory_index;
	result = g_vk.allocate_memory(ctx->device, &allocate_info, NULL, &ctx->memory);
	if (result != VK_SUCCESS) {
		shim_log("could not allocate Vulkan staging memory for capture");
		g_vk.destroy_buffer(ctx->device, ctx->buffer, NULL);
		ctx->buffer = VK_NULL_HANDLE;
		ctx->memory = VK_NULL_HANDLE;
		return -1;
	}
	result = g_vk.bind_buffer_memory(ctx->device, ctx->buffer, ctx->memory, 0);
	if (result != VK_SUCCESS) {
		shim_log("could not bind Vulkan staging memory for capture");
		g_vk.free_memory(ctx->device, ctx->memory, NULL);
		g_vk.destroy_buffer(ctx->device, ctx->buffer, NULL);
		ctx->buffer = VK_NULL_HANDLE;
		ctx->memory = VK_NULL_HANDLE;
		return -1;
	}
	ctx->capacity = size;
	return 0;
}

static int
read_vulkan_image_rgb(const struct swapchain_info *info,
                      uint32_t image_index,
                      uint32_t array_index,
                      uint8_t *out_rgb,
                      int out_width,
                      int out_height)
{
	int bytes_per_pixel = 4;
	int is_bgra = 0;
	int is_srgb = 0;
	int is_float = 0;
	if (info->is_vulkan == 0 || info->images == NULL || image_index >= info->count ||
	    info->width == 0 || info->height == 0) {
		return -1;
	}
	if (vk_format_info(info->format, &bytes_per_pixel, &is_bgra, &is_srgb, &is_float) != 0) {
		if (g_debug) {
			fprintf(stderr, "[ovrc-shim] unsupported Vulkan swapchain format %u\n",
			        info->format);
		}
		return -1;
	}
	VkImage image = info->images[image_index];
	if (image == VK_NULL_HANDLE) {
		return -1;
	}
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] vk read begin %ux%u fmt=%u index=%u\n",
		        info->width, info->height, info->format, image_index);
		fflush(stderr);
	}

	pthread_mutex_lock(&g_vk_lock);
	struct session_info *session;
	pthread_mutex_lock(&g_lock);
	session = find_session_locked(info->session);
	pthread_mutex_unlock(&g_lock);
	if (session == NULL || ensure_vk_context_locked(session) != 0) {
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	struct vk_context *ctx = &session->vk;
	VkDeviceSize size = (VkDeviceSize)info->width * info->height * (VkDeviceSize)bytes_per_pixel;
	if (ensure_vk_buffer_locked(session, size) != 0) {
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	if (g_vk.reset_command_buffer(ctx->command_buffer, 0) != VK_SUCCESS) {
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	VkCommandBufferBeginInfo begin_info = {0};
	begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (g_vk.begin_command_buffer(ctx->command_buffer, &begin_info) != VK_SUCCESS) {
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	VkImageMemoryBarrier barrier = {0};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseArrayLayer = array_index;
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.layerCount = 1;
	g_vk.cmd_pipeline_barrier(ctx->command_buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
	                          &barrier);
	VkBufferImageCopy copy_region = {0};
	copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy_region.imageSubresource.baseArrayLayer = array_index;
	copy_region.imageSubresource.layerCount = 1;
	copy_region.imageExtent.width = info->width;
	copy_region.imageExtent.height = info->height;
	copy_region.imageExtent.depth = 1;
	g_vk.cmd_copy_image_to_buffer(ctx->command_buffer, image,
	                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ctx->buffer, 1,
	                              &copy_region);
	VkImageMemoryBarrier restore = barrier;
	restore.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	restore.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	restore.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	restore.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	g_vk.cmd_pipeline_barrier(ctx->command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0,
	                          NULL, 1, &restore);
	if (g_vk.end_command_buffer(ctx->command_buffer) != VK_SUCCESS) {
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	g_vk.reset_fences(ctx->device, 1, &ctx->fence);
	VkSubmitInfo submit_info = {0};
	submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit_info.commandBufferCount = 1;
	submit_info.pCommandBuffers = &ctx->command_buffer;
	VkResult result = g_vk.queue_submit(ctx->queue, 1, &submit_info, ctx->fence);
	if (result != VK_SUCCESS) {
		if (g_debug) {
			fprintf(stderr, "[ovrc-shim] Vulkan capture queue submit failed: %d\n",
			        (int)result);
		}
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] vk submit done, waiting fence\n");
		fflush(stderr);
	}
	result = g_vk.wait_for_fences(ctx->device, 1, &ctx->fence, VK_TRUE, 2000000000ULL);
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] vk wait result=%d\n", (int)result);
		fflush(stderr);
	}
	if (result != VK_SUCCESS) {
		if (g_debug) {
			fprintf(stderr, "[ovrc-shim] Vulkan capture fence wait failed: %d\n",
			        (int)result);
		}
		g_vk.queue_wait_idle(ctx->queue);
		g_vk.reset_fences(ctx->device, 1, &ctx->fence);
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	void *mapped = NULL;
	result = g_vk.map_memory(ctx->device, ctx->memory, 0, size, 0, &mapped);
	if (result != VK_SUCCESS || mapped == NULL) {
		shim_log("could not map Vulkan staging buffer for capture");
		pthread_mutex_unlock(&g_vk_lock);
		return -1;
	}
	const uint8_t *source = (const uint8_t *)mapped;
	const int source_width = (int)info->width;
	const int source_height = (int)info->height;
	if (source_width == out_width && source_height == out_height) {
		for (int y = 0; y < out_height; y++) {
			uint8_t *dst = out_rgb + (size_t)y * out_width * 3;
			const uint8_t *src_row =
			    source + (size_t)y * source_width * (size_t)bytes_per_pixel;
			for (int x = 0; x < out_width; x++) {
				float rgb[3];
				vk_decode_pixel(src_row + (size_t)x * bytes_per_pixel,
				                bytes_per_pixel, is_bgra, is_float, rgb);
				dst[x * 3 + 0] = vk_encode_channel(rgb[0], is_srgb, is_float);
				dst[x * 3 + 1] = vk_encode_channel(rgb[1], is_srgb, is_float);
				dst[x * 3 + 2] = vk_encode_channel(rgb[2], is_srgb, is_float);
			}
		}
	} else {
		for (int y = 0; y < out_height; y++) {
			float sy = ((float)y + 0.5f) * source_height / out_height - 0.5f;
			if (sy < 0.0f) {
				sy = 0.0f;
			}
			if (sy > source_height - 1.0f) {
				sy = (float)(source_height - 1);
			}
			int y0 = (int)sy;
			int y1 = y0 + 1 < source_height ? y0 + 1 : y0;
			float fy = sy - (float)y0;
			uint8_t *dst = out_rgb + (size_t)y * out_width * 3;
			for (int x = 0; x < out_width; x++) {
				float sx = ((float)x + 0.5f) * source_width / out_width - 0.5f;
				if (sx < 0.0f) {
					sx = 0.0f;
				}
				if (sx > source_width - 1.0f) {
					sx = (float)(source_width - 1);
				}
				int x0 = (int)sx;
				int x1 = x0 + 1 < source_width ? x0 + 1 : x0;
				float fx = sx - (float)x0;
				float rgb[3] = {0.0f, 0.0f, 0.0f};
				for (int dy = 0; dy < 2; dy++) {
					int yy = dy == 0 ? y0 : y1;
					float wy = dy == 0 ? 1.0f - fy : fy;
					for (int dx = 0; dx < 2; dx++) {
						int xx = dx == 0 ? x0 : x1;
						float wx = dx == 0 ? 1.0f - fx : fx;
						float weight = wx * wy;
						float sample_rgb[3];
						const uint8_t *pixel =
						    source + ((size_t)yy * source_width + (size_t)xx) *
						                 (size_t)bytes_per_pixel;
						vk_decode_pixel(pixel, bytes_per_pixel, is_bgra, is_float,
						                sample_rgb);
						for (int c = 0; c < 3; c++) {
							rgb[c] += weight * sample_rgb[c];
						}
					}
				}
				dst[x * 3 + 0] = vk_encode_channel(rgb[0], is_srgb, is_float);
				dst[x * 3 + 1] = vk_encode_channel(rgb[1], is_srgb, is_float);
				dst[x * 3 + 2] = vk_encode_channel(rgb[2], is_srgb, is_float);
			}
		}
	}
	g_vk.unmap_memory(ctx->device, ctx->memory);
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] vk read done\n");
		fflush(stderr);
	}
	pthread_mutex_unlock(&g_vk_lock);
	return 0;
}

static void
enqueue_frame(uint32_t sequence, double timestamp, int width, int height, uint8_t *rgb)
{
	pthread_mutex_lock(&g_lock);
	if (g_frame_count >= MAX_FRAMES) {
		struct frame_job *oldest = &g_frames[g_frame_head];
		free(oldest->rgb);
		g_frame_head = (g_frame_head + 1) % MAX_FRAMES;
		g_frame_count--;
	}
	int index = (g_frame_head + g_frame_count) % MAX_FRAMES;
	g_frames[index].sequence = sequence;
	g_frames[index].timestamp = timestamp;
	g_frames[index].width = (uint32_t)width;
	g_frames[index].height = (uint32_t)height;
	g_frames[index].rgb = rgb;
	g_frame_count++;
	pthread_cond_broadcast(&g_cond);
	pthread_mutex_unlock(&g_lock);
}

static void
capture_frame(const XrCompositionLayerProjection *projection)
{
	int view_count = (int)projection->viewCount;
	if (view_count > 2) {
		view_count = 2;
	}
	int out_width = g_eye_width * (view_count == 1 ? 1 : 2);
	int out_height = g_eye_height;
	uint8_t *rgb = (uint8_t *)malloc((size_t)out_width * out_height * 3);
	if (rgb == NULL) {
		return;
	}
	memset(rgb, 0, (size_t)out_width * out_height * 3);

	int captured = 0;
	for (int view = 0; view < view_count; view++) {
		XrSwapchain handle = projection->views[view].subImage.swapchain;
		struct swapchain_info *info = find_swapchain(handle);
		if (g_debug) {
			fprintf(stderr,
			        "[ovrc-shim] capture view=%d handle=%llu "
			        "pos=(%.4f %.4f %.4f) rot=(%.4f %.4f %.4f %.4f) "
			        "info=%s valid=%d index=%u count=%u\n",
			        view, (unsigned long long)handle,
			        (double)projection->views[view].pose.position.x,
			        (double)projection->views[view].pose.position.y,
			        (double)projection->views[view].pose.position.z,
			        (double)projection->views[view].pose.orientation.x,
			        (double)projection->views[view].pose.orientation.y,
			        (double)projection->views[view].pose.orientation.z,
			        (double)projection->views[view].pose.orientation.w,
			        info != NULL ? "yes" : "no",
			        info != NULL ? info->last_valid : -1,
			        info != NULL ? info->last_index : 0,
			        info != NULL ? info->count : 0);
		}
		if (info == NULL || !info->last_valid || info->last_index >= info->count) {
			continue;
		}
		if (info->is_vulkan) {
			if (info->images == NULL) {
				continue;
			}
		} else if (info->textures == NULL) {
			continue;
		}
		/* OpenXR mandates that projection view index 0 is the left eye and
		 * index 1 is the right eye, independent of head orientation. */
		int right = view == 1;
		int target_x = right ? g_eye_width : 0;
		uint8_t *target = (uint8_t *)malloc((size_t)g_eye_width * g_eye_height * 3);
		if (target == NULL) {
			continue;
		}
		int read_result;
		if (info->is_vulkan) {
			read_result = read_vulkan_image_rgb(
			    info, info->last_index,
			    projection->views[view].subImage.imageArrayIndex, target,
			    g_eye_width, g_eye_height);
		} else {
			read_result = read_texture_rgb(info->textures[info->last_index], info->width,
			                               info->height, target, g_eye_width,
			                               g_eye_height);
		}
		if (read_result == 0) {
			for (int y = 0; y < g_eye_height; y++) {
				memcpy(rgb + ((size_t)y * out_width + target_x) * 3,
				       target + (size_t)y * g_eye_width * 3,
				       (size_t)g_eye_width * 3);
			}
			captured++;
		}
		free(target);
	}
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] capture views=%d captured=%d\n", view_count, captured);
	}

	if (captured == 0) {
		free(rgb);
		return;
	}
	if (view_count == 1) {
		/* Duplicate a mono view so downstream SBS handling is uniform. */
		uint8_t *stereo = (uint8_t *)malloc((size_t)g_eye_width * 2 * g_eye_height * 3);
		if (stereo == NULL) {
			free(rgb);
			return;
		}
		for (int y = 0; y < g_eye_height; y++) {
			memcpy(stereo + ((size_t)y * g_eye_width * 2) * 3,
			       rgb + (size_t)y * g_eye_width * 3, (size_t)g_eye_width * 3);
			memcpy(stereo + ((size_t)y * g_eye_width * 2 + g_eye_width) * 3,
			       rgb + (size_t)y * g_eye_width * 3, (size_t)g_eye_width * 3);
		}
		free(rgb);
		rgb = stereo;
		out_width = g_eye_width * 2;
	}

	enqueue_frame(g_sequence++, now_seconds() - g_started_at, out_width, out_height, rgb);
}

struct capture_layer_ref
{
	XrSwapchain swapchain;
	uint32_t array_index;
	int rank;
	uint64_t area;
};

static int
layer_swapchain_ref(const XrCompositionLayerBaseHeader *layer,
                    struct capture_layer_ref *ref)
{
	if (layer == NULL) {
		return 0;
	}
	switch (layer->type) {
	case XR_TYPE_COMPOSITION_LAYER_CYLINDER_KHR: {
		const XrCompositionLayerCylinderKHR *c =
		    (const XrCompositionLayerCylinderKHR *)layer;
		ref->swapchain = c->subImage.swapchain;
		ref->array_index = c->subImage.imageArrayIndex;
		ref->area = (uint64_t)c->subImage.imageRect.extent.width *
		            (uint64_t)c->subImage.imageRect.extent.height;
		ref->rank = 4;
		return 1;
	}
	case XR_TYPE_COMPOSITION_LAYER_QUAD: {
		const XrCompositionLayerQuad *q = (const XrCompositionLayerQuad *)layer;
		ref->swapchain = q->subImage.swapchain;
		ref->array_index = q->subImage.imageArrayIndex;
		ref->area = (uint64_t)q->subImage.imageRect.extent.width *
		            (uint64_t)q->subImage.imageRect.extent.height;
		ref->rank = 3;
		return 1;
	}
	case XR_TYPE_COMPOSITION_LAYER_EQUIRECT2_KHR: {
		const XrCompositionLayerEquirect2KHR *e =
		    (const XrCompositionLayerEquirect2KHR *)layer;
		ref->swapchain = e->subImage.swapchain;
		ref->array_index = e->subImage.imageArrayIndex;
		ref->area = (uint64_t)e->subImage.imageRect.extent.width *
		            (uint64_t)e->subImage.imageRect.extent.height;
		ref->rank = 2;
		return 1;
	}
	case XR_TYPE_COMPOSITION_LAYER_EQUIRECT_KHR: {
		const XrCompositionLayerEquirectKHR *e =
		    (const XrCompositionLayerEquirectKHR *)layer;
		ref->swapchain = e->subImage.swapchain;
		ref->array_index = e->subImage.imageArrayIndex;
		ref->area = (uint64_t)e->subImage.imageRect.extent.width *
		            (uint64_t)e->subImage.imageRect.extent.height;
		ref->rank = 2;
		return 1;
	}
	case XR_TYPE_COMPOSITION_LAYER_CUBE_KHR: {
		const XrCompositionLayerCubeKHR *c =
		    (const XrCompositionLayerCubeKHR *)layer;
		ref->swapchain = c->swapchain;
		ref->array_index = c->imageArrayIndex;
		ref->area = 1024 * 1024;
		ref->rank = 2;
		return 1;
	}
	default:
		return 0;
	}
}

static int
find_capture_layer(const XrFrameEndInfo *info, struct capture_layer_ref *best)
{
	int found = 0;
	if (info == NULL || info->layers == NULL) {
		return 0;
	}
	for (uint32_t i = 0; i < info->layerCount; i++) {
		struct capture_layer_ref ref;
		memset(&ref, 0, sizeof(ref));
		if (!layer_swapchain_ref(info->layers[i], &ref)) {
			continue;
		}
		if (ref.swapchain == XR_NULL_HANDLE || ref.area <= 1) {
			continue;
		}
		if (!found || ref.rank > best->rank ||
		    (ref.rank == best->rank && ref.area > best->area)) {
			*best = ref;
			found = 1;
		}
	}
	return found;
}

static int
read_swapchain_view(const struct swapchain_info *info,
                    uint32_t array_index,
                    uint8_t *target)
{
	if (info == NULL || !info->last_valid || info->last_index >= info->count) {
		return -1;
	}
	if (info->is_vulkan) {
		if (info->images == NULL) {
			return -1;
		}
		return read_vulkan_image_rgb(info, info->last_index, array_index, target,
		                             g_eye_width, g_eye_height);
	}
	if (info->textures == NULL) {
		return -1;
	}
	return read_texture_rgb(info->textures[info->last_index], info->width,
	                        info->height, target, g_eye_width, g_eye_height);
}

static void
capture_layer_swapchain(const struct capture_layer_ref *ref)
{
	XrSwapchain handle = ref->swapchain;
	struct swapchain_info *info = find_swapchain(handle);
	if (g_debug) {
		fprintf(stderr,
		        "[ovrc-shim] capture layer handle=%llu array=%u info=%s valid=%d "
		        "index=%u count=%u vulkan=%d size=%ux%u\n",
		        (unsigned long long)handle, ref->array_index,
		        info != NULL ? "yes" : "no", info != NULL ? info->last_valid : -1,
		        info != NULL ? info->last_index : 0, info != NULL ? info->count : 0,
		        info != NULL ? info->is_vulkan : -1, info != NULL ? info->width : 0,
		        info != NULL ? info->height : 0);
		fflush(stderr);
	}
	if (info == NULL) {
		return;
	}
	uint8_t *eye = (uint8_t *)malloc((size_t)g_eye_width * g_eye_height * 3);
	if (eye == NULL) {
		return;
	}
	if (read_swapchain_view(info, ref->array_index, eye) != 0) {
		free(eye);
		return;
	}
	int out_width = g_eye_width * 2;
	uint8_t *stereo = (uint8_t *)malloc((size_t)out_width * g_eye_height * 3);
	if (stereo == NULL) {
		free(eye);
		return;
	}
	for (int y = 0; y < g_eye_height; y++) {
		uint8_t *row = stereo + (size_t)y * out_width * 3;
		memcpy(row, eye + (size_t)y * g_eye_width * 3, (size_t)g_eye_width * 3);
		memcpy(row + g_eye_width * 3, eye + (size_t)y * g_eye_width * 3,
		       (size_t)g_eye_width * 3);
	}
	free(eye);
	enqueue_frame(g_sequence++, now_seconds() - g_started_at, out_width, g_eye_height,
	              stereo);
}

/*
 *
 * Interposed OpenXR entry points.
 *
 */

static void
record_graphics_binding(XrSession session, const XrSessionCreateInfo *create_info)
{
	if (session == XR_NULL_HANDLE || create_info == NULL) {
		return;
	}
	int graphics_api = 0;
	VkInstance vk_instance = VK_NULL_HANDLE;
	VkPhysicalDevice vk_physical_device = VK_NULL_HANDLE;
	VkDevice vk_device = VK_NULL_HANDLE;
	uint32_t queue_family = 0;
	uint32_t queue_index = 0;
	const XrBaseInStructure *next =
	    (const XrBaseInStructure *)create_info->next;
	while (next != NULL) {
		switch (next->type) {
		case XR_TYPE_GRAPHICS_BINDING_VULKAN_KHR: {
			const XrGraphicsBindingVulkanKHR *binding =
			    (const XrGraphicsBindingVulkanKHR *)next;
			graphics_api = 2;
			vk_instance = binding->instance;
			vk_physical_device = binding->physicalDevice;
			vk_device = binding->device;
			queue_family = binding->queueFamilyIndex;
			queue_index = binding->queueIndex;
			break;
		}
		case XR_TYPE_GRAPHICS_BINDING_OPENGL_WAYLAND_KHR:
		case XR_TYPE_GRAPHICS_BINDING_OPENGL_XLIB_KHR:
		case XR_TYPE_GRAPHICS_BINDING_OPENGL_XCB_KHR:
		case XR_TYPE_GRAPHICS_BINDING_OPENGL_WIN32_KHR:
			graphics_api = 1;
			break;
		default:
			break;
		}
		next = next->next;
	}
	pthread_mutex_lock(&g_lock);
	struct session_info *info = add_session_locked(session);
	if (info != NULL) {
		info->graphics_api = graphics_api;
		info->instance = vk_instance;
		info->physical_device = vk_physical_device;
		info->device = vk_device;
		info->queue_family = queue_family;
		info->queue_index = queue_index;
	}
	pthread_mutex_unlock(&g_lock);
}

static const char *
path_string_locked(XrPath path)
{
	for (int i = 0; i < g_path_count; i++) {
		if (g_paths[i].path == path) {
			return g_paths[i].str;
		}
	}
	return "";
}

OVRC_EXPORT XrResult
xrCreateSession(XrInstance instance,
                const XrSessionCreateInfo *create_info,
                XrSession *session)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrCreateSession == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrCreateSession(instance, create_info, session);
	if (XR_SUCCEEDED(result) && session != NULL) {
		record_graphics_binding(*session, create_info);
		if (g_debug) {
			fprintf(stderr, "[ovrc-shim] xrCreateSession result=0 next=%p graphics_api=%d\n",
			        create_info ? create_info->next : NULL,
			        g_session_count > 0 ? g_sessions[g_session_count - 1].graphics_api : -1);
			fflush(stderr);
		}
	}
	return result;
}

OVRC_EXPORT XrResult
xrDestroySession(XrSession session)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrDestroySession == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrDestroySession(session);
	pthread_mutex_lock(&g_lock);
	for (int i = 0; i < g_swapchain_count;) {
		if (g_swapchains[i].session == session) {
			free(g_swapchains[i].textures);
			free(g_swapchains[i].images);
			g_swapchains[i] = g_swapchains[g_swapchain_count - 1];
			g_swapchain_count--;
		} else {
			i++;
		}
	}
	remove_session_locked(session);
	pthread_mutex_unlock(&g_lock);
	return result;
}

OVRC_EXPORT XrResult
xrCreateSwapchain(XrSession session, const XrSwapchainCreateInfo *create_info, XrSwapchain *swapchain)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrCreateSwapchain == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrCreateSwapchain(session, create_info, swapchain);
	if (g_debug && create_info != NULL) {
		fprintf(stderr, "[ovrc-shim] xrCreateSwapchain %ux%u fmt=%lld result=%d\n",
		        create_info->width, create_info->height,
		        (long long)create_info->format, (int)result);
		fflush(stderr);
	}
	if (XR_SUCCEEDED(result) && swapchain != NULL && *swapchain != XR_NULL_HANDLE &&
	    create_info != NULL) {
		pthread_mutex_lock(&g_lock);
		struct session_info *session_info = find_session_locked(session);
		int is_vulkan = session_info != NULL && session_info->graphics_api == 2;
		if (g_debug) {
			fprintf(stderr, "[ovrc-shim] session found=%d graphics_api=%d vulkan=%d\n",
			        session_info != NULL, session_info ? session_info->graphics_api : -1,
			        is_vulkan);
			fflush(stderr);
		}
		add_swapchain(*swapchain, session, create_info->width, create_info->height,
		              (uint32_t)create_info->format, is_vulkan);
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrDestroySwapchain(XrSwapchain swapchain)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrDestroySwapchain == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrDestroySwapchain(swapchain);
	pthread_mutex_lock(&g_lock);
	remove_swapchain(swapchain);
	pthread_mutex_unlock(&g_lock);
	return result;
}

OVRC_EXPORT XrResult
xrEnumerateSwapchainImages(XrSwapchain swapchain,
                           uint32_t image_capacity_input,
                           uint32_t *image_count_output,
                           XrSwapchainImageBaseHeader *images)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrEnumerateSwapchainImages == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrEnumerateSwapchainImages(swapchain, image_capacity_input,
	                                                  image_count_output, images);
	if (XR_SUCCEEDED(result) && images != NULL && image_count_output != NULL) {
		pthread_mutex_lock(&g_lock);
		struct swapchain_info *info = find_swapchain(swapchain);
		if (info != NULL) {
			uint32_t count = *image_count_output;
			if (info->is_vulkan) {
				VkImage *vk_images =
				    (VkImage *)calloc(count ? count : 1, sizeof(VkImage));
				if (vk_images != NULL) {
					for (uint32_t i = 0; i < count; i++) {
						XrSwapchainImageBaseHeader *base =
						    (XrSwapchainImageBaseHeader *)((uint8_t *)images +
						        i * sizeof(XrSwapchainImageVulkanKHR));
						if (base->type == XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR) {
							vk_images[i] =
							    ((XrSwapchainImageVulkanKHR *)base)->image;
						}
					}
					free(info->images);
					info->images = vk_images;
					info->count = count;
					info->last_valid = 0;
				}
			} else {
				GLuint *textures =
				    (GLuint *)calloc(count ? count : 1, sizeof(GLuint));
				if (textures != NULL) {
					for (uint32_t i = 0; i < count; i++) {
						XrSwapchainImageBaseHeader *base =
						    (XrSwapchainImageBaseHeader *)((uint8_t *)images +
						        i * sizeof(XrSwapchainImageOpenGLKHR));
						if (base->type == XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_KHR) {
							textures[i] =
							    ((XrSwapchainImageOpenGLKHR *)base)->image;
						}
					}
					free(info->textures);
					info->textures = textures;
					info->count = count;
					info->last_valid = 0;
				}
			}
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrAcquireSwapchainImage(XrSwapchain swapchain,
                        const XrSwapchainImageAcquireInfo *acquire_info,
                        uint32_t *index)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrAcquireSwapchainImage == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrAcquireSwapchainImage(swapchain, acquire_info, index);
	if (XR_SUCCEEDED(result) && index != NULL) {
		pthread_mutex_lock(&g_lock);
		struct swapchain_info *info = find_swapchain(swapchain);
		if (info != NULL) {
			info->last_index = *index;
			info->last_valid = 1;
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrEndFrame(XrSession session, const XrFrameEndInfo *frame_end_info)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrEndFrame == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}

	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] xrEndFrame layers=%u\n",
		        frame_end_info ? frame_end_info->layerCount : 0);
	}
	const XrCompositionLayerProjection *projection = find_projection_layer(frame_end_info);
	double now = now_seconds();
	if (g_last_capture <= 0.0 || now - g_last_capture >= 1.0 / g_fps) {
		if (projection != NULL) {
			g_last_capture = now;
			/* The GL context is current on this thread; capture while the
			 * textures are still guaranteed to be alive. Swapchain metadata is
			 * only mutated on this thread, so no lock is needed here. */
			capture_frame(projection);
		} else {
			struct capture_layer_ref layer;
			if (find_capture_layer(frame_end_info, &layer)) {
				g_last_capture = now;
				capture_layer_swapchain(&layer);
			}
		}
	}

	return real_xrEndFrame(session, frame_end_info);
}

OVRC_EXPORT XrResult
xrSuggestInteractionProfileBindings(
    XrInstance instance, const XrInteractionProfileSuggestedBinding *suggested)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrSuggestInteractionProfileBindings == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrSuggestInteractionProfileBindings(instance, suggested);
	if (suggested != NULL) {
		pthread_mutex_lock(&g_lock);
		for (uint32_t i = 0; i < suggested->countSuggestedBindings; i++) {
			const XrActionSuggestedBinding *binding =
			    &suggested->suggestedBindings[i];
			struct action_info *action = find_action(binding->action);
			if (action == NULL) {
				continue;
			}
			const char *hand = hand_for_path(binding->binding);
			if (strcmp(hand, "left") == 0 || strcmp(hand, "right") == 0) {
				snprintf(action->hand, sizeof(action->hand), "%s", hand);
			}
		}
		if (g_debug) {
			const char *profile = path_string_locked(suggested->interactionProfile);
			fprintf(stderr, "[ovrc-shim] suggest profile %s (%llu) count=%u result=%d\n",
			        profile, (unsigned long long)suggested->interactionProfile,
			        suggested->countSuggestedBindings, (int)result);
		}
		pthread_mutex_unlock(&g_lock);
		if (g_debug) {
			fflush(stderr);
		}
	}
	return result;
}

OVRC_EXPORT XrResult
xrGetCurrentInteractionProfile(
    XrSession session, XrPath topLevelUserPath, XrInteractionProfileState *state)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrGetCurrentInteractionProfile == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result =
	    real_xrGetCurrentInteractionProfile(session, topLevelUserPath, state);
	if (g_debug) {
		pthread_mutex_lock(&g_lock);
		const char *user = path_string_locked(topLevelUserPath);
		const char *profile =
		    state != NULL ? path_string_locked(state->interactionProfile) : "";
		fprintf(stderr, "[ovrc-shim] current profile user=%s profile=%s result=%d\n",
		        user, profile, (int)result);
		pthread_mutex_unlock(&g_lock);
		fflush(stderr);
	}
	return result;
}

OVRC_EXPORT XrResult
xrGetActionStateBoolean(XrSession session,
                        const XrActionStateGetInfo *get_info,
                        XrActionStateBoolean *state)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrGetActionStateBoolean == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrGetActionStateBoolean(session, get_info, state);
	if (g_debug && XR_SUCCEEDED(result) && get_info != NULL && state != NULL &&
	    state->currentState) {
		pthread_mutex_lock(&g_lock);
		struct action_info *action = find_action(get_info->action);
		if (action != NULL) {
			fprintf(stderr, "[ovrc-shim] action bool %s sub=%s = %d\n",
			        action->name, path_string_locked(get_info->subactionPath),
			        (int)state->currentState);
			fflush(stderr);
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrGetActionStateVector2f(XrSession session,
                         const XrActionStateGetInfo *get_info,
                         XrActionStateVector2f *state)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrGetActionStateVector2f == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrGetActionStateVector2f(session, get_info, state);
	if (g_debug && XR_SUCCEEDED(result) && get_info != NULL && state != NULL &&
	    state->isActive &&
	    (fabsf(state->currentState.x) > 0.05f || fabsf(state->currentState.y) > 0.05f)) {
		pthread_mutex_lock(&g_lock);
		struct action_info *action = find_action(get_info->action);
		if (action != NULL) {
			fprintf(stderr, "[ovrc-shim] action vec2 %s sub=%s = %.2f,%.2f\n",
			        action->name, path_string_locked(get_info->subactionPath),
			        (double)state->currentState.x, (double)state->currentState.y);
			fflush(stderr);
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrCreateAction(XrActionSet action_set, const XrActionCreateInfo *create_info, XrAction *action)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrCreateAction == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrCreateAction(action_set, create_info, action);
	if (XR_SUCCEEDED(result) && action != NULL && create_info != NULL) {
		pthread_mutex_lock(&g_lock);
		if (g_action_count < MAX_ACTIONS) {
			struct action_info *info = &g_actions[g_action_count++];
			memset(info, 0, sizeof(*info));
			info->handle = *action;
			snprintf(info->name, sizeof(info->name), "%s", create_info->actionName);
			for (uint32_t i = 0; i < create_info->countSubactionPaths; i++) {
				const char *hand =
				    hand_for_path(create_info->subactionPaths[i]);
				if (strcmp(hand, "left") == 0 ||
				    strcmp(hand, "right") == 0) {
					snprintf(info->hand, sizeof(info->hand), "%s", hand);
					break;
				}
			}
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrStringToPath(XrInstance instance, const char *path_string, XrPath *path)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrStringToPath == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrStringToPath(instance, path_string, path);
	if (XR_SUCCEEDED(result) && path != NULL && path_string != NULL) {
		pthread_mutex_lock(&g_lock);
		for (int i = 0; i < g_path_count; i++) {
			if (g_paths[i].path == *path) {
				pthread_mutex_unlock(&g_lock);
				return result;
			}
		}
		if (g_path_count < MAX_PATHS) {
			struct path_info *info = &g_paths[g_path_count++];
			info->path = *path;
			snprintf(info->str, sizeof(info->str), "%s", path_string);
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrGetActionStateFloat(XrSession session,
                      const XrActionStateGetInfo *get_info,
                      XrActionStateFloat *state)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrGetActionStateFloat == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrGetActionStateFloat(session, get_info, state);
	if (XR_SUCCEEDED(result) && get_info != NULL && state != NULL) {
		pthread_mutex_lock(&g_lock);
		struct action_info *action = find_action(get_info->action);
		if (g_debug && action != NULL && state->isActive) {
			float value = state->currentState;
			double now = now_seconds();
			if (fabsf(value) > 0.05f &&
			    (fabsf(value - action->last_debug_value) >= 0.05f ||
			     now - action->last_debug_time >= 0.5)) {
				fprintf(stderr,
				        "[ovrc-shim] action float %s sub=%s = %.2f\n",
				        action->name,
				        path_string_locked(get_info->subactionPath),
				        (double)value);
				fflush(stderr);
				action->last_debug_time = now;
				action->last_debug_value = value;
			}
		}
		if (action != NULL && strstr(action->name, "grab") != NULL) {
			const char *hand = hand_for_path(get_info->subactionPath);
			int index = hand_index(hand);
			double now = now_seconds();
			if (index >= 0) {
				float value = state->currentState;
				float previous = g_last_grab_value[index];
				if (previous < 0.0f || fabsf(value - previous) >= 0.05f ||
				    now - g_last_grab[index] >= 0.25) {
					char json[256];
					snprintf(json, sizeof(json),
					         "{\"type\":\"grab\",\"hand\":\"%s\",\"value\":%.3f,"
					         "\"active\":%s}",
					         hand, (double)value,
					         state->isActive ? "true" : "false");
					enqueue_event_locked(json);
					g_last_grab[index] = now;
					g_last_grab_value[index] = value;
				}
			}
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

OVRC_EXPORT XrResult
xrApplyHapticFeedback(XrSession session,
                      const XrHapticActionInfo *haptic_action_info,
                      const XrHapticBaseHeader *haptic_feedback)
{
	pthread_once(&g_once, initialize_once);
	if (real_xrApplyHapticFeedback == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	XrResult result = real_xrApplyHapticFeedback(session, haptic_action_info, haptic_feedback);
	if (g_debug) {
		fprintf(stderr, "[ovrc-shim] xrApplyHapticFeedback result=%d\n", (int)result);
		fflush(stderr);
	}
	if (XR_SUCCEEDED(result) && haptic_action_info != NULL && haptic_feedback != NULL &&
	    haptic_feedback->type == XR_TYPE_HAPTIC_VIBRATION) {
		const XrHapticVibration *vibration = (const XrHapticVibration *)haptic_feedback;
		pthread_mutex_lock(&g_lock);
		const char *hand = hand_for_path(haptic_action_info->subactionPath);
		if (hand_index(hand) < 0) {
			hand = hand_for_action_locked(haptic_action_info->action);
		}
		int index = hand_index(hand);
		double now = now_seconds();
		if (index >= 0 && (g_last_haptic[index] < 0.0 || now - g_last_haptic[index] >= 0.05)) {
			char json[256];
			snprintf(json, sizeof(json),
			         "{\"type\":\"haptic\",\"hand\":\"%s\",\"amplitude\":%.3f,"
			         "\"duration_ms\":%.3f,\"frequency\":%.2f}",
			         hand, (double)vibration->amplitude,
			         (double)vibration->duration / 1000000.0,
			         (double)vibration->frequency);
			enqueue_event_locked(json);
			g_last_haptic[index] = now;
		}
		pthread_mutex_unlock(&g_lock);
	}
	return result;
}

static void
populate_negotiated_symbols(XrInstance instance)
{
	if (g_negotiated_runtime_gipa == NULL || g_negotiated_symbols_loaded ||
	    instance == XR_NULL_HANDLE) {
		return;
	}
	g_negotiated_symbols_loaded = 1;
	PFN_xrVoidFunction symbol = NULL;
#define RESOLVE_REAL(target, symbol_name)                                         \
	do {                                                                       \
		symbol = NULL;                                                         \
		if (XR_SUCCEEDED(g_negotiated_runtime_gipa(instance, symbol_name, &symbol)) && \
		    symbol != NULL) {                                                   \
			(target) = (__typeof__(target))symbol;                           \
		}                                                                       \
	} while (0)
	RESOLVE_REAL(real_xrCreateSession, "xrCreateSession");
	RESOLVE_REAL(real_xrDestroySession, "xrDestroySession");
	RESOLVE_REAL(real_xrCreateSwapchain, "xrCreateSwapchain");
	RESOLVE_REAL(real_xrDestroySwapchain, "xrDestroySwapchain");
	RESOLVE_REAL(real_xrEnumerateSwapchainImages, "xrEnumerateSwapchainImages");
	RESOLVE_REAL(real_xrAcquireSwapchainImage, "xrAcquireSwapchainImage");
	RESOLVE_REAL(real_xrEndFrame, "xrEndFrame");
	RESOLVE_REAL(real_xrCreateAction, "xrCreateAction");
	RESOLVE_REAL(real_xrStringToPath, "xrStringToPath");
	RESOLVE_REAL(real_xrGetActionStateFloat, "xrGetActionStateFloat");
	RESOLVE_REAL(real_xrApplyHapticFeedback, "xrApplyHapticFeedback");
	RESOLVE_REAL(real_xrSuggestInteractionProfileBindings,
	             "xrSuggestInteractionProfileBindings");
	RESOLVE_REAL(real_xrGetCurrentInteractionProfile, "xrGetCurrentInteractionProfile");
	RESOLVE_REAL(real_xrGetActionStateBoolean, "xrGetActionStateBoolean");
	RESOLVE_REAL(real_xrGetActionStateVector2f, "xrGetActionStateVector2f");
#undef RESOLVE_REAL
}

OVRC_EXPORT XrResult
xrNegotiateLoaderRuntimeInterface(const XrNegotiateLoaderInfo *loader_info,
                                  XrNegotiateRuntimeRequest *runtime_request)
{
	if (loader_info == NULL || runtime_request == NULL) {
		return XR_ERROR_INITIALIZATION_FAILED;
	}
	if (!ensure_real_runtime_library()) {
		return XR_ERROR_RUNTIME_UNAVAILABLE;
	}
	typedef XrResult (*NegotiateFn)(const XrNegotiateLoaderInfo *,
	                                XrNegotiateRuntimeRequest *);
	NegotiateFn negotiate = (NegotiateFn)dlsym(
	    g_real_runtime_lib, "xrNegotiateLoaderRuntimeInterface");
	if (negotiate == NULL) {
		shim_log("OpenXR runtime is missing xrNegotiateLoaderRuntimeInterface");
		return XR_ERROR_RUNTIME_UNAVAILABLE;
	}
	XrResult result = negotiate(loader_info, runtime_request);
	if (XR_SUCCEEDED(result)) {
		g_negotiated_runtime_gipa = runtime_request->getInstanceProcAddr;
		/* Route every function lookup through the capture hooks as well. */
		runtime_request->getInstanceProcAddr = xrGetInstanceProcAddr;
	}
	return result;
}

OVRC_EXPORT XrResult
xrGetInstanceProcAddr(XrInstance instance, const char *name, PFN_xrVoidFunction *function)
{
	pthread_once(&g_once, initialize_once);
	PFN_xrGetInstanceProcAddr backend =
	    g_negotiated_runtime_gipa != NULL ? g_negotiated_runtime_gipa
	                                     : real_xrGetInstanceProcAddr;
	if (function == NULL) {
		if (backend != NULL) {
			return backend(instance, name, function);
		}
		return XR_ERROR_VALIDATION_FAILURE;
	}
	*function = NULL;
	if (name == NULL) {
		if (backend != NULL) {
			return backend(instance, name, function);
		}
		return XR_ERROR_VALIDATION_FAILURE;
	}
	if (strcmp(name, "xrGetInstanceProcAddr") == 0) {
		*function = (PFN_xrVoidFunction)xrGetInstanceProcAddr;
		return XR_SUCCESS;
	}
	if (backend == NULL) {
		return XR_ERROR_FUNCTION_UNSUPPORTED;
	}
	if (g_negotiated_runtime_gipa != NULL) {
		populate_negotiated_symbols(instance);
	}
	XrResult result = backend(instance, name, function);
	if (!XR_SUCCEEDED(result) || *function == NULL) {
		return result;
	}
	if (g_negotiated_runtime_gipa != NULL && instance != XR_NULL_HANDLE) {
#define SAVE_REAL(target, symbol_name)                                           \
		if (strcmp(name, symbol_name) == 0) {                                \
			(target) = (__typeof__(target))(*function);                  \
		}
		SAVE_REAL(real_xrCreateSession, "xrCreateSession");
		SAVE_REAL(real_xrDestroySession, "xrDestroySession");
		SAVE_REAL(real_xrCreateSwapchain, "xrCreateSwapchain");
		SAVE_REAL(real_xrDestroySwapchain, "xrDestroySwapchain");
		SAVE_REAL(real_xrEnumerateSwapchainImages, "xrEnumerateSwapchainImages");
		SAVE_REAL(real_xrAcquireSwapchainImage, "xrAcquireSwapchainImage");
		SAVE_REAL(real_xrEndFrame, "xrEndFrame");
		SAVE_REAL(real_xrCreateAction, "xrCreateAction");
		SAVE_REAL(real_xrStringToPath, "xrStringToPath");
		SAVE_REAL(real_xrGetActionStateFloat, "xrGetActionStateFloat");
		SAVE_REAL(real_xrApplyHapticFeedback, "xrApplyHapticFeedback");
		SAVE_REAL(real_xrSuggestInteractionProfileBindings,
		          "xrSuggestInteractionProfileBindings");
		SAVE_REAL(real_xrGetCurrentInteractionProfile,
		          "xrGetCurrentInteractionProfile");
		SAVE_REAL(real_xrGetActionStateBoolean, "xrGetActionStateBoolean");
		SAVE_REAL(real_xrGetActionStateVector2f, "xrGetActionStateVector2f");
#undef SAVE_REAL
	}
#define HOOK_XR(func_name, symbol_name)                                             \
	if (strcmp(name, symbol_name) == 0) {                                       \
		*function = (PFN_xrVoidFunction)func_name;                          \
		return XR_SUCCESS;                                                  \
	}
	HOOK_XR(xrCreateSession, "xrCreateSession");
	HOOK_XR(xrDestroySession, "xrDestroySession");
	HOOK_XR(xrCreateSwapchain, "xrCreateSwapchain");
	HOOK_XR(xrDestroySwapchain, "xrDestroySwapchain");
	HOOK_XR(xrEnumerateSwapchainImages, "xrEnumerateSwapchainImages");
	HOOK_XR(xrAcquireSwapchainImage, "xrAcquireSwapchainImage");
	HOOK_XR(xrEndFrame, "xrEndFrame");
	HOOK_XR(xrCreateAction, "xrCreateAction");
	HOOK_XR(xrStringToPath, "xrStringToPath");
	HOOK_XR(xrGetActionStateFloat, "xrGetActionStateFloat");
	HOOK_XR(xrApplyHapticFeedback, "xrApplyHapticFeedback");
	HOOK_XR(xrSuggestInteractionProfileBindings, "xrSuggestInteractionProfileBindings");
	HOOK_XR(xrGetCurrentInteractionProfile, "xrGetCurrentInteractionProfile");
	HOOK_XR(xrGetActionStateBoolean, "xrGetActionStateBoolean");
	HOOK_XR(xrGetActionStateVector2f, "xrGetActionStateVector2f");
#undef HOOK_XR
	return result;
}
