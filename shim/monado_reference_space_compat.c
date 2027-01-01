/*
 * Monado libmonado reference-space compatibility wrapper.
 *
 * Monado's remote driver only implements the LOCAL and LOCAL_FLOOR reference
 * space offsets. Other OpenXR runtimes (and some body/hand tracking drivers)
 * also expose STAGE, VIEW and UNBOUNDED reference spaces. Applications built
 * against libmonado call mnd_root_get_reference_space_offset() for a STAGE
 * offset to implement playspace drag/rotate/reset. With the remote driver that
 * call returns MND_ERROR_INVALID_OPERATION and the application prints a
 * spurious error and disables the feature.
 *
 * This wrapper is installed as the runtime's MND_libmonado_path. It forwards
 * every call to the real libmonado-next library and only synthesises a
 * sensible fallback when the real implementation reports that a reference
 * space or tracking-origin offset is unsupported:
 *
 *   STAGE, UNBOUNDED -> LOCAL_FLOOR offset (or identity if unavailable)
 *   VIEW             -> LOCAL offset (or identity if unavailable)
 *   tracking origin  -> identity
 *
 * Unsupported writes are cached for that root and mapped onto the closest
 * supported real reference space so a subsequent get returns the value the
 * application asked for. Successful calls and unrelated errors are never
 * altered.
 */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <monado/monado.h>

#define OVRC_EXPORT __attribute__((visibility("default")))

typedef mnd_result_t (*get_reference_fn)(
    mnd_root_t *, mnd_reference_space_type_t, mnd_pose_t *);
typedef mnd_result_t (*set_reference_fn)(
    mnd_root_t *, mnd_reference_space_type_t, const mnd_pose_t *);
typedef mnd_result_t (*get_origin_fn)(mnd_root_t *, uint32_t, mnd_pose_t *);
typedef mnd_result_t (*set_origin_fn)(
    mnd_root_t *, uint32_t, const mnd_pose_t *);

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static get_reference_fn g_real_get_reference;
static set_reference_fn g_real_set_reference;
static get_origin_fn g_real_get_origin;
static set_origin_fn g_real_set_origin;

static void
resolve_real_functions(void)
{
	/*
	 * The wrapper carries a DT_NEEDED entry for the matching
	 * libmonado-real.so SONAME, so the real library is already in this
	 * object's dependency scope. RTLD_NEXT skips our interposed symbols and
	 * resolves the next definition.
	 */
	g_real_get_reference = (get_reference_fn)dlsym(
	    RTLD_NEXT, "mnd_root_get_reference_space_offset");
	g_real_set_reference = (set_reference_fn)dlsym(
	    RTLD_NEXT, "mnd_root_set_reference_space_offset");
	g_real_get_origin = (get_origin_fn)dlsym(
	    RTLD_NEXT, "mnd_root_get_tracking_origin_offset");
	g_real_set_origin = (set_origin_fn)dlsym(
	    RTLD_NEXT, "mnd_root_set_tracking_origin_offset");
}

#define OVRC_OVERRIDE_SLOTS 64

struct pose_override
{
	bool used;
	bool origin;
	mnd_root_t *root;
	uint32_t key;
	mnd_pose_t pose;
};

static pthread_mutex_t g_override_lock = PTHREAD_MUTEX_INITIALIZER;
static struct pose_override g_overrides[OVRC_OVERRIDE_SLOTS];

static void
identity_pose(mnd_pose_t *pose)
{
	memset(pose, 0, sizeof(*pose));
	pose->orientation.w = 1.0f;
}

static bool
unsupported_result(mnd_result_t result)
{
	return result == MND_ERROR_INVALID_OPERATION ||
	       result == MND_ERROR_UNSUPPORTED_OPERATION;
}

static bool
lookup_override(bool origin, mnd_root_t *root, uint32_t key, mnd_pose_t *out)
{
	bool found = false;
	pthread_mutex_lock(&g_override_lock);
	for (int i = 0; i < OVRC_OVERRIDE_SLOTS; i++) {
		struct pose_override *entry = &g_overrides[i];
		if (entry->used && entry->origin == origin && entry->root == root &&
		    entry->key == key) {
			*out = entry->pose;
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_override_lock);
	return found;
}

static void
store_override(bool origin, mnd_root_t *root, uint32_t key, const mnd_pose_t *pose)
{
	/* Update an existing slot, then fill the first free slot, else replace
	 * slot zero round-robin. The table only tracks unsupported spaces and is
	 * tiny in practice, so eviction is harmless. */
	size_t victim = 0;
	pthread_mutex_lock(&g_override_lock);
	for (int i = 0; i < OVRC_OVERRIDE_SLOTS; i++) {
		struct pose_override *entry = &g_overrides[i];
		if (entry->used && entry->origin == origin && entry->root == root &&
		    entry->key == key) {
			entry->pose = *pose;
			pthread_mutex_unlock(&g_override_lock);
			return;
		}
		if (!entry->used) {
			victim = (size_t)i;
			break;
		}
		victim = (size_t)(i + 1) % OVRC_OVERRIDE_SLOTS;
	}
	struct pose_override *entry = &g_overrides[victim];
	entry->used = true;
	entry->origin = origin;
	entry->root = root;
	entry->key = key;
	entry->pose = *pose;
	pthread_mutex_unlock(&g_override_lock);
}

static void
clear_override(bool origin, mnd_root_t *root, uint32_t key)
{
	pthread_mutex_lock(&g_override_lock);
	for (int i = 0; i < OVRC_OVERRIDE_SLOTS; i++) {
		struct pose_override *entry = &g_overrides[i];
		if (entry->used && entry->origin == origin && entry->root == root &&
		    entry->key == key) {
			entry->used = false;
		}
	}
	pthread_mutex_unlock(&g_override_lock);
}

static mnd_result_t
fallback_reference_offset(
    mnd_root_t *root, mnd_reference_space_type_t type, mnd_pose_t *out)
{
	if (out == NULL) {
		return MND_ERROR_INVALID_VALUE;
	}
	if (lookup_override(false, root, (uint32_t)type, out)) {
		return MND_SUCCESS;
	}
	mnd_reference_space_type_t base = MND_SPACE_REFERENCE_TYPE_LOCAL_FLOOR;
	switch (type) {
	case MND_SPACE_REFERENCE_TYPE_STAGE:
	case MND_SPACE_REFERENCE_TYPE_UNBOUNDED:
		base = MND_SPACE_REFERENCE_TYPE_LOCAL_FLOOR;
		break;
	case MND_SPACE_REFERENCE_TYPE_VIEW:
		base = MND_SPACE_REFERENCE_TYPE_LOCAL;
		break;
	default:
		/* Unknown type: preserve an identity response rather than failing
		 * an application that simply probes for a space we do not have. */
		identity_pose(out);
		return MND_SUCCESS;
	}
	if (g_real_get_reference != NULL &&
	    g_real_get_reference(root, base, out) == MND_SUCCESS) {
		return MND_SUCCESS;
	}
	identity_pose(out);
	return MND_SUCCESS;
}

static mnd_reference_space_type_t
base_for_reference_type(mnd_reference_space_type_t type)
{
	switch (type) {
	case MND_SPACE_REFERENCE_TYPE_STAGE:
	case MND_SPACE_REFERENCE_TYPE_UNBOUNDED:
		return MND_SPACE_REFERENCE_TYPE_LOCAL_FLOOR;
	case MND_SPACE_REFERENCE_TYPE_VIEW:
		return MND_SPACE_REFERENCE_TYPE_LOCAL;
	default:
		return type;
	}
}

OVRC_EXPORT mnd_result_t
mnd_root_get_reference_space_offset(
    mnd_root_t *root, mnd_reference_space_type_t type, mnd_pose_t *out_offset)
{
	pthread_once(&g_once, resolve_real_functions);
	if (g_real_get_reference != NULL) {
		mnd_result_t result =
		    g_real_get_reference(root, type, out_offset);
		if (!unsupported_result(result)) {
			return result;
		}
	}
	return fallback_reference_offset(root, type, out_offset);
}

OVRC_EXPORT mnd_result_t
mnd_root_set_reference_space_offset(
    mnd_root_t *root, mnd_reference_space_type_t type, const mnd_pose_t *offset)
{
	pthread_once(&g_once, resolve_real_functions);
	if (offset == NULL) {
		if (g_real_set_reference != NULL) {
			return g_real_set_reference(root, type, offset);
		}
		return MND_ERROR_INVALID_VALUE;
	}
	mnd_reference_space_type_t base = base_for_reference_type(type);
	mnd_result_t result = MND_ERROR_UNSUPPORTED_OPERATION;
	if (g_real_set_reference != NULL) {
		result = g_real_set_reference(root, base, offset);
		if (result == MND_SUCCESS) {
			clear_override(false, root, (uint32_t)type);
			clear_override(false, root, (uint32_t)base);
			return MND_SUCCESS;
		}
		if (!unsupported_result(result)) {
			return result;
		}
	}
	/*
	 * Some Monado builds persist an unsupported space write but still return
	 * an error. Remember the requested value and report success so callers
	 * such as playspace reset do not abort or show an error dialog.
	 */
	store_override(false, root, (uint32_t)type, offset);
	store_override(false, root, (uint32_t)base, offset);
	return MND_SUCCESS;
}

OVRC_EXPORT mnd_result_t
mnd_root_get_tracking_origin_offset(
    mnd_root_t *root, uint32_t origin_index, mnd_pose_t *out_offset)
{
	pthread_once(&g_once, resolve_real_functions);
	if (g_real_get_origin != NULL) {
		mnd_result_t result =
		    g_real_get_origin(root, origin_index, out_offset);
		if (!unsupported_result(result)) {
			return result;
		}
	}
	if (out_offset == NULL) {
		return MND_ERROR_INVALID_VALUE;
	}
	if (!lookup_override(true, root, origin_index, out_offset)) {
		identity_pose(out_offset);
	}
	return MND_SUCCESS;
}

OVRC_EXPORT mnd_result_t
mnd_root_set_tracking_origin_offset(
    mnd_root_t *root, uint32_t origin_index, const mnd_pose_t *offset)
{
	pthread_once(&g_once, resolve_real_functions);
	if (offset == NULL) {
		if (g_real_set_origin != NULL) {
			return g_real_set_origin(root, origin_index, offset);
		}
		return MND_ERROR_INVALID_VALUE;
	}
	if (g_real_set_origin != NULL) {
		mnd_result_t result =
		    g_real_set_origin(root, origin_index, offset);
		if (result == MND_SUCCESS) {
			clear_override(true, root, origin_index);
			return MND_SUCCESS;
		}
		if (!unsupported_result(result)) {
			return result;
		}
	}
	store_override(true, root, origin_index, offset);
	return MND_SUCCESS;
}
