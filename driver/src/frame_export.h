#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

#include "openvr_driver.h"

namespace ovrc {

// Returns the SteamVR adapter identifier (the low 64 bits of the Vulkan
// deviceUUID on Linux) of the GPU preferred for both rendering and frame
// export, or 0 when unavailable. Publishing this as
// Prop_GraphicsAdapterLuid_Uint64 makes the SteamVR compositor use the same
// discrete GPU as the exporter instead of an integrated GPU.
uint64_t PreferredGraphicsAdapterId();

// One direct-mode swap texture set whose images SteamVR allocated through
// IVRIPCResourceManagerClient. On Linux the exporter keeps a RefResource/
// ReceiveSharedFd reference so a worker thread can import the dma-buf into its
// own Vulkan context and publish the rendered eye images to shared memory.
struct ExportedTextureSet {
	struct Slot {
		vr::SharedTextureHandle_t handle = 0;
		int fd = -1;
	};

	uint64_t id = 0;
	uint32_t pid = 0;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t format = 0;
	std::array<Slot, 3> slots{};
	std::atomic<bool> handlesReleased{ false };
	class FrameExporter *owner = nullptr;

	ExportedTextureSet() = default;
	ExportedTextureSet( const ExportedTextureSet & ) = delete;
	ExportedTextureSet &operator=( const ExportedTextureSet & ) = delete;
	~ExportedTextureSet();

	// Unreference the SteamVR shared texture handles once. Must be called
	// from a SteamVR/driver callback thread, never from the export worker.
	void UnrefHandles();
};

// Exports the per-eye textures submitted to the direct-mode component into a
// single-producer/single-consumer shared-memory ring, consumed by the desktop
// app's "steamvr" phone video source. All paths are Linux-only; other
// platforms keep owning and releasing swap textures but publish no frames.
class FrameExporter {
public:
	FrameExporter();
	~FrameExporter();
	FrameExporter( const FrameExporter & ) = delete;
	FrameExporter &operator=( const FrameExporter & ) = delete;

	// Stop the background publish worker and release any pending frame job.
	// Texture sets may still be released afterwards until the exporter is
	// destroyed.
	void Shutdown();

	// Takes ownership of the handles whether creation succeeds or fails. On
	// failure the returned pointer is null and the handles have already been
	// unreferenced.
	std::shared_ptr<ExportedTextureSet> CreateTextureSet( uint32_t pid,
		const std::array<vr::SharedTextureHandle_t, 3> &handles, uint32_t width, uint32_t height,
		uint32_t format );

	void QueueFrame( const std::shared_ptr<ExportedTextureSet> &leftSet, uint32_t leftIndex,
		const std::shared_ptr<ExportedTextureSet> &rightSet, uint32_t rightIndex );

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;

	void ReleaseTextureSet( ExportedTextureSet *set );
	friend struct ExportedTextureSet;
};

} // namespace ovrc
