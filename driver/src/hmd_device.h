#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "device_base.h"
#include "frame_export.h"
#include "settings.h"

namespace ovrc {

class HmdDisplayComponent : public vr::IVRDisplayComponent {
public:
	explicit HmdDisplayComponent( const DisplaySettings &settings ) : settings_( settings ) {}

	void GetWindowBounds( int32_t *pnX, int32_t *pnY, uint32_t *pnWidth, uint32_t *pnHeight ) override;
	bool IsDisplayOnDesktop() override { return settings_.displayOnDesktop; }
	bool IsDisplayRealDisplay() override { return false; }
	void GetRecommendedRenderTargetSize( uint32_t *pnWidth, uint32_t *pnHeight ) override;
	void GetEyeOutputViewport( vr::EVREye eEye, uint32_t *pnX, uint32_t *pnY, uint32_t *pnWidth, uint32_t *pnHeight ) override;
	void GetProjectionRaw( vr::EVREye eEye, float *pfLeft, float *pfRight, float *pfTop, float *pfBottom ) override;
	vr::DistortionCoordinates_t ComputeDistortion( vr::EVREye eEye, float fU, float fV ) override;
	bool ComputeInverseDistortion( vr::HmdVector2_t *pResult, vr::EVREye eEye, uint32_t unChannel, float fU, float fV ) override;

private:
	DisplaySettings settings_;
};

class HmdDriverDirectModeComponent : public vr::IVRDriverDirectModeComponent {
public:
	HmdDriverDirectModeComponent();
	~HmdDriverDirectModeComponent();
	void CreateSwapTextureSet( uint32_t unPid, const SwapTextureSetDesc_t *pSwapTextureSetDesc,
		SwapTextureSet_t *pOutSwapTextureSet ) override;
	void DestroySwapTextureSet( vr::SharedTextureHandle_t sharedTextureHandle ) override;
	void DestroyAllSwapTextureSets( uint32_t unPid ) override;
	void GetNextSwapTextureSetIndex( vr::SharedTextureHandle_t sharedTextureHandles[ 2 ], uint32_t ( *pIndices )[ 2 ] ) override;
	void SubmitLayer( const SubmitLayerPerEye_t ( &perEye )[ 2 ] ) override;
	void Present( vr::SharedTextureHandle_t syncTexture ) override;
	void PostPresent( const Throttling_t *pThrottling ) override;
	void GetFrameTiming( vr::DriverDirectMode_FrameTiming *pFrameTiming ) override;

private:
	struct SwapTextureSetRecord {
		uint32_t pid = 0;
		std::shared_ptr<ExportedTextureSet> exported;
		uint32_t nextIndex = 0;
	};

	void ReleaseHandles( const std::array<vr::SharedTextureHandle_t, 3> &handles );
	SwapTextureSetRecord *FindSwapTextureSetLocked( vr::SharedTextureHandle_t handle );
	bool FindSlotLocked( vr::SharedTextureHandle_t handle, std::shared_ptr<ExportedTextureSet> &set,
		uint32_t &index );

	std::mutex swapTextureSetsMutex_;
	std::map<uint64_t, SwapTextureSetRecord> swapTextureSets_;
	bool haveSubmittedLayer_ = false;
	vr::SharedTextureHandle_t submittedLayerHandles_[ 2 ] = { 0, 0 };
	FrameExporter exporter_;
};

class HmdDevice : public DeviceBase {
public:
	HmdDevice( std::string serial, const DisplaySettings &display, bool headModelPrediction );

	vr::EVRInitError OnActivate( vr::PropertyContainerHandle_t container ) override;
	void *OnGetComponent( const char *componentNameAndVersion ) override;
	void SetProximity( bool present );

private:
	DisplaySettings display_;
	bool headModelPrediction_ = true;
	vr::VRInputComponentHandle_t proximityComponent_ = vr::k_ulInvalidInputComponentHandle;
	bool proximity_ = false;
	HmdDisplayComponent component_;
	HmdDriverDirectModeComponent directModeComponent_;
};

} // namespace ovrc
