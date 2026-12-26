#include "hmd_device.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "logging.h"

namespace ovrc {

namespace {
constexpr float kProjectionTanX = 1.0f;
constexpr float kProjectionTanY = 0.75f;
// VkImageCreateFlagBits::MUTABLE_FORMAT: the compositor samples sRGB views of
// the swap textures as linear images.
constexpr uint32_t kSwapTextureCreateFlags = 0x00000008;
// TransferSrc | Sampled | InputAttachment.
constexpr uint32_t kSwapTextureUsageFlags = 0x00000001 | 0x00000004 | 0x00000080;
} // namespace

HmdDriverDirectModeComponent::HmdDriverDirectModeComponent() = default;

HmdDriverDirectModeComponent::~HmdDriverDirectModeComponent()
{
	std::vector<std::shared_ptr<ExportedTextureSet>> exportedSets;
	{
		std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
		for ( auto &entry : swapTextureSets_ ) {
			if ( entry.second.exported )
				exportedSets.push_back( entry.second.exported );
		}
		swapTextureSets_.clear();
		haveSubmittedLayer_ = false;
	}
	for ( auto &exported : exportedSets )
		exported->UnrefHandles();
	exportedSets.clear();
	exporter_.Shutdown();
}

void HmdDriverDirectModeComponent::CreateSwapTextureSet( uint32_t unPid, const SwapTextureSetDesc_t *pSwapTextureSetDesc,
	SwapTextureSet_t *pOutSwapTextureSet )
{
	Log( "DirectMode CreateSwapTextureSet pid=%u %ux%u format=%u samples=%u", unPid,
		pSwapTextureSetDesc ? pSwapTextureSetDesc->nWidth : 0,
		pSwapTextureSetDesc ? pSwapTextureSetDesc->nHeight : 0,
		pSwapTextureSetDesc ? pSwapTextureSetDesc->nFormat : 0,
		pSwapTextureSetDesc ? pSwapTextureSetDesc->nSampleCount : 0 );
	if ( !pSwapTextureSetDesc || !pOutSwapTextureSet )
		return;

	std::memset( pOutSwapTextureSet, 0, sizeof( *pOutSwapTextureSet ) );
	if ( pSwapTextureSetDesc->nSampleCount != 1 ) {
		Log( "DirectMode CreateSwapTextureSet unsupported sample count %u", pSwapTextureSetDesc->nSampleCount );
		return;
	}

	vr::IVRIPCResourceManagerClient *resourceManager = vr::VRIPCResourceManager();
	if ( !resourceManager ) {
		Log( "DirectMode CreateSwapTextureSet IPC resource manager unavailable" );
		return;
	}

	std::array<vr::SharedTextureHandle_t, 3> handles{};
	bool createdAll = true;
	for ( uint32_t i = 0; i < handles.size(); ++i ) {
		vr::SharedTextureHandle_t handle = 0;
		const bool created = resourceManager->NewSharedVulkanImage( pSwapTextureSetDesc->nFormat,
			pSwapTextureSetDesc->nWidth, pSwapTextureSetDesc->nHeight, true, false, false, 1, 1,
			kSwapTextureCreateFlags, kSwapTextureUsageFlags, &handle );
		if ( !created || handle == 0 ) {
			Log( "DirectMode CreateSwapTextureSet NewSharedVulkanImage failed index=%u", i );
			createdAll = false;
			break;
		}
		handles[ i ] = handle;
	}

	if ( !createdAll ) {
		ReleaseHandles( handles );
		return;
	}

	std::shared_ptr<ExportedTextureSet> exported = exporter_.CreateTextureSet( unPid, handles,
		pSwapTextureSetDesc->nWidth, pSwapTextureSetDesc->nHeight, pSwapTextureSetDesc->nFormat );
	if ( !exported ) {
		Log( "DirectMode CreateSwapTextureSet frame export setup failed" );
		return;
	}

	SwapTextureSetRecord record;
	record.pid = unPid;
	record.exported = exported;
	record.nextIndex = 0;
	{
		std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
		swapTextureSets_[ exported->id ] = record;
	}
	for ( size_t i = 0; i < handles.size(); ++i )
		pOutSwapTextureSet->rSharedTextureHandles[ i ] = exported->slots[ i ].handle;
	pOutSwapTextureSet->unTextureFlags = 0;
	Log( "DirectMode CreateSwapTextureSet handles=%llu,%llu,%llu",
		(unsigned long long)exported->slots[ 0 ].handle, (unsigned long long)exported->slots[ 1 ].handle,
		(unsigned long long)exported->slots[ 2 ].handle );
}

HmdDriverDirectModeComponent::SwapTextureSetRecord *
HmdDriverDirectModeComponent::FindSwapTextureSetLocked( vr::SharedTextureHandle_t handle )
{
	if ( handle == 0 )
		return nullptr;
	for ( auto &entry : swapTextureSets_ ) {
		auto &record = entry.second;
		if ( !record.exported )
			continue;
		for ( const auto &slot : record.exported->slots ) {
			if ( slot.handle == handle )
				return &record;
		}
	}
	return nullptr;
}

bool HmdDriverDirectModeComponent::FindSlotLocked( vr::SharedTextureHandle_t handle,
	std::shared_ptr<ExportedTextureSet> &set, uint32_t &index )
{
	SwapTextureSetRecord *record = FindSwapTextureSetLocked( handle );
	if ( !record || !record->exported )
		return false;
	for ( uint32_t i = 0; i < record->exported->slots.size(); ++i ) {
		if ( record->exported->slots[ i ].handle == handle ) {
			set = record->exported;
			index = i;
			return true;
		}
	}
	return false;
}

void HmdDriverDirectModeComponent::ReleaseHandles( const std::array<vr::SharedTextureHandle_t, 3> &handles )
{
	vr::IVRIPCResourceManagerClient *resourceManager = vr::VRIPCResourceManager();
	if ( !resourceManager )
		return;
	for ( vr::SharedTextureHandle_t handle : handles ) {
		if ( handle != 0 )
			resourceManager->UnrefResource( handle );
	}
}

void HmdDriverDirectModeComponent::DestroySwapTextureSet( vr::SharedTextureHandle_t sharedTextureHandle )
{
	Log( "DirectMode DestroySwapTextureSet handle=%llu", (unsigned long long)sharedTextureHandle );
	std::shared_ptr<ExportedTextureSet> exported;
	bool found = false;
	{
		std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
		for ( auto it = swapTextureSets_.begin(); it != swapTextureSets_.end(); ++it ) {
			const auto &record = it->second;
			if ( !record.exported )
				continue;
			bool matches = false;
			for ( const auto &slot : record.exported->slots ) {
				if ( slot.handle == sharedTextureHandle ) {
					matches = true;
					break;
				}
			}
			if ( matches ) {
				exported = record.exported;
				swapTextureSets_.erase( it );
				found = true;
				break;
			}
		}
	}
	if ( exported )
		exported->UnrefHandles();
	if ( !found )
		Log( "DirectMode DestroySwapTextureSet unknown handle=%llu", (unsigned long long)sharedTextureHandle );
}

void HmdDriverDirectModeComponent::DestroyAllSwapTextureSets( uint32_t unPid )
{
	Log( "DirectMode DestroyAllSwapTextureSets pid=%u", unPid );
	std::vector<std::shared_ptr<ExportedTextureSet>> exportedSets;
	{
		std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
		for ( auto it = swapTextureSets_.begin(); it != swapTextureSets_.end(); ) {
			if ( it->second.pid == unPid ) {
				if ( it->second.exported )
					exportedSets.push_back( it->second.exported );
				it = swapTextureSets_.erase( it );
			} else {
				++it;
			}
		}
	}
	for ( auto &exported : exportedSets )
		exported->UnrefHandles();
}

void HmdDriverDirectModeComponent::GetNextSwapTextureSetIndex( vr::SharedTextureHandle_t sharedTextureHandles[ 2 ],
	uint32_t ( *pIndices )[ 2 ] )
{
	if ( !pIndices )
		return;
	std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
	const SwapTextureSetRecord *advanced[ 2 ] = { nullptr, nullptr };
	for ( uint32_t eye = 0; eye < 2; ++eye ) {
		const vr::SharedTextureHandle_t handle = sharedTextureHandles ? sharedTextureHandles[ eye ] : 0;
		SwapTextureSetRecord *record = FindSwapTextureSetLocked( handle );
		if ( !record || !record->exported ) {
			( *pIndices )[ eye ] = 0;
			continue;
		}
		const bool alreadyAdvanced = ( eye > 0 && advanced[ 0 ] == record );
		if ( !alreadyAdvanced ) {
			const uint32_t count = static_cast<uint32_t>( record->exported->slots.size() );
			record->nextIndex = ( record->nextIndex + 1 ) % ( count ? count : 1 );
		}
		advanced[ eye ] = record;
		( *pIndices )[ eye ] = record->nextIndex;
	}
}

void HmdDriverDirectModeComponent::SubmitLayer( const SubmitLayerPerEye_t ( &perEye )[ 2 ] )
{
	std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
	if ( haveSubmittedLayer_ )
		return;
	haveSubmittedLayer_ = true;
	submittedLayerHandles_[ 0 ] = perEye[ 0 ].hTexture;
	submittedLayerHandles_[ 1 ] = perEye[ 1 ].hTexture;
}

void HmdDriverDirectModeComponent::Present( vr::SharedTextureHandle_t syncTexture )
{
	(void)syncTexture;
	std::shared_ptr<ExportedTextureSet> leftSet;
	std::shared_ptr<ExportedTextureSet> rightSet;
	uint32_t leftIndex = 0;
	uint32_t rightIndex = 0;
	bool queued = false;
	{
		std::lock_guard<std::mutex> lock( swapTextureSetsMutex_ );
		if ( haveSubmittedLayer_ ) {
			const vr::SharedTextureHandle_t leftHandle = submittedLayerHandles_[ 0 ];
			const vr::SharedTextureHandle_t rightHandle = submittedLayerHandles_[ 1 ];
			haveSubmittedLayer_ = false;
			queued = FindSlotLocked( leftHandle, leftSet, leftIndex )
				&& FindSlotLocked( rightHandle, rightSet, rightIndex );
		}
	}
	if ( queued )
		exporter_.QueueFrame( leftSet, leftIndex, rightSet, rightIndex );
}

void HmdDriverDirectModeComponent::PostPresent( const Throttling_t *pThrottling )
{
	(void)pThrottling;
}

void HmdDriverDirectModeComponent::GetFrameTiming( vr::DriverDirectMode_FrameTiming *pFrameTiming )
{
	if ( !pFrameTiming || pFrameTiming->m_nSize < sizeof( vr::DriverDirectMode_FrameTiming ) )
		return;
	pFrameTiming->m_nNumFramePresents = 1;
	pFrameTiming->m_nNumMisPresented = 0;
	pFrameTiming->m_nNumDroppedFrames = 0;
	pFrameTiming->m_nReprojectionFlags = 0;
}

void HmdDisplayComponent::GetWindowBounds( int32_t *pnX, int32_t *pnY, uint32_t *pnWidth, uint32_t *pnHeight )
{
	*pnX = settings_.windowX;
	*pnY = settings_.windowY;
	*pnWidth = static_cast<uint32_t>( settings_.windowWidth );
	*pnHeight = static_cast<uint32_t>( settings_.windowHeight );
}

void HmdDisplayComponent::GetRecommendedRenderTargetSize( uint32_t *pnWidth, uint32_t *pnHeight )
{
	*pnWidth = static_cast<uint32_t>( settings_.renderWidth );
	*pnHeight = static_cast<uint32_t>( settings_.renderHeight );
}

void HmdDisplayComponent::GetEyeOutputViewport( vr::EVREye eEye, uint32_t *pnX, uint32_t *pnY, uint32_t *pnWidth, uint32_t *pnHeight )
{
	*pnY = 0;
	*pnWidth = static_cast<uint32_t>( settings_.windowWidth / 2 );
	*pnHeight = static_cast<uint32_t>( settings_.windowHeight );
	*pnX = eEye == vr::Eye_Left ? 0 : static_cast<uint32_t>( settings_.windowWidth / 2 );
}

void HmdDisplayComponent::GetProjectionRaw( vr::EVREye eEye, float *pfLeft, float *pfRight, float *pfTop, float *pfBottom )
{
	(void)eEye;
	*pfLeft = -kProjectionTanX;
	*pfRight = kProjectionTanX;
	*pfTop = kProjectionTanY;
	*pfBottom = -kProjectionTanY;
}

vr::DistortionCoordinates_t HmdDisplayComponent::ComputeDistortion( vr::EVREye eEye, float fU, float fV )
{
	(void)eEye;
	vr::DistortionCoordinates_t coordinates{};
	coordinates.rfBlue[ 0 ] = coordinates.rfGreen[ 0 ] = coordinates.rfRed[ 0 ] = fU;
	coordinates.rfBlue[ 1 ] = coordinates.rfGreen[ 1 ] = coordinates.rfRed[ 1 ] = fV;
	return coordinates;
}

bool HmdDisplayComponent::ComputeInverseDistortion( vr::HmdVector2_t *pResult, vr::EVREye eEye, uint32_t unChannel, float fU, float fV )
{
	(void)pResult;
	(void)eEye;
	(void)unChannel;
	(void)fU;
	(void)fV;
	return false;
}

HmdDevice::HmdDevice( std::string serial, const DisplaySettings &display, bool headModelPrediction )
	: DeviceBase( std::move( serial ), vr::TrackedDeviceClass_HMD ),
	  display_( display ), headModelPrediction_( headModelPrediction ), component_( display )
{
	SetShouldApplyHeadModel( headModelPrediction_ );
}

vr::EVRInitError HmdDevice::OnActivate( vr::PropertyContainerHandle_t container )
{
	vr::VRProperties()->SetStringProperty( container, vr::Prop_ModelNumber_String, "OpenVR Cardboard Virtual HMD" );
	vr::VRProperties()->SetStringProperty( container, vr::Prop_RenderModelName_String, "generic_hmd" );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_DeviceIsWireless_Bool, true );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_DeviceProvidesBatteryStatus_Bool, false );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_HasDisplayComponent_Bool, true );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_HasDriverDirectModeComponent_Bool, true );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_IsOnDesktop_Bool, display_.displayOnDesktop );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_DisplayDebugMode_Bool, true );
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_ContainsProximitySensor_Bool, true );
#if !defined( _WIN32 ) && !defined( __APPLE__ )
	vr::VRProperties()->SetBoolProperty( container, vr::Prop_Hmd_AllowsClientToControlTextureIndex, true );
	const uint64_t adapterId = PreferredGraphicsAdapterId();
	if ( adapterId != 0 ) {
		vr::VRProperties()->SetUint64Property( container, vr::Prop_GraphicsAdapterLuid_Uint64, adapterId );
		Log( "HMD graphics adapter LUID 0x%llx", (unsigned long long)adapterId );
	}
#endif
	vr::VRProperties()->SetFloatProperty( container, vr::Prop_UserIpdMeters_Float, display_.ipdMeters );
	vr::VRProperties()->SetFloatProperty( container, vr::Prop_DisplayFrequency_Float, display_.frequency );
	vr::VRProperties()->SetFloatProperty( container, vr::Prop_UserHeadToEyeDepthMeters_Float, 0.0f );
	vr::VRProperties()->SetFloatProperty( container, vr::Prop_SecondsFromVsyncToPhotons_Float, 0.011f );
	vr::VRProperties()->SetFloatProperty( container, vr::Prop_SecondsFromPhotonsToVblank_Float, 0.0f );
	if ( vr::VRDriverInput() ) {
		const vr::EVRInputError error =
			vr::VRDriverInput()->CreateBooleanComponent( container, "/proximity", &proximityComponent_ );
		if ( error != vr::VRInputError_None ) {
			Log( "HMD proximity component creation failed: %d", static_cast<int>( error ) );
			proximityComponent_ = vr::k_ulInvalidInputComponentHandle;
		}
	}
	Log( "HMD activated: serial=%s window=%dx%d render=%dx%d @ %.0f Hz", GetSerialNumber().c_str(),
		display_.windowWidth, display_.windowHeight, display_.renderWidth, display_.renderHeight, display_.frequency );
	return vr::VRInitError_None;
}

void HmdDevice::SetProximity( bool present )
{
	if ( present == proximity_ )
		return;
	proximity_ = present;
	if ( proximityComponent_ == vr::k_ulInvalidInputComponentHandle || !vr::VRDriverInput() )
		return;
	const vr::EVRInputError error =
		vr::VRDriverInput()->UpdateBooleanComponent( proximityComponent_, present, 0.0 );
	if ( error != vr::VRInputError_None )
		Log( "HMD proximity update failed: %d", static_cast<int>( error ) );
}

void *HmdDevice::OnGetComponent( const char *componentNameAndVersion )
{
	if ( std::strcmp( componentNameAndVersion, vr::IVRDisplayComponent_Version ) == 0 )
		return &component_;
	if ( std::strcmp( componentNameAndVersion, vr::IVRDriverDirectModeComponent_Version ) == 0 )
		return &directModeComponent_;
	return nullptr;
}

} // namespace ovrc
