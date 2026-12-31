#include "frame_export.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "logging.h"

namespace ovrc {

ExportedTextureSet::~ExportedTextureSet()
{
	if ( owner )
		owner->ReleaseTextureSet( this );
}

void ExportedTextureSet::UnrefHandles()
{
	if ( handlesReleased.exchange( true ) )
		return;
	vr::IVRIPCResourceManagerClient *resourceManager = vr::VRIPCResourceManager();
	if ( !resourceManager ) {
		Log( "FrameExporter: IPC resource manager unavailable while releasing texture set" );
		return;
	}
	for ( auto &slot : slots ) {
		if ( slot.handle != 0 ) {
			resourceManager->UnrefResource( slot.handle );
			slot.handle = 0;
		}
	}
}

#if defined( __linux__ )

} // namespace ovrc

#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

namespace ovrc {

namespace {

constexpr uint32_t kFrameRingMagic = 0x4F565243u; // "OVRC"
constexpr uint32_t kFrameRingVersion = 1;
constexpr uint32_t kHeaderSize = 4096;
constexpr uint32_t kSlotCount = 3;
constexpr uint32_t kSlotHeaderSize = 64;
constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
constexpr uint32_t kMaxEyeDimension = 4096;
constexpr uint64_t kMaxEyeBytes = uint64_t( kMaxEyeDimension ) * kMaxEyeDimension * 4;
constexpr uint64_t kSlotRegionSize = ( ( kSlotHeaderSize + 2 * kMaxEyeBytes ) + 4095 ) / 4096 * 4096;
constexpr uint64_t kFrameRingFileSize = kHeaderSize + uint64_t( kSlotCount ) * kSlotRegionSize;

constexpr size_t kHeaderMagicOffset = 0;
constexpr size_t kHeaderVersionOffset = 4;
constexpr size_t kHeaderSizeOffset = 8;
constexpr size_t kHeaderSlotCountOffset = 12;
constexpr size_t kHeaderSlotStrideOffset = 16;
constexpr size_t kHeaderLatestSlotOffset = 24;
constexpr size_t kHeaderWriteCountOffset = 32;
constexpr size_t kHeaderTimestampOffset = 40;
constexpr size_t kHeaderGenerationOffset = 48;
constexpr size_t kHeaderSlotOffsetsOffset = 64;

constexpr size_t kSlotSequenceOffset = 0;
constexpr size_t kSlotTimestampOffset = 8;
constexpr size_t kSlotFrameIdOffset = 16;
constexpr size_t kSlotWidthOffset = 24;
constexpr size_t kSlotHeightOffset = 28;
constexpr size_t kSlotFormatOffset = 32;
constexpr size_t kSlotEyeBytesOffset = 36;
constexpr size_t kSlotLeftOffsetOffset = 40;
constexpr size_t kSlotRightOffsetOffset = 48;

constexpr uint32_t kRingPixelFormatRGBA = 0;
constexpr uint32_t kRingPixelFormatBGRA = 1;

constexpr uint64_t kGuardSleepMs = 4;
constexpr int kWriterWaitPollMs = 40;
constexpr uint32_t kWriterWaitDisarmThreshold = 30;
constexpr uint64_t kGpuWaitTimeoutNs = 500000000ull;

inline void Store32( void *base, size_t offset, uint32_t value, int order = __ATOMIC_RELAXED )
{
	__atomic_store_n( reinterpret_cast<uint32_t *>( static_cast<char *>( base ) + offset ), value, order );
}

inline void Store64( void *base, size_t offset, uint64_t value, int order = __ATOMIC_RELAXED )
{
	__atomic_store_n( reinterpret_cast<uint64_t *>( static_cast<char *>( base ) + offset ), value, order );
}

inline uint64_t Load64( const void *base, size_t offset )
{
	return __atomic_load_n( reinterpret_cast<const uint64_t *>( static_cast<const char *>( base ) + offset ),
		__ATOMIC_RELAXED );
}

uint64_t MonotonicNs()
{
	struct timespec ts {};
	if ( clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
		return 0;
	return uint64_t( ts.tv_sec ) * 1000000000ull + uint64_t( ts.tv_nsec );
}

std::string FrameRingPath()
{
	const char *overridePath = std::getenv( "OVRC_STEAMVR_FRAME_PATH" );
	if ( overridePath && overridePath[ 0 ] != '\0' )
		return std::string( overridePath );
	// SteamVR runs inside Steam Linux Runtime's pressure-vessel container,
	// whose XDG_RUNTIME_DIR (/run/user/<uid>) is private to the container.
	// /tmp is shared with the host desktop app, so use it for both sides.
	return "/tmp/openvrcardboard-steamvr-frames-" + std::to_string( static_cast<unsigned long>( getuid() ) );
}

int ExportReadSyncFd( int dmabufFd )
{
#if defined( DMA_BUF_IOCTL_EXPORT_SYNC_FILE )
	if ( dmabufFd < 0 )
		return -1;
	struct dma_buf_export_sync_file exportInfo {};
	exportInfo.flags = DMA_BUF_SYNC_READ;
	exportInfo.fd = -1;
	if ( ioctl( dmabufFd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &exportInfo ) != 0 )
		return -1;
	return exportInfo.fd;
#else
	(void)dmabufFd;
	return -1;
#endif
}

void CloseFd( int &fd )
{
	if ( fd >= 0 ) {
		close( fd );
		fd = -1;
	}
}

uint32_t FindMemoryType( VkPhysicalDevice physicalDevice, uint32_t typeBits, VkMemoryPropertyFlags properties )
{
	VkPhysicalDeviceMemoryProperties memoryProperties {};
	vkGetPhysicalDeviceMemoryProperties( physicalDevice, &memoryProperties );
	for ( uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i ) {
		if ( ( typeBits & ( 1u << i ) ) != 0
			&& ( memoryProperties.memoryTypes[ i ].propertyFlags & properties ) == properties ) {
			return i;
		}
	}
	return UINT32_MAX;
}

bool MapVkFormat( uint32_t vkFormat, uint32_t &ringFormat )
{
	switch ( vkFormat ) {
	case 37: // VK_FORMAT_R8G8B8A8_UNORM
	case 43: // VK_FORMAT_R8G8B8A8_SRGB
		ringFormat = kRingPixelFormatRGBA;
		return true;
	case 44: // VK_FORMAT_B8G8R8A8_UNORM
	case 50: // VK_FORMAT_B8G8R8A8_SRGB
		ringFormat = kRingPixelFormatBGRA;
		return true;
	default:
		return false;
	}
}

struct VulkanDeviceChoice {
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	uint32_t queueFamily = UINT32_MAX;
	uint64_t adapterId = 0;
	int score = -1;
	std::string name;
};

uint64_t QueryDeviceAdapterId( VkInstance instance, VkPhysicalDevice device )
{
	auto getProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
		vkGetInstanceProcAddr( instance, "vkGetPhysicalDeviceProperties2" ) );
	if ( !getProperties2 ) {
		getProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
			vkGetInstanceProcAddr( instance, "vkGetPhysicalDeviceProperties2KHR" ) );
	}
	if ( !getProperties2 )
		return 0;

	VkPhysicalDeviceIDProperties idProperties {};
	idProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
	VkPhysicalDeviceProperties2 properties2 {};
	properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
	properties2.pNext = &idProperties;
	getProperties2( device, &properties2 );

	uint64_t adapterId = 0;
	static_assert( sizeof( adapterId ) <= VK_UUID_SIZE, "adapter ID must fit in deviceUUID" );
	std::memcpy( &adapterId, idProperties.deviceUUID, sizeof( adapterId ) );
	return adapterId;
}

int ScoreVulkanDeviceType( VkPhysicalDeviceType type )
{
	switch ( type ) {
	case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
		return 300;
	case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
		return 200;
	case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
		return 100;
	default:
		return 0;
	}
}

bool SelectPreferredVulkanDevice( VkInstance instance, VulkanDeviceChoice &best )
{
	best = VulkanDeviceChoice{};
	uint32_t physicalCount = 0;
	const VkResult result = vkEnumeratePhysicalDevices( instance, &physicalCount, nullptr );
	if ( result != VK_SUCCESS || physicalCount == 0 )
		return false;
	std::vector<VkPhysicalDevice> physicalDevices( physicalCount );
	if ( vkEnumeratePhysicalDevices( instance, &physicalCount, physicalDevices.data() ) != VK_SUCCESS )
		return false;

	for ( VkPhysicalDevice candidate : physicalDevices ) {
		uint32_t extensionCount = 0;
		vkEnumerateDeviceExtensionProperties( candidate, nullptr, &extensionCount, nullptr );
		std::vector<VkExtensionProperties> extensions( extensionCount );
		vkEnumerateDeviceExtensionProperties( candidate, nullptr, &extensionCount, extensions.data() );
		bool hasExternalMemoryFd = false;
		for ( const auto &extension : extensions ) {
			if ( std::strcmp( extension.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME ) == 0 ) {
				hasExternalMemoryFd = true;
				break;
			}
		}
		if ( !hasExternalMemoryFd )
			continue;

		uint32_t familyCount = 0;
		vkGetPhysicalDeviceQueueFamilyProperties( candidate, &familyCount, nullptr );
		std::vector<VkQueueFamilyProperties> families( familyCount );
		vkGetPhysicalDeviceQueueFamilyProperties( candidate, &familyCount, families.data() );
		uint32_t selectedFamily = UINT32_MAX;
		for ( uint32_t i = 0; i < familyCount; ++i ) {
			if ( families[ i ].queueCount > 0
				&& ( families[ i ].queueFlags & ( VK_QUEUE_TRANSFER_BIT | VK_QUEUE_GRAPHICS_BIT ) ) != 0 ) {
				selectedFamily = i;
				break;
			}
		}
		if ( selectedFamily == UINT32_MAX )
			continue;

		VkPhysicalDeviceProperties properties {};
		vkGetPhysicalDeviceProperties( candidate, &properties );
		const uint64_t adapterId = QueryDeviceAdapterId( instance, candidate );
		if ( adapterId == 0 )
			continue;
		const int score = ScoreVulkanDeviceType( properties.deviceType );
		if ( score > best.score ) {
			best.physicalDevice = candidate;
			best.queueFamily = selectedFamily;
			best.adapterId = adapterId;
			best.score = score;
			best.name = properties.deviceName;
		}
	}
	return best.physicalDevice != VK_NULL_HANDLE;
}

class RingWriter {
public:
	bool Initialize()
	{
		if ( ready_ )
			return true;
		if ( failed_ )
			return false;
		path_ = FrameRingPath();
		const int fd = open( path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600 );
		if ( fd < 0 ) {
			Log( "FrameExporter: cannot open frame ring %s: %s", path_.c_str(), std::strerror( errno ) );
			failed_ = true;
			return false;
		}
		struct stat fileStat {};
		if ( fstat( fd, &fileStat ) != 0 || !S_ISREG( fileStat.st_mode )
			|| fileStat.st_uid != getuid() ) {
			Log( "FrameExporter: frame ring %s is not a regular file owned by this user", path_.c_str() );
			close( fd );
			failed_ = true;
			return false;
		}
		if ( fchmod( fd, 0600 ) != 0 ) {
			Log( "FrameExporter: cannot set permissions on frame ring %s: %s", path_.c_str(),
				std::strerror( errno ) );
			close( fd );
			failed_ = true;
			return false;
		}
		if ( fileStat.st_size < static_cast<off_t>( kFrameRingFileSize ) ) {
			if ( ftruncate( fd, static_cast<off_t>( kFrameRingFileSize ) ) != 0 ) {
				Log( "FrameExporter: cannot size frame ring %s: %s", path_.c_str(), std::strerror( errno ) );
				close( fd );
				failed_ = true;
				return false;
			}
		}
		void *mapping = mmap( nullptr, kFrameRingFileSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
		if ( mapping == MAP_FAILED ) {
			Log( "FrameExporter: cannot map frame ring %s: %s", path_.c_str(), std::strerror( errno ) );
			close( fd );
			failed_ = true;
			return false;
		}

		uint64_t previousGeneration = 0;
		if ( fileStat.st_size >= static_cast<off_t>( kHeaderSize )
			&& __atomic_load_n( static_cast<uint32_t *>( mapping ), __ATOMIC_ACQUIRE ) == kFrameRingMagic ) {
			previousGeneration = __atomic_load_n(
				reinterpret_cast<uint64_t *>( static_cast<char *>( mapping ) + kHeaderGenerationOffset ),
				__ATOMIC_RELAXED );
		}
		std::memset( mapping, 0, kHeaderSize );
		for ( uint32_t i = 0; i < kSlotCount; ++i ) {
			std::memset( static_cast<char *>( mapping ) + kHeaderSize + i * kSlotRegionSize, 0, kSlotHeaderSize );
		}
		Store32( mapping, kHeaderMagicOffset, 0 );
		Store32( mapping, kHeaderVersionOffset, kFrameRingVersion );
		Store32( mapping, kHeaderSizeOffset, kHeaderSize );
		Store32( mapping, kHeaderSlotCountOffset, kSlotCount );
		Store64( mapping, kHeaderSlotStrideOffset, kSlotRegionSize );
		Store32( mapping, kHeaderLatestSlotOffset, kInvalidSlot );
		Store64( mapping, kHeaderWriteCountOffset, 0 );
		Store64( mapping, kHeaderTimestampOffset, 0 );
		Store64( mapping, kHeaderGenerationOffset, previousGeneration + 1 );
		for ( uint32_t i = 0; i < kSlotCount; ++i ) {
			Store64( mapping, kHeaderSlotOffsetsOffset + i * sizeof( uint64_t ),
				kHeaderSize + uint64_t( i ) * kSlotRegionSize );
		}
		__atomic_thread_fence( __ATOMIC_SEQ_CST );
		Store32( mapping, kHeaderMagicOffset, kFrameRingMagic, __ATOMIC_RELEASE );

		fd_ = fd;
		mapping_ = mapping;
		nextSlot_ = 0;
		writeCount_ = 0;
		ready_ = true;
		Log( "FrameExporter: frame ring ready at %s", path_.c_str() );
		return true;
	}

	bool Publish( const void *leftEye, const void *rightEye, uint32_t width, uint32_t height, uint32_t ringFormat )
	{
		if ( !ready_ || !leftEye || !rightEye || width == 0 || height == 0 )
			return false;
		if ( width > kMaxEyeDimension || height > kMaxEyeDimension )
			return false;
		const uint64_t eyeBytes = uint64_t( width ) * height * 4;
		if ( eyeBytes == 0 || eyeBytes > kMaxEyeBytes )
			return false;

		const uint32_t slot = nextSlot_;
		nextSlot_ = ( nextSlot_ + 1 ) % kSlotCount;
		const uint64_t slotOffset = kHeaderSize + uint64_t( slot ) * kSlotRegionSize;
		char *base = static_cast<char *>( mapping_ );
		void *slotBase = base + slotOffset;

		const uint64_t oldSequence = Load64( slotBase, kSlotSequenceOffset );
		const uint64_t oddSequence = ( oldSequence & 1ull ) ? oldSequence + 2 : oldSequence + 1;
		Store64( slotBase, kSlotSequenceOffset, oddSequence, __ATOMIC_RELEASE );
		__atomic_thread_fence( __ATOMIC_SEQ_CST );

		const uint64_t leftOffset = slotOffset + kSlotHeaderSize;
		const uint64_t rightOffset = leftOffset + eyeBytes;
		if ( rightOffset + eyeBytes > kFrameRingFileSize ) {
			Store64( slotBase, kSlotSequenceOffset, oddSequence + 1, __ATOMIC_RELEASE );
			return false;
		}
		std::memcpy( base + leftOffset, leftEye, eyeBytes );
		std::memcpy( base + rightOffset, rightEye, eyeBytes );

		const uint64_t timestamp = MonotonicNs();
		Store64( slotBase, kSlotTimestampOffset, timestamp );
		Store64( slotBase, kSlotFrameIdOffset, writeCount_ + 1 );
		Store32( slotBase, kSlotWidthOffset, width );
		Store32( slotBase, kSlotHeightOffset, height );
		Store32( slotBase, kSlotFormatOffset, ringFormat );
		Store32( slotBase, kSlotEyeBytesOffset, static_cast<uint32_t>( eyeBytes ) );
		Store64( slotBase, kSlotLeftOffsetOffset, leftOffset );
		Store64( slotBase, kSlotRightOffsetOffset, rightOffset );
		__atomic_thread_fence( __ATOMIC_SEQ_CST );
		Store64( slotBase, kSlotSequenceOffset, oddSequence + 1, __ATOMIC_RELEASE );

		writeCount_ += 1;
		Store32( mapping_, kHeaderLatestSlotOffset, slot, __ATOMIC_RELEASE );
		Store64( mapping_, kHeaderTimestampOffset, timestamp, __ATOMIC_RELEASE );
		Store64( mapping_, kHeaderWriteCountOffset, writeCount_, __ATOMIC_RELEASE );
		return true;
	}

	void Close()
	{
		if ( mapping_ != nullptr ) {
			munmap( mapping_, kFrameRingFileSize );
			mapping_ = nullptr;
		}
		if ( fd_ >= 0 ) {
			struct stat pathStat {};
			struct stat fdStat {};
			if ( !path_.empty() && stat( path_.c_str(), &pathStat ) == 0 && fstat( fd_, &fdStat ) == 0
				&& pathStat.st_dev == fdStat.st_dev && pathStat.st_ino == fdStat.st_ino ) {
				unlink( path_.c_str() );
			}
			close( fd_ );
			fd_ = -1;
		}
		ready_ = false;
	}

private:
	int fd_ = -1;
	void *mapping_ = nullptr;
	std::string path_;
	uint32_t nextSlot_ = 0;
	uint64_t writeCount_ = 0;
	bool ready_ = false;
	bool failed_ = false;
};

struct ImportedImage {
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	bool transitioned = false;
};

struct VulkanState {
	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	VkQueue queue = VK_NULL_HANDLE;
	VkCommandPool commandPool = VK_NULL_HANDLE;
	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkBuffer stagingBuffer = VK_NULL_HANDLE;
	VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
	void *stagingMapped = nullptr;
	VkDeviceSize stagingSize = 0;
	bool stagingCoherent = true;
	bool ready = false;
	bool failed = false;
};

} // namespace

struct FrameExporter::Impl {
	struct PendingJob {
		std::shared_ptr<ExportedTextureSet> leftSet;
		std::shared_ptr<ExportedTextureSet> rightSet;
		uint32_t leftIndex = 0;
		uint32_t rightIndex = 0;
	};

	std::mutex mutex;
	std::condition_variable condition;
	bool exitRequested = false;
	bool hasJob = false;
	PendingJob job;
	std::vector<uint64_t> pendingReleases;
	std::atomic<uint64_t> nextSetId{ 1 };
	std::thread worker;

	RingWriter ring;
	VulkanState vk;
	std::map<uint64_t, ImportedImage> imported;
	uint32_t writerWaitTimeouts = 0;
	bool writerWaitDisarmed = false;
	bool loggedWriterFenceMode = false;
	bool loggedPublish = false;
	uint64_t publishedFrames = 0;
	uint64_t droppedFrames = 0;
	std::chrono::steady_clock::time_point lastErrorLog {};

	Impl()
	{
		ring.Initialize();
		worker = std::thread( &Impl::WorkerLoop, this );
	}

	~Impl()
	{
		Shutdown();
	}

	void Shutdown()
	{
		{
			std::lock_guard<std::mutex> lock( mutex );
			if ( exitRequested && !worker.joinable() )
				return;
			exitRequested = true;
		}
		condition.notify_all();
		if ( worker.joinable() )
			worker.join();
		PendingJob dropped;
		{
			std::lock_guard<std::mutex> lock( mutex );
			if ( hasJob ) {
				dropped = std::move( job );
				hasJob = false;
			}
		}
	}

	void LogErrorLimited( const char *message )
	{
		const auto now = std::chrono::steady_clock::now();
		if ( lastErrorLog.time_since_epoch().count() == 0
			|| now - lastErrorLog >= std::chrono::seconds( 2 ) ) {
			lastErrorLog = now;
			Log( "FrameExporter: %s", message );
		}
	}

	void ReleaseId( uint64_t id )
	{
		if ( id == 0 )
			return;
		{
			std::lock_guard<std::mutex> lock( mutex );
			pendingReleases.push_back( id );
		}
		condition.notify_one();
	}

	void WorkerLoop()
	{
		std::vector<uint64_t> releases;
		for ( ;; ) {
			PendingJob current;
			bool runJob = false;
			bool exiting = false;
			{
				std::unique_lock<std::mutex> lock( mutex );
				condition.wait( lock, [ this ] {
					return exitRequested || hasJob || !pendingReleases.empty();
				} );
				if ( !pendingReleases.empty() )
					releases.swap( pendingReleases );
				if ( exitRequested ) {
					exiting = true;
				} else if ( hasJob ) {
					current = std::move( job );
					hasJob = false;
					runJob = true;
				}
			}
			for ( uint64_t id : releases )
				DestroyImportedSet( id );
			releases.clear();
			if ( exiting )
				break;
			if ( runJob )
				ProcessJob( current );
		}
		DestroyAllImported();
		DestroyVulkan();
		ring.Close();
	}

	bool EnsureVulkan()
	{
		if ( vk.failed )
			return false;
		if ( vk.ready )
			return true;

		VkApplicationInfo appInfo {};
		appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
		appInfo.pApplicationName = "openvrcardboard-frame-exporter";
		appInfo.applicationVersion = 1;
		appInfo.pEngineName = "openvrcardboard";
		appInfo.engineVersion = 1;
		appInfo.apiVersion = VK_API_VERSION_1_1;

		VkInstanceCreateInfo instanceInfo {};
		instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
		instanceInfo.pApplicationInfo = &appInfo;
		VkResult result = vkCreateInstance( &instanceInfo, nullptr, &vk.instance );
		if ( result != VK_SUCCESS ) {
			Log( "FrameExporter: vkCreateInstance failed (%d)", static_cast<int>( result ) );
			vk.failed = true;
			return false;
		}

		VulkanDeviceChoice choice;
		if ( !SelectPreferredVulkanDevice( vk.instance, choice ) ) {
			Log( "FrameExporter: no Vulkan device with VK_KHR_external_memory_fd" );
			DestroyVulkan();
			vk.failed = true;
			return false;
		}
		vk.physicalDevice = choice.physicalDevice;
		vk.queueFamily = choice.queueFamily;

		VkPhysicalDeviceProperties deviceProperties {};
		vkGetPhysicalDeviceProperties( vk.physicalDevice, &deviceProperties );
		const float queuePriority = 1.0f;
		VkDeviceQueueCreateInfo queueInfo {};
		queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
		queueInfo.queueFamilyIndex = vk.queueFamily;
		queueInfo.queueCount = 1;
		queueInfo.pQueuePriorities = &queuePriority;
		const char *enabledExtensions[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME };
		VkDeviceCreateInfo deviceInfo {};
		deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
		deviceInfo.queueCreateInfoCount = 1;
		deviceInfo.pQueueCreateInfos = &queueInfo;
		deviceInfo.enabledExtensionCount = 1;
		deviceInfo.ppEnabledExtensionNames = enabledExtensions;
		result = vkCreateDevice( vk.physicalDevice, &deviceInfo, nullptr, &vk.device );
		if ( result != VK_SUCCESS ) {
			Log( "FrameExporter: vkCreateDevice failed (%d)", static_cast<int>( result ) );
			DestroyVulkan();
			vk.failed = true;
			return false;
		}
		vkGetDeviceQueue( vk.device, vk.queueFamily, 0, &vk.queue );

		VkCommandPoolCreateInfo poolInfo {};
		poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		poolInfo.queueFamilyIndex = vk.queueFamily;
		result = vkCreateCommandPool( vk.device, &poolInfo, nullptr, &vk.commandPool );
		if ( result != VK_SUCCESS ) {
			Log( "FrameExporter: vkCreateCommandPool failed (%d)", static_cast<int>( result ) );
			DestroyVulkan();
			vk.failed = true;
			return false;
		}
		VkCommandBufferAllocateInfo bufferInfo {};
		bufferInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		bufferInfo.commandPool = vk.commandPool;
		bufferInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		bufferInfo.commandBufferCount = 1;
		result = vkAllocateCommandBuffers( vk.device, &bufferInfo, &vk.commandBuffer );
		if ( result != VK_SUCCESS ) {
			Log( "FrameExporter: vkAllocateCommandBuffers failed (%d)", static_cast<int>( result ) );
			DestroyVulkan();
			vk.failed = true;
			return false;
		}
		VkFenceCreateInfo fenceInfo {};
		fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		result = vkCreateFence( vk.device, &fenceInfo, nullptr, &vk.fence );
		if ( result != VK_SUCCESS ) {
			Log( "FrameExporter: vkCreateFence failed (%d)", static_cast<int>( result ) );
			DestroyVulkan();
			vk.failed = true;
			return false;
		}
		vk.ready = true;
		Log( "FrameExporter: Vulkan device %s adapter=0x%llx", deviceProperties.deviceName,
			(unsigned long long)choice.adapterId );
		return true;
	}

	void DestroyImported( ImportedImage &image )
	{
		if ( !vk.device )
			return;
		if ( image.image != VK_NULL_HANDLE )
			vkDestroyImage( vk.device, image.image, nullptr );
		if ( image.memory != VK_NULL_HANDLE )
			vkFreeMemory( vk.device, image.memory, nullptr );
		image.image = VK_NULL_HANDLE;
		image.memory = VK_NULL_HANDLE;
		image.transitioned = false;
	}

	void DestroyImportedSet( uint64_t setId )
	{
		for ( auto it = imported.begin(); it != imported.end(); ) {
			if ( ( it->first >> 2 ) == setId ) {
				DestroyImported( it->second );
				it = imported.erase( it );
			} else {
				++it;
			}
		}
	}

	void DestroyAllImported()
	{
		for ( auto &entry : imported )
			DestroyImported( entry.second );
		imported.clear();
	}

	void DestroyStaging()
	{
		if ( vk.stagingMapped && vk.stagingMemory ) {
			vkUnmapMemory( vk.device, vk.stagingMemory );
			vk.stagingMapped = nullptr;
		}
		if ( vk.stagingBuffer ) {
			vkDestroyBuffer( vk.device, vk.stagingBuffer, nullptr );
			vk.stagingBuffer = VK_NULL_HANDLE;
		}
		if ( vk.stagingMemory ) {
			vkFreeMemory( vk.device, vk.stagingMemory, nullptr );
			vk.stagingMemory = VK_NULL_HANDLE;
		}
		vk.stagingSize = 0;
	}

	void DestroyVulkan()
	{
		if ( vk.device ) {
			vkDeviceWaitIdle( vk.device );
			DestroyAllImported();
			DestroyStaging();
			if ( vk.fence )
				vkDestroyFence( vk.device, vk.fence, nullptr );
			if ( vk.commandPool )
				vkDestroyCommandPool( vk.device, vk.commandPool, nullptr );
			vkDestroyDevice( vk.device, nullptr );
		}
		if ( vk.instance )
			vkDestroyInstance( vk.instance, nullptr );
		vk = VulkanState {};
	}

	bool EnsureStaging( VkDeviceSize requiredSize )
	{
		if ( vk.stagingBuffer && vk.stagingMapped && vk.stagingSize >= requiredSize )
			return true;
		DestroyStaging();
		VkBufferCreateInfo bufferInfo {};
		bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bufferInfo.size = requiredSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		VkResult result = vkCreateBuffer( vk.device, &bufferInfo, nullptr, &vk.stagingBuffer );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkCreateBuffer failed" );
			return false;
		}
		VkMemoryRequirements requirements {};
		vkGetBufferMemoryRequirements( vk.device, vk.stagingBuffer, &requirements );
		// Prefer host-cached memory: without it, discrete GPUs can hand back
		// write-combined/uncached memory, making CPU reads of the staging
		// buffer (the frame ring memcpy) an order of magnitude slower.
		VkPhysicalDeviceMemoryProperties memoryProperties {};
		vkGetPhysicalDeviceMemoryProperties( vk.physicalDevice, &memoryProperties );
		const VkMemoryPropertyFlags candidateFlags[] = {
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT
				| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
		};
		uint32_t typeIndex = UINT32_MAX;
		VkMemoryPropertyFlags typeFlags = 0;
		for ( VkMemoryPropertyFlags wanted : candidateFlags ) {
			for ( uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i ) {
				if ( ( requirements.memoryTypeBits & ( 1u << i ) ) == 0 )
					continue;
				const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[ i ].propertyFlags;
				if ( ( flags & wanted ) == wanted ) {
					typeIndex = i;
					typeFlags = flags;
					break;
				}
			}
			if ( typeIndex != UINT32_MAX )
				break;
		}
		if ( typeIndex == UINT32_MAX ) {
			LogErrorLimited( "no host-visible Vulkan memory type" );
			DestroyStaging();
			return false;
		}
		VkMemoryAllocateInfo allocateInfo {};
		allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocateInfo.allocationSize = requirements.size;
		allocateInfo.memoryTypeIndex = typeIndex;
		result = vkAllocateMemory( vk.device, &allocateInfo, nullptr, &vk.stagingMemory );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkAllocateMemory failed for staging buffer" );
			DestroyStaging();
			return false;
		}
		result = vkBindBufferMemory( vk.device, vk.stagingBuffer, vk.stagingMemory, 0 );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkBindBufferMemory failed for staging buffer" );
			DestroyStaging();
			return false;
		}
		result = vkMapMemory( vk.device, vk.stagingMemory, 0, VK_WHOLE_SIZE, 0, &vk.stagingMapped );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkMapMemory failed for staging buffer" );
			DestroyStaging();
			return false;
		}
		vk.stagingSize = requiredSize;
		vk.stagingCoherent = ( typeFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ) != 0;
		Log( "FrameExporter: staging memory type %u flags=0x%x", typeIndex,
			static_cast<unsigned>( typeFlags ) );
		return true;
	}

	ImportedImage *GetOrImport( const ExportedTextureSet &set, uint32_t index )
	{
		if ( index >= 3 )
			return nullptr;
		const uint64_t key = ( set.id << 2 ) | index;
		auto existing = imported.find( key );
		if ( existing != imported.end() )
			return &existing->second;
		const ExportedTextureSet::Slot &slot = set.slots[ index ];
		if ( slot.fd < 0 || set.width == 0 || set.height == 0 )
			return nullptr;

		VkExternalMemoryImageCreateInfo externalInfo {};
		externalInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
		externalInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

		VkImageCreateInfo imageInfo {};
		imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageInfo.pNext = &externalInfo;
		imageInfo.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
		imageInfo.imageType = VK_IMAGE_TYPE_2D;
		imageInfo.format = static_cast<VkFormat>( set.format );
		imageInfo.extent = { set.width, set.height, 1 };
		imageInfo.mipLevels = 1;
		imageInfo.arrayLayers = 1;
		imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
			| VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
		imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

		VkImage image = VK_NULL_HANDLE;
		VkResult result = vkCreateImage( vk.device, &imageInfo, nullptr, &image );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkCreateImage failed for shared texture" );
			return nullptr;
		}

		VkMemoryDedicatedRequirements dedicatedRequirements {};
		dedicatedRequirements.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
		VkMemoryRequirements2 requirements2 {};
		requirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
		requirements2.pNext = &dedicatedRequirements;
		VkImageMemoryRequirementsInfo2 requirementsInfo {};
		requirementsInfo.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
		requirementsInfo.image = image;
		vkGetImageMemoryRequirements2( vk.device, &requirementsInfo, &requirements2 );
		uint32_t typeIndex = FindMemoryType( vk.physicalDevice, requirements2.memoryRequirements.memoryTypeBits,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT );
		if ( typeIndex == UINT32_MAX ) {
			typeIndex = FindMemoryType( vk.physicalDevice, requirements2.memoryRequirements.memoryTypeBits, 0 );
		}
		if ( typeIndex == UINT32_MAX ) {
			LogErrorLimited( "no memory type for imported shared texture" );
			vkDestroyImage( vk.device, image, nullptr );
			return nullptr;
		}

		const int importFd = dup( slot.fd );
		if ( importFd < 0 ) {
			LogErrorLimited( "dup failed for shared texture fd" );
			vkDestroyImage( vk.device, image, nullptr );
			return nullptr;
		}
		VkImportMemoryFdInfoKHR importInfo {};
		importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
		importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
		importInfo.fd = importFd;
		VkMemoryDedicatedAllocateInfo dedicatedInfo {};
		dedicatedInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
		dedicatedInfo.pNext = &importInfo;
		dedicatedInfo.image = image;
		VkMemoryAllocateInfo allocateInfo {};
		allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocateInfo.pNext = &dedicatedInfo;
		allocateInfo.allocationSize = requirements2.memoryRequirements.size;
		allocateInfo.memoryTypeIndex = typeIndex;
		VkDeviceMemory memory = VK_NULL_HANDLE;
		result = vkAllocateMemory( vk.device, &allocateInfo, nullptr, &memory );
		if ( result != VK_SUCCESS ) {
			close( importFd );
			vkDestroyImage( vk.device, image, nullptr );
			LogErrorLimited( "vkAllocateMemory failed for imported shared texture" );
			return nullptr;
		}
		result = vkBindImageMemory( vk.device, image, memory, 0 );
		if ( result != VK_SUCCESS ) {
			vkFreeMemory( vk.device, memory, nullptr );
			vkDestroyImage( vk.device, image, nullptr );
			LogErrorLimited( "vkBindImageMemory failed for imported shared texture" );
			return nullptr;
		}
		ImportedImage importedImage;
		importedImage.image = image;
		importedImage.memory = memory;
		auto inserted = imported.emplace( key, importedImage );
		if ( !inserted.second ) {
			vkFreeMemory( vk.device, memory, nullptr );
			vkDestroyImage( vk.device, image, nullptr );
			return &inserted.first->second;
		}
		return &inserted.first->second;
	}

	bool WaitForWriterFences( ExportedTextureSet &leftSet, uint32_t leftIndex,
		ExportedTextureSet &rightSet, uint32_t rightIndex )
	{
		if ( writerWaitDisarmed ) {
			std::this_thread::sleep_for( std::chrono::milliseconds( kGuardSleepMs ) );
			return false;
		}
		int waitFds[ 2 ] = { -1, -1 };
		if ( leftIndex < 3 )
			waitFds[ 0 ] = ExportReadSyncFd( leftSet.slots[ leftIndex ].fd );
		if ( rightIndex < 3 )
			waitFds[ 1 ] = ExportReadSyncFd( rightSet.slots[ rightIndex ].fd );
		if ( !loggedWriterFenceMode ) {
			loggedWriterFenceMode = true;
			Log( "FrameExporter: writer sync fences left=%s right=%s",
				waitFds[ 0 ] >= 0 ? "yes" : "no", waitFds[ 1 ] >= 0 ? "yes" : "no" );
		}

		if ( waitFds[ 0 ] < 0 && waitFds[ 1 ] < 0 ) {
			std::this_thread::sleep_for( std::chrono::milliseconds( kGuardSleepMs ) );
			return false;
		}
		if ( waitFds[ 0 ] < 0 || waitFds[ 1 ] < 0 ) {
			// One eye has no fence export; give that writer the same short
			// guard window while still waiting on the other eye's fence.
			std::this_thread::sleep_for( std::chrono::milliseconds( kGuardSleepMs ) );
		}

		struct pollfd pollFds[ 2 ] {};
		uint32_t pendingCount = 0;
		for ( int eye = 0; eye < 2; ++eye ) {
			if ( waitFds[ eye ] >= 0 ) {
				pollFds[ pendingCount ].fd = waitFds[ eye ];
				pollFds[ pendingCount ].events = POLLIN;
				++pendingCount;
			}
		}
		bool waitTimedOut = false;
		if ( pendingCount > 0 ) {
			const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( kWriterWaitPollMs );
			while ( pendingCount > 0 ) {
				const auto now = std::chrono::steady_clock::now();
				if ( now >= deadline ) {
					waitTimedOut = true;
					break;
				}
				const auto remainingMs = std::chrono::duration_cast<std::chrono::milliseconds>(
					deadline - now ).count();
				const int pollTimeout = static_cast<int>( std::max<int64_t>( 1, remainingMs ) );
				const int polled = poll( pollFds, static_cast<nfds_t>( pendingCount ), pollTimeout );
				if ( polled <= 0 )
					continue;
				uint32_t active = 0;
				for ( uint32_t i = 0; i < pendingCount; ++i ) {
					if ( pollFds[ i ].revents != 0 )
						continue;
					pollFds[ active++ ] = pollFds[ i ];
				}
				pendingCount = active;
			}
		}
		for ( int eye = 0; eye < 2; ++eye )
			CloseFd( waitFds[ eye ] );

		if ( waitTimedOut ) {
			++writerWaitTimeouts;
			if ( writerWaitTimeouts >= kWriterWaitDisarmThreshold ) {
				writerWaitDisarmed = true;
				Log( "FrameExporter: writer fence polling timed out repeatedly; using guard sleep" );
			}
			std::this_thread::sleep_for( std::chrono::milliseconds( kGuardSleepMs ) );
			return false;
		}
		writerWaitTimeouts = 0;
		return true;
	}

	void ProcessJob( const PendingJob &current )
	{
		if ( !current.leftSet || !current.rightSet )
			return;
		if ( current.leftIndex >= 3 || current.rightIndex >= 3 )
			return;

		ExportedTextureSet &leftSet = *current.leftSet;
		ExportedTextureSet &rightSet = *current.rightSet;
		if ( leftSet.width != rightSet.width || leftSet.height != rightSet.height
			|| leftSet.format != rightSet.format ) {
			DroppedFrame();
			return;
		}
		uint32_t ringFormat = 0;
		if ( !MapVkFormat( leftSet.format, ringFormat ) ) {
			DroppedFrame();
			return;
		}
		if ( leftSet.width == 0 || leftSet.height == 0 || leftSet.width > kMaxEyeDimension
			|| leftSet.height > kMaxEyeDimension ) {
			DroppedFrame();
			return;
		}
		if ( !EnsureVulkan() )
			return;

		ImportedImage *leftImage = GetOrImport( leftSet, current.leftIndex );
		ImportedImage *rightImage = GetOrImport( rightSet, current.rightIndex );
		if ( !leftImage || !rightImage )
			return;
		if ( leftImage->image == rightImage->image )
			return;

		const uint64_t eyeBytes = uint64_t( leftSet.width ) * leftSet.height * 4;
		if ( !EnsureStaging( eyeBytes * 2 ) )
			return;

		WaitForWriterFences( leftSet, current.leftIndex, rightSet, current.rightIndex );

		VkResult result = vkResetCommandBuffer( vk.commandBuffer, 0 );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkResetCommandBuffer failed" );
			return;
		}
		VkCommandBufferBeginInfo beginInfo {};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		result = vkBeginCommandBuffer( vk.commandBuffer, &beginInfo );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkBeginCommandBuffer failed" );
			return;
		}

		ImportedImage *images[ 2 ] = { leftImage, rightImage };
		for ( int eye = 0; eye < 2; ++eye ) {
			if ( images[ eye ]->transitioned )
				continue;
			VkImageMemoryBarrier barrier {};
			barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			barrier.srcAccessMask = 0;
			barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
			barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.image = images[ eye ]->image;
			barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			barrier.subresourceRange.baseMipLevel = 0;
			barrier.subresourceRange.levelCount = 1;
			barrier.subresourceRange.baseArrayLayer = 0;
			barrier.subresourceRange.layerCount = 1;
			vkCmdPipelineBarrier( vk.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
				VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier );
		}
		for ( int eye = 0; eye < 2; ++eye ) {
			VkBufferImageCopy region {};
			region.bufferOffset = eyeBytes * static_cast<uint64_t>( eye );
			region.bufferRowLength = 0;
			region.bufferImageHeight = 0;
			region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			region.imageSubresource.mipLevel = 0;
			region.imageSubresource.baseArrayLayer = 0;
			region.imageSubresource.layerCount = 1;
			region.imageOffset = { 0, 0, 0 };
			region.imageExtent = { leftSet.width, leftSet.height, 1 };
			vkCmdCopyImageToBuffer( vk.commandBuffer, images[ eye ]->image, VK_IMAGE_LAYOUT_GENERAL,
				vk.stagingBuffer, 1, &region );
		}
		result = vkEndCommandBuffer( vk.commandBuffer );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkEndCommandBuffer failed" );
			return;
		}

		VkSubmitInfo submitInfo {};
		submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submitInfo.commandBufferCount = 1;
		submitInfo.pCommandBuffers = &vk.commandBuffer;
		result = vkResetFences( vk.device, 1, &vk.fence );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkResetFences failed" );
			vk.failed = true;
			return;
		}
		result = vkQueueSubmit( vk.queue, 1, &submitInfo, vk.fence );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkQueueSubmit failed" );
			vk.failed = true;
			return;
		}
		result = vkWaitForFences( vk.device, 1, &vk.fence, VK_TRUE, kGpuWaitTimeoutNs );
		if ( result != VK_SUCCESS ) {
			LogErrorLimited( "vkWaitForFences failed for frame copy" );
			vk.failed = true;
			return;
		}
		if ( !vk.stagingCoherent ) {
			VkMappedMemoryRange range {};
			range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
			range.memory = vk.stagingMemory;
			range.offset = 0;
			range.size = VK_WHOLE_SIZE;
			result = vkInvalidateMappedMemoryRanges( vk.device, 1, &range );
			if ( result != VK_SUCCESS )
				LogErrorLimited( "vkInvalidateMappedMemoryRanges failed" );
		}
		leftImage->transitioned = true;
		rightImage->transitioned = true;

		const char *mapped = static_cast<const char *>( vk.stagingMapped );
		if ( !ring.Publish( mapped, mapped + eyeBytes, leftSet.width, leftSet.height, ringFormat ) )
			return;
		publishedFrames += 1;
		if ( !loggedPublish ) {
			loggedPublish = true;
			Log( "FrameExporter: publishing %ux%u per-eye frames format=%u", leftSet.width, leftSet.height,
				ringFormat );
		} else if ( ( publishedFrames % 600 ) == 0 ) {
			Log( "FrameExporter: published %llu frames", (unsigned long long)publishedFrames );
		}
	}

	void DroppedFrame()
	{
		droppedFrames += 1;
		if ( droppedFrames == 1 || ( droppedFrames % 600 ) == 0 )
			Log( "FrameExporter: skipped unsupported frame dimensions/format (%llu skipped)",
				(unsigned long long)droppedFrames );
	}
};

uint64_t PreferredGraphicsAdapterId()
{
	static std::mutex mutex;
	static bool resolved = false;
	static uint64_t adapterId = 0;
	std::lock_guard<std::mutex> lock( mutex );
	if ( resolved )
		return adapterId;

	VkApplicationInfo appInfo {};
	appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	appInfo.pApplicationName = "openvrcardboard-adapter-probe";
	appInfo.applicationVersion = 1;
	appInfo.pEngineName = "openvrcardboard";
	appInfo.engineVersion = 1;
	appInfo.apiVersion = VK_API_VERSION_1_1;
	VkInstanceCreateInfo instanceInfo {};
	instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	instanceInfo.pApplicationInfo = &appInfo;
	VkInstance instance = VK_NULL_HANDLE;
	if ( vkCreateInstance( &instanceInfo, nullptr, &instance ) == VK_SUCCESS ) {
		VulkanDeviceChoice choice;
		if ( SelectPreferredVulkanDevice( instance, choice ) ) {
			adapterId = choice.adapterId;
			Log( "FrameExporter: preferred graphics adapter %s id=0x%llx", choice.name.c_str(),
				(unsigned long long)adapterId );
		} else {
			Log( "FrameExporter: no preferred graphics adapter available" );
		}
		vkDestroyInstance( instance, nullptr );
	}
	resolved = true;
	return adapterId;
}

FrameExporter::FrameExporter() : impl_( std::make_unique<Impl>() ) {}

FrameExporter::~FrameExporter()
{
	Shutdown();
}

void FrameExporter::Shutdown()
{
	if ( impl_ )
		impl_->Shutdown();
}

std::shared_ptr<ExportedTextureSet> FrameExporter::CreateTextureSet( uint32_t pid,
	const std::array<vr::SharedTextureHandle_t, 3> &handles, uint32_t width, uint32_t height, uint32_t format )
{
	auto set = std::make_shared<ExportedTextureSet>();
	set->id = impl_->nextSetId.fetch_add( 1, std::memory_order_relaxed );
	set->owner = this;
	set->pid = pid;
	set->width = width;
	set->height = height;
	set->format = format;
	vr::IVRIPCResourceManagerClient *resourceManager = vr::VRIPCResourceManager();
	if ( !resourceManager ) {
		Log( "FrameExporter: IPC resource manager unavailable" );
		return nullptr;
	}
	// Record every input handle before taking extra references. The caller
	// transfers ownership of the whole array, so a partial failure must still
	// release handles that RefResource never got to (or failed to reference).
	for ( size_t i = 0; i < handles.size(); ++i )
		set->slots[ i ].handle = handles[ i ];
	bool success = true;
	for ( size_t i = 0; i < handles.size(); ++i ) {
		const vr::SharedTextureHandle_t handle = handles[ i ];
		if ( handle == 0 ) {
			success = false;
			break;
		}
		uint64_t ipcHandle = 0;
		if ( !resourceManager->RefResource( handle, &ipcHandle ) ) {
			Log( "FrameExporter: RefResource failed for handle %llu",
				(unsigned long long)handle );
			success = false;
			break;
		}
		int fd = -1;
		if ( !resourceManager->ReceiveSharedFd( ipcHandle, &fd ) || fd < 0 ) {
			Log( "FrameExporter: ReceiveSharedFd failed for handle %llu",
				(unsigned long long)handle );
			success = false;
			break;
		}
		set->slots[ i ].fd = fd;
	}
	if ( !success ) {
		set->UnrefHandles();
		return nullptr;
	}
	return set;
}

void FrameExporter::ReleaseTextureSet( ExportedTextureSet *set )
{
	if ( !set )
		return;
	for ( auto &slot : set->slots )
		CloseFd( slot.fd );
	if ( !set->handlesReleased.load() )
		Log( "FrameExporter: texture set %llu released without handle unref",
			(unsigned long long)set->id );
	if ( impl_ )
		impl_->ReleaseId( set->id );
}

void FrameExporter::QueueFrame( const std::shared_ptr<ExportedTextureSet> &leftSet, uint32_t leftIndex,
	const std::shared_ptr<ExportedTextureSet> &rightSet, uint32_t rightIndex )
{
	if ( !impl_ || !leftSet || !rightSet )
		return;
	Impl::PendingJob replaced;
	{
		std::lock_guard<std::mutex> lock( impl_->mutex );
		if ( impl_->exitRequested )
			return;
		if ( impl_->hasJob ) {
			replaced = std::move( impl_->job );
		}
		impl_->job.leftSet = leftSet;
		impl_->job.rightSet = rightSet;
		impl_->job.leftIndex = leftIndex;
		impl_->job.rightIndex = rightIndex;
		impl_->hasJob = true;
	}
	impl_->condition.notify_one();
}

#else

uint64_t PreferredGraphicsAdapterId()
{
	return 0;
}

struct FrameExporter::Impl {
	std::mutex mutex;
	bool shutdown = false;

	void Shutdown() {}
	void ReleaseId( uint64_t ) {}
};

FrameExporter::FrameExporter() : impl_( std::make_unique<Impl>() ) {}

FrameExporter::~FrameExporter()
{
	Shutdown();
}

void FrameExporter::Shutdown()
{
	if ( impl_ )
		impl_->Shutdown();
}

std::shared_ptr<ExportedTextureSet> FrameExporter::CreateTextureSet( uint32_t pid,
	const std::array<vr::SharedTextureHandle_t, 3> &handles, uint32_t width, uint32_t height, uint32_t format )
{
	auto set = std::make_shared<ExportedTextureSet>();
	set->id = 0;
	set->owner = this;
	set->pid = pid;
	set->width = width;
	set->height = height;
	set->format = format;
	for ( size_t i = 0; i < handles.size(); ++i ) {
		set->slots[ i ].handle = handles[ i ];
		set->slots[ i ].fd = -1;
	}
	return set;
}

void FrameExporter::ReleaseTextureSet( ExportedTextureSet *set )
{
	(void)set;
}

void FrameExporter::QueueFrame( const std::shared_ptr<ExportedTextureSet> &, uint32_t,
	const std::shared_ptr<ExportedTextureSet> &, uint32_t )
{
}

#endif

} // namespace ovrc
