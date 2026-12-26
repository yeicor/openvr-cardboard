/* Optional CUDA/NVDEC phone-camera backend.
 *
 * The extension owns a direct libavcodec ``h264_cuvid``/``hevc_cuvid``
 * decoder and runs a fused CUDA preprocessing kernel plus an optional
 * OpenCV-compatible ArUco marker pipeline for each decoded NV12 frame:
 *
 *   - full-resolution gray (bit-exact with ffmpeg's ``format=gray`` range
 *     conversion, which is the image OpenCV's ArUco detector consumes)
 *   - an optional area-downscaled gray image for lower-cost board detection
 *   - full-resolution BGR for previews and the CPU fallback paths
 *   - an optional area-downscaled RGB image for MediaPipe inference
 *   - a luminance mean for diagnostics
 *   - a 64-byte marker header plus sorted accepted marker records, with
 *     OpenCV-equivalent subpixel refinement, full-resolution adaptive window
 *     ladders for 4K/8K close-range markers and a full-resolution retry.
 *     When a valid full-resolution marker result is present, callers may opt
 *     out of copying the large gray plane to the host (``copy_gray=False``).
 *
 * Outputs are staged together in a pinned host slot and exposed through the
 * CPython buffer protocol, so no NumPy C-API dependency is needed.  The Python
 * wrapper turns the exported buffer into zero-copy NumPy views.  Any failure
 * during construction or decoding raises ``RuntimeError``; the pure
 * Python/ffmpeg decoder remains the fallback.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixfmt.h>
}

#ifndef AV_PIX_FMT_CUDA
#define AV_PIX_FMT_CUDA AV_PIX_FMT_CUDA
#endif

namespace {

constexpr int kBlockSize = 256;
constexpr int kStatsFloats = 64;

struct ColorParams {
    float y_scale;
    float y_offset;
    float c_scale;
    float c_offset;
    float r_cr;
    float g_cb;
    float g_cr;
    float b_cb;
};

__device__ __forceinline__ unsigned char to_byte(float value)
{
    int rounded = __float2int_rn(value);
    return static_cast<unsigned char>(rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded));
}

/* One launch produces every requested output plane for a frame.
 *
 * The 2-D grid has one block-row per output row:
 *   rows [0, height)                          -> full-resolution gray + BGR
 *   rows [height, height + det_height)        -> detection-width area gray
 *   rows [height + det_height, ...)            -> inference RGB (area averaged)
 * A null plane pointer disables that stage (the row still converts luma when
 * only BGR is skipped, or returns immediately when the inference plane is not
 * requested).  Brightness is reduced warp-to-warp into one shared sum per
 * block and 64 striped accumulators so blocks do not serialize on a single
 * atomic address. */
__device__ __forceinline__ float clamp_byte_float(float value)
{
    value = value < 0.0f ? 0.0f : value;
    return value > 255.0f ? 255.0f : value;
}

__device__ __forceinline__ void convert_yuv_to_rgb(
    float yf,
    float u,
    float v,
    const ColorParams &p,
    float &r,
    float &g,
    float &b)
{
    const float cb = fmaf(u, p.c_scale, p.c_offset);
    const float cr = fmaf(v, p.c_scale, p.c_offset);
    r = yf + p.r_cr * cr;
    g = yf + p.g_cb * cb + p.g_cr * cr;
    b = yf + p.b_cb * cb;
}

__global__ __launch_bounds__(kBlockSize) void fused_nv12_kernel(
    const unsigned char *__restrict__ y_plane,
    const unsigned char *__restrict__ uv_plane,
    int y_stride,
    int uv_stride,
    int width,
    int height,
    unsigned char *__restrict__ gray_out,
    unsigned char *__restrict__ det_out,
    int det_width,
    int det_height,
    unsigned char *__restrict__ bgr_out,
    unsigned char *__restrict__ rgb_out,
    int inf_width,
    int inf_height,
    float *__restrict__ stats_out,
    ColorParams color)
{
    const int row = static_cast<int>(blockIdx.x);
    const int chroma_width = (width + 1) >> 1;
    const int chroma_height = (height + 1) >> 1;
    const float inv_total =
        1.0f / (static_cast<float>(width) * static_cast<float>(height));

    if (row < height) {
        const int cy = row >> 1;
        const unsigned char *uv_row = uv_plane + static_cast<size_t>(cy) * uv_stride;
        const unsigned char *y_row = y_plane + static_cast<size_t>(row) * y_stride;
        const size_t base = static_cast<size_t>(row) * width;
        const bool want_bgr = bgr_out != nullptr;
        float sum = 0.0f;
        for (int x = static_cast<int>(threadIdx.x); x < width;
             x += static_cast<int>(blockDim.x)) {
            const int luma = y_row[x];
            const float raw_y =
                fmaf(static_cast<float>(luma), color.y_scale, color.y_offset);
            const float gray_value = clamp_byte_float(raw_y);
            gray_out[base + x] = to_byte(gray_value);
            sum += gray_value;

            if (want_bgr) {
                /* Match ffmpeg swscale's yuv420p -> bgr24 chroma mapping
                 * (nearest chroma sample) so GPU and CPU fallback previews
                 * and inference inputs are colour-compatible. */
                const int cx = x >> 1;
                const float u = static_cast<float>(uv_row[2 * cx]);
                const float v = static_cast<float>(uv_row[2 * cx + 1]);
                float r;
                float g;
                float b;
                convert_yuv_to_rgb(raw_y, u, v, color, r, g, b);
                const size_t bgr_index = (base + x) * 3;
                bgr_out[bgr_index] = to_byte(b);
                bgr_out[bgr_index + 1] = to_byte(g);
                bgr_out[bgr_index + 2] = to_byte(r);
            }
        }
        /* Warp shuffle reduction needs one shared slot per warp and only a
         * single block-wide barrier.  One block owns a whole row, so the
         * frame writes only ``height`` atomics instead of one per 256-pixel
         * tile. */
        __shared__ float warp_sums[kBlockSize / 32];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if ((threadIdx.x & 31) == 0) {
            warp_sums[threadIdx.x >> 5] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float block_sum = 0.0f;
            #pragma unroll
            for (int warp = 0; warp < kBlockSize / 32; ++warp) {
                block_sum += warp_sums[warp];
            }
            atomicAdd(stats_out + (row & 63), block_sum);
        }
        return;
    }

    if (row < height + det_height && det_out != nullptr) {
        const int dy = row - height;
        const int y_start = dy * height;
        const int y_end = (dy + 1) * height;
        const int sy0 = y_start / det_height;
        int sy1 = (y_end + det_height - 1) / det_height;
        if (sy1 > height) {
            sy1 = height;
        }
        const size_t out_row = static_cast<size_t>(dy) * det_width;
        for (int x = static_cast<int>(threadIdx.x); x < det_width;
             x += static_cast<int>(blockDim.x)) {
            const int x_start = x * width;
            const int x_end = (x + 1) * width;
            const int sx0 = x_start / det_width;
            int sx1 = (x_end + det_width - 1) / det_width;
            if (sx1 > width) {
                sx1 = width;
            }
            float sum = 0.0f;
            for (int sy = sy0; sy < sy1; ++sy) {
                const int py0 = sy * det_height;
                const int wy =
                    min(y_end, py0 + det_height) - max(y_start, py0);
                if (wy <= 0) {
                    continue;
                }
                const unsigned char *row_ptr =
                    y_plane + static_cast<size_t>(sy) * y_stride;
                for (int sx = sx0; sx < sx1; ++sx) {
                    const int px0 = sx * det_width;
                    const int wx =
                        min(x_end, px0 + det_width) - max(x_start, px0);
                    if (wx <= 0) {
                        continue;
                    }
                    const float gray_value = clamp_byte_float(
                        fmaf(
                            static_cast<float>(row_ptr[sx]),
                            color.y_scale,
                            color.y_offset));
                    sum += gray_value * static_cast<float>(wx * wy);
                }
            }
            det_out[out_row + x] = to_byte(sum * inv_total);
        }
        return;
    }

    if (rgb_out != nullptr && inf_width > 0) {
        const int dy = row - height - det_height;
        if (dy >= inf_height) {
            return;
        }
        const int y_start = dy * height;
        const int y_end = (dy + 1) * height;
        const int sy0 = y_start / inf_height;
        int sy1 = (y_end + inf_height - 1) / inf_height;
        if (sy1 > height) {
            sy1 = height;
        }
        const int chroma_step_x = 2 * inf_width;
        const int chroma_step_y = 2 * inf_height;
        const int cx_scale = inf_width;
        const int cy0 = y_start / chroma_step_y;
        int cy1 = (y_end + chroma_step_y - 1) / chroma_step_y;
        if (cy1 > chroma_height) {
            cy1 = chroma_height;
        }
        const size_t out_row = static_cast<size_t>(dy) * inf_width;
        for (int x = static_cast<int>(threadIdx.x); x < inf_width;
             x += static_cast<int>(blockDim.x)) {
            const int x_start = x * width;
            const int x_end = (x + 1) * width;
            const int sx0 = x_start / cx_scale;
            int sx1 = (x_end + cx_scale - 1) / cx_scale;
            if (sx1 > width) {
                sx1 = width;
            }
            float sum_y = 0.0f;
            for (int sy = sy0; sy < sy1; ++sy) {
                const int py0 = sy * inf_height;
                const int wy =
                    min(y_end, py0 + inf_height) - max(y_start, py0);
                if (wy <= 0) {
                    continue;
                }
                const unsigned char *row_ptr =
                    y_plane + static_cast<size_t>(sy) * y_stride;
                for (int sx = sx0; sx < sx1; ++sx) {
                    const int px0 = sx * inf_width;
                    const int wx =
                        min(x_end, px0 + inf_width) - max(x_start, px0);
                    if (wx <= 0) {
                        continue;
                    }
                    sum_y += static_cast<float>(row_ptr[sx]) *
                        static_cast<float>(wx * wy);
                }
            }

            const int cx0 = x_start / chroma_step_x;
            int cx1 = (x_end + chroma_step_x - 1) / chroma_step_x;
            if (cx1 > chroma_width) {
                cx1 = chroma_width;
            }
            float sum_u = 0.0f;
            float sum_v = 0.0f;
            for (int cy = cy0; cy < cy1; ++cy) {
                const int py0 = cy * chroma_step_y;
                const int wy =
                    min(y_end, py0 + chroma_step_y) - max(y_start, py0);
                if (wy <= 0) {
                    continue;
                }
                const unsigned char *row_ptr =
                    uv_plane + static_cast<size_t>(cy) * uv_stride;
                for (int cx = cx0; cx < cx1; ++cx) {
                    const int px0 = cx * chroma_step_x;
                    const int wx =
                        min(x_end, px0 + chroma_step_x) - max(x_start, px0);
                    if (wx <= 0) {
                        continue;
                    }
                    const float weight = static_cast<float>(wx * wy);
                    sum_u += static_cast<float>(row_ptr[2 * cx]) * weight;
                    sum_v += static_cast<float>(row_ptr[2 * cx + 1]) * weight;
                }
            }
            const float y_avg = sum_y * inv_total;
            const float u_avg = sum_u * inv_total;
            const float v_avg = sum_v * inv_total;
            const float yf = fmaf(y_avg, color.y_scale, color.y_offset);
            float r;
            float g;
            float b;
            convert_yuv_to_rgb(yf, u_avg, v_avg, color, r, g, b);
            const size_t rgb_index = (out_row + x) * 3;
            rgb_out[rgb_index] = to_byte(r);
            rgb_out[rgb_index + 1] = to_byte(g);
            rgb_out[rgb_index + 2] = to_byte(b);
        }
    }
}

/* ------------------------------------------------------------------ */
/* GPU marker detector (custom 3x3 dictionary, OpenCV-compatible)      */
/* ------------------------------------------------------------------ */

constexpr int kMaxMarkerComponents = 65536;
/* Only components that survive the cheap area/bbox prefilter are traced;
 * keep a fixed pool of tracer warps so the component tables can grow with
 * high-resolution scene noise without inflating per-warp trace scratch. */
constexpr int kMarkerTraceWarps = 256;
constexpr int kMarkerTraceBlocks =
    (kMarkerTraceWarps + (kBlockSize / 32) - 1) / (kBlockSize / 32);
constexpr int kMaxMarkerCandidates = 1024;
constexpr int kMaxCloseContours = 8;
constexpr int kContourPoolPoints = 2000000;
constexpr int kRdpMaxOut = 512;
constexpr int kRdpStackCap = 520;
constexpr int kRdpLocalCap = 64;
constexpr int kRdpLocalStack = 96;
constexpr int kRdpWarpsPerBlock = kBlockSize / 32;
constexpr int kMaxTreeDepth = 32;
constexpr int kMarkerMaxResults = 128;
constexpr int kMarkerHeaderBytes = 64;
constexpr int kMarkerEntryBytes = 40;
constexpr int kMarkerRegionBytes =
    kMarkerHeaderBytes + kMarkerMaxResults * kMarkerEntryBytes;
constexpr uint32_t kMarkerMagic = 0x4D4B5254u;  /* "MKRT" */
constexpr int kAdaptiveWinMin = 3;
constexpr int kAdaptiveWinMax = 23;
constexpr int kAdaptiveWinStep = 20;
constexpr int kAdaptiveConstant = 7;
constexpr int kIntegralMaxRadius = 11;
constexpr int kCornerRefineWin = 5;
constexpr int kCornerRefineIters = 50;
constexpr double kCornerRefineEps = 0.01;
/* exp(-(d / win)^2) evaluated in IEEE float32 like OpenCV's
 * cornerSubPix mask, for win = 1..5 and |d| = 0..5.  Keeping the finite
 * table avoids device libm differences changing the refinement trajectory. */
__device__ __constant__ float kMarkerGauss[6][6] = {
    {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {1.0f, 0.36787945f, 0.0f, 0.0f, 0.0f, 0.0f},
    {1.0f, 0.778800786f, 0.36787945f, 0.0f, 0.0f, 0.0f},
    {1.0f, 0.894839287f, 0.641180396f, 0.36787945f, 0.0f, 0.0f},
    {1.0f, 0.939413071f, 0.778800786f, 0.569782853f, 0.36787945f, 0.0f},
    {1.0f, 0.960789442f, 0.852143764f, 0.697676301f, 0.527292371f, 0.36787945f},
};
constexpr float kFullRefineEps = 0.05f;
constexpr int kFullRefineIters = 20;
constexpr int kFullRefineWin = 3;
constexpr float kMinGroupDistance = 0.21f;
constexpr float kRelativeCornerWin = 0.3f;
constexpr float kValidBitThreshold = 0.49f;
constexpr double kMinMarkerPerimeterRate = 0.012;
constexpr double kMaxMarkerPerimeterRate = 4.0;
constexpr double kPolygonalApproxAccuracyRate = 0.04;
constexpr double kMinCornerDistanceRate = 0.05;
constexpr double kMinMarkerDistanceRate = 0.125;
constexpr int kMinDistanceToBorder = 3;
constexpr int kMarkerSize = 3;
constexpr int kMarkerBorderBits = 1;
constexpr int kMarkerSizeWithBorders = kMarkerSize + 2 * kMarkerBorderBits;
constexpr int kPerspectivePixelPerCell = 4;
constexpr float kPerspectiveIgnoredMarginPerCell = 0.13f;
constexpr int kPerspectiveResultSize =
    kMarkerSizeWithBorders * kPerspectivePixelPerCell;
constexpr float kMinOtsuStdDev = 3.0f;
constexpr float kMaxErroneousBitsInBorderRate = 0.35f;
constexpr int kMaxErrorsInBorder = static_cast<int>(
    static_cast<float>(kMarkerSize * kMarkerSize) *
    kMaxErroneousBitsInBorderRate);
constexpr float kErrorCorrectionRate = 0.6f;

struct GpuRun {
    int start;
    int end;
};

struct GpuRawStorage {
    float corners[8];
    float perimeter;
    int window;
};

struct GpuCandidate {
    float corners[8];
    float perimeter;
    int close_count;
    float close_corners[kMaxCloseContours][8];
    int parent;
    int depth;
    int id;
    int rotated;
    unsigned char valid;
    unsigned char was;
    unsigned char processed;
    unsigned char selected;
    int refine_win;
    int window;
    int close_windows[kMaxCloseContours];
};

struct GpuAccepted {
    int id;
    float corners[8];
    int refine_win;
};

struct GpuRdpSlice {
    int start;
    int end;
};

struct GpuControl {
    int overflow;
    int status;
    int raw_count;
    int comp_count;
    int active_count;
    int pool_used;
    int selected_count;
    int accepted_count;
    int max_depth;
    int active;
    int identify_counter;
    int identify_done;
    int identify_depth;
    int pad[3];
};

struct GpuWorkLayout {
    int max_width;
    int max_height;
    int max_runs_per_row;
    int max_runs;
    int max_trace_points;
    size_t max_pixels;
    size_t off_integral;
    size_t off_thresh;
    size_t off_thresh1;
    size_t mask_stride;
    int mask_count;
    size_t off_row_counts;
    size_t off_runs;
    size_t off_parent;
    size_t off_root_key;
    size_t off_seeds;
    size_t off_comp_len;
    size_t off_comp_bbox;
    size_t off_comp_pool_off;
    size_t off_contour_list;
    size_t off_trace_scratch;
    size_t off_raw;
    size_t off_trees;
    size_t off_trees_tmp;
    size_t off_gid;
    size_t off_group_next;
    size_t off_group_head;
    size_t off_group_tail;
    size_t off_group_size;
    size_t off_sel_flag;
    size_t off_group_members;
    size_t off_group_offsets;
    size_t off_selected;
    size_t off_valid;
    size_t off_accepted;
    size_t off_conflict_count;
    size_t off_conflict_list;
    size_t off_control;
    size_t total_bytes;
};

struct MarkerHeader {
    uint32_t magic;
    int32_t status;
    int32_t overflow;
    int32_t count;
    int32_t width;
    int32_t height;
    float scale;
    int32_t reserved[9];
};

static_assert(sizeof(MarkerHeader) == kMarkerHeaderBytes, "marker header size");
static_assert(sizeof(GpuAccepted) == kMarkerEntryBytes, "marker entry size");

static size_t gpu_align(size_t value, size_t alignment = 256)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

static void build_work_layout(
    GpuWorkLayout *layout,
    int max_width,
    int max_height,
    int mask_count)
{
    std::memset(layout, 0, sizeof(*layout));
    layout->max_width = max_width;
    layout->max_height = max_height;
    const size_t max_pixels =
        static_cast<size_t>(max_width) * static_cast<size_t>(max_height);
    layout->max_pixels = max_pixels;
    const int max_runs_per_row = (max_width + 1) / 2 + 1;
    const int max_runs = max_runs_per_row * max_height;
    layout->max_runs_per_row = max_runs_per_row;
    layout->max_runs = max_runs;
    size_t cursor = 0;
    auto add = [&](size_t bytes) {
        cursor = gpu_align(cursor);
        size_t offset = cursor;
        cursor += bytes;
        return offset;
    };
    layout->off_integral = add(
        static_cast<size_t>(max_width + 1) *
        static_cast<size_t>(max_height + 1) * sizeof(unsigned int));
    const size_t max_words = (static_cast<size_t>(max_width) + 31u) / 32u;
    const size_t padded_height =
        ((static_cast<size_t>(max_height) + 31u) / 32u) * 32u;
    /* Tiled mask layout gets one guard word column on each side and one
     * guard tile row above/below so contour tracing can index neighbors
     * without per-load bounds handling.  Guard cells stay zero. */
    const size_t mask_bytes =
        (max_words + 2u) * (padded_height + 64u) * sizeof(unsigned int);
    if (mask_count < 2) {
        mask_count = 2;
    }
    layout->mask_stride = gpu_align(mask_bytes);
    layout->mask_count = mask_count;
    layout->off_thresh = add(
        layout->mask_stride * static_cast<size_t>(mask_count));
    layout->off_thresh1 = layout->off_thresh + layout->mask_stride;
    layout->off_row_counts =
        add(static_cast<size_t>(max_height) * sizeof(int));
    layout->off_runs =
        add(static_cast<size_t>(max_runs) * sizeof(GpuRun));
    layout->off_parent =
        add(static_cast<size_t>(max_runs) * sizeof(int));
    layout->off_root_key =
        add(static_cast<size_t>(max_runs) * sizeof(int));
    layout->off_seeds =
        add(static_cast<size_t>(kMaxMarkerComponents) * sizeof(unsigned int));
    layout->off_comp_len =
        add(static_cast<size_t>(kMaxMarkerComponents) * sizeof(int));
    layout->off_comp_bbox =
        add(static_cast<size_t>(kMaxMarkerComponents) * 4 * sizeof(int));
    layout->off_comp_pool_off =
        add(static_cast<size_t>(kMaxMarkerComponents) * sizeof(int));
    layout->off_contour_list =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    const int max_trace_points = static_cast<int>(
        kMaxMarkerPerimeterRate *
        static_cast<double>(max_width > max_height ? max_width : max_height)) + 2;
    layout->max_trace_points = max_trace_points;
    layout->off_trace_scratch = add(
        static_cast<size_t>(kMarkerTraceWarps) *
        static_cast<size_t>(max_trace_points) * sizeof(unsigned int));
    layout->off_raw =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(GpuRawStorage));
    layout->off_trees =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(GpuCandidate));
    layout->off_trees_tmp =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(GpuCandidate));
    layout->off_gid =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_group_next =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_group_head =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_group_tail =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_group_size =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_sel_flag =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(unsigned char));
    layout->off_group_members =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_group_offsets =
        add(static_cast<size_t>(kMaxMarkerCandidates + 1) * sizeof(int));
    layout->off_selected =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_valid =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_accepted =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(GpuAccepted));
    layout->off_conflict_count =
        add(static_cast<size_t>(kMaxMarkerCandidates) * sizeof(int));
    layout->off_conflict_list =
        add(static_cast<size_t>(kMaxMarkerCandidates) *
            static_cast<size_t>(kMaxMarkerCandidates) * sizeof(unsigned short));
    layout->off_control = add(sizeof(GpuControl));
    layout->total_bytes = gpu_align(cursor);
}

/* OpenCV's adaptive threshold window has to grow with the apparent marker
 * module size.  OpenCV's fixed 3..23 px sweep covers ordinary 1080p framing,
 * but at 4K/8K (or a narrow lens) the same physical marker spans hundreds of
 * pixels at close range.  Derive a small geometric window ladder from the
 * largest marker's physical size, the camera focal length and the 0.5 m near
 * limit, while keeping the original 3 and 23 px passes for exact OpenCV
 * parity on ordinary frames. */
static std::vector<int> compute_marker_windows(
    int width,
    int height,
    double marker_size_m,
    double horizontal_fov_deg,
    double focal_length_px)
{
    std::vector<int> windows;
    windows.push_back(3);
    windows.push_back(23);
    if (width < 16 || height < 16 || !(marker_size_m > 0.0)) {
        return windows;
    }
    double fx = focal_length_px;
    if (!(fx > 0.0)) {
        double fov = horizontal_fov_deg;
        if (!(fov >= 10.0 && fov <= 150.0)) {
            fov = 60.0;
        }
        const double half = fov * 0.5 * 3.14159265358979323846 / 180.0;
        fx = 0.5 * static_cast<double>(width) / std::tan(half);
    }
    const int module_cells = kMarkerSize + 2 * kMarkerBorderBits;
    const double module_max_px =
        marker_size_m * fx / 0.5 / static_cast<double>(module_cells);
    const double target = 0.35 * module_max_px;
    const int min_dim = width < height ? width : height;
    int cap = min_dim > 1 ? (min_dim - 1) : 1;
    if (cap > 1023) {
        cap = 1023;
    }
    if ((cap & 1) == 0) {
        cap -= 1;
    }
    int current = 23;
    while (static_cast<double>(current) < target &&
           windows.size() < 8) {
        long long next = static_cast<long long>(current) * 3;
        if (next > cap) {
            next = cap;
        }
        if ((next & 1) == 0) {
            next -= 1;
        }
        if (next <= current) {
            break;
        }
        windows.push_back(static_cast<int>(next));
        current = static_cast<int>(next);
    }
    return windows;
}

__device__ __constant__ unsigned short kDict3x3Table[15][4] = {
    {223, 505, 502, 319},
    {18, 24, 144, 48},
    {469, 373, 343, 349},
    {472, 436, 55, 91},
    {178, 58, 154, 184},
    {275, 92, 401, 116},
    {67, 328, 388, 37},
    {301, 199, 361, 454},
    {251, 506, 446, 191},
    {499, 382, 415, 253},
    {160, 34, 10, 136},
    {412, 181, 115, 346},
    {169, 226, 298, 142},
    {77, 449, 356, 263},
    {203, 488, 422, 47},
};

__device__ __forceinline__ const unsigned short *dict3x3_table()
{
    return &kDict3x3Table[0][0];
}

__device__ __forceinline__ uint32_t pack_point(int x, int y)
{
    return (static_cast<uint32_t>(x) & 0xFFFFu) |
        ((static_cast<uint32_t>(y) & 0xFFFFu) << 16);
}

__device__ __forceinline__ int unpack_x(uint32_t p)
{
    return static_cast<int>(p & 0xFFFFu);
}

__device__ __forceinline__ int unpack_y(uint32_t p)
{
    return static_cast<int>((p >> 16) & 0xFFFFu);
}

__device__ __constant__ int kCodeDx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
__device__ __constant__ int kCodeDy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

struct BitRowRegWindow {
    const unsigned int *bits;
    int stride;
    int base_y;
    int word_x;
    int bit;
    int rb0;
    int rb1;
    int rb2;
    unsigned int l0;
    unsigned int l1;
    unsigned int l2;
    unsigned int h0;
    unsigned int h1;
    unsigned int h2;

    __device__ __forceinline__ int floor_word(int value) const
    {
        return value >= 0 ? (value >> 5) : -(((-value) + 31) >> 5);
    }

    __device__ __forceinline__ int row_offset(int y) const
    {
        return (((y >> 5) + 1) * stride) + (y & 31);
    }

    __device__ __forceinline__ unsigned int load_word(int rb, int w) const
    {
        return bits[rb + ((w + 1) << 5)];
    }

    __device__ __forceinline__ void init(
        const unsigned int *src,
        int w,
        int h,
        int word_count,
        int cx,
        int cy)
    {
        (void)w;
        (void)h;
        bits = src;
        stride = (word_count + 2) << 5;
        base_y = cy;
        rb0 = row_offset(cy - 1);
        rb1 = row_offset(cy);
        rb2 = row_offset(cy + 1);
        word_x = floor_word(cx - 1);
        bit = (cx - 1) - (word_x << 5);
        l0 = load_word(rb0, word_x);
        h0 = load_word(rb0, word_x + 1);
        l1 = load_word(rb1, word_x);
        h1 = load_word(rb1, word_x + 1);
        l2 = load_word(rb2, word_x);
        h2 = load_word(rb2, word_x + 1);
    }

    __device__ __forceinline__ unsigned int neighbors() const
    {
        const unsigned int t0 =
            __funnelshift_r(l0, h0, bit) & 7u;
        const unsigned int t1 =
            __funnelshift_r(l1, h1, bit) & 7u;
        const unsigned int t2 =
            __funnelshift_r(l2, h2, bit) & 7u;
        return (t2 << 5) | ((t1 & 1u) << 4) | (t1 >> 2) |
            (__brev(t0) >> 28);
    }

    __device__ __forceinline__ void move(int cx, int cy)
    {
        const int nword = floor_word(cx - 1);
        const int nbit = (cx - 1) - (nword << 5);
        if (nword != word_x) {
            if (cy != base_y) {
                if (cy > base_y) {
                    rb0 = rb1;
                    rb1 = rb2;
                    rb2 = row_offset(cy + 1);
                } else {
                    rb2 = rb1;
                    rb1 = rb0;
                    rb0 = row_offset(cy - 1);
                }
                base_y = cy;
            }
            word_x = nword;
            bit = nbit;
            l0 = load_word(rb0, nword);
            h0 = load_word(rb0, nword + 1);
            l1 = load_word(rb1, nword);
            h1 = load_word(rb1, nword + 1);
            l2 = load_word(rb2, nword);
            h2 = load_word(rb2, nword + 1);
            return;
        }
        bit = nbit;
        if (cy == base_y) {
            return;
        }
        if (cy > base_y) {
            rb0 = rb1;
            rb1 = rb2;
            rb2 = row_offset(cy + 1);
            l0 = l1;
            l1 = l2;
            l2 = load_word(rb2, word_x);
            h0 = h1;
            h1 = h2;
            h2 = load_word(rb2, word_x + 1);
        } else {
            rb2 = rb1;
            rb1 = rb0;
            rb0 = row_offset(cy - 1);
            l2 = l1;
            l1 = l0;
            l0 = load_word(rb0, word_x);
            h2 = h1;
            h1 = h0;
            h0 = load_word(rb0, word_x + 1);
        }
        base_y = cy;
    }
};

template <bool STORE>
__device__ __forceinline__ int trace_component_contour(
    const unsigned int *bits,
    int width,
    int height,
    int words,
    int start_x,
    int start_y,
    bool is_hole,
    uint32_t *out,
    int max_points,
    int max_steps)
{
    (void)width;
    (void)height;
    const int stride = (words + 2) << 5;
    auto row_offset = [stride](int y) {
        return (((y >> 5) + 1) * stride) + (y & 31);
    };
    /* Read the 3x3 neighbourhood directly from the tiled bitmask.  The
     * rows of a 32-row tile are contiguous within each 32-bit word column,
     * so all six loads normally hit two L1 lines (the current and next word
     * column) even when tracing a diagonal boundary.  This avoids the long
     * dependent branch/reload chain of the incremental row-window update. */
    auto neighbor_mask = [&](int x, int y) -> unsigned int {
        int wx = (x - 1) >= 0
            ? ((x - 1) >> 5)
            : -(((-(x - 1)) + 31) >> 5);
        const int bit = (x - 1) - (wx << 5);
        const int col = (wx + 1) << 5;
        const int rb0 = row_offset(y - 1);
        const int rb1 = row_offset(y);
        const int rb2 = row_offset(y + 1);
        const unsigned int l0 = bits[rb0 + col];
        const unsigned int h0 = bits[rb0 + col + 32];
        const unsigned int l1 = bits[rb1 + col];
        const unsigned int h1 = bits[rb1 + col + 32];
        const unsigned int l2 = bits[rb2 + col];
        const unsigned int h2 = bits[rb2 + col + 32];
        const unsigned int t0 =
            __funnelshift_r(l0, h0, bit) & 7u;
        const unsigned int t1 =
            __funnelshift_r(l1, h1, bit) & 7u;
        const unsigned int t2 =
            __funnelshift_r(l2, h2, bit) & 7u;
        return (t2 << 5) | ((t1 & 1u) << 4) | (t1 >> 2) |
            (__brev(t0) >> 28);
    };
    unsigned int mask = neighbor_mask(start_x, start_y);
    const int s_end = is_hole ? 0 : 4;
    int s = -1;
    int d = (s_end - 1) & 7;
    for (int k = 0; k < 7; ++k) {
        if ((mask & (1u << d)) != 0u) {
            s = d;
            break;
        }
        d = (d - 1) & 7;
    }
    if (s < 0) {
        if (STORE) {
            if (max_points <= 0) {
                return 1;
            }
            out[0] = pack_point(start_x, start_y);
        }
        return 1;
    }
    const int i1x = start_x + kCodeDx[s];
    const int i1y = start_y + kCodeDy[s];
    int x = start_x;
    int y = start_y;
    int len = 0;
    for (;;) {
        if (len > 0) {
            mask = neighbor_mask(x, y);
        }
        const int start_dir = (s + 1) & 7;
        const unsigned int rotated =
            (((mask << 8) | mask) >> start_dir) & 0xFFu;
        if (rotated != 0u) {
            s = (start_dir + __ffs(rotated) - 1) & 7;
        } else {
            s = 7;
        }
        ++len;
        if (max_steps > 0 && len > max_steps) {
            return len;
        }
        if (STORE) {
            if (len <= max_points) {
                out[len - 1] = pack_point(x, y);
            }
        }
        const int i4x = x + kCodeDx[s];
        const int i4y = y + kCodeDy[s];
        if (i4x == start_x && i4y == start_y && x == i1x && y == i1y) {
            break;
        }
        x = i4x;
        y = i4y;
        s = (s + 4) & 7;
    }
    return len;
}

__device__ __forceinline__ void warp_reduce_max_dist(
    float dist,
    int index,
    float *out_dist,
    int *out_index,
    int lane)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float od = __shfl_down_sync(0xffffffffu, dist, offset);
        const int oi = __shfl_down_sync(0xffffffffu, index, offset);
        if (oi >= 0 && (index < 0 || od > dist ||
                        (od == dist && oi < index))) {
            dist = od;
            index = oi;
        }
    }
    *out_dist = __shfl_sync(0xffffffffu, dist, 0);
    *out_index = __shfl_sync(0xffffffffu, index, 0);
    (void)lane;
}

__device__ int rdp_closed_points_warp(
    const uint32_t *src_contour,
    int count,
    float eps,
    uint32_t *dst_contour,
    int dst_cap,
    GpuRdpSlice *stack,
    int stack_cap,
    bool *aborted,
    int lane)
{
    if (count == 0) {
        return 0;
    }
    eps *= eps;
    int budget = count * 16 + 1024;
    int new_count = 0;
    int pos = 0;
    GpuRdpSlice slice{0, 0};
    GpuRdpSlice right_slice{0, 0};
    int start_x = -1000000;
    int start_y = -1000000;
    int end_x = 0;
    int end_y = 0;
    bool le_eps = false;
    int top = 0;
    const int init_iters = 3;

    right_slice.start = 0;
    for (int i = 0; i < init_iters; ++i) {
        pos = (pos + right_slice.start) % count;
        const int start_index = pos;
        start_x = unpack_x(src_contour[start_index]);
        start_y = unpack_y(src_contour[start_index]);
        const int npts = count - 1;
        if (budget < npts) {
            *aborted = true;
            return 0;
        }
        budget -= npts;
        float best_dist = 0.0f;
        int best_t = -1;
        for (int j = 1 + lane; j < count; j += 32) {
            int idx = start_index + j;
            if (idx >= count) {
                idx -= count;
            }
            const int pt_x = unpack_x(src_contour[idx]);
            const int pt_y = unpack_y(src_contour[idx]);
            const float dx = static_cast<float>(pt_x - start_x);
            const float dy = static_cast<float>(pt_y - start_y);
            const float dist = dx * dx + dy * dy;
            if (dist > best_dist) {
                best_dist = dist;
                best_t = j;
            }
        }
        float max_dist = 0.0f;
        int chosen = -1;
        warp_reduce_max_dist(best_dist, best_t, &max_dist, &chosen, lane);
        if (chosen >= 0) {
            right_slice.start = chosen;
        } else {
            max_dist = 0.0f;
        }
        le_eps = max_dist <= eps;
        pos = start_index;
    }

    if (!le_eps) {
        right_slice.end = slice.start = pos % count;
        slice.end = right_slice.start =
            (right_slice.start + slice.start) % count;
        if (top + 2 > stack_cap) {
            *aborted = true;
            return 0;
        }
        if (lane == 0) {
            stack[top] = right_slice;
            stack[top + 1] = slice;
        }
        top += 2;
        __syncwarp();
    } else {
        if (new_count >= dst_cap) {
            *aborted = true;
            return 0;
        }
        if (lane == 0) {
            dst_contour[new_count] = pack_point(start_x, start_y);
        }
        ++new_count;
    }

    while (top > 0) {
        --top;
        __syncwarp();
        const GpuRdpSlice popped = stack[top];
        slice.start = popped.start;
        slice.end = popped.end;
        end_x = unpack_x(src_contour[slice.end]);
        end_y = unpack_y(src_contour[slice.end]);
        pos = slice.start;
        start_x = unpack_x(src_contour[pos]);
        start_y = unpack_y(src_contour[pos]);
        if (++pos >= count) {
            pos = 0;
        }
        if (pos != slice.end) {
            const int arc = (slice.end - slice.start + count) % count;
            const int npts = arc == 0 ? count - 1 : arc - 1;
            if (budget < npts) {
                *aborted = true;
                return 0;
            }
            budget -= npts;
            const float dx = static_cast<float>(end_x - start_x);
            const float dy = static_cast<float>(end_y - start_y);
            const float segment_len_2 = dx * dx + dy * dy;
            float best_dist = 0.0f;
            int best_t = -1;
            for (int j = 1 + lane; j <= npts; j += 32) {
                int idx = slice.start + j;
                if (idx >= count) {
                    idx -= count;
                }
                const int pt_x = unpack_x(src_contour[idx]);
                const int pt_y = unpack_y(src_contour[idx]);
                const float projection =
                    static_cast<float>(pt_x - start_x) * dx +
                    static_cast<float>(pt_y - start_y) * dy;
                float dist_2;
                if (projection < 0.0f) {
                    const float px = static_cast<float>(pt_x - start_x);
                    const float py = static_cast<float>(pt_y - start_y);
                    dist_2 = (px * px + py * py) * segment_len_2;
                } else if (projection > segment_len_2) {
                    const float px = static_cast<float>(pt_x - end_x);
                    const float py = static_cast<float>(pt_y - end_y);
                    dist_2 = (px * px + py * py) * segment_len_2;
                } else {
                    const float dist =
                        static_cast<float>(pt_y - start_y) * dx -
                        static_cast<float>(pt_x - start_x) * dy;
                    dist_2 = dist * dist;
                }
                if (dist_2 > best_dist) {
                    best_dist = dist_2;
                    best_t = j;
                }
            }
            float max_dist_2 = 0.0f;
            int chosen = -1;
            warp_reduce_max_dist(
                best_dist, best_t, &max_dist_2, &chosen, lane);
            if (chosen >= 0) {
                int idx = slice.start + chosen;
                if (idx >= count) {
                    idx -= count;
                }
                right_slice.start = idx;
            }
            le_eps = !(max_dist_2 > eps * segment_len_2);
        } else {
            le_eps = true;
            start_x = unpack_x(src_contour[slice.start]);
            start_y = unpack_y(src_contour[slice.start]);
        }
        if (le_eps) {
            if (new_count >= dst_cap) {
                *aborted = true;
                return 0;
            }
            if (lane == 0) {
                dst_contour[new_count] = pack_point(start_x, start_y);
            }
            ++new_count;
        } else {
            right_slice.end = slice.end;
            slice.end = right_slice.start;
            if (top + 2 > stack_cap) {
                *aborted = true;
                return 0;
            }
            if (lane == 0) {
                stack[top] = right_slice;
                stack[top + 1] = slice;
            }
            top += 2;
            __syncwarp();
        }
    }

    int out_count = new_count;
    if (lane == 0) {
        count = new_count;
        pos = count > 0 ? count - 1 : 0;
        if (count == 0) {
            out_count = 0;
        } else {
            int sx = unpack_x(dst_contour[pos]);
            int sy = unpack_y(dst_contour[pos]);
            if (++pos >= count) {
                pos = 0;
            }
            int wpos = pos;
            int px = unpack_x(dst_contour[pos]);
            int py = unpack_y(dst_contour[pos]);
            if (++pos >= count) {
                pos = 0;
            }
            for (int i = 0; i < count && out_count > 2; ++i) {
                const int ex = unpack_x(dst_contour[pos]);
                const int ey = unpack_y(dst_contour[pos]);
                if (++pos >= count) {
                    pos = 0;
                }
                const float dx = static_cast<float>(ex - sx);
                const float dy = static_cast<float>(ey - sy);
                const float dist = fabsf(
                    static_cast<float>(px - sx) * dy -
                    static_cast<float>(py - sy) * dx);
                const float successive_inner_product =
                    static_cast<float>(px - sx) * static_cast<float>(ex - px) +
                    static_cast<float>(py - sy) * static_cast<float>(ey - py);
                if (dist * dist <= 0.5f * eps * (dx * dx + dy * dy) &&
                    (dx != 0.0f || dy != 0.0f) &&
                    successive_inner_product >= 0.0f) {
                    --out_count;
                    sx = ex;
                    sy = ey;
                    dst_contour[wpos] = pack_point(sx, sy);
                    if (++wpos >= count) {
                        wpos = 0;
                    }
                    px = unpack_x(dst_contour[pos]);
                    py = unpack_y(dst_contour[pos]);
                    if (++pos >= count) {
                        pos = 0;
                    }
                    ++i;
                    continue;
                }
                dst_contour[wpos] = pack_point(px, py);
                sx = px;
                sy = py;
                if (++wpos >= count) {
                    wpos = 0;
                }
                px = ex;
                py = ey;
            }
        }
    }
    __syncwarp();
    out_count = __shfl_sync(0xffffffffu, out_count, 0);
    return out_count;
}

__device__ bool contour_is_convex4(const int xs[4], const int ys[4])
{
    int prev_x = xs[2];
    int prev_y = ys[2];
    int cur_x = xs[3];
    int cur_y = ys[3];
    int dx0 = cur_x - prev_x;
    int dy0 = cur_y - prev_y;
    int orientation = 0;
    for (int i = 0; i < 4; ++i) {
        prev_x = cur_x;
        prev_y = cur_y;
        cur_x = xs[i];
        cur_y = ys[i];
        const long long dx = cur_x - prev_x;
        const long long dy = cur_y - prev_y;
        const long long dxdy0 = dx * dy0;
        const long long dydx0 = dy * dx0;
        orientation |=
            (dydx0 > dxdy0) ? 1 : ((dydx0 < dxdy0) ? 2 : 3);
        if (orientation == 3) {
            return false;
        }
        dx0 = static_cast<int>(dx);
        dy0 = static_cast<int>(dy);
    }
    return true;
}

__device__ int point_in_quad_float(const float *quad, float px, float py)
{
    float v0x = quad[6];
    float v0y = quad[7];
    int counter = 0;
    for (int i = 0; i < 4; ++i) {
        const float vx = quad[i * 2];
        const float vy = quad[i * 2 + 1];
        if ((v0y <= py && vy <= py) || (v0y > py && vy > py) ||
            (v0x < px && vx < px)) {
            if (py == vy && (px == vx || (py == v0y &&
                ((v0x <= px && px <= vx) || (vx <= px && px <= v0x))))) {
                return 0;
            }
            v0x = vx;
            v0y = vy;
            continue;
        }
        double dist = static_cast<double>(py - v0y) *
                static_cast<double>(vx - v0x) -
            static_cast<double>(px - v0x) * static_cast<double>(vy - v0y);
        if (dist == 0.0) {
            return 0;
        }
        if (vy < v0y) {
            dist = -dist;
        }
        counter += dist > 0.0;
        v0x = vx;
        v0y = vy;
    }
    return (counter & 1) ? 1 : -1;
}

__device__ bool marker_inside_marker(const float *inner, const float *outer)
{
    for (int i = 0; i < 4; ++i) {
        if (point_in_quad_float(outer, inner[i * 2], inner[i * 2 + 1]) < 0) {
            return false;
        }
    }
    return true;
}

__device__ float average_distance(const float *a, const float *b)
{
    float min_dist_sq = FLT_MAX;
    for (int fc = 0; fc < 4; ++fc) {
        float dist_sq = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const int mod_c = (c + fc) & 3;
            const float dx = a[mod_c * 2] - b[c * 2];
            const float dy = a[mod_c * 2 + 1] - b[c * 2 + 1];
            dist_sq += dx * dx + dy * dy;
        }
        dist_sq /= 4.0f;
        min_dist_sq = dist_sq < min_dist_sq ? dist_sq : min_dist_sq;
    }
    return sqrtf(min_dist_sq);
}

__device__ float average_module_size(const float *corners)
{
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        const float dx = corners[i * 2] - corners[j * 2];
        const float dy = corners[i * 2 + 1] - corners[j * 2 + 1];
        total += sqrtf(dx * dx + dy * dy);
    }
    return total / 20.0f;
}

/* The original 3..23 px windows keep OpenCV's exact behavior even for
 * small/distant markers, where the local window is intentionally larger than
 * the marker.  Extra adaptive windows beyond 23 px exist for large
 * close-range markers, though a large window can also help a distant marker
 * under sensor noise.  Reject only contours whose side is more than 3x
 * smaller than the adaptive window (for example a tiny false square next to
 * a high-contrast board); the marker side is five average modules. */
__device__ __forceinline__ bool marker_window_fits_candidate(
    const float *corners,
    int window_px,
    int adaptive)
{
    if (adaptive == 0 || window_px <= 23) {
        return true;
    }
    return average_module_size(corners) * 15.0f >=
        static_cast<float>(window_px);
}

__device__ float corners_perimeter(const float *corners)
{
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        const float dx = corners[i * 2] - corners[j * 2];
        const float dy = corners[i * 2 + 1] - corners[j * 2 + 1];
        total += sqrtf(dx * dx + dy * dy);
    }
    return total;
}

/* ------------------------------------------------------------------ */
/* GPU marker detector kernels                                         */
/* ------------------------------------------------------------------ */

template <typename T>
__device__ __forceinline__ T *marker_work(unsigned char *work, size_t offset)
{
    return reinterpret_cast<T *>(work + offset);
}

__device__ __forceinline__ bool marker_retry_gated(
    int gated,
    const GpuControl *control)
{
    return gated != 0 && control->active == 0;
}

__global__ __launch_bounds__(kBlockSize) void marker_integral_row_kernel(
    const unsigned char *__restrict__ gray,
    int width,
    int height,
    unsigned int *__restrict__ integral,
    int gated,
    const GpuControl *control)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    constexpr int kWarps = kBlockSize / 32;
    const int y = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (y >= height) {
        return;
    }
    const int stride = width + 1;
    if (y == 0) {
        for (int idx = lane; idx <= width; idx += 32) {
            integral[idx] = 0;
        }
    }
    const unsigned char *row = gray + static_cast<size_t>(y) * width;
    unsigned int *out = integral + static_cast<size_t>(y + 1) * stride;
    if (lane == 0) {
        out[0] = 0;
    }
    unsigned int running = 0;
    for (int base = 0; base < width; base += 32) {
        const int idx = base + lane;
        const unsigned int value = idx < width ? row[idx] : 0u;
        unsigned int scan = value;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const unsigned int other =
                __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) {
                scan += other;
            }
        }
        if (idx < width) {
            out[idx + 1] = running + scan;
        }
        running += __shfl_sync(0xffffffffu, scan, 31);
    }
}

__device__ __forceinline__ unsigned int marker_row_hsum(
    const unsigned char *__restrict__ gray,
    const unsigned int *__restrict__ integral,
    int width,
    int stride,
    int row,
    int left,
    int right,
    int left_extra,
    int right_extra)
{
    const unsigned int *prefix =
        integral + static_cast<size_t>(row + 1) * stride;
    unsigned int sum = prefix[right + 1] - prefix[left];
    const unsigned char *src = gray + static_cast<size_t>(row) * width;
    sum += static_cast<unsigned int>(left_extra) * src[0];
    sum += static_cast<unsigned int>(right_extra) * src[width - 1];
    return sum;
}

__global__ __launch_bounds__(kBlockSize) void marker_threshold_bits_kernel(
    const unsigned char *__restrict__ gray,
    const unsigned int *__restrict__ integral,
    unsigned int *__restrict__ mask0,
    unsigned int *__restrict__ mask1,
    int width,
    int height,
    int gated,
    const GpuControl *control)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int words = (width + 31) >> 5;
    constexpr int kWarps = kBlockSize / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int wx = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (wx >= words) {
        return;
    }
    const int mask_stride = (words + 2) << 5;
    const int tile = static_cast<int>(blockIdx.y);
    const int tiles = static_cast<int>(gridDim.y);
    const int y_begin = (height * tile) / tiles;
    const int y_end = (height * (tile + 1)) / tiles;
    if (y_begin >= y_end) {
        return;
    }
    const int x = wx * 32 + lane;
    const bool valid = x < width;
    const int xc = valid ? x : 0;
    const int stride = width + 1;

    constexpr int kR0 = 1;
    constexpr int kR1 = 11;
    const int left0 = xc > kR0 ? xc - kR0 : 0;
    const int right0 = xc + kR0 < width ? xc + kR0 : width - 1;
    const int lext0 = left0 - (xc - kR0);
    const int rext0 = (xc + kR0) - right0;
    const int left1 = xc > kR1 ? xc - kR1 : 0;
    const int right1 = xc + kR1 < width ? xc + kR1 : width - 1;
    const int lext1 = left1 - (xc - kR1);
    const int rext1 = (xc + kR1) - right1;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ unsigned int ring1[23 * kBlockSize];

    auto hsum0 = [&](int row) {
        return marker_row_hsum(
            gray, integral, width, stride, row,
            left0, right0, lext0, rext0);
    };
    auto hsum1 = [&](int row) {
        return marker_row_hsum(
            gray, integral, width, stride, row,
            left1, right1, lext1, rext1);
    };
    auto clamp_row = [&](int row) {
        if (row < 0) {
            return 0;
        }
        if (row >= height) {
            return height - 1;
        }
        return row;
    };

    const unsigned int r0a = hsum0(clamp_row(y_begin - 1));
    const unsigned int r0b = hsum0(clamp_row(y_begin));
    const unsigned int r0c = hsum0(clamp_row(y_begin + 1));
    unsigned int sum0 = r0a + r0b + r0c;
    unsigned int sum1 = 0;
    #pragma unroll
    for (int k = 0; k < 23; ++k) {
        const int yy = clamp_row(y_begin + k - kR1);
        const unsigned int hv = hsum1(yy);
        ring1[k * kBlockSize + tid] = hv;
        sum1 += hv;
    }
    int head = 0;
    unsigned int prev0 = r0a;
    unsigned int mid0 = r0b;
    unsigned int last0 = r0c;

    const unsigned char *gray_col = gray + xc;
    for (int y = y_begin; y < y_end; ++y) {
        if (y > y_begin) {
            const int in0 = clamp_row(y + kR0);
            const unsigned int new0 = hsum0(in0);
            sum0 += new0 - prev0;
            prev0 = mid0;
            mid0 = last0;
            last0 = new0;
            const int in1 = clamp_row(y + kR1);
            const unsigned int new1 = hsum1(in1);
            const unsigned int old1 = ring1[head * kBlockSize + tid];
            sum1 += new1 - old1;
            ring1[head * kBlockSize + tid] = new1;
            head = head + 1;
            if (head == 23) {
                head = 0;
            }
        }
        const int mean0 =
            static_cast<int>((sum0 + 4u) / 9u);
        const int mean1 =
            static_cast<int>((sum1 + 264u) / 529u);
        const int value = valid
            ? static_cast<int>(gray_col[static_cast<size_t>(y) * width])
            : 0;
        const bool dark0 = valid && (value - mean0 <= -kAdaptiveConstant);
        const bool dark1 = valid && (value - mean1 <= -kAdaptiveConstant);
        const unsigned int word0 =
            __ballot_sync(0xffffffffu, dark0);
        const unsigned int word1 =
            __ballot_sync(0xffffffffu, dark1);
        if (lane == 0) {
            const size_t index =
                static_cast<size_t>((y >> 5) + 1) * mask_stride +
                (static_cast<size_t>(wx) + 1u) * 32u +
                static_cast<size_t>(y & 31);
            mask0[index] = word0;
            mask1[index] = word1;
        }
    }
}

__global__ __launch_bounds__(kBlockSize) void marker_threshold_bits_window_kernel(
    const unsigned char *__restrict__ gray,
    const unsigned int *__restrict__ integral,
    unsigned int *__restrict__ mask,
    int width,
    int height,
    int radius,
    int gated,
    const GpuControl *control)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int words = (width + 31) >> 5;
    constexpr int kWarps = kBlockSize / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int wx = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (wx >= words) {
        return;
    }
    const int mask_stride = (words + 2) << 5;
    const int tile = static_cast<int>(blockIdx.y);
    const int tiles = static_cast<int>(gridDim.y);
    const int y_begin = (height * tile) / tiles;
    const int y_end = (height * (tile + 1)) / tiles;
    if (y_begin >= y_end) {
        return;
    }
    const int x = wx * 32 + lane;
    const bool valid = x < width;
    const int xc = valid ? x : 0;
    const int stride = width + 1;
    const int left = xc > radius ? xc - radius : 0;
    const int right = xc + radius < width ? xc + radius : width - 1;
    const int lext = left - (xc - radius);
    const int rext = (xc + radius) - right;
    auto hsum = [&](int row) {
        return marker_row_hsum(
            gray, integral, width, stride, row,
            left, right, lext, rext);
    };
    auto clamp_row = [&](int row) {
        if (row < 0) {
            return 0;
        }
        if (row >= height) {
            return height - 1;
        }
        return row;
    };
    const unsigned int side = static_cast<unsigned int>(2 * radius + 1);
    const unsigned int area = side * side;
    const unsigned int bias = area / 2u;
    unsigned int sum = 0;
    for (int k = -radius; k <= radius; ++k) {
        sum += hsum(clamp_row(y_begin + k));
    }
    const unsigned char *gray_col = gray + xc;
    for (int y = y_begin; y < y_end; ++y) {
        if (y > y_begin) {
            const unsigned int entering = hsum(clamp_row(y + radius));
            const unsigned int leaving = hsum(clamp_row(y - radius - 1));
            sum = sum + entering - leaving;
        }
        const int mean = static_cast<int>((sum + bias) / area);
        const int value = valid
            ? static_cast<int>(gray_col[static_cast<size_t>(y) * width])
            : 0;
        const bool dark = valid && (value - mean <= -kAdaptiveConstant);
        const unsigned int word = __ballot_sync(0xffffffffu, dark);
        if (lane == 0) {
            const size_t index =
                static_cast<size_t>((y >> 5) + 1) * mask_stride +
                (static_cast<size_t>(wx) + 1u) * 32u +
                static_cast<size_t>(y & 31);
            mask[index] = word;
        }
    }
}

template <bool INVERT>
__global__ void marker_runs_kernel(
    const unsigned int *__restrict__ bits,
    int width,
    int height,
    int words,
    int max_runs_per_row,
    GpuRun *__restrict__ runs,
    int *__restrict__ row_counts,
    int *__restrict__ parent,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        control->comp_count = 0;
        control->active_count = 0;
    }
    for (int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         y < height;
         y += static_cast<int>(gridDim.x * blockDim.x)) {
        GpuRun *out =
            runs + static_cast<size_t>(y) * max_runs_per_row;
        int *par = parent + static_cast<size_t>(y) * max_runs_per_row;
        const size_t slot_base =
            static_cast<size_t>(y) * max_runs_per_row;
        const size_t cols = static_cast<size_t>(words + 2);
        const size_t tile_row =
            static_cast<size_t>((y >> 5) + 1) * cols * 32u;
        const size_t tile_lane = static_cast<size_t>(y & 31);
        int count = 0;
        auto emit = [&](int start, int end) {
            out[count] = GpuRun{start, end};
            par[count] = static_cast<int>(slot_base + count);
            ++count;
        };
        int open_start = -1;
        for (int w = 0; w < words; ++w) {
            const unsigned int raw =
                bits[tile_row + (static_cast<size_t>(w) + 1u) * 32u +
                     tile_lane];
            const int valid_bits = min(32, width - (w << 5));
            const unsigned int valid_mask = valid_bits == 32
                ? 0xFFFFFFFFu
                : ((1u << valid_bits) - 1u);
            unsigned int m = INVERT
                ? (~raw & valid_mask)
                : (raw & valid_mask);
            const int base = w << 5;
            if (open_start >= 0) {
                const unsigned int inv = ~m;
                if (inv == 0u) {
                    continue;
                }
                const int z = __ffs(inv) - 1;
                emit(open_start, base + z - 1);
                open_start = -1;
                if (z >= 31) {
                    m = 0u;
                } else {
                    m &= ~((1u << (z + 1)) - 1u);
                }
            }
            while (m != 0u) {
                const int s = __ffs(m) - 1;
                const unsigned int shifted = m >> s;
                const unsigned int invs = ~shifted;
                const int trailing = invs == 0u
                    ? (32 - s)
                    : (__ffs(invs) - 1);
                const int run_start = base + s;
                if (s + trailing >= 32) {
                    open_start = run_start;
                    m = 0u;
                } else {
                    emit(run_start, base + s + trailing - 1);
                    const int clear = s + trailing + 1;
                    if (clear >= 32) {
                        m = 0u;
                    } else {
                        m &= ~((1u << clear) - 1u);
                    }
                }
            }
        }
        if (open_start >= 0) {
            emit(open_start, width - 1);
        }
        row_counts[y] = count;
    }
}

__device__ __forceinline__ int uf_find_root(int *parent, int x)
{
    int root = x;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[x] != root) {
        const int next = parent[x];
        parent[x] = root;
        x = next;
    }
    return root;
}

__device__ __forceinline__ int uf_find_root_nc(const int *parent, int x)
{
    while (parent[x] != x) {
        x = parent[x];
    }
    return x;
}

__device__ __forceinline__ void uf_union(int *parent, int a, int b)
{
    while (true) {
        a = uf_find_root_nc(parent, a);
        b = uf_find_root_nc(parent, b);
        if (a == b) {
            return;
        }
        if (a > b) {
            const int tmp = a;
            a = b;
            b = tmp;
        }
        const int old = atomicCAS(parent + b, b, a);
        if (old == b) {
            return;
        }
    }
}

template <bool CONNECT8>
__global__ void marker_ccl_union_kernel(
    int width,
    int height,
    int max_runs_per_row,
    const int *__restrict__ row_counts,
    const GpuRun *__restrict__ runs,
    int *__restrict__ parent,
    int gated,
    const GpuControl *control)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int tolerance = CONNECT8 ? 1 : 0;
    for (int y = static_cast<int>(blockIdx.x) + 1; y < height;
         y += static_cast<int>(gridDim.x)) {
        const int nprev = row_counts[y - 1];
        const int ncur = row_counts[y];
        if (nprev == 0 || ncur == 0) {
            continue;
        }
        const GpuRun *prev =
            runs + static_cast<size_t>(y - 1) * max_runs_per_row;
        const GpuRun *cur =
            runs + static_cast<size_t>(y) * max_runs_per_row;
        const size_t prev_base =
            static_cast<size_t>(y - 1) * max_runs_per_row;
        const size_t cur_base =
            static_cast<size_t>(y) * max_runs_per_row;
        for (int j = static_cast<int>(threadIdx.x); j < ncur;
             j += static_cast<int>(blockDim.x)) {
            const int cur_start = cur[j].start;
            const int cur_end = cur[j].end;
            int lo = 0;
            int hi = nprev;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (prev[mid].end + tolerance < cur_start) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (int i = lo; i < nprev; ++i) {
                if (prev[i].start > cur_end + tolerance) {
                    break;
                }
                uf_union(
                    parent,
                    static_cast<int>(prev_base + i),
                    static_cast<int>(cur_base + j));
            }
        }
    }
}

__global__ void marker_ccl_roots_kernel(
    int width,
    int height,
    int max_runs_per_row,
    const int *__restrict__ row_counts,
    int *__restrict__ parent,
    int *__restrict__ root_key,
    unsigned int *__restrict__ seeds,
    int *__restrict__ comp_area,
    int *__restrict__ comp_bbox,
    GpuControl *control,
    int gated)
{
    (void)width;
    if (marker_retry_gated(gated, control)) {
        return;
    }
    for (int y = static_cast<int>(blockIdx.x); y < height;
         y += static_cast<int>(gridDim.x)) {
        const int n = row_counts[y];
        const size_t base = static_cast<size_t>(y) * max_runs_per_row;
        for (int k = static_cast<int>(threadIdx.x); k < n;
             k += static_cast<int>(blockDim.x)) {
            const int index = static_cast<int>(base + k);
            const int root = uf_find_root(parent, index);
            if (root != index) {
                continue;
            }
            const int id = atomicAdd(&control->comp_count, 1);
            if (id < kMaxMarkerComponents) {
                root_key[root] = id;
                seeds[id] = 0xFFFFFFFFu;
                comp_area[id] = 0;
                comp_bbox[id * 4 + 0] = 0x7FFFFFFF;
                comp_bbox[id * 4 + 1] = -1;
                comp_bbox[id * 4 + 2] = 0x7FFFFFFF;
                comp_bbox[id * 4 + 3] = -1;
            } else {
                root_key[root] = -1;
                control->overflow = 1;
            }
        }
    }
}

template <bool INVERT>
__global__ void marker_ccl_seeds_kernel(
    int width,
    int height,
    int max_runs_per_row,
    const int *__restrict__ row_counts,
    const GpuRun *__restrict__ runs,
    int *__restrict__ parent,
    const int *__restrict__ root_key,
    unsigned int *__restrict__ seeds,
    int *__restrict__ comp_area,
    int *__restrict__ comp_bbox,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    for (int y = static_cast<int>(blockIdx.x); y < height;
         y += static_cast<int>(gridDim.x)) {
        const int n = row_counts[y];
        const GpuRun *row_runs =
            runs + static_cast<size_t>(y) * max_runs_per_row;
        const size_t base = static_cast<size_t>(y) * max_runs_per_row;
        for (int k = static_cast<int>(threadIdx.x); k < n;
             k += static_cast<int>(blockDim.x)) {
            const int root =
                uf_find_root(parent, static_cast<int>(base + k));
            const int comp = root_key[root];
            if (comp < 0 || comp >= kMaxMarkerComponents) {
                continue;
            }
            const GpuRun run = row_runs[k];
            atomicAdd(&comp_area[comp], run.end - run.start + 1);
            int *bbox = comp_bbox + comp * 4;
            atomicMin(&bbox[0], run.start);
            atomicMax(&bbox[1], run.end);
            atomicMin(&bbox[2], y);
            atomicMax(&bbox[3], y);
            unsigned int key = 0;
            if (INVERT) {
                if (y == 0 || y == height - 1 ||
                    run.start == 0 || run.end == width - 1) {
                    key = 0;
                } else {
                    key = (static_cast<unsigned int>(y) << 16) |
                        static_cast<unsigned int>(run.start - 1);
                }
            } else {
                key = (static_cast<unsigned int>(y) << 16) |
                    static_cast<unsigned int>(run.start);
            }
            atomicMin(&seeds[comp], key);
        }
    }
}

template <bool INVERT>
__global__ void marker_contour_len_kernel(
    const unsigned int *__restrict__ bits,
    int width,
    int height,
    int words,
    const unsigned int *__restrict__ seeds,
    int *__restrict__ comp_len,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int max_perimeter = static_cast<int>(
        kMaxMarkerPerimeterRate *
        static_cast<double>(max(width, height)));
    const int limit = min(control->comp_count, kMaxMarkerComponents);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_global =
        static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps =
        (static_cast<int>(gridDim.x * blockDim.x)) >> 5;
    for (int comp = warp_global; comp < limit; comp += total_warps) {
        if (lane != 0) {
            continue;
        }
        const unsigned int seed = seeds[comp];
        if (seed == 0xFFFFFFFFu || (INVERT && seed == 0u)) {
            comp_len[comp] = 0;
            continue;
        }
        const int sx = static_cast<int>(seed & 0xFFFFu);
        const int sy = static_cast<int>((seed >> 16) & 0xFFFFu);
        const int len = trace_component_contour<false>(
            bits,
            width,
            height,
            words,
            sx,
            sy,
            INVERT,
            nullptr,
            0,
            max_perimeter);
        comp_len[comp] = len;
    }
}

template <bool INVERT>
__global__ void marker_pool_reserve_kernel(
    int width,
    int height,
    const unsigned int *__restrict__ seeds,
    const int *__restrict__ comp_len,
    int *__restrict__ comp_pool_off,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const unsigned int min_perimeter = static_cast<unsigned int>(
        kMinMarkerPerimeterRate * static_cast<double>(max(width, height)));
    const unsigned int max_perimeter = static_cast<unsigned int>(
        kMaxMarkerPerimeterRate * static_cast<double>(max(width, height)));
    const int limit = min(control->comp_count, kMaxMarkerComponents);
    for (int comp = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         comp < limit;
         comp += static_cast<int>(gridDim.x * blockDim.x)) {
        const unsigned int seed = seeds[comp];
        const int len = comp_len[comp];
        if (seed == 0xFFFFFFFFu || (INVERT && seed == 0u) ||
            len < 4 ||
            static_cast<unsigned int>(len) < min_perimeter ||
            static_cast<unsigned int>(len) > max_perimeter) {
            comp_pool_off[comp] = -1;
            continue;
        }
        const int offset = atomicAdd(&control->pool_used, len);
        if (offset + len > kContourPoolPoints) {
            comp_pool_off[comp] = -1;
            control->overflow = 1;
        } else {
            comp_pool_off[comp] = offset;
        }
    }
}

template <bool INVERT>
__global__ void marker_contour_trace_kernel(
    const unsigned int *__restrict__ bits,
    int width,
    int height,
    int words,
    const unsigned int *__restrict__ seeds,
    const int *__restrict__ comp_len,
    const int *__restrict__ comp_pool_off,
    unsigned int *__restrict__ contour_pool,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int limit = min(control->comp_count, kMaxMarkerComponents);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_global =
        static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps =
        (static_cast<int>(gridDim.x * blockDim.x)) >> 5;
    for (int comp = warp_global; comp < limit; comp += total_warps) {
        if (lane != 0) {
            continue;
        }
        const int offset = comp_pool_off[comp];
        if (offset < 0) {
            continue;
        }
        const unsigned int seed = seeds[comp];
        const int sx = static_cast<int>(seed & 0xFFFFu);
        const int sy = static_cast<int>((seed >> 16) & 0xFFFFu);
        const int len = comp_len[comp];
        trace_component_contour<true>(
            bits,
            width,
            height,
            words,
            sx,
            sy,
            INVERT,
            contour_pool + offset,
            len,
            len);
    }
}

template <bool INVERT>
__global__ void marker_components_to_raw_kernel(
    const unsigned int *__restrict__ bits,
    int width,
    int height,
    int words,
    const unsigned int *__restrict__ seeds,
    const int *__restrict__ comp_area,
    const int *__restrict__ comp_bbox,
    unsigned int *__restrict__ trace_scratch,
    int scratch_stride,
    GpuRawStorage *__restrict__ raw,
    GpuControl *control,
    int window_size,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    __shared__ uint32_t s_dst[kRdpWarpsPerBlock][kRdpLocalCap];
    __shared__ GpuRdpSlice s_stack[kRdpWarpsPerBlock][kRdpLocalStack];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_local = static_cast<int>(threadIdx.x) >> 5;
    const int warp_global = static_cast<int>(blockIdx.x) +
        warp_local * static_cast<int>(gridDim.x);
    const int total_warps =
        (static_cast<int>(gridDim.x * blockDim.x)) >> 5;
    const int limit = min(control->comp_count, kMaxMarkerComponents);
    const float max_dim = static_cast<float>(max(width, height));
    const int max_perimeter = static_cast<int>(
        kMaxMarkerPerimeterRate * static_cast<double>(max(width, height)));
    const int min_perimeter = static_cast<int>(
        kMinMarkerPerimeterRate * static_cast<double>(max(width, height)));
    unsigned int *scratch = trace_scratch +
        static_cast<size_t>(warp_global) * static_cast<size_t>(scratch_stride);
    for (int comp = warp_global; comp < limit; comp += total_warps) {
        const unsigned int seed = seeds[comp];
        if (seed == 0xFFFFFFFFu || (INVERT && seed == 0u)) {
            continue;
        }
        /* The traced outer boundary of an 8-connected pixel set of area A
         * cannot exceed 2*A+2 steps, even for one-pixel-thick shapes whose
         * contour walks both sides.  This cheap safe bound filters most
         * sensor-noise speckles before serial contour tracing. */
        if (comp_area[comp] * 2 + 2 < min_perimeter) {
            continue;
        }
        const int *bbox = comp_bbox + comp * 4;
        if (bbox[0] >= bbox[1] || bbox[2] >= bbox[3]) {
            continue;
        }
        int len = 0;
        if (lane == 0) {
            const int sx = static_cast<int>(seed & 0xFFFFu);
            const int sy = static_cast<int>((seed >> 16) & 0xFFFFu);
            len = trace_component_contour<true>(
                bits,
                width,
                height,
                words,
                sx,
                sy,
                INVERT,
                scratch,
                max_perimeter,
                max_perimeter);
        }
        __syncwarp();
        len = __shfl_sync(0xffffffffu, len, 0);
        if (len < 4 || len < min_perimeter || len > max_perimeter) {
            continue;
        }
        uint32_t *dst = s_dst[warp_local];
        GpuRdpSlice *stack = s_stack[warp_local];
        bool aborted = false;
        const int approx_count = rdp_closed_points_warp(
            scratch,
            len,
            static_cast<float>(len) *
                static_cast<float>(kPolygonalApproxAccuracyRate),
            dst,
            kRdpLocalCap,
            stack,
            kRdpLocalStack,
            &aborted,
            lane);
        if (aborted || approx_count != 4) {
            continue;
        }
        /* Keep all warp lanes in lockstep: every lane must reach the
         * trailing __syncwarp().  A lane-0-only `continue` would strand the
         * other 31 lanes at the barrier when a candidate fails the convexity
         * or minimum-corner-distance check. */
        if (lane == 0) {
            int xs[4];
            int ys[4];
            for (int i = 0; i < 4; ++i) {
                xs[i] = unpack_x(dst[i]);
                ys[i] = unpack_y(dst[i]);
            }
            bool accept = contour_is_convex4(xs, ys);
            if (accept) {
                float min_dist_sq = max_dim * max_dim;
                for (int j = 0; j < 4; ++j) {
                    const int k = (j + 1) & 3;
                    const float dx = static_cast<float>(xs[j] - xs[k]);
                    const float dy = static_cast<float>(ys[j] - ys[k]);
                    const float d = dx * dx + dy * dy;
                    if (d < min_dist_sq) {
                        min_dist_sq = d;
                    }
                }
                const float min_corner_distance =
                    static_cast<float>(len) *
                    static_cast<float>(kMinCornerDistanceRate);
                accept =
                    min_dist_sq >= min_corner_distance * min_corner_distance;
            }
            if (accept) {
                const int raw_index =
                    atomicAdd(&control->raw_count, 1);
                if (raw_index >= kMaxMarkerCandidates) {
                    control->overflow = 1;
                } else {
                    GpuRawStorage entry;
                    for (int j = 0; j < 4; ++j) {
                        entry.corners[j * 2] =
                            static_cast<float>(xs[j]);
                        entry.corners[j * 2 + 1] =
                            static_cast<float>(ys[j]);
                    }
                    entry.perimeter = 0.0f;
                    entry.window = window_size;
                    raw[raw_index] = entry;
                }
            }
        }
        __syncwarp();
    }
}

__global__ void marker_reorder_raw_kernel(
    GpuRawStorage *__restrict__ raw,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int count = min(control->raw_count, kMaxMarkerCandidates);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < count;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        GpuRawStorage &entry = raw[i];
        float *c = entry.corners;
        const float dx1 = c[2] - c[0];
        const float dy1 = c[3] - c[1];
        const float dx2 = c[4] - c[0];
        const float dy2 = c[5] - c[1];
        const float cross = dx1 * dy2 - dy1 * dx2;
        if (cross < 0.0f) {
            const float tx = c[2];
            const float ty = c[3];
            c[2] = c[6];
            c[3] = c[7];
            c[6] = tx;
            c[7] = ty;
        }
        float perimeter = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int k = (j + 1) & 3;
            const float ddx = c[j * 2] - c[k * 2];
            const float ddy = c[j * 2 + 1] - c[k * 2 + 1];
            perimeter += sqrtf(ddx * ddx + ddy * ddy);
        }
        entry.perimeter = perimeter;
    }
}

__global__ void marker_sort_trees_kernel(
    const GpuRawStorage *__restrict__ raw,
    GpuCandidate *__restrict__ trees,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    __shared__ unsigned long long keys[kMaxMarkerCandidates];
    __shared__ unsigned long long temp[kMaxMarkerCandidates];
    const int n = min(control->raw_count, kMaxMarkerCandidates);
    for (int i = static_cast<int>(threadIdx.x); i < n;
         i += static_cast<int>(blockDim.x)) {
        const unsigned int bits = __float_as_uint(raw[i].perimeter);
        keys[i] = (static_cast<unsigned long long>(~bits) << 32) |
            static_cast<unsigned long long>(static_cast<unsigned int>(i));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int width = 1; width < n; width <<= 1) {
            for (int start = 0; start < n; start += width * 2) {
                int left = start;
                int mid = min(start + width, n);
                int right = min(start + width * 2, n);
                int i = left;
                int j = mid;
                int out = left;
                while (i < mid && j < right) {
                    if (keys[i] <= keys[j]) {
                        temp[out++] = keys[i++];
                    } else {
                        temp[out++] = keys[j++];
                    }
                }
                while (i < mid) {
                    temp[out++] = keys[i++];
                }
                while (j < right) {
                    temp[out++] = keys[j++];
                }
            }
            for (int i = 0; i < n; ++i) {
                keys[i] = temp[i];
            }
        }
    }
    __syncthreads();
    for (int t = static_cast<int>(threadIdx.x); t < n;
         t += static_cast<int>(blockDim.x)) {
        const int raw_index =
            static_cast<int>(keys[t] & 0xFFFFFFFFull);
        GpuCandidate candidate;
        for (int k = 0; k < 8; ++k) {
            candidate.corners[k] = raw[raw_index].corners[k];
        }
        candidate.perimeter = raw[raw_index].perimeter;
        candidate.window = raw[raw_index].window;
        candidate.close_count = 0;
        for (int g = 0; g < kMaxCloseContours; ++g) {
            candidate.close_windows[g] = -1;
            for (int k = 0; k < 8; ++k) {
                candidate.close_corners[g][k] = 0.0f;
            }
        }
        candidate.parent = -1;
        candidate.depth = 0;
        candidate.id = -1;
        candidate.rotated = 0;
        candidate.valid = 0;
        candidate.was = 0;
        candidate.processed = 0;
        candidate.selected = 0;
        candidate.refine_win = kCornerRefineWin;
        trees[t] = candidate;
    }
}

__global__ __launch_bounds__(32) void marker_group_conflicts_kernel(
    const GpuCandidate *__restrict__ trees,
    const GpuControl *control,
    int *__restrict__ conflict_count,
    unsigned short *__restrict__ conflict_list,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int n = min(control->raw_count, kMaxMarkerCandidates);
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const float *corners = trees[i].corners;
    unsigned short *list =
        conflict_list + static_cast<size_t>(i) * kMaxMarkerCandidates;
    int count = 0;
    for (int j = i + 1; j < n; ++j) {
        const float min_dist =
            average_distance(corners, trees[j].corners);
        if (min_dist <
            trees[j].perimeter * static_cast<float>(kMinMarkerDistanceRate)) {
            list[count++] = static_cast<unsigned short>(j);
        }
    }
    conflict_count[i] = count;
}

__global__ void marker_group_select_kernel(
    GpuCandidate *__restrict__ trees,
    GpuCandidate *__restrict__ selected_trees,
    int *__restrict__ gid,
    int *__restrict__ group_next,
    int *__restrict__ group_head,
    int *__restrict__ group_tail,
    int *__restrict__ group_size,
    unsigned char *__restrict__ sel_flag,
    int *__restrict__ group_members,
    const int *__restrict__ conflict_count,
    const unsigned short *__restrict__ conflict_list,
    int width,
    int height,
    int adaptive,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const int n = min(control->raw_count, kMaxMarkerCandidates);
    for (int i = 0; i < n; ++i) {
        gid[i] = -1;
        group_next[i] = -1;
        sel_flag[i] = 1;
        trees[i].selected = 0;
        trees[i].close_count = 0;
        trees[i].parent = -1;
        trees[i].depth = 0;
        trees[i].valid = 0;
        trees[i].was = 0;
    }
    int group_count = 0;
    for (int i = 0; i < n; ++i) {
        const int conflicts = conflict_count[i];
        const unsigned short *list =
            conflict_list + static_cast<size_t>(i) * kMaxMarkerCandidates;
        for (int m = 0; m < conflicts; ++m) {
            const int j = static_cast<int>(list[m]);
            sel_flag[i] = 0;
            sel_flag[j] = 0;
            const int gi = gid[i];
            const int gj = gid[j];
            if (gi < 0 && gj < 0) {
                const int g = group_count++;
                gid[i] = g;
                gid[j] = g;
                group_head[g] = i;
                group_tail[g] = j;
                group_size[g] = 2;
                group_next[i] = j;
                group_next[j] = -1;
            } else if (gi >= 0 && gj < 0) {
                gid[j] = gi;
                group_next[group_tail[gi]] = j;
                group_tail[gi] = j;
                group_next[j] = -1;
                group_size[gi] += 1;
            } else if (gj >= 0 && gi < 0) {
                gid[i] = gj;
                group_next[group_tail[gj]] = i;
                group_tail[gj] = i;
                group_next[i] = -1;
                group_size[gj] += 1;
            }
        }
        if (sel_flag[i] != 0) {
            sel_flag[i] = 0;
            const int g = group_count++;
            gid[i] = g;
            group_head[g] = i;
            group_tail[g] = i;
            group_size[g] = 1;
            group_next[i] = -1;
        }
    }
    for (int g = 0; g < group_count; ++g) {
        int count = group_size[g];
        int node = group_head[g];
        for (int m = 0; m < count; ++m) {
            group_members[m] = node;
            node = group_next[node];
        }
        for (int a = 1; a < count; ++a) {
            const int value = group_members[a];
            int b = a - 1;
            while (b >= 0 && group_members[b] > value) {
                group_members[b + 1] = group_members[b];
                --b;
            }
            group_members[b + 1] = value;
        }
        const int first = group_members[0];
        bool too_near_border = false;
        for (int c = 0; c < 4; ++c) {
            const float x = trees[first].corners[c * 2];
            const float y = trees[first].corners[c * 2 + 1];
            if (x < static_cast<float>(kMinDistanceToBorder) ||
                y < static_cast<float>(kMinDistanceToBorder) ||
                x > static_cast<float>(width - 1 - kMinDistanceToBorder) ||
                y > static_cast<float>(height - 1 - kMinDistanceToBorder)) {
                too_near_border = true;
                break;
            }
        }
        if (too_near_border) {
            continue;
        }
        trees[first].selected = 1;
        int curr_id = first;
        for (int m = 1; m < count; ++m) {
            const int id = group_members[m];
            const float dist =
                average_distance(trees[id].corners, trees[curr_id].corners);
            const float module_size = average_module_size(trees[id].corners);
            if (adaptive != 0 || dist > kMinGroupDistance * module_size) {
                if (adaptive == 0 || dist > 0.0f) {
                    curr_id = id;
                    GpuCandidate &host_tree = trees[first];
                    if (host_tree.close_count < kMaxCloseContours) {
                        const int slot = host_tree.close_count++;
                        for (int k = 0; k < 8; ++k) {
                            host_tree.close_corners[slot][k] =
                                trees[id].corners[k];
                        }
                        host_tree.close_windows[slot] = trees[id].window;
                    }
                }
            }
        }
    }
    int selected_count = 0;
    for (int i = 0; i < n; ++i) {
        if (trees[i].selected != 0) {
            selected_trees[selected_count] = trees[i];
            selected_trees[selected_count].valid = 0;
            selected_trees[selected_count].was = 0;
            selected_trees[selected_count].parent = -1;
            selected_trees[selected_count].depth = 0;
            selected_trees[selected_count].id = -1;
            selected_trees[selected_count].rotated = 0;
            ++selected_count;
        }
    }
    control->selected_count = selected_count;
    control->max_depth = 0;
}

__global__ void marker_hierarchy_kernel(
    GpuCandidate *__restrict__ trees,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    if (blockIdx.x != 0) {
        return;
    }
    const int count = control->selected_count;
    for (int i = static_cast<int>(threadIdx.x); i < count;
         i += static_cast<int>(blockDim.x)) {
        int parent = -1;
        for (int j = i - 1; j >= 0; --j) {
            if (marker_inside_marker(trees[i].corners, trees[j].corners)) {
                parent = j;
                break;
            }
        }
        trees[i].parent = parent;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = count - 1; i >= 0; --i) {
            const int parent = trees[i].parent;
            if (parent >= 0) {
                const int candidate_depth = trees[i].depth + 1;
                if (candidate_depth > trees[parent].depth) {
                    trees[parent].depth = candidate_depth;
                }
            }
        }
        int max_depth = 0;
        for (int i = 0; i < count; ++i) {
            if (trees[i].depth > max_depth) {
                max_depth = trees[i].depth;
            }
        }
        control->max_depth = max_depth;
    }
}

__device__ __forceinline__ bool marker_solve_homography(
    const float *corners,
    float h[8])
{
    const double x0 = static_cast<double>(corners[0]);
    const double y0 = static_cast<double>(corners[1]);
    const double x1 = static_cast<double>(corners[2]);
    const double y1 = static_cast<double>(corners[3]);
    const double x2 = static_cast<double>(corners[4]);
    const double y2 = static_cast<double>(corners[5]);
    const double x3 = static_cast<double>(corners[6]);
    const double y3 = static_cast<double>(corners[7]);
    const double dx1 = x1 - x2;
    const double dx2 = x3 - x2;
    const double dx3 = x0 - x1 + x2 - x3;
    const double dy1 = y1 - y2;
    const double dy2 = y3 - y2;
    const double dy3 = y0 - y1 + y2 - y3;
    double a, b, c, d, e, f, g, hh;
    if (dx3 == 0.0 && dy3 == 0.0) {
        a = x1 - x0;
        b = x3 - x0;
        c = x0;
        d = y1 - y0;
        e = y3 - y0;
        f = y0;
        g = 0.0;
        hh = 0.0;
    } else {
        const double den = dx1 * dy2 - dx2 * dy1;
        if (fabs(den) < 1e-12) {
            return false;
        }
        g = (dx3 * dy2 - dx2 * dy3) / den;
        hh = (dx1 * dy3 - dx3 * dy1) / den;
        a = x1 - x0 + g * x1;
        b = x3 - x0 + hh * x3;
        c = x0;
        d = y1 - y0 + g * y1;
        e = y3 - y0 + hh * y3;
        f = y0;
    }
    const double inv = 1.0 / 19.0;
    h[0] = static_cast<float>(a * inv);
    h[1] = static_cast<float>(b * inv);
    h[2] = static_cast<float>(c);
    h[3] = static_cast<float>(d * inv);
    h[4] = static_cast<float>(e * inv);
    h[5] = static_cast<float>(f);
    h[6] = static_cast<float>(g * inv);
    h[7] = static_cast<float>(hh * inv);
    return true;
}

__device__ __forceinline__ float marker_warp_sum(float value)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

constexpr int kIdentifyThreads = 256;
constexpr int kIdentifyWarps = kIdentifyThreads / 32;

__device__ bool marker_identify_candidate_warp(
    const unsigned char *__restrict__ gray,
    int width,
    int height,
    const float *corners,
    unsigned char *warp_pixels,
    int *hist,
    float *ratios,
    int lane,
    int *out_id,
    int *out_rotation,
    int *out_border_errors)
{
    int solved = 0;
    float h[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (lane == 0) {
        solved = marker_solve_homography(corners, h) ? 1 : 0;
    }
    solved = __shfl_sync(0xffffffffu, solved, 0);
    if (solved == 0) {
        return false;
    }
    const float h0 = __shfl_sync(0xffffffffu, h[0], 0);
    const float h1 = __shfl_sync(0xffffffffu, h[1], 0);
    const float h2 = __shfl_sync(0xffffffffu, h[2], 0);
    const float h3 = __shfl_sync(0xffffffffu, h[3], 0);
    const float h4 = __shfl_sync(0xffffffffu, h[4], 0);
    const float h5 = __shfl_sync(0xffffffffu, h[5], 0);
    const float h6 = __shfl_sync(0xffffffffu, h[6], 0);
    const float h7 = __shfl_sync(0xffffffffu, h[7], 0);

    float all_sum = 0.0f;
    for (int idx = lane; idx < 400; idx += 32) {
        const int yy = idx / 20;
        const int xx = idx - yy * 20;
        const float fx = static_cast<float>(xx);
        const float fy = static_cast<float>(yy);
        const float denom = h6 * fx + h7 * fy + 1.0f;
        unsigned char value = 0;
        if (denom != 0.0f) {
            const float inv = 1.0f / denom;
            const int iu = __float2int_rn((h0 * fx + h1 * fy + h2) * inv);
            const int iv = __float2int_rn((h3 * fx + h4 * fy + h5) * inv);
            if (iu >= 0 && iu < width && iv >= 0 && iv < height) {
                value = gray[static_cast<size_t>(iv) * width + iu];
            }
        }
        warp_pixels[idx] = value;
        all_sum += static_cast<float>(value);
    }
    __syncwarp();
    const float total_all = marker_warp_sum(all_sum);

    float sum = 0.0f;
    float sq = 0.0f;
    for (int idx = lane; idx < 256; idx += 32) {
        const int iy = idx >> 4;
        const int ix = idx & 15;
        const float value = static_cast<float>(
            warp_pixels[(iy + 2) * 20 + (ix + 2)]);
        sum += value;
        sq += value * value;
    }
    const float total_sum = marker_warp_sum(sum);
    const float total_sq = marker_warp_sum(sq);
    const float mean = total_sum * (1.0f / 256.0f);
    float variance = total_sq * (1.0f / 256.0f) - mean * mean;
    if (variance < 0.0f) {
        variance = 0.0f;
    }
    const float stddev = sqrtf(variance);
    if (stddev < kMinOtsuStdDev) {
        if (lane < 25) {
            ratios[lane] = mean > 127.0f ? 1.0f : 0.0f;
        }
        __syncwarp();
    } else {
        for (int i = lane; i < 256; i += 32) {
            hist[i] = 0;
        }
        __syncwarp();
        for (int idx = lane; idx < 400; idx += 32) {
            atomicAdd(&hist[static_cast<int>(warp_pixels[idx])], 1);
        }
        __syncwarp();
        const float scale = 1.0f / 400.0f;
        float max_val = 0.0f;
        if (lane == 0) {
            const float mu = total_all * scale;
            float s1 = 0.0f;
            float q1 = 0.0f;
            float max_sigma = 0.0f;
            for (int i = 0; i < 256; ++i) {
                const int count_i = hist[i];
                if (count_i == 0) {
                    continue;
                }
                const float p_i = static_cast<float>(count_i) * scale;
                q1 += p_i;
                const float q2 = 1.0f - q1;
                if (fminf(q1, q2) < FLT_EPSILON ||
                    fmaxf(q1, q2) > 1.0f - FLT_EPSILON) {
                    continue;
                }
                s1 += static_cast<float>(i) * p_i;
                const float delta = s1 - q1 * mu;
                const float sigma = (delta * delta) / (q1 * q2);
                if (sigma > max_sigma) {
                    max_sigma = sigma;
                    max_val = static_cast<float>(i);
                }
            }
        }
        max_val = __shfl_sync(0xffffffffu, max_val, 0);
        const int ithresh = static_cast<int>(floorf(max_val));
        if (lane < 25) {
            const int cy = lane / 5;
            const int cx = lane - cy * 5;
            float ratio;
            if (ithresh < 0) {
                ratio = 1.0f;
            } else if (ithresh >= 255) {
                ratio = 0.0f;
            } else {
                int nonzero = 0;
                for (int yy = cy * 4; yy < cy * 4 + 4; ++yy) {
                    for (int xx = cx * 4; xx < cx * 4 + 4; ++xx) {
                        if (static_cast<int>(warp_pixels[yy * 20 + xx]) >
                            ithresh) {
                            ++nonzero;
                        }
                    }
                }
                ratio = static_cast<float>(nonzero) / 16.0f;
            }
            ratios[lane] = ratio;
        }
        __syncwarp();
    }

    int local_valid = 0;
    int local_border_errors = 0;
    if (lane == 0) {
        int border_errors = 0;
        for (int y = 0; y < 5; ++y) {
            const int k = 0;
            const float left = ratios[y * 5 + k];
            const float right = ratios[y * 5 + (4 - k)];
            if (left > kValidBitThreshold) {
                ++border_errors;
            }
            if (right > kValidBitThreshold) {
                ++border_errors;
            }
        }
        for (int x = 1; x < 4; ++x) {
            const float top = ratios[x];
            const float bottom = ratios[4 * 5 + x];
            if (top > kValidBitThreshold) {
                ++border_errors;
            }
            if (bottom > kValidBitThreshold) {
                ++border_errors;
            }
        }
        local_border_errors = border_errors;
        if (border_errors <= kMaxErrorsInBorder) {
            unsigned int not0 = 0;
            unsigned int not1 = 0;
            for (int y = 1; y <= 3; ++y) {
                for (int x = 1; x <= 3; ++x) {
                    const float ratio = ratios[y * 5 + x];
                    not0 = (not0 << 1) |
                        (ratio > kValidBitThreshold ? 1u : 0u);
                    not1 = (not1 << 1) |
                        (ratio < (1.0f - kValidBitThreshold) ? 1u : 0u);
                }
            }
            const unsigned short *table = dict3x3_table();
            for (int id = 0; id < 15; ++id) {
                int min_distance = 10;
                int best_rotation = 0;
                for (int r = 0; r < 4; ++r) {
                    const unsigned int stored = table[id * 4 + r];
                    const unsigned int temp = (not0 ^ not1) & stored;
                    const int distance = __popc(not0 ^ temp);
                    if (distance < min_distance) {
                        min_distance = distance;
                        best_rotation = r;
                        if (distance == 0) {
                            break;
                        }
                    }
                }
                if (min_distance <= 0) {
                    *out_id = id;
                    *out_rotation = best_rotation;
                    local_valid = 1;
                    break;
                }
            }
        }
    }
    local_valid = __shfl_sync(0xffffffffu, local_valid, 0);
    *out_id = __shfl_sync(0xffffffffu, *out_id, 0);
    *out_rotation = __shfl_sync(0xffffffffu, *out_rotation, 0);
    *out_border_errors =
        __shfl_sync(0xffffffffu, local_border_errors, 0);
    return local_valid != 0;
}

__global__ void marker_identify_kernel(
    const unsigned char *__restrict__ gray,
    int width,
    int height,
    GpuCandidate *__restrict__ trees,
    GpuControl *control,
    int adaptive,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    if (blockIdx.x != 0) {
        return;
    }
    __shared__ unsigned char warp_pixels[kIdentifyWarps][400];
    __shared__ int warp_hist[kIdentifyWarps][256];
    __shared__ float warp_ratios[kIdentifyWarps][25];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    unsigned char *my_pixels = warp_pixels[warp];
    int *my_hist = warp_hist[warp];
    float *my_ratios = warp_ratios[warp];
    int depth = 0;
    while (true) {
        __syncthreads();
        if (control->identify_counter >= control->selected_count) {
            break;
        }
        if (depth > control->max_depth || depth > kMaxTreeDepth) {
            break;
        }
        const int candidate_count = control->selected_count;
        for (int i = warp; i < candidate_count; i += kIdentifyWarps) {
            if (trees[i].depth != depth) {
                continue;
            }
            if (lane == 0) {
                trees[i].was = 1;
            }
            int id = -1;
            int rotation = 0;
            int border_errors = 0;
            bool valid = marker_identify_candidate_warp(
                gray,
                width,
                height,
                trees[i].corners,
                my_pixels,
                my_hist,
                my_ratios,
                lane,
                &id,
                &rotation,
                &border_errors);
            if (valid && !marker_window_fits_candidate(
                    trees[i].corners, trees[i].window, adaptive)) {
                valid = false;
            }
            int best_close = -1;
            int best_border = valid ? border_errors : 1000;
            int best_window = valid ? trees[i].window : 0x7fffffff;
            const int close_count = trees[i].close_count;
            if (adaptive == 0) {
                if (!valid) {
                    for (int c = 0; c < close_count; ++c) {
                        int close_id = -1;
                        int close_rotation = 0;
                        int close_border = 0;
                        if (marker_identify_candidate_warp(
                                gray,
                                width,
                                height,
                                trees[i].close_corners[c],
                                my_pixels,
                                my_hist,
                                my_ratios,
                                lane,
                                &close_id,
                                &close_rotation,
                                &close_border)) {
                            best_close = c;
                            id = close_id;
                            rotation = close_rotation;
                            valid = true;
                            break;
                        }
                    }
                }
            } else {
                for (int c = 0; c < close_count; ++c) {
                    int close_id = -1;
                    int close_rotation = 0;
                    int close_border = 0;
                    if (!marker_identify_candidate_warp(
                            gray,
                            width,
                            height,
                            trees[i].close_corners[c],
                            my_pixels,
                            my_hist,
                            my_ratios,
                            lane,
                            &close_id,
                            &close_rotation,
                            &close_border)) {
                        continue;
                    }
                    const int close_window = trees[i].close_windows[c];
                    if (!marker_window_fits_candidate(
                            trees[i].close_corners[c],
                            close_window,
                            adaptive)) {
                        continue;
                    }
                    if (!valid || close_border < best_border ||
                        (close_border == best_border &&
                         close_window < best_window)) {
                        best_close = c;
                        id = close_id;
                        rotation = close_rotation;
                        best_border = close_border;
                        best_window = close_window;
                        valid = true;
                    }
                }
            }
            if (lane == 0) {
                if (valid && best_close >= 0) {
                    for (int k = 0; k < 8; ++k) {
                        trees[i].corners[k] =
                            trees[i].close_corners[best_close][k];
                    }
                }
                trees[i].id = valid ? id : -1;
                trees[i].rotated = valid ? rotation : 0;
                trees[i].valid = valid ? 1 : 0;
            }
            __syncwarp();
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int counter = control->identify_counter;
            for (int v = 0; v < candidate_count; ++v) {
                if (trees[v].depth != depth) {
                    continue;
                }
                if (trees[v].valid != 0) {
                    int parent = trees[v].parent;
                    int guard = 0;
                    while (parent != -1 && guard++ < kMaxMarkerCandidates) {
                        if (trees[parent].was == 0) {
                            trees[parent].was = 1;
                            ++counter;
                        }
                        parent = trees[parent].parent;
                    }
                }
                ++counter;
            }
            control->identify_counter = counter;
        }
        ++depth;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int accepted = 0;
        const int candidate_count = control->selected_count;
        for (int i = 0; i < candidate_count; ++i) {
            if (trees[i].valid != 0) {
                ++accepted;
            }
        }
        control->accepted_count = accepted;
        control->identify_done = 1;
    }
}

__global__ void marker_retry_dispatch_kernel(
    GpuControl *control,
    int retry_allowed)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        control->active =
            (retry_allowed != 0 && control->accepted_count == 0) ? 1 : 0;
    }
}

__global__ void marker_pass_begin_kernel(
    GpuControl *control,
    int gated)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (marker_retry_gated(gated, control)) {
            return;
        }
        control->raw_count = 0;
        control->comp_count = 0;
        control->active_count = 0;
        control->pool_used = 0;
        control->selected_count = 0;
        control->accepted_count = 0;
        control->max_depth = 0;
        control->identify_counter = 0;
        control->identify_done = 0;
        control->identify_depth = 0;
        control->overflow = 0;
    }
}

__global__ void marker_reset_window_kernel(
    unsigned int *mask0,
    unsigned int *mask1,
    int width,
    int height,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    if (threadIdx.x == 0) {
        control->comp_count = 0;
        control->active_count = 0;
    }
    const int words = (width + 31) >> 5;
    const int stride = (words + 2) << 5;
    const size_t row_base =
        static_cast<size_t>((height >> 5) + 1) * stride +
        static_cast<size_t>(height & 31);
    for (int w = static_cast<int>(threadIdx.x); w < words;
         w += static_cast<int>(blockDim.x)) {
        const size_t index =
            row_base + (static_cast<size_t>(w) + 1u) * 32u;
        mask0[index] = 0u;
        mask1[index] = 0u;
    }
}

__global__ void marker_rotate_corners_kernel(
    GpuCandidate *__restrict__ trees,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    const int count = control->selected_count;
    for (int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         v < count;
         v += static_cast<int>(gridDim.x * blockDim.x)) {
        GpuCandidate &tree = trees[v];
        if (tree.valid == 0) {
            continue;
        }
        const int rotation = tree.rotated & 3;
        float rotated[8];
        for (int c = 0; c < 4; ++c) {
            const int src = (c + 4 - rotation) & 3;
            rotated[c * 2] = tree.corners[src * 2];
            rotated[c * 2 + 1] = tree.corners[src * 2 + 1];
        }
        for (int k = 0; k < 8; ++k) {
            tree.corners[k] = rotated[k];
        }
        const float module_size = average_module_size(tree.corners);
        int win = __float2int_rn(kRelativeCornerWin * module_size);
        if (win < 1) {
            win = 1;
        }
        if (win > kCornerRefineWin) {
            win = kCornerRefineWin;
        }
        tree.refine_win = win;
    }
}

__device__ __forceinline__ float marker_bilinear_sample(
    const unsigned char *gray,
    int width,
    int height,
    int ix,
    int iy,
    float ax,
    float ay)
{
    int x0 = ix;
    int x1 = ix + 1;
    int y0 = iy;
    int y1 = iy + 1;
    if (x0 < 0) {
        x0 = 0;
    } else if (x0 >= width) {
        x0 = width - 1;
    }
    if (x1 < 0) {
        x1 = 0;
    } else if (x1 >= width) {
        x1 = width - 1;
    }
    if (y0 < 0) {
        y0 = 0;
    } else if (y0 >= height) {
        y0 = height - 1;
    }
    if (y1 < 0) {
        y1 = 0;
    } else if (y1 >= height) {
        y1 = height - 1;
    }
    const float ia = __fsub_rn(1.0f, ax);
    const float ib = __fsub_rn(1.0f, ay);
    const float w00 = __fmul_rn(ia, ib);
    const float w10 = __fmul_rn(ax, ib);
    const float w01 = __fmul_rn(ia, ay);
    const float w11 = __fmul_rn(ax, ay);
    const unsigned char *row0 = gray + static_cast<size_t>(y0) * width;
    const unsigned char *row1 = gray + static_cast<size_t>(y1) * width;
    const float top = __fadd_rn(
        __fmul_rn(w00, static_cast<float>(row0[x0])),
        __fmul_rn(w10, static_cast<float>(row0[x1])));
    const float bottom = __fadd_rn(
        __fmul_rn(w01, static_cast<float>(row1[x0])),
        __fmul_rn(w11, static_cast<float>(row1[x1])));
    return __fadd_rn(top, bottom);
}

__device__ void marker_corner_subpix_warp(
    const unsigned char *gray,
    int width,
    int height,
    float *corner,
    int win,
    double eps,
    int max_iters,
    float *s_patch)
{
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (width < win * 2 + 5 || height < win * 2 + 5) {
        return;
    }
    const float cTx = corner[0];
    const float cTy = corner[1];
    if (!(cTx >= 0.0f && cTx < static_cast<float>(width) &&
          cTy >= 0.0f && cTy < static_cast<float>(height))) {
        return;
    }
    float cIx = cTx;
    float cIy = cTy;
    const int win_w = win * 2 + 1;
    const int win_h = win * 2 + 1;
    const int patch_w = win_w + 2;
    const int patch_h = win_h + 2;
    const int patch_count = patch_w * patch_h;
    const int term_count = win_w * win_h;
    const double eps2 = eps * eps;
    int iter = 0;
    for (;;) {
        const float center_x =
            __fsub_rn(cIx, static_cast<float>(patch_w - 1) * 0.5f);
        const float center_y =
            __fsub_rn(cIy, static_cast<float>(patch_h - 1) * 0.5f);
        const int ipx = static_cast<int>(floorf(center_x));
        const int ipy = static_cast<int>(floorf(center_y));
        const float ax = __fsub_rn(center_x, static_cast<float>(ipx));
        const float ay = __fsub_rn(center_y, static_cast<float>(ipy));
        const bool inside_patch =
            ipx >= 0 && ipy >= 0 &&
            ipx + patch_w < width && ipy + patch_h < height;
        if (inside_patch) {
            const float ia = __fsub_rn(1.0f, ax);
            const float ib = __fsub_rn(1.0f, ay);
            const float w00 = __fmul_rn(ia, ib);
            const float w10 = __fmul_rn(ax, ib);
            const float w01 = __fmul_rn(ia, ay);
            const float w11 = __fmul_rn(ax, ay);
            for (int k = lane; k < patch_count; k += 32) {
                const int oy = k / patch_w;
                const int ox = k - oy * patch_w;
                const unsigned char *row0 =
                    gray + static_cast<size_t>(ipy + oy) * width + ipx;
                const unsigned char *row1 = row0 + width;
                /* OpenCV's IPP getRectSubPix path rounds direct bilinear
                 * weights and forms row pairs before adding the two rows;
                 * explicit rounding keeps the iterative solver in the same
                 * fixed-point basin as the CPU reference. */
                const float top = __fadd_rn(
                    __fmul_rn(w00, static_cast<float>(row0[ox])),
                    __fmul_rn(w10, static_cast<float>(row0[ox + 1])));
                const float bottom = __fadd_rn(
                    __fmul_rn(w01, static_cast<float>(row1[ox])),
                    __fmul_rn(w11, static_cast<float>(row1[ox + 1])));
                s_patch[k] = __fadd_rn(top, bottom);
            }
        } else {
            for (int k = lane; k < patch_count; k += 32) {
                const int oy = k / patch_w;
                const int ox = k - oy * patch_w;
                s_patch[k] = marker_bilinear_sample(
                    gray, width, height, ipx + ox, ipy + oy, ax, ay);
            }
        }
        __syncwarp();
        /* Accumulate the 11x11 gradient-moment sums across the warp
         * instead of serially on lane 0.  Each lane still applies the
         * explicit __d*_rn rounding in OpenCV's order per pixel; only the
         * final summation tree is parallel, which keeps the fixed-point
         * trajectory well inside the CPU corner tolerance while removing
         * the serial double-precision bottleneck at 1080p240. */
        double pa = 0.0;
        double pb = 0.0;
        double pc = 0.0;
        double pbb1 = 0.0;
        double pbb2 = 0.0;
        const float *gauss = kMarkerGauss[win];
        for (int k = lane; k < term_count; k += 32) {
            const int i = k / win_w;
            const int j = k - i * win_w;
            const int di = i > win ? i - win : win - i;
            const int dj = j > win ? j - win : win - j;
            const float vy = gauss[di];
            const float m_f = __fmul_rn(vy, gauss[dj]);
            const double m = static_cast<double>(m_f);
            const int row = i + 1;
            const float tgx_f = __fsub_rn(
                s_patch[row * patch_w + (j + 2)],
                s_patch[row * patch_w + j]);
            const float tgy_f = __fsub_rn(
                s_patch[(i + 2) * patch_w + (j + 1)],
                s_patch[i * patch_w + (j + 1)]);
            const double tgx = static_cast<double>(tgx_f);
            const double tgy = static_cast<double>(tgy_f);
            const double gxx =
                __dmul_rn(__dmul_rn(tgx, tgx), m);
            const double gxy =
                __dmul_rn(__dmul_rn(tgx, tgy), m);
            const double gyy =
                __dmul_rn(__dmul_rn(tgy, tgy), m);
            const double px = static_cast<double>(j - win);
            const double py = static_cast<double>(i - win);
            pa = __dadd_rn(pa, gxx);
            pb = __dadd_rn(pb, gxy);
            pc = __dadd_rn(pc, gyy);
            pbb1 = __dadd_rn(pbb1,
                __dadd_rn(__dmul_rn(gxx, px),
                          __dmul_rn(gxy, py)));
            pbb2 = __dadd_rn(pbb2,
                __dadd_rn(__dmul_rn(gxy, px),
                          __dmul_rn(gyy, py)));
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            pa = __dadd_rn(
                pa, __shfl_down_sync(0xffffffffu, pa, offset));
            pb = __dadd_rn(
                pb, __shfl_down_sync(0xffffffffu, pb, offset));
            pc = __dadd_rn(
                pc, __shfl_down_sync(0xffffffffu, pc, offset));
            pbb1 = __dadd_rn(
                pbb1, __shfl_down_sync(0xffffffffu, pbb1, offset));
            pbb2 = __dadd_rn(
                pbb2, __shfl_down_sync(0xffffffffu, pbb2, offset));
        }
        const double a = __shfl_sync(0xffffffffu, pa, 0);
        const double b = __shfl_sync(0xffffffffu, pb, 0);
        const double c = __shfl_sync(0xffffffffu, pc, 0);
        const double bb1 = __shfl_sync(0xffffffffu, pbb1, 0);
        const double bb2 = __shfl_sync(0xffffffffu, pbb2, 0);
        int stop = 0;
        if (lane == 0) {
            const double det = __dsub_rn(
                __dmul_rn(a, c), __dmul_rn(b, b));
            if (fabs(det) <= DBL_EPSILON * DBL_EPSILON) {
                stop = 1;
            } else {
                const double scale = __ddiv_rn(1.0, det);
                const double tx = __dmul_rn(__dmul_rn(c, scale), bb1);
                const double ty = __dmul_rn(__dmul_rn(b, scale), bb2);
                const float cI2x = static_cast<float>(__dsub_rn(
                    __dadd_rn(static_cast<double>(cIx), tx), ty));
                const double ux = __dmul_rn(__dmul_rn(b, scale), bb1);
                const double uy = __dmul_rn(__dmul_rn(a, scale), bb2);
                const float cI2y = static_cast<float>(__dadd_rn(
                    __dsub_rn(static_cast<double>(cIy), ux), uy));
                const float move_x = __fsub_rn(cI2x, cIx);
                const float move_y = __fsub_rn(cI2y, cIy);
                const float err_f = __fadd_rn(
                    __fmul_rn(move_x, move_x),
                    __fmul_rn(move_y, move_y));
                const double err = static_cast<double>(err_f);
                if (!(cI2x >= 0.0f && cI2x < static_cast<float>(width) &&
                      cI2y >= 0.0f && cI2y < static_cast<float>(height))) {
                    stop = 1;
                } else {
                    cIx = cI2x;
                    cIy = cI2y;
                    if (!(err > eps2)) {
                        stop = 1;
                    }
                }
            }
        }
        stop = __shfl_sync(0xffffffffu, stop, 0);
        cIx = __shfl_sync(0xffffffffu, cIx, 0);
        cIy = __shfl_sync(0xffffffffu, cIy, 0);
        __syncwarp();
        if (stop || ++iter >= max_iters) {
            break;
        }
    }
    if (lane == 0) {
        if (fabsf(cIx - cTx) > static_cast<float>(win) ||
            fabsf(cIy - cTy) > static_cast<float>(win)) {
            cIx = cTx;
            cIy = cTy;
        }
        corner[0] = cIx;
        corner[1] = cIy;
    }
}

__global__ void marker_refine_kernel(
    const unsigned char *__restrict__ primary_gray,
    int primary_width,
    int primary_height,
    const unsigned char *__restrict__ full_gray,
    int full_width,
    int full_height,
    GpuCandidate *__restrict__ trees,
    GpuControl *control,
    int gated)
{
    if (marker_retry_gated(gated, control)) {
        return;
    }
    __shared__ float patch_shared[kBlockSize / 32][
        (2 * kCornerRefineWin + 3) * (2 * kCornerRefineWin + 3)];
    const int warp_local = static_cast<int>(threadIdx.x >> 5);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int warp_global =
        static_cast<int>(blockIdx.x) * warps_per_block + warp_local;
    const int total_warps =
        static_cast<int>(gridDim.x) * warps_per_block;
    const int count = control->selected_count;
    const int total = count * 4;
    float *s_patch = &patch_shared[warp_local][0];
    for (int index = warp_global; index < total; index += total_warps) {
        const int v = index >> 2;
        const int c = index & 3;
        if (trees[v].valid == 0) {
            continue;
        }
        const unsigned char *gray = primary_gray;
        int width = primary_width;
        int height = primary_height;
        const int win = trees[v].refine_win;
        const int iters = kCornerRefineIters;
        const double eps = static_cast<double>(kCornerRefineEps);
        if (control->active != 0) {
            gray = full_gray;
            width = full_width;
            height = full_height;
        }
        marker_corner_subpix_warp(
            gray,
            width,
            height,
            &trees[v].corners[c * 2],
            win,
            eps,
            iters,
            s_patch);
    }
}

__global__ void marker_finalize_kernel(
    const GpuCandidate *__restrict__ trees,
    const GpuControl *control,
    unsigned char *__restrict__ marker_region,
    int full_width,
    int full_height,
    int analysis_width,
    int analysis_height,
    float analysis_scale)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    MarkerHeader header;
    std::memset(&header, 0, sizeof(header));
    header.magic = kMarkerMagic;
    header.status = 0;
    header.overflow = control->overflow;
    if (control->active != 0) {
        header.width = full_width;
        header.height = full_height;
        header.scale = 1.0f;
    } else {
        header.width = analysis_width;
        header.height = analysis_height;
        header.scale = analysis_scale;
    }
    GpuAccepted *out = reinterpret_cast<GpuAccepted *>(
        marker_region + kMarkerHeaderBytes);
    int count = 0;
    const int total = control->selected_count;
    for (int i = 0; i < total; ++i) {
        if (trees[i].valid == 0) {
            continue;
        }
        if (count >= kMarkerMaxResults) {
            header.overflow = 1;
            continue;
        }
        GpuAccepted entry;
        entry.id = trees[i].id;
        for (int k = 0; k < 8; ++k) {
            entry.corners[k] = trees[i].corners[k];
        }
        entry.refine_win = trees[i].refine_win;
        out[count++] = entry;
    }
    /* Stable ascending-ID order keeps results reproducible even though the
     * parallel component and candidate passes use atomic allocation. */
    for (int i = 1; i < count; ++i) {
        GpuAccepted entry = out[i];
        int j = i - 1;
        while (j >= 0 && out[j].id > entry.id) {
            out[j + 1] = out[j];
            --j;
        }
        out[j + 1] = entry;
    }
    header.count = count;
    *reinterpret_cast<MarkerHeader *>(marker_region) = header;
}

struct HostSlot {
    unsigned char *ptr;
    size_t size;
    bool in_use;
};

struct ProfileEntry {
    std::string name;
    float ms;
};

struct PendingFrame {
    bool active = false;
    int slot = -1;
    long long pts = 0;
    bool can_skip_gray = false;
    bool has_color = false;
    bool has_inference = false;
    unsigned long long tag = 0;
    double launch_host_ms = 0.0;
};

struct DecoderImpl {
    int width = 0;
    int height = 0;
    int det_width = 0;
    int det_height = 0;
    int inf_width = 0;
    int inf_height = 0;
    size_t off_gray = 0;
    size_t off_det = 0;
    size_t off_bgr = 0;
    size_t off_inf = 0;
    size_t off_stats = 0;
    size_t off_marker = 0;
    size_t total_bytes = 0;
    GpuWorkLayout work_layout{};
    double marker_size_m = 0.08;
    double horizontal_fov_deg = 60.0;
    double focal_length_px = 0.0;
    std::vector<int> marker_windows;

    AVCodecContext *ctx = nullptr;
    AVBufferRef *hw_device = nullptr;
    AVFrame *frame = nullptr;
    AVFrame *pending_frame = nullptr;
    AVPacket *pkt = nullptr;
    CUcontext cuda_ctx = nullptr;
    /* Marker/preprocessing work runs on a private non-blocking stream so it
     * overlaps the next NVDEC decode submitted by avcodec_send_packet on the
     * CUDA default stream.  The last decoded frame is kept pending here until
     * the following decode() call has submitted its packet; finalize_pending()
     * then synchronizes the marker stream and releases the CUVID surface. */
    cudaStream_t stream = nullptr;
    cudaEvent_t decode_event = nullptr;
    PendingFrame pending;
    unsigned long long pending_tag = 0;
    unsigned char *dev_buf = nullptr;
    unsigned char *work_buf = nullptr;

    std::mutex pool_mutex;
    std::vector<HostSlot> slots;
    bool closed = false;
    bool failed = false;
    bool flushing = false;
    bool packet_sent = false;

    /* Optional CUDA-event stage profiling.  Events are only recorded when
     * explicitly enabled through ``set_profiling``; disabled runs pay no
     * event overhead. */
    static constexpr int kMaxProfileEvents = 96;
    bool profile_enabled = false;
    bool profile_created = false;
    int profile_count = 0;
    cudaEvent_t profile_events[kMaxProfileEvents]{};
    std::string profile_names[kMaxProfileEvents];
    std::deque<std::vector<ProfileEntry>> profile_frames;
};

struct FrameResult {
    int slot = -1;
    float brightness = 0.0f;
    long long pts = 0;
    bool has_color = false;
    bool has_inference = false;
};

static void release_profile_events(DecoderImpl *impl)
{
    if (impl == nullptr || !impl->profile_created) {
        return;
    }
    for (int i = 0; i < DecoderImpl::kMaxProfileEvents; ++i) {
        if (impl->profile_events[i] != nullptr) {
            cudaEventDestroy(impl->profile_events[i]);
            impl->profile_events[i] = nullptr;
        }
    }
    impl->profile_created = false;
    impl->profile_enabled = false;
    impl->profile_count = 0;
    impl->profile_frames.clear();
}

static bool ensure_profile_events(DecoderImpl *impl, std::string *error)
{
    if (impl->profile_created) {
        return true;
    }
    for (int i = 0; i < DecoderImpl::kMaxProfileEvents; ++i) {
        cudaError_t err = cudaEventCreateWithFlags(
            &impl->profile_events[i], cudaEventDefault);
        if (err != cudaSuccess) {
            *error = std::string("cudaEventCreateWithFlags failed: ") +
                cudaGetErrorString(err);
            release_profile_events(impl);
            return false;
        }
    }
    impl->profile_created = true;
    return true;
}

static inline void profile_mark(DecoderImpl *impl, const char *name)
{
    if (!impl->profile_enabled || !impl->profile_created ||
        impl->profile_count >= DecoderImpl::kMaxProfileEvents) {
        return;
    }
    cudaError_t err = cudaEventRecord(
        impl->profile_events[impl->profile_count], impl->stream);
    if (err == cudaSuccess) {
        impl->profile_names[impl->profile_count] = name;
        impl->profile_count += 1;
    }
}

static inline void profile_mark_prefixed(
    DecoderImpl *impl,
    const char *prefix,
    const char *stage)
{
    if (!impl->profile_enabled || !impl->profile_created ||
        impl->profile_count >= DecoderImpl::kMaxProfileEvents) {
        return;
    }
    profile_mark(impl, (std::string(prefix) + stage).c_str());
}

static void profile_finish_frame(DecoderImpl *impl, double host_total_ms)
{
    if (!impl->profile_enabled || !impl->profile_created) {
        return;
    }
    std::vector<ProfileEntry> entries;
    entries.reserve(static_cast<size_t>(impl->profile_count));
    for (int index = 1; index < impl->profile_count; ++index) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(
                &ms,
                impl->profile_events[index - 1],
                impl->profile_events[index]) == cudaSuccess) {
            entries.push_back(ProfileEntry{
                impl->profile_names[index], ms});
        }
    }
    entries.push_back(ProfileEntry{
        "host_total", static_cast<float>(host_total_ms)});
    impl->profile_frames.push_back(std::move(entries));
    while (impl->profile_frames.size() > 64) {
        impl->profile_frames.pop_front();
    }
    impl->profile_count = 0;
}

struct CudaDecoderObject {
    PyObject_HEAD
    DecoderImpl *impl;
};

struct PinnedBufferObject {
    PyObject_HEAD
    PyObject *owner;
    int slot_index;
    unsigned char *ptr;
    size_t size;
    int has_color;
    int has_inference;
};

static size_t align_up(size_t value, size_t alignment)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

static std::string av_error_string(int code)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(code, buffer, sizeof(buffer));
    return std::string(buffer);
}

static bool push_cuda_context(CUcontext context, std::string *error)
{
    CUresult result = cuCtxPushCurrent(context);
    if (result != CUDA_SUCCESS) {
        const char *name = nullptr;
        cuGetErrorName(result, &name);
        *error = std::string("cuCtxPushCurrent failed: ") + (name ? name : "unknown");
        return false;
    }
    return true;
}

static void pop_cuda_context()
{
    CUcontext dummy = nullptr;
    cuCtxPopCurrent(&dummy);
}

static ColorParams color_params_for_frame(const AVFrame *frame)
{
    ColorParams p;
    const bool full_range = frame->color_range == AVCOL_RANGE_JPEG;
    p.y_scale = full_range ? 1.0f : static_cast<float>(255.0 / 219.0);
    p.y_offset = full_range ? 0.0f : static_cast<float>(-16.0 * 255.0 / 219.0);
    p.c_scale = full_range ? 1.0f : static_cast<float>(255.0 / 224.0);
    p.c_offset = full_range ? -128.0f : -128.0f * p.c_scale;

    float kr = 0.299f;
    float kb = 0.114f;
    switch (frame->colorspace) {
    case AVCOL_SPC_BT709:
        kr = 0.2126f;
        kb = 0.0722f;
        break;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
        kr = 0.2627f;
        kb = 0.0593f;
        break;
    case AVCOL_SPC_FCC:
        kr = 0.30f;
        kb = 0.11f;
        break;
    case AVCOL_SPC_SMPTE240M:
        kr = 0.212f;
        kb = 0.087f;
        break;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
    default:
        break;
    }
    const float kg = 1.0f - kr - kb;
    p.r_cr = 2.0f * (1.0f - kr);
    p.b_cb = 2.0f * (1.0f - kb);
    p.g_cb = -2.0f * kb * (1.0f - kb) / kg;
    p.g_cr = -2.0f * kr * (1.0f - kr) / kg;
    return p;
}

static int acquire_host_slot(DecoderImpl *impl, std::string *error)
{
    std::lock_guard<std::mutex> lock(impl->pool_mutex);
    for (size_t index = 0; index < impl->slots.size(); ++index) {
        if (!impl->slots[index].in_use) {
            impl->slots[index].in_use = true;
            return static_cast<int>(index);
        }
    }
    unsigned char *ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, impl->total_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        *error = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err);
        return -1;
    }
    impl->slots.push_back(HostSlot{ptr, impl->total_bytes, true});
    return static_cast<int>(impl->slots.size() - 1);
}

static void release_host_slot(DecoderImpl *impl, int index)
{
    if (impl == nullptr || index < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl->pool_mutex);
    if (static_cast<size_t>(index) < impl->slots.size()) {
        impl->slots[static_cast<size_t>(index)].in_use = false;
    }
}

static enum AVPixelFormat get_cuda_format(
    AVCodecContext *ctx,
    const enum AVPixelFormat *formats)
{
    (void)ctx;
    for (const enum AVPixelFormat *format = formats;
         *format != AV_PIX_FMT_NONE;
         ++format) {
        if (*format == AV_PIX_FMT_CUDA) {
            return *format;
        }
    }
    return formats[0];
}

static void release_codec_resources(DecoderImpl *impl)
{
    if (impl->ctx != nullptr) {
        avcodec_free_context(&impl->ctx);
    }
    if (impl->frame != nullptr) {
        av_frame_free(&impl->frame);
    }
    if (impl->pending_frame != nullptr) {
        av_frame_free(&impl->pending_frame);
    }
    if (impl->pkt != nullptr) {
        av_packet_free(&impl->pkt);
    }
}

static void discard_pending(DecoderImpl *impl)
{
    if (impl == nullptr) {
        return;
    }
    if (impl->pending.active) {
        if (impl->stream != nullptr) {
            cudaStreamSynchronize(impl->stream);
        }
        release_host_slot(impl, impl->pending.slot);
        impl->pending = PendingFrame{};
    }
    if (impl->pending_frame != nullptr) {
        av_frame_unref(impl->pending_frame);
    }
}

static void release_host_slots(DecoderImpl *impl)
{
    for (HostSlot &slot : impl->slots) {
        if (slot.ptr != nullptr) {
            cudaFreeHost(slot.ptr);
            slot.ptr = nullptr;
        }
    }
    impl->slots.clear();
}

static void destroy_impl(DecoderImpl *impl)
{
    if (impl == nullptr) {
        return;
    }
    if (impl->cuda_ctx != nullptr) {
        std::string ignored;
        if (push_cuda_context(impl->cuda_ctx, &ignored)) {
            /* Tear down the CUVID/hwdevice state while its CUDA context is
             * current; freeing codec resources without it can leak or crash
             * inside libavcodec's driver teardown. */
            discard_pending(impl);
            release_codec_resources(impl);
            if (impl->dev_buf != nullptr) {
                cudaDeviceSynchronize();
                cudaFree(impl->dev_buf);
                impl->dev_buf = nullptr;
            }
            if (impl->work_buf != nullptr) {
                cudaDeviceSynchronize();
                cudaFree(impl->work_buf);
                impl->work_buf = nullptr;
            }
            if (impl->stream != nullptr) {
                cudaStreamSynchronize(impl->stream);
                cudaStreamDestroy(impl->stream);
                impl->stream = nullptr;
            }
            if (impl->decode_event != nullptr) {
                cudaEventDestroy(impl->decode_event);
                impl->decode_event = nullptr;
            }
            release_host_slots(impl);
            release_profile_events(impl);
            if (impl->hw_device != nullptr) {
                av_buffer_unref(&impl->hw_device);
            }
            pop_cuda_context();
        } else {
            discard_pending(impl);
            release_codec_resources(impl);
            release_host_slots(impl);
            release_profile_events(impl);
            if (impl->hw_device != nullptr) {
                av_buffer_unref(&impl->hw_device);
            }
        }
    } else {
        discard_pending(impl);
        release_codec_resources(impl);
        release_host_slots(impl);
        release_profile_events(impl);
        if (impl->hw_device != nullptr) {
            av_buffer_unref(&impl->hw_device);
        }
    }
    delete impl;
}

/* Launch the fused kernel and copy its outputs for one decoded frame. */
static bool copy_stage(
    DecoderImpl *impl,
    unsigned char *host,
    size_t offset,
    size_t size,
    std::string *error)
{
    cudaError_t err = cudaMemcpyAsync(
        host + offset,
        impl->dev_buf + offset,
        size,
        cudaMemcpyDeviceToHost,
        impl->stream);
    if (err != cudaSuccess) {
        *error = std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

static dim3 marker_row_grid(int height)
{
    int blocks = height < 256 ? height : 256;
    if (blocks < 1) {
        blocks = 1;
    }
    return dim3(static_cast<unsigned int>(blocks));
}

static dim3 marker_grid(size_t count, int block_size = kBlockSize)
{
    size_t blocks = (count + static_cast<size_t>(block_size) - 1) /
        static_cast<size_t>(block_size);
    if (blocks == 0) {
        blocks = 1;
    }
    if (blocks > 65535) {
        blocks = 65535;
    }
    return dim3(static_cast<unsigned int>(blocks));
}

static void launch_marker_pass(
    DecoderImpl *impl,
    const unsigned char *gray,
    int width,
    int height,
    const std::vector<int> &windows,
    int gated,
    const char *profile_prefix)
{
    unsigned char *work = impl->work_buf;
    const GpuWorkLayout &layout = impl->work_layout;
    auto ptr = [&](size_t offset) -> unsigned char * {
        return work + offset;
    };
    unsigned char *integral = ptr(layout.off_integral);
    unsigned int *mask0 =
        reinterpret_cast<unsigned int *>(ptr(layout.off_thresh));
    unsigned int *mask1 =
        reinterpret_cast<unsigned int *>(ptr(layout.off_thresh1));
    const size_t mask_stride = layout.mask_stride;
    std::vector<unsigned int *> mask_ptrs;
    mask_ptrs.reserve(windows.size());
    for (size_t index = 0; index < windows.size(); ++index) {
        mask_ptrs.push_back(reinterpret_cast<unsigned int *>(
            ptr(layout.off_thresh + mask_stride * index)));
    }
    int *row_counts = reinterpret_cast<int *>(ptr(layout.off_row_counts));
    GpuRun *runs = reinterpret_cast<GpuRun *>(ptr(layout.off_runs));
    int *parent = reinterpret_cast<int *>(ptr(layout.off_parent));
    int *root_key = reinterpret_cast<int *>(ptr(layout.off_root_key));
    unsigned int *seeds =
        reinterpret_cast<unsigned int *>(ptr(layout.off_seeds));
    int *comp_area = reinterpret_cast<int *>(ptr(layout.off_comp_len));
    int *comp_bbox = reinterpret_cast<int *>(ptr(layout.off_comp_bbox));
    unsigned int *trace_scratch =
        reinterpret_cast<unsigned int *>(ptr(layout.off_trace_scratch));
    GpuRawStorage *raw =
        reinterpret_cast<GpuRawStorage *>(ptr(layout.off_raw));
    GpuCandidate *trees =
        reinterpret_cast<GpuCandidate *>(ptr(layout.off_trees));
    GpuCandidate *selected_trees =
        reinterpret_cast<GpuCandidate *>(ptr(layout.off_trees_tmp));
    int *gid = reinterpret_cast<int *>(ptr(layout.off_gid));
    int *group_next =
        reinterpret_cast<int *>(ptr(layout.off_group_next));
    int *group_head =
        reinterpret_cast<int *>(ptr(layout.off_group_head));
    int *group_tail =
        reinterpret_cast<int *>(ptr(layout.off_group_tail));
    int *group_size =
        reinterpret_cast<int *>(ptr(layout.off_group_size));
    unsigned char *sel_flag = ptr(layout.off_sel_flag);
    int *group_members =
        reinterpret_cast<int *>(ptr(layout.off_group_members));
    int *conflict_count =
        reinterpret_cast<int *>(ptr(layout.off_conflict_count));
    unsigned short *conflict_list =
        reinterpret_cast<unsigned short *>(ptr(layout.off_conflict_list));
    GpuControl *control =
        reinterpret_cast<GpuControl *>(ptr(layout.off_control));

    const int max_runs_per_row = layout.max_runs_per_row;
    const int words = (width + 31) >> 5;
    const int adaptive = windows.size() > 2 ? 1 : 0;

    constexpr int kIntegralWarps = kBlockSize / 32;
    marker_integral_row_kernel<<<marker_grid(height, kIntegralWarps), kBlockSize, 0, impl->stream>>>(
        gray,
        width,
        height,
        reinterpret_cast<unsigned int *>(integral),
        gated,
        control);
    profile_mark_prefixed(impl, profile_prefix, "integral");

    const int tiles_y = height >= 360 ? 12 : (height >= 180 ? 6 : 3);
    marker_threshold_bits_kernel<<<
        dim3((words + kIntegralWarps - 1) / kIntegralWarps, tiles_y),
        kBlockSize, 0, impl->stream>>>(
        gray,
        reinterpret_cast<const unsigned int *>(integral),
        mask0,
        mask1,
        width,
        height,
        gated,
        control);
    profile_mark_prefixed(impl, profile_prefix, "threshold");

    for (size_t window_index = 2; window_index < windows.size();
         ++window_index) {
        const int radius = (windows[window_index] - 1) / 2;
        const int span = 2 * radius + 1;
        int denominator = 4 * span;
        if (denominator < 256) {
            denominator = 256;
        }
        int tiles = height / denominator;
        if (tiles < 1) {
            tiles = 1;
        }
        if (tiles > 12) {
            tiles = 12;
        }
        marker_threshold_bits_window_kernel<<<
            dim3((words + kIntegralWarps - 1) / kIntegralWarps,
                 static_cast<unsigned int>(tiles)),
            kBlockSize>>>(
            gray,
            reinterpret_cast<const unsigned int *>(integral),
            mask_ptrs[window_index],
            width,
            height,
            radius,
            gated,
            control);
        profile_mark_prefixed(impl, profile_prefix, "threshold");
    }

    for (size_t window_index = 0; window_index < windows.size();
         ++window_index) {
        const unsigned int *bits = mask_ptrs[window_index];
        unsigned int *reset_a = mask_ptrs[window_index];
        unsigned int *reset_b = mask_ptrs[window_index];
        if (window_index < 2) {
            reset_a = mask0;
            reset_b = mask1;
        }

        marker_reset_window_kernel<<<1, 128, 0, impl->stream>>>(
            reset_a, reset_b, width, height, control, gated);
        marker_runs_kernel<false><<<marker_grid(height), kBlockSize, 0, impl->stream>>>(
            bits,
            width,
            height,
            words,
            max_runs_per_row,
            runs,
            row_counts,
            parent,
            control,
            gated);
        marker_ccl_union_kernel<true><<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            runs,
            parent,
            gated,
            control);
        marker_ccl_roots_kernel<<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            parent,
            root_key,
            seeds,
            comp_area,
            comp_bbox,
            control,
            gated);
        marker_ccl_seeds_kernel<false><<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            runs,
            parent,
            root_key,
            seeds,
            comp_area,
            comp_bbox,
            control,
            gated);
        marker_components_to_raw_kernel<false>
            <<<dim3(kMarkerTraceBlocks), kBlockSize, 0, impl->stream>>>(
                bits,
                width,
                height,
                words,
                seeds,
                comp_area,
                comp_bbox,
                trace_scratch,
                layout.max_trace_points,
                raw,
                control,
                windows[window_index],
                gated);
        profile_mark_prefixed(impl, profile_prefix, "subpass_dark");

        marker_reset_window_kernel<<<1, 128, 0, impl->stream>>>(
            reset_a, reset_b, width, height, control, gated);
        marker_runs_kernel<true><<<marker_grid(height), kBlockSize, 0, impl->stream>>>(
            bits,
            width,
            height,
            words,
            max_runs_per_row,
            runs,
            row_counts,
            parent,
            control,
            gated);
        marker_ccl_union_kernel<false><<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            runs,
            parent,
            gated,
            control);
        marker_ccl_roots_kernel<<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            parent,
            root_key,
            seeds,
            comp_area,
            comp_bbox,
            control,
            gated);
        marker_ccl_seeds_kernel<true><<<marker_row_grid(height), kBlockSize, 0, impl->stream>>>(
            width,
            height,
            max_runs_per_row,
            row_counts,
            runs,
            parent,
            root_key,
            seeds,
            comp_area,
            comp_bbox,
            control,
            gated);
        marker_components_to_raw_kernel<true>
            <<<dim3(kMarkerTraceBlocks), kBlockSize, 0, impl->stream>>>(
                bits,
                width,
                height,
                words,
                seeds,
                comp_area,
                comp_bbox,
                trace_scratch,
                layout.max_trace_points,
                raw,
                control,
                windows[window_index],
                gated);
        profile_mark_prefixed(impl, profile_prefix, "subpass_invert");
    }

    marker_reorder_raw_kernel
        <<<marker_grid(kMaxMarkerCandidates), kBlockSize, 0, impl->stream>>>(
            raw,
            control,
            gated);
    profile_mark_prefixed(impl, profile_prefix, "reorder");
    marker_sort_trees_kernel<<<1, kBlockSize, 0, impl->stream>>>(
        raw,
        trees,
        control,
        gated);
    profile_mark_prefixed(impl, profile_prefix, "sort");
    marker_group_conflicts_kernel
        <<<marker_grid(kMaxMarkerCandidates, 32), 32, 0, impl->stream>>>(
            trees,
            control,
            conflict_count,
            conflict_list,
            gated);
    profile_mark_prefixed(impl, profile_prefix, "conflicts");
    marker_group_select_kernel<<<1, 1, 0, impl->stream>>>(
        trees,
        selected_trees,
        gid,
        group_next,
        group_head,
        group_tail,
        group_size,
        sel_flag,
        group_members,
        conflict_count,
        conflict_list,
        width,
        height,
        adaptive,
        control,
        gated);
    profile_mark_prefixed(impl, profile_prefix, "group_select");
    marker_hierarchy_kernel<<<1, kBlockSize, 0, impl->stream>>>(
        selected_trees,
        control,
        gated);
    profile_mark_prefixed(impl, profile_prefix, "hierarchy");
    marker_identify_kernel<<<1, kIdentifyThreads, 0, impl->stream>>>(
        gray,
        width,
        height,
        selected_trees,
        control,
        adaptive,
        gated);
    profile_mark_prefixed(impl, profile_prefix, "identify");
}

static void launch_marker_pipeline(
    DecoderImpl *impl,
    const unsigned char *primary_gray,
    int primary_width,
    int primary_height,
    float primary_scale,
    int retry_allowed)
{
    unsigned char *work = impl->work_buf;
    const GpuWorkLayout &layout = impl->work_layout;
    GpuControl *control = reinterpret_cast<GpuControl *>(
        work + layout.off_control);
    GpuCandidate *selected_trees = reinterpret_cast<GpuCandidate *>(
        work + layout.off_trees_tmp);
    const unsigned char *full_gray = impl->dev_buf + impl->off_gray;

    cudaMemsetAsync(control, 0, sizeof(GpuControl), impl->stream);

    launch_marker_pass(
        impl,
        primary_gray,
        primary_width,
        primary_height,
        impl->marker_windows,
        0,
        "primary.");
    if (retry_allowed != 0) {
        marker_retry_dispatch_kernel<<<1, 1, 0, impl->stream>>>(control, retry_allowed);
        profile_mark(impl, "retry_dispatch");
        marker_pass_begin_kernel<<<1, 1, 0, impl->stream>>>(control, 1);
        launch_marker_pass(
            impl,
            full_gray,
            impl->width,
            impl->height,
            impl->marker_windows,
            1,
            "retry.");
    }

    marker_rotate_corners_kernel
        <<<marker_grid(kMaxMarkerCandidates), kBlockSize, 0, impl->stream>>>(
            selected_trees,
            control,
            0);
    profile_mark(impl, "rotate");
    marker_refine_kernel<<<16, kBlockSize, 0, impl->stream>>>(
            primary_gray,
            primary_width,
            primary_height,
            full_gray,
            impl->width,
            impl->height,
            selected_trees,
            control,
            0);
    profile_mark(impl, "refine");
    marker_finalize_kernel<<<1, 1, 0, impl->stream>>>(
        selected_trees,
        control,
        impl->dev_buf + impl->off_marker,
        impl->width,
        impl->height,
        primary_width,
        primary_height,
        primary_scale);
    profile_mark(impl, "finalize");
}

static bool launch_frame(
    DecoderImpl *impl,
    AVFrame *frame,
    bool want_color,
    bool want_inference,
    bool retry_allowed,
    bool copy_gray,
    long long fallback_pts,
    std::string *error)
{
    if (impl->pending.active) {
        *error = "internal error: a previous CUDA frame is still pending";
        return false;
    }
    if (frame->format != AV_PIX_FMT_CUDA) {
        *error = "cuvid decoder returned a non-CUDA frame";
        return false;
    }
    if (frame->width != impl->width || frame->height != impl->height) {
        *error = "decoded frame size changed from the stream header";
        return false;
    }
    if (frame->data[0] == nullptr || frame->data[1] == nullptr) {
        *error = "cuvid decoder returned empty frame planes";
        return false;
    }
    const int y_stride = frame->linesize[0];
    const int uv_stride = frame->linesize[1];
    if (y_stride < impl->width || uv_stride < 2 * ((impl->width + 1) / 2)) {
        *error = "cuvid decoder returned an unexpected plane stride";
        return false;
    }
    const unsigned char *y_plane = frame->data[0];
    const unsigned char *uv_plane = frame->data[1];

    const size_t full_pixels = static_cast<size_t>(impl->width) * impl->height;
    if (full_pixels == 0) {
        *error = "empty frame work grid";
        return false;
    }
    const bool compute_bgr = want_color;
    const bool compute_inf = want_inference && impl->inf_width > 0;
    const int rows = impl->height + impl->det_height +
        (compute_inf ? impl->inf_height : 0);
    const ColorParams color = color_params_for_frame(frame);

    /* CUVID enqueues decode/copy work on the legacy default stream. Record
     * an event there and make the private marker stream wait for it before
     * touching the decoded frame planes. */
    cudaError_t err = cudaEventRecord(impl->decode_event, nullptr);
    if (err == cudaSuccess) {
        err = cudaStreamWaitEvent(impl->stream, impl->decode_event, 0);
    }
    if (err != cudaSuccess) {
        *error = std::string("CUDA decode synchronization failed: ") +
            cudaGetErrorString(err);
        return false;
    }

    impl->profile_count = 0;
    profile_mark(impl, "begin");
    const auto profile_started = std::chrono::steady_clock::now();

    err = cudaMemsetAsync(
        impl->dev_buf + impl->off_stats,
        0,
        kStatsFloats * sizeof(float),
        impl->stream);
    if (err != cudaSuccess) {
        *error = std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err);
        return false;
    }

    fused_nv12_kernel<<<dim3(rows), kBlockSize, 0, impl->stream>>>(
        y_plane,
        uv_plane,
        y_stride,
        uv_stride,
        impl->width,
        impl->height,
        impl->dev_buf + impl->off_gray,
        impl->det_width > 0 ? impl->dev_buf + impl->off_det : nullptr,
        impl->det_width,
        impl->det_height,
        compute_bgr ? impl->dev_buf + impl->off_bgr : nullptr,
        compute_inf ? impl->dev_buf + impl->off_inf : nullptr,
        impl->inf_width,
        impl->inf_height,
        reinterpret_cast<float *>(impl->dev_buf + impl->off_stats),
        color);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        *error = std::string("fused NV12 kernel launch failed: ") + cudaGetErrorString(err);
        return false;
    }
    profile_mark(impl, "preprocess");

    const bool use_detection =
        impl->det_width > 0 && impl->det_height > 0;
    const unsigned char *primary_gray = use_detection
        ? impl->dev_buf + impl->off_det
        : impl->dev_buf + impl->off_gray;
    const int primary_width = use_detection ? impl->det_width : impl->width;
    const int primary_height = use_detection ? impl->det_height : impl->height;
    const float primary_scale = use_detection
        ? static_cast<float>(impl->det_width) / static_cast<float>(impl->width)
        : 1.0f;
    launch_marker_pipeline(
        impl,
        primary_gray,
        primary_width,
        primary_height,
        primary_scale,
        retry_allowed ? 1 : 0);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        *error = std::string("marker pipeline launch failed: ") + cudaGetErrorString(err);
        return false;
    }

    const int slot = acquire_host_slot(impl, error);
    if (slot < 0) {
        return false;
    }
    unsigned char *host_slot = impl->slots[static_cast<size_t>(slot)].ptr;
    const size_t stats_bytes = kStatsFloats * sizeof(float);
    const size_t marker_bytes = kMarkerRegionBytes;
    bool copied = true;
    const bool can_skip_gray = !copy_gray && !use_detection;
    if (can_skip_gray) {
        /* Full-resolution GPU marker results already carry refined corners.
         * Skip the large gray plane; after the marker stream completes the
         * small marker header is validated on the host, and only a malformed
         * result triggers a recovery gray copy for CPU fallback. */
        copied = copy_stage(impl, host_slot, impl->off_stats, stats_bytes, error) &&
            copy_stage(
                impl, host_slot, impl->off_marker, marker_bytes, error);
        if (copied) {
            if (compute_bgr && compute_inf) {
                copied = copy_stage(
                    impl,
                    host_slot,
                    impl->off_bgr,
                    impl->off_stats - impl->off_bgr,
                    error);
            } else if (compute_bgr) {
                copied = copy_stage(
                    impl,
                    host_slot,
                    impl->off_bgr,
                    impl->off_inf - impl->off_bgr,
                    error);
            } else if (compute_inf) {
                copied = copy_stage(
                    impl,
                    host_slot,
                    impl->off_inf,
                    impl->off_stats - impl->off_inf,
                    error);
            }
        }
    } else if (compute_bgr && compute_inf) {
        /* One bulk copy covers every plane, the stats block and marker region. */
        copied = copy_stage(
            impl, host_slot, 0, impl->total_bytes, error);
    } else if (compute_bgr) {
        copied = copy_stage(impl, host_slot, 0, impl->off_inf, error) &&
            copy_stage(impl, host_slot, impl->off_stats, stats_bytes, error) &&
            copy_stage(impl, host_slot, impl->off_marker, marker_bytes, error);
    } else if (compute_inf) {
        copied = copy_stage(impl, host_slot, 0, impl->off_bgr, error) &&
            copy_stage(
                impl,
                host_slot,
                impl->off_inf,
                impl->off_stats - impl->off_inf,
                error) &&
            copy_stage(impl, host_slot, impl->off_stats, stats_bytes, error) &&
            copy_stage(impl, host_slot, impl->off_marker, marker_bytes, error);
    } else {
        copied = copy_stage(impl, host_slot, 0, impl->off_bgr, error) &&
            copy_stage(impl, host_slot, impl->off_stats, stats_bytes, error) &&
            copy_stage(impl, host_slot, impl->off_marker, marker_bytes, error);
    }
    if (!copied) {
        release_host_slot(impl, slot);
        return false;
    }
    profile_mark(impl, "copy");

    const double launch_host_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - profile_started).count();
    PendingFrame &pending = impl->pending;
    pending.active = true;
    pending.slot = slot;
    pending.pts = frame->pts != AV_NOPTS_VALUE ? frame->pts : fallback_pts;
    pending.can_skip_gray = can_skip_gray;
    pending.has_color = compute_bgr;
    pending.has_inference = compute_inf;
    pending.tag = ++impl->pending_tag;
    pending.launch_host_ms = launch_host_ms;
    return true;
}

static bool finalize_pending(
    DecoderImpl *impl,
    std::vector<FrameResult> *results,
    std::string *error)
{
    if (!impl->pending.active) {
        return true;
    }
    const auto finalize_started = std::chrono::steady_clock::now();
    const PendingFrame pending = impl->pending;
    unsigned char *host = impl->slots[static_cast<size_t>(pending.slot)].ptr;
    cudaError_t err = cudaStreamSynchronize(impl->stream);
    if (err != cudaSuccess) {
        release_host_slot(impl, pending.slot);
        impl->pending = PendingFrame{};
        av_frame_unref(impl->pending_frame);
        *error = std::string("cudaStreamSynchronize failed: ") +
            cudaGetErrorString(err);
        return false;
    }
    if (pending.can_skip_gray) {
        MarkerHeader *header = reinterpret_cast<MarkerHeader *>(
            host + impl->off_marker);
        const bool marker_valid =
            header->magic == kMarkerMagic &&
            header->status == 0 &&
            std::isfinite(header->scale) &&
            header->scale == 1.0f &&
            header->width == impl->width &&
            header->height == impl->height &&
            header->count >= 0 &&
            header->count <= kMarkerMaxResults;
        if (marker_valid) {
            header->reserved[0] = 1;  /* gray plane intentionally omitted */
        } else {
            /* Malformed GPU markers fall back to CPU; recover the skipped
             * full-resolution gray plane before publishing the frame. */
            if (!copy_stage(impl, host, 0, impl->off_bgr, error)) {
                release_host_slot(impl, pending.slot);
                impl->pending = PendingFrame{};
                av_frame_unref(impl->pending_frame);
                return false;
            }
            err = cudaStreamSynchronize(impl->stream);
            if (err != cudaSuccess) {
                release_host_slot(impl, pending.slot);
                impl->pending = PendingFrame{};
                av_frame_unref(impl->pending_frame);
                *error = std::string("cudaStreamSynchronize failed: ") +
                    cudaGetErrorString(err);
                return false;
            }
        }
    }
    const double finalize_host_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - finalize_started).count();
    profile_finish_frame(impl, pending.launch_host_ms + finalize_host_ms);

    const size_t full_pixels = static_cast<size_t>(impl->width) * impl->height;
    float partial[kStatsFloats];
    std::memcpy(partial, host + impl->off_stats, sizeof(partial));
    float sum = 0.0f;
    for (int index = 0; index < kStatsFloats; ++index) {
        if (std::isfinite(partial[index]) && partial[index] > 0.0f) {
            sum += partial[index];
        }
    }
    FrameResult result;
    result.slot = pending.slot;
    result.pts = pending.pts;
    result.has_color = pending.has_color;
    result.has_inference = pending.has_inference;
    result.brightness = sum / (255.0f * static_cast<float>(full_pixels));
    results->push_back(result);
    impl->pending = PendingFrame{};
    av_frame_unref(impl->pending_frame);
    return true;
}

/* Drain frames currently ready from libavcodec.  Each decoded frame starts
 * the asynchronous preprocessing/marker pipeline; only the most recent one
 * stays pending so the next decode() call can overlap its marker work with
 * the next NVDEC packet submission. */
static bool drain_available_frames(
    DecoderImpl *impl,
    bool want_color,
    bool want_inference,
    bool retry_allowed,
    bool copy_gray,
    bool hold_pending,
    long long *out_pts,
    std::vector<FrameResult> *results,
    std::string *error)
{
    while (true) {
        av_frame_unref(impl->frame);
        int ret = avcodec_receive_frame(impl->ctx, impl->frame);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            return true;
        }
        if (ret < 0) {
            *error = std::string("cuvid receive_frame failed: ") + av_error_string(ret);
            return false;
        }
        if (impl->pending.active) {
            if (!finalize_pending(impl, results, error)) {
                av_frame_unref(impl->frame);
                return false;
            }
        }
        std::swap(impl->frame, impl->pending_frame);
        const long long fallback_pts = *out_pts;
        if (!launch_frame(
                impl,
                impl->pending_frame,
                want_color,
                want_inference,
                retry_allowed,
                copy_gray,
                fallback_pts,
                error)) {
            av_frame_unref(impl->pending_frame);
            return false;
        }
        *out_pts = impl->pending.pts;
        if (!hold_pending) {
            if (!finalize_pending(impl, results, error)) {
                return false;
            }
        }
    }
}

static bool send_packet_and_drain(
    DecoderImpl *impl,
    const unsigned char *data,
    size_t size,
    long long pts,
    bool keyframe,
    bool flush,
    bool want_color,
    bool want_inference,
    bool retry_allowed,
    bool copy_gray,
    bool hold_pending,
    long long *out_pts,
    std::vector<FrameResult> *results,
    std::string *error)
{
    if (impl->failed) {
        *error = "CUDA decoder has already failed";
        return false;
    }
    if (impl->closed) {
        *error = "CUDA decoder is closed";
        return false;
    }
    if (flush) {
        if (impl->flushing) {
            return true;
        }
        impl->flushing = true;
        int ret = avcodec_send_packet(impl->ctx, nullptr);
        for (int attempt = 0; ret == AVERROR(EAGAIN) && attempt < 3; ++attempt) {
            if (!drain_available_frames(
                    impl,
                    want_color,
                    want_inference,
                    false,
                    true,
                    false,
                    out_pts,
                    results,
                    error)) {
                impl->failed = true;
                return false;
            }
            ret = avcodec_send_packet(impl->ctx, nullptr);
        }
        if (ret < 0 && ret != AVERROR_EOF) {
            *error = std::string("cuvid flush failed: ") + av_error_string(ret);
            impl->failed = true;
            return false;
        }
        if (!drain_available_frames(
                impl,
                want_color,
                want_inference,
                false,
                true,
                false,
                out_pts,
                results,
                error)) {
            impl->failed = true;
            return false;
        }
        if (!finalize_pending(impl, results, error)) {
            impl->failed = true;
            return false;
        }
        return true;
    }
    if (impl->flushing) {
        *error = "CUDA decoder is flushing";
        return false;
    }
    if (impl->pkt == nullptr) {
        *error = "CUDA decoder packet is not allocated";
        return false;
    }
    if (size > static_cast<size_t>(INT32_MAX)) {
        *error = "H.264 access unit is too large";
        return false;
    }
    if (av_new_packet(impl->pkt, static_cast<int>(size)) < 0) {
        *error = "could not allocate an H.264 packet";
        return false;
    }
    if (size > 0) {
        std::memcpy(impl->pkt->data, data, size);
    }
    impl->pkt->pts = pts;
    impl->pkt->dts = pts;
    impl->pkt->flags = keyframe ? AV_PKT_FLAG_KEY : 0;
    const bool had_pending = impl->pending.active;
    const unsigned long long prior_pending_tag =
        had_pending ? impl->pending.tag : 0;
    int ret = avcodec_send_packet(impl->ctx, impl->pkt);
    for (int attempt = 0; ret == AVERROR(EAGAIN) && attempt < 3; ++attempt) {
        /* The decoder's input queue was full. Drain its ready frames and
         * resend the same access unit instead of silently dropping a frame
         * from the reference chain. */
        if (!drain_available_frames(
                impl,
                want_color,
                want_inference,
                retry_allowed,
                copy_gray,
                hold_pending,
                out_pts,
                results,
                error)) {
            av_packet_unref(impl->pkt);
            impl->failed = true;
            return false;
        }
        ret = avcodec_send_packet(impl->ctx, impl->pkt);
    }
    av_packet_unref(impl->pkt);
    if (ret < 0) {
        *error = std::string("cuvid send_packet failed: ") + av_error_string(ret);
        impl->failed = true;
        return false;
    }
    if (!drain_available_frames(
            impl,
            want_color,
            want_inference,
            retry_allowed,
            copy_gray,
            hold_pending,
            out_pts,
            results,
            error)) {
        impl->failed = true;
        return false;
    }
    if (had_pending && impl->pending.active &&
        impl->pending.tag == prior_pending_tag) {
        if (!finalize_pending(impl, results, error)) {
            impl->failed = true;
            return false;
        }
    }
    return true;
}

/* Pinned host buffer exposed as a read-only/writable bytes-like object. */
static int pinned_getbuffer(PyObject *exporter, Py_buffer *view, int flags)
{
    PinnedBufferObject *self = reinterpret_cast<PinnedBufferObject *>(exporter);
    if (self->ptr == nullptr) {
        PyErr_SetString(PyExc_BufferError, "pinned frame buffer is released");
        return -1;
    }
    return PyBuffer_FillInfo(
        view,
        exporter,
        self->ptr,
        static_cast<Py_ssize_t>(self->size),
        0,
        flags);
}

static void pinned_dealloc(PyObject *exporter)
{
    PinnedBufferObject *self = reinterpret_cast<PinnedBufferObject *>(exporter);
    PyObject *owner = self->owner;
    self->owner = nullptr;
    if (owner != nullptr) {
        CudaDecoderObject *decoder = reinterpret_cast<CudaDecoderObject *>(owner);
        if (decoder->impl != nullptr) {
            release_host_slot(decoder->impl, self->slot_index);
        }
        Py_DECREF(owner);
    }
    Py_TYPE(exporter)->tp_free(exporter);
}

static PyBufferProcs pinned_buffer_procs = {
    pinned_getbuffer,
    nullptr,
};

static PyObject *pinned_get_has_color(PyObject *exporter, void *closure)
{
    (void)closure;
    PinnedBufferObject *self = reinterpret_cast<PinnedBufferObject *>(exporter);
    return PyBool_FromLong(self->has_color);
}

static PyObject *pinned_get_has_inference(PyObject *exporter, void *closure)
{
    (void)closure;
    PinnedBufferObject *self = reinterpret_cast<PinnedBufferObject *>(exporter);
    return PyBool_FromLong(self->has_inference);
}

static PyGetSetDef pinned_getset[] = {
    {"has_color", pinned_get_has_color, nullptr, nullptr, nullptr},
    {"has_inference", pinned_get_has_inference, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyTypeObject PinnedBuffer_Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyObject *build_result_list(
    CudaDecoderObject *self,
    const std::vector<FrameResult> &results)
{
    DecoderImpl *impl = self->impl;
    PyObject *list = PyList_New(static_cast<Py_ssize_t>(results.size()));
    if (list == nullptr) {
        for (const FrameResult &result : results) {
            release_host_slot(impl, result.slot);
        }
        return nullptr;
    }
    for (size_t index = 0; index < results.size(); ++index) {
        const FrameResult &result = results[index];
        PinnedBufferObject *buffer = PyObject_New(PinnedBufferObject, &PinnedBuffer_Type);
        if (buffer == nullptr) {
            for (size_t rest = index; rest < results.size(); ++rest) {
                release_host_slot(impl, results[rest].slot);
            }
            Py_DECREF(list);
            return nullptr;
        }
        buffer->owner = reinterpret_cast<PyObject *>(self);
        Py_INCREF(self);
        buffer->slot_index = result.slot;
        buffer->ptr = impl->slots[static_cast<size_t>(result.slot)].ptr;
        buffer->size = impl->total_bytes;
        buffer->has_color = result.has_color ? 1 : 0;
        buffer->has_inference = result.has_inference ? 1 : 0;

        PyObject *tuple = PyTuple_New(3);
        PyObject *brightness = PyFloat_FromDouble(static_cast<double>(result.brightness));
        PyObject *pts = PyLong_FromLongLong(result.pts);
        if (tuple == nullptr || brightness == nullptr || pts == nullptr) {
            Py_XDECREF(tuple);
            Py_XDECREF(brightness);
            Py_XDECREF(pts);
            Py_DECREF(buffer);
            for (size_t rest = index + 1; rest < results.size(); ++rest) {
                release_host_slot(impl, results[rest].slot);
            }
            Py_DECREF(list);
            return nullptr;
        }
        PyTuple_SET_ITEM(tuple, 0, reinterpret_cast<PyObject *>(buffer));
        PyTuple_SET_ITEM(tuple, 1, brightness);
        PyTuple_SET_ITEM(tuple, 2, pts);
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(index), tuple);
    }
    return list;
}

static PyObject *cuda_decoder_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    (void)args;
    (void)kwds;
    CudaDecoderObject *self =
        reinterpret_cast<CudaDecoderObject *>(type->tp_alloc(type, 0));
    if (self != nullptr) {
        self->impl = nullptr;
    }
    return reinterpret_cast<PyObject *>(self);
}

static int cuda_decoder_init(
    CudaDecoderObject *self,
    PyObject *args,
    PyObject *kwds)
{
    static const char *kwlist[] = {
        "width",
        "height",
        "detection_width",
        "detection_height",
        "inference_width",
        "inference_height",
        "codec",
        "marker_size",
        "horizontal_fov_deg",
        "focal_length_px",
        nullptr,
    };
    int width = 0;
    int height = 0;
    int det_width = 0;
    int det_height = 0;
    int inf_width = 0;
    int inf_height = 0;
    const char *codec_name = "h264";
    double marker_size = 0.08;
    double horizontal_fov_deg = 60.0;
    double focal_length_px = 0.0;
    if (!PyArg_ParseTupleAndKeywords(
            args,
            kwds,
            "ii|iiiisddd",
            const_cast<char **>(kwlist),
            &width,
            &height,
            &det_width,
            &det_height,
            &inf_width,
            &inf_height,
            &codec_name,
            &marker_size,
            &horizontal_fov_deg,
            &focal_length_px)) {
        return -1;
    }
    bool use_hevc = false;
    if (codec_name != nullptr &&
        (std::strcmp(codec_name, "h264") == 0 ||
         std::strcmp(codec_name, "avc") == 0)) {
        use_hevc = false;
    } else if (codec_name != nullptr &&
               (std::strcmp(codec_name, "hevc") == 0 ||
                std::strcmp(codec_name, "h265") == 0)) {
        use_hevc = true;
    } else {
        PyErr_SetString(
            PyExc_ValueError,
            "codec must be 'h264' or 'hevc'");
        return -1;
    }
    if (width < 16 || height < 16 || width > 8192 || height > 8192) {
        PyErr_SetString(PyExc_ValueError, "invalid CUDA decoder dimensions");
        return -1;
    }
    if ((det_width == 0) != (det_height == 0) || det_width < 0 || det_height < 0 ||
        det_width > width || det_height > height) {
        PyErr_SetString(PyExc_ValueError, "invalid detection output dimensions");
        return -1;
    }
    if ((inf_width == 0) != (inf_height == 0) || inf_width < 0 || inf_height < 0 ||
        inf_width > width || inf_height > height) {
        PyErr_SetString(PyExc_ValueError, "invalid inference output dimensions");
        return -1;
    }
    if (!(marker_size > 0.0) || !(horizontal_fov_deg > 0.0) ||
        focal_length_px < 0.0) {
        PyErr_SetString(PyExc_ValueError, "invalid marker geometry");
        return -1;
    }
    if (self->impl != nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA decoder is already initialized");
        return -1;
    }

    DecoderImpl *impl = new (std::nothrow) DecoderImpl();
    if (impl == nullptr) {
        PyErr_NoMemory();
        return -1;
    }
    self->impl = impl;
    impl->width = width;
    impl->height = height;
    impl->det_width = det_width;
    impl->det_height = det_height;
    impl->inf_width = inf_width;
    impl->inf_height = inf_height;
    impl->marker_size_m = marker_size;
    impl->horizontal_fov_deg = horizontal_fov_deg;
    impl->focal_length_px = focal_length_px;
    impl->marker_windows = compute_marker_windows(
        width,
        height,
        marker_size,
        horizontal_fov_deg,
        focal_length_px);

    std::string error;
    const char *decoder_name = use_hevc ? "hevc_cuvid" : "h264_cuvid";
    const AVCodec *codec = avcodec_find_decoder_by_name(decoder_name);
    if (codec == nullptr) {
        error = std::string("ffmpeg/libavcodec was built without the ") +
            decoder_name + " decoder";
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return -1;
    }
    int ret = av_hwdevice_ctx_create(
        &impl->hw_device,
        AV_HWDEVICE_TYPE_CUDA,
        nullptr,
        nullptr,
        0);
    if (ret < 0) {
        error = "could not create a CUDA hardware device: " + av_error_string(ret);
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return -1;
    }
    AVHWDeviceContext *device_ctx =
        reinterpret_cast<AVHWDeviceContext *>(impl->hw_device->data);
    AVCUDADeviceContext *cuda_device =
        reinterpret_cast<AVCUDADeviceContext *>(device_ctx->hwctx);
    impl->cuda_ctx = cuda_device->cuda_ctx;
    if (impl->cuda_ctx == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA hardware context has no CUcontext");
        return -1;
    }

    impl->ctx = avcodec_alloc_context3(codec);
    if (impl->ctx == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "could not allocate the CUVID context");
        return -1;
    }
    impl->ctx->hw_device_ctx = av_buffer_ref(impl->hw_device);
    if (impl->ctx->hw_device_ctx == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "could not reference the CUDA device");
        return -1;
    }
    impl->ctx->get_format = get_cuda_format;
    impl->ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    impl->ctx->pkt_timebase = AVRational{1, 240};
    ret = avcodec_open2(impl->ctx, codec, nullptr);
    if (ret < 0) {
        error = std::string("could not open ") + decoder_name + ": " +
            av_error_string(ret);
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return -1;
    }
    impl->frame = av_frame_alloc();
    impl->pending_frame = av_frame_alloc();
    impl->pkt = av_packet_alloc();
    if (impl->frame == nullptr || impl->pending_frame == nullptr ||
        impl->pkt == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "could not allocate CUVID frame buffers");
        return -1;
    }

    const size_t gray_bytes = static_cast<size_t>(width) * height;
    const size_t det_bytes = static_cast<size_t>(det_width) * det_height;
    const size_t bgr_bytes = gray_bytes * 3;
    const size_t inf_bytes = static_cast<size_t>(inf_width) * inf_height * 3;
    impl->off_gray = 0;
    impl->off_det = align_up(impl->off_gray + gray_bytes, 256);
    impl->off_bgr = align_up(impl->off_det + det_bytes, 256);
    impl->off_inf = align_up(impl->off_bgr + bgr_bytes, 256);
    impl->off_stats = align_up(impl->off_inf + inf_bytes, 256);
    impl->off_marker = align_up(
        impl->off_stats + kStatsFloats * sizeof(float), 256);
    impl->total_bytes = align_up(
        impl->off_marker + kMarkerRegionBytes, 256);
    build_work_layout(
        &impl->work_layout,
        width,
        height,
        static_cast<int>(impl->marker_windows.size()));

    if (!push_cuda_context(impl->cuda_ctx, &error)) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return -1;
    }
    bool ok = true;
    cudaError_t ce = cudaStreamCreateWithFlags(
        &impl->stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        error = std::string("cudaStreamCreateWithFlags failed: ") +
            cudaGetErrorString(ce);
        ok = false;
    }
    if (ok) {
        ce = cudaEventCreateWithFlags(
            &impl->decode_event, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            error = std::string("cudaEventCreateWithFlags failed: ") +
                cudaGetErrorString(ce);
            ok = false;
        }
    }
    if (ok) {
        ce = cudaMalloc(&impl->dev_buf, impl->total_bytes);
    }
    if (ok && ce != cudaSuccess) {
        error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
        ok = false;
    }
    if (ok) {
        ce = cudaMalloc(&impl->work_buf, impl->work_layout.total_bytes);
        if (ce != cudaSuccess) {
            error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
            ok = false;
        }
    }
    if (ok) {
        ce = cudaMemsetAsync(
            impl->work_buf, 0, impl->work_layout.total_bytes, impl->stream);
        if (ce != cudaSuccess) {
            error = std::string("cudaMemset failed: ") + cudaGetErrorString(ce);
            ok = false;
        } else {
            ce = cudaStreamSynchronize(impl->stream);
            if (ce != cudaSuccess) {
                error = std::string("cudaStreamSynchronize failed: ") +
                    cudaGetErrorString(ce);
                ok = false;
            }
        }
    }
    if (ok) {
        /* Keep a few slots warm so the steady-state path never allocates. */
        for (int index = 0; index < 8; ++index) {
            unsigned char *ptr = nullptr;
            ce = cudaHostAlloc(&ptr, impl->total_bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                error = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(ce);
                ok = false;
                break;
            }
            impl->slots.push_back(HostSlot{ptr, impl->total_bytes, false});
        }
    }
    if (!ok && impl->stream != nullptr) {
        cudaStreamDestroy(impl->stream);
        impl->stream = nullptr;
    }
    if (!ok && impl->decode_event != nullptr) {
        cudaEventDestroy(impl->decode_event);
        impl->decode_event = nullptr;
    }
    pop_cuda_context();
    if (!ok) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return -1;
    }
    return 0;
}

static PyObject *cuda_decoder_decode(
    CudaDecoderObject *self,
    PyObject *args,
    PyObject *kwds)
{
    static const char *kwlist[] = {
        "data",
        "pts",
        "keyframe",
        "color",
        "inference",
        "retry_allowed",
        "copy_gray",
        "pipeline",
        nullptr,
    };
    PyObject *data_obj = nullptr;
    long long pts = 0;
    int keyframe = 0;
    int color = 1;
    int inference = 1;
    int retry_allowed = 0;
    int copy_gray = 1;
    int pipeline = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args,
            kwds,
            "O|Lpppppp",
            const_cast<char **>(kwlist),
            &data_obj,
            &pts,
            &keyframe,
            &color,
            &inference,
            &retry_allowed,
            &copy_gray,
            &pipeline)) {
        return nullptr;
    }
    DecoderImpl *impl = self->impl;
    if (impl == nullptr || impl->closed || impl->failed) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA decoder is not usable");
        return nullptr;
    }
    Py_buffer input;
    if (PyObject_GetBuffer(data_obj, &input, PyBUF_SIMPLE) != 0) {
        return nullptr;
    }
    if (input.len > static_cast<Py_ssize_t>(INT32_MAX)) {
        PyBuffer_Release(&input);
        PyErr_SetString(PyExc_ValueError, "access unit is too large");
        return nullptr;
    }
    std::string error;
    std::vector<FrameResult> results;
    long long out_pts = pts;
    bool ok = true;

    Py_BEGIN_ALLOW_THREADS
    if (!push_cuda_context(impl->cuda_ctx, &error)) {
        ok = false;
    } else {
        ok = send_packet_and_drain(
            impl,
            static_cast<const unsigned char *>(input.buf),
            static_cast<size_t>(input.len),
            pts,
            keyframe != 0,
            false,
            color != 0,
            inference != 0,
            retry_allowed != 0,
            copy_gray != 0,
            pipeline != 0,
            &out_pts,
            &results,
            &error);
        pop_cuda_context();
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&input);
    if (!ok) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return nullptr;
    }
    return build_result_list(self, results);
}

static PyObject *cuda_decoder_flush(CudaDecoderObject *self, PyObject *args)
{
    (void)args;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr || impl->closed) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA decoder is not usable");
        return nullptr;
    }
    std::string error;
    std::vector<FrameResult> results;
    long long out_pts = 0;
    bool ok = true;
    Py_BEGIN_ALLOW_THREADS
    if (!push_cuda_context(impl->cuda_ctx, &error)) {
        ok = false;
    } else {
        ok = send_packet_and_drain(
            impl,
            nullptr,
            0,
            0,
            false,
            true,
            true,
            true,
            false,
            true,
            false,
            &out_pts,
            &results,
            &error);
        pop_cuda_context();
    }
    Py_END_ALLOW_THREADS
    if (!ok) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return nullptr;
    }
    return build_result_list(self, results);
}

static PyObject *cuda_decoder_flush_pending(
    CudaDecoderObject *self,
    PyObject *args)
{
    (void)args;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr || impl->closed || impl->failed) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA decoder is not usable");
        return nullptr;
    }
    std::vector<FrameResult> results;
    std::string error;
    bool ok = true;
    if (impl->pending.active) {
        Py_BEGIN_ALLOW_THREADS
        if (!push_cuda_context(impl->cuda_ctx, &error)) {
            ok = false;
        } else {
            ok = finalize_pending(impl, &results, &error);
            pop_cuda_context();
        }
        Py_END_ALLOW_THREADS
    }
    if (!ok) {
        if (impl->cuda_ctx != nullptr) {
            impl->failed = true;
        }
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return nullptr;
    }
    return build_result_list(self, results);
}

static PyObject *cuda_decoder_set_profiling(
    CudaDecoderObject *self,
    PyObject *args)
{
    int enabled = 1;
    if (!PyArg_ParseTuple(args, "|p", &enabled)) {
        return nullptr;
    }
    DecoderImpl *impl = self->impl;
    if (impl == nullptr || impl->closed || impl->failed) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA decoder is not usable");
        return nullptr;
    }
    if (enabled) {
        if (!impl->profile_created) {
            std::string error;
            if (!push_cuda_context(impl->cuda_ctx, &error)) {
                PyErr_SetString(PyExc_RuntimeError, error.c_str());
                return nullptr;
            }
            const bool ok = ensure_profile_events(impl, &error);
            pop_cuda_context();
            if (!ok) {
                PyErr_SetString(PyExc_RuntimeError, error.c_str());
                return nullptr;
            }
        }
        impl->profile_enabled = true;
    } else {
        impl->profile_enabled = false;
    }
    impl->profile_count = 0;
    impl->profile_frames.clear();
    Py_RETURN_NONE;
}

static PyObject *cuda_decoder_take_profiles(
    CudaDecoderObject *self,
    PyObject *args)
{
    (void)args;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr) {
        return PyList_New(0);
    }
    PyObject *outer = PyList_New(
        static_cast<Py_ssize_t>(impl->profile_frames.size()));
    if (outer == nullptr) {
        return nullptr;
    }
    for (size_t frame_index = 0;
         frame_index < impl->profile_frames.size();
         ++frame_index) {
        const std::vector<ProfileEntry> &entries =
            impl->profile_frames[frame_index];
        PyObject *inner = PyList_New(static_cast<Py_ssize_t>(entries.size()));
        if (inner == nullptr) {
            Py_DECREF(outer);
            return nullptr;
        }
        for (size_t entry_index = 0;
             entry_index < entries.size();
             ++entry_index) {
            const ProfileEntry &entry = entries[entry_index];
            PyObject *item = Py_BuildValue(
                "(sf)", entry.name.c_str(), static_cast<double>(entry.ms));
            if (item == nullptr) {
                Py_DECREF(inner);
                Py_DECREF(outer);
                return nullptr;
            }
            PyList_SET_ITEM(
                inner, static_cast<Py_ssize_t>(entry_index), item);
        }
        PyList_SET_ITEM(outer, static_cast<Py_ssize_t>(frame_index), inner);
    }
    impl->profile_frames.clear();
    return outer;
}

static PyObject *cuda_decoder_close(CudaDecoderObject *self, PyObject *args)
{
    (void)args;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr || impl->closed) {
        Py_RETURN_NONE;
    }
    if (impl->cuda_ctx != nullptr) {
        std::string ignored;
        if (push_cuda_context(impl->cuda_ctx, &ignored)) {
            discard_pending(impl);
            release_codec_resources(impl);
            if (impl->dev_buf != nullptr) {
                cudaDeviceSynchronize();
                cudaFree(impl->dev_buf);
                impl->dev_buf = nullptr;
            }
            if (impl->work_buf != nullptr) {
                cudaDeviceSynchronize();
                cudaFree(impl->work_buf);
                impl->work_buf = nullptr;
            }
            if (impl->stream != nullptr) {
                cudaStreamSynchronize(impl->stream);
                cudaStreamDestroy(impl->stream);
                impl->stream = nullptr;
            }
            if (impl->decode_event != nullptr) {
                cudaEventDestroy(impl->decode_event);
                impl->decode_event = nullptr;
            }
            release_profile_events(impl);
            pop_cuda_context();
        } else {
            discard_pending(impl);
            release_codec_resources(impl);
            release_profile_events(impl);
        }
    } else {
        discard_pending(impl);
        release_codec_resources(impl);
        release_profile_events(impl);
    }
    impl->closed = true;
    Py_RETURN_NONE;
}

static void cuda_decoder_dealloc(PyObject *obj)
{
    CudaDecoderObject *self = reinterpret_cast<CudaDecoderObject *>(obj);
    if (self->impl != nullptr) {
        destroy_impl(self->impl);
        self->impl = nullptr;
    }
    Py_TYPE(obj)->tp_free(obj);
}

static PyObject *cuda_decoder_get_plane_offsets(CudaDecoderObject *self, void *closure)
{
    (void)closure;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr) {
        Py_RETURN_NONE;
    }
    return Py_BuildValue(
        "(KKKKKK)",
        static_cast<unsigned long long>(impl->off_gray),
        static_cast<unsigned long long>(impl->off_det),
        static_cast<unsigned long long>(impl->off_bgr),
        static_cast<unsigned long long>(impl->off_inf),
        static_cast<unsigned long long>(impl->off_stats),
        static_cast<unsigned long long>(impl->total_bytes));
}

static PyObject *cuda_decoder_get_marker_offset(CudaDecoderObject *self, void *closure)
{
    (void)closure;
    DecoderImpl *impl = self->impl;
    if (impl == nullptr) {
        Py_RETURN_NONE;
    }
    return PyLong_FromUnsignedLongLong(
        static_cast<unsigned long long>(impl->off_marker));
}

static PyObject *cuda_decoder_get_closed(CudaDecoderObject *self, void *closure)
{
    (void)closure;
    if (self->impl == nullptr || self->impl->closed) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyGetSetDef cuda_decoder_getset[] = {
    {"plane_offsets", reinterpret_cast<getter>(cuda_decoder_get_plane_offsets), nullptr, nullptr, nullptr},
    {"marker_offset", reinterpret_cast<getter>(cuda_decoder_get_marker_offset), nullptr, nullptr, nullptr},
    {"closed", reinterpret_cast<getter>(cuda_decoder_get_closed), nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyMethodDef cuda_decoder_methods[] = {
    {"decode", reinterpret_cast<PyCFunction>(cuda_decoder_decode), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"flush", reinterpret_cast<PyCFunction>(cuda_decoder_flush), METH_NOARGS, nullptr},
    {"flush_pending", reinterpret_cast<PyCFunction>(cuda_decoder_flush_pending), METH_NOARGS, nullptr},
    {"close", reinterpret_cast<PyCFunction>(cuda_decoder_close), METH_NOARGS, nullptr},
    {"set_profiling", reinterpret_cast<PyCFunction>(cuda_decoder_set_profiling), METH_VARARGS, nullptr},
    {"take_profiles", reinterpret_cast<PyCFunction>(cuda_decoder_take_profiles), METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject CudaDecoder_Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

/* Initialize the CUDA driver/primary context once without holding the GIL.
 * The first CUDA runtime call in a process can block for a couple of seconds
 * while the driver loads; doing it on the phone-camera receiver's warmup
 * thread keeps the first WebSocket frames from stalling behind it. */
/* GPU compositor for SteamVR eye exports.  The driver publishes raw RGBA/BGRA
 * eyes in shared memory; this kernel resizes each eye into the phone layout,
 * converts RGB to limited-range I420 and writes the packed Y/U/V planes. */
struct RenderWorkspace {
    void *input = nullptr;
    void *output = nullptr;
    size_t input_capacity = 0;
    size_t output_capacity = 0;
    size_t input_pitch = 0;
    int input_width = 0;
    int input_height = 0;
    cudaTextureObject_t left_texture = 0;
    cudaTextureObject_t right_texture = 0;
    cudaStream_t stream = nullptr;
};

static std::mutex g_render_mutex;
static RenderWorkspace g_render;

static void destroy_render_textures()
{
    if (g_render.left_texture != 0) {
        cudaDestroyTextureObject(g_render.left_texture);
        g_render.left_texture = 0;
    }
    if (g_render.right_texture != 0) {
        cudaDestroyTextureObject(g_render.right_texture);
        g_render.right_texture = 0;
    }
}

__device__ __forceinline__ void sample_render_eye_tex(
    cudaTextureObject_t texture,
    int src_w,
    int src_h,
    int pixel_format,
    int new_w,
    int new_h,
    int offset_x,
    int offset_y,
    int local_x,
    int local_y,
    float &r,
    float &g,
    float &b)
{
    if (local_x < offset_x || local_y < offset_y ||
        local_x >= offset_x + new_w || local_y >= offset_y + new_h) {
        r = 0.0f;
        g = 0.0f;
        b = 0.0f;
        return;
    }
    float sx = (static_cast<float>(local_x - offset_x) + 0.5f) *
                   (static_cast<float>(src_w) / static_cast<float>(new_w)) -
               0.5f;
    float sy = (static_cast<float>(local_y - offset_y) + 0.5f) *
                   (static_cast<float>(src_h) / static_cast<float>(new_h)) -
               0.5f;
    sx = sx < 0.0f ? 0.0f : (sx > static_cast<float>(src_w - 1) ? static_cast<float>(src_w - 1) : sx);
    sy = sy < 0.0f ? 0.0f : (sy > static_cast<float>(src_h - 1) ? static_cast<float>(src_h - 1) : sy);
    const float4 color = tex2D<float4>(texture, sx + 0.5f, sy + 0.5f);
    if (pixel_format == 1) {
        r = color.z * 255.0f;
        g = color.y * 255.0f;
        b = color.x * 255.0f;
    } else {
        r = color.x * 255.0f;
        g = color.y * 255.0f;
        b = color.z * 255.0f;
    }
}

__global__ void render_i420_kernel(
    cudaTextureObject_t left_texture,
    cudaTextureObject_t right_texture,
    int src_w,
    int src_h,
    int pixel_format,
    int layout,
    int eye_w,
    int eye_h,
    int new_w,
    int new_h,
    int offset_x,
    int offset_y,
    int out_w,
    int out_h,
    unsigned char *output)
{
    const int chroma_w = out_w / 2;
    const int total = chroma_w * (out_h / 2);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const int cx = index % chroma_w;
    const int cy = index / chroma_w;
    const int ox = cx * 2;
    const int oy = cy * 2;
    unsigned char *y_plane = output;
    unsigned char *u_plane = output + static_cast<size_t>(out_w) * out_h;
    unsigned char *v_plane = u_plane + static_cast<size_t>(chroma_w) * (out_h / 2);
    int sum_u = 0;
    int sum_v = 0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int gx = ox + dx;
            const int gy = oy + dy;
            bool right_eye = false;
            int local_x = gx;
            int local_y = gy;
            if (layout == 1) {
                if (gx >= eye_w) {
                    right_eye = true;
                    local_x -= eye_w;
                }
            } else if (layout == 2) {
                if (gy >= eye_h) {
                    right_eye = true;
                    local_y -= eye_h;
                }
            }
            float rf = 0.0f;
            float gf = 0.0f;
            float bf = 0.0f;
            sample_render_eye_tex(
                right_eye ? right_texture : left_texture, src_w, src_h,
                pixel_format, new_w, new_h, offset_x, offset_y, local_x,
                local_y, rf, gf, bf);
            const int r = static_cast<int>(rf + 0.5f);
            const int g = static_cast<int>(gf + 0.5f);
            const int b = static_cast<int>(bf + 0.5f);
            int y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            int u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            int v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            y = y < 0 ? 0 : (y > 255 ? 255 : y);
            u = u < 0 ? 0 : (u > 255 ? 255 : u);
            v = v < 0 ? 0 : (v > 255 ? 255 : v);
            y_plane[static_cast<size_t>(gy) * out_w + gx] = static_cast<unsigned char>(y);
            sum_u += u;
            sum_v += v;
        }
    }
    u_plane[static_cast<size_t>(cy) * chroma_w + cx] = static_cast<unsigned char>((sum_u + 2) / 4);
    v_plane[static_cast<size_t>(cy) * chroma_w + cx] = static_cast<unsigned char>((sum_v + 2) / 4);
}

static bool create_render_texture(
    void *ptr, size_t pitch, int width, int height, cudaTextureObject_t &texture,
    std::string &error)
{
    cudaResourceDesc resource {};
    resource.resType = cudaResourceTypePitch2D;
    resource.res.pitch2D.devPtr = ptr;
    resource.res.pitch2D.desc = cudaCreateChannelDesc<uchar4>();
    resource.res.pitch2D.width = width;
    resource.res.pitch2D.height = height;
    resource.res.pitch2D.pitchInBytes = pitch;
    cudaTextureDesc descriptor {};
    descriptor.addressMode[0] = cudaAddressModeClamp;
    descriptor.addressMode[1] = cudaAddressModeClamp;
    descriptor.filterMode = cudaFilterModeLinear;
    descriptor.readMode = cudaReadModeNormalizedFloat;
    descriptor.normalizedCoords = 0;
    cudaError_t err = cudaCreateTextureObject(&texture, &resource, &descriptor, nullptr);
    if (err != cudaSuccess) {
        error = std::string("cudaCreateTextureObject failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

static bool ensure_render_workspace(
    int src_w, int src_h, size_t output_bytes, std::string &error)
{
    if (g_render.stream == nullptr) {
        cudaError_t err = cudaStreamCreateWithFlags(&g_render.stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            error = std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(err);
            return false;
        }
    }
    if (g_render.input == nullptr || g_render.input_width != src_w ||
        g_render.input_height != src_h) {
        destroy_render_textures();
        if (g_render.input) {
            cudaFree(g_render.input);
            g_render.input = nullptr;
            g_render.input_capacity = 0;
            g_render.input_pitch = 0;
            g_render.input_width = 0;
            g_render.input_height = 0;
        }
        size_t pitch = 0;
        const size_t row_bytes = static_cast<size_t>(src_w) * 4;
        cudaError_t err = cudaMallocPitch(
            &g_render.input, &pitch, row_bytes, static_cast<size_t>(src_h) * 2);
        if (err != cudaSuccess) {
            error = std::string("cudaMallocPitch render input failed: ") + cudaGetErrorString(err);
            return false;
        }
        g_render.input_pitch = pitch;
        g_render.input_capacity = pitch * static_cast<size_t>(src_h) * 2;
        g_render.input_width = src_w;
        g_render.input_height = src_h;
        unsigned char *base = static_cast<unsigned char *>(g_render.input);
        if (!create_render_texture(base, pitch, src_w, src_h, g_render.left_texture, error) ||
            !create_render_texture(
                base + pitch * static_cast<size_t>(src_h), pitch, src_w, src_h,
                g_render.right_texture, error)) {
            destroy_render_textures();
            return false;
        }
    }
    if (output_bytes > g_render.output_capacity) {
        if (g_render.output) {
            cudaFree(g_render.output);
            g_render.output = nullptr;
            g_render.output_capacity = 0;
        }
        cudaError_t err = cudaMalloc(&g_render.output, output_bytes);
        if (err != cudaSuccess) {
            error = std::string("cudaMalloc render output failed: ") + cudaGetErrorString(err);
            return false;
        }
        g_render.output_capacity = output_bytes;
    }
    return true;
}

static PyObject *cuda_render_i420(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *left_obj = nullptr;
    PyObject *right_obj = nullptr;
    PyObject *out_obj = nullptr;
    int src_width = 0;
    int src_height = 0;
    int pixel_format = 0;
    int layout = 0;
    int eye_width = 0;
    int eye_height = 0;
    if (!PyArg_ParseTuple(args, "OOiiiiiiO", &left_obj, &right_obj, &src_width, &src_height,
            &pixel_format, &layout, &eye_width, &eye_height, &out_obj)) {
        return nullptr;
    }
    if (src_width <= 0 || src_height <= 0 || eye_width <= 0 || eye_height <= 0) {
        PyErr_SetString(PyExc_ValueError, "render_i420 dimensions must be positive");
        return nullptr;
    }
    if (pixel_format < 0 || pixel_format > 1 || layout < 0 || layout > 2) {
        PyErr_SetString(PyExc_ValueError, "render_i420 format or layout is invalid");
        return nullptr;
    }
    const int out_w = layout == 1 ? eye_width * 2 : eye_width;
    const int out_h = layout == 2 ? eye_height * 2 : eye_height;
    if ((out_w & 1) != 0 || (out_h & 1) != 0) {
        PyErr_SetString(PyExc_ValueError, "render_i420 output dimensions must be even");
        return nullptr;
    }
    const size_t eye_bytes = static_cast<size_t>(src_width) * src_height * 4;
    const size_t out_bytes = static_cast<size_t>(out_w) * out_h * 3 / 2;
    Py_buffer left_buf {};
    Py_buffer right_buf {};
    Py_buffer out_buf {};
    if (PyObject_GetBuffer(left_obj, &left_buf, PyBUF_SIMPLE) < 0)
        return nullptr;
    if (PyObject_GetBuffer(right_obj, &right_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&left_buf);
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &out_buf, PyBUF_WRITABLE | PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&left_buf);
        PyBuffer_Release(&right_buf);
        return nullptr;
    }
    if (left_buf.len < static_cast<Py_ssize_t>(eye_bytes) ||
        right_buf.len < static_cast<Py_ssize_t>(eye_bytes) ||
        out_buf.len < static_cast<Py_ssize_t>(out_bytes)) {
        PyBuffer_Release(&out_buf);
        PyBuffer_Release(&right_buf);
        PyBuffer_Release(&left_buf);
        PyErr_SetString(PyExc_ValueError, "render_i420 buffer is too small");
        return nullptr;
    }
    const double scale = std::min(static_cast<double>(eye_width) / src_width,
        static_cast<double>(eye_height) / src_height);
    const int new_width = std::min(eye_width,
        std::max(1, static_cast<int>(std::nearbyint(src_width * scale))));
    const int new_height = std::min(eye_height,
        std::max(1, static_cast<int>(std::nearbyint(src_height * scale))));
    const int offset_x = (eye_width - new_width) / 2;
    const int offset_y = (eye_height - new_height) / 2;

    std::string error;
    bool success = true;
    Py_BEGIN_ALLOW_THREADS
    std::lock_guard<std::mutex> lock(g_render_mutex);
    success = ensure_render_workspace(src_width, src_height, out_bytes, error);
    if (success) {
        unsigned char *device_left = static_cast<unsigned char *>(g_render.input);
        unsigned char *device_right =
            device_left + g_render.input_pitch * static_cast<size_t>(src_height);
        unsigned char *device_out = static_cast<unsigned char *>(g_render.output);
        const size_t row_bytes = static_cast<size_t>(src_width) * 4;
        cudaError_t err = cudaMemcpy2DAsync(device_left, g_render.input_pitch,
            left_buf.buf, row_bytes, row_bytes, src_height,
            cudaMemcpyHostToDevice, g_render.stream);
        if (err == cudaSuccess) {
            err = cudaMemcpy2DAsync(device_right, g_render.input_pitch,
                right_buf.buf, row_bytes, row_bytes, src_height,
                cudaMemcpyHostToDevice, g_render.stream);
        }
        if (err == cudaSuccess) {
            const int chroma_total = (out_w / 2) * (out_h / 2);
            const int threads = 256;
            const int blocks = (chroma_total + threads - 1) / threads;
            render_i420_kernel<<<blocks, threads, 0, g_render.stream>>>(
                g_render.left_texture, g_render.right_texture, src_width, src_height,
                pixel_format, layout, eye_width, eye_height, new_width, new_height,
                offset_x, offset_y, out_w, out_h, device_out);
            err = cudaGetLastError();
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(out_buf.buf, device_out, out_bytes,
                cudaMemcpyDeviceToHost, g_render.stream);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(g_render.stream);
        }
        if (err != cudaSuccess) {
            success = false;
            error = std::string("render_i420 CUDA failure: ") + cudaGetErrorString(err);
        }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&out_buf);
    PyBuffer_Release(&right_buf);
    PyBuffer_Release(&left_buf);
    if (!success) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject *cuda_warmup(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    cudaError_t err = cudaSuccess;
    Py_BEGIN_ALLOW_THREADS
    err = cudaFree(0);
    Py_END_ALLOW_THREADS
    if (err != cudaSuccess) {
        PyErr_Format(
            PyExc_RuntimeError,
            "CUDA warmup failed: %s",
            cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef cuda_module_methods[] = {
    {"warmup", reinterpret_cast<PyCFunction>(cuda_warmup), METH_NOARGS, nullptr},
    {"render_i420", reinterpret_cast<PyCFunction>(cuda_render_i420), METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef cuda_module = {
    PyModuleDef_HEAD_INIT,
    "_cuda",
    "Optional CUDA/NVDEC phone-camera decoder and fused preprocessing kernel.",
    -1,
    cuda_module_methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__cuda(void)
{
    CudaDecoder_Type.tp_name = "openvrcardboard._cuda.CudaDecoder";
    CudaDecoder_Type.tp_basicsize = sizeof(CudaDecoderObject);
    CudaDecoder_Type.tp_flags = Py_TPFLAGS_DEFAULT;
    CudaDecoder_Type.tp_new = cuda_decoder_new;
    CudaDecoder_Type.tp_init = reinterpret_cast<initproc>(cuda_decoder_init);
    CudaDecoder_Type.tp_dealloc = cuda_decoder_dealloc;
    CudaDecoder_Type.tp_methods = cuda_decoder_methods;
    CudaDecoder_Type.tp_getset = cuda_decoder_getset;
    if (PyType_Ready(&CudaDecoder_Type) < 0) {
        return nullptr;
    }

    PinnedBuffer_Type.tp_name = "openvrcardboard._cuda.PinnedBuffer";
    PinnedBuffer_Type.tp_basicsize = sizeof(PinnedBufferObject);
    PinnedBuffer_Type.tp_flags = Py_TPFLAGS_DEFAULT;
    PinnedBuffer_Type.tp_dealloc = pinned_dealloc;
    PinnedBuffer_Type.tp_as_buffer = &pinned_buffer_procs;
    PinnedBuffer_Type.tp_getset = pinned_getset;
    PinnedBuffer_Type.tp_new = nullptr;
    if (PyType_Ready(&PinnedBuffer_Type) < 0) {
        return nullptr;
    }

    PyObject *module = PyModule_Create(&cuda_module);
    if (module == nullptr) {
        return nullptr;
    }
    Py_INCREF(&CudaDecoder_Type);
    if (PyModule_AddObject(
            module,
            "CudaDecoder",
            reinterpret_cast<PyObject *>(&CudaDecoder_Type)) < 0) {
        Py_DECREF(&CudaDecoder_Type);
        Py_DECREF(module);
        return nullptr;
    }
    if (PyModule_AddIntConstant(module, "available", 1) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
