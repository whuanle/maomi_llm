#include "maomi_ffmpeg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  include <intrin.h>
#endif

#define MFF_STATE_CREATED 0
#define MFF_STATE_OPENED 1
#define MFF_STATE_PARTIAL 2
#define MFF_STATE_CLOSED 3

#define MFF_GATE_IDLE 0
#define MFF_GATE_OPERATION 1
#define MFF_GATE_CONTROL 2

#define MFF_MAX_PATH_BYTES 8192u
#define MFF_TEST_FRAME_BYTES 6u

#if defined(MFF_TEST_SEAMS)
#  define MFF_TEST_OPEN_SYNTHETIC 0x1u
#  define MFF_TEST_OPEN_FAILURE 0x2u
#  define MFF_TEST_CLOSE_FAILURE 0x4u
#endif

struct MffDecoder {
    volatile long gate;
    volatile long state;
    volatile long cancelled;
    MffDecoderOptions options;
    char last_error[256];
#if defined(MFF_TEST_SEAMS)
    uint32_t test_scenario;
    uint32_t next_frame;
    uint32_t pending_frame;
    MffFrameInfo pending_info;
    uint8_t pending_pixels[MFF_TEST_FRAME_BYTES];
#endif
};

#if defined(MFF_TEST_SEAMS)
static volatile long test_close_attempts;
static volatile long test_close_successes;
static volatile long test_close_rejections;
static volatile long test_destroy_attempts;
static volatile long test_destroy_successes;
static volatile long test_destroy_rejections;
static volatile long test_pending_releases;
static volatile long test_event_sequence;
static volatile long test_close_sequence;
static volatile long test_destroy_sequence;
#endif

static long mff_compare_exchange(
    volatile long* destination, long exchange, long comparand)
{
#if defined(_WIN32)
    return _InterlockedCompareExchange(destination, exchange, comparand);
#else
    return __sync_val_compare_and_swap(destination, comparand, exchange);
#endif
}

static long mff_exchange(volatile long* destination, long exchange)
{
#if defined(_WIN32)
    return _InterlockedExchange(destination, exchange);
#else
    return __atomic_exchange_n(destination, exchange, __ATOMIC_ACQ_REL);
#endif
}

static long mff_load(volatile long* source)
{
#if defined(_WIN32)
    return _InterlockedCompareExchange(source, 0, 0);
#else
    return __atomic_load_n(source, __ATOMIC_ACQUIRE);
#endif
}

#if defined(MFF_TEST_SEAMS)
static long mff_increment(volatile long* destination)
{
#if defined(_WIN32)
    return _InterlockedIncrement(destination);
#else
    return __sync_add_and_fetch(destination, 1);
#endif
}
#endif

static void mff_set_error(MffDecoder* handle, const char* message)
{
    if (handle == NULL || message == NULL)
        return;

    size_t length = strlen(message);
    if (length >= sizeof(handle->last_error))
        length = sizeof(handle->last_error) - 1u;
    memcpy(handle->last_error, message, length);
    handle->last_error[length] = '\0';
}

static int32_t mff_begin_operation(MffDecoder* handle)
{
    if (handle == NULL)
        return MFF_INVALID_ARGUMENT;
    if (mff_compare_exchange(
            &handle->gate, MFF_GATE_OPERATION, MFF_GATE_IDLE) != MFF_GATE_IDLE)
        return MFF_INVALID_STATE;
    return MFF_OK;
}

static void mff_end_operation(MffDecoder* handle)
{
    (void)mff_exchange(&handle->gate, MFF_GATE_IDLE);
}

static int mff_is_valid_utf8_argument(
    const uint8_t* value, uint32_t value_bytes)
{
    if (value == NULL || value_bytes == 0u ||
        value_bytes > MFF_MAX_PATH_BYTES)
        return 0;

    uint32_t index = 0u;
    while (index < value_bytes)
    {
        uint8_t first = value[index++];
        if (first <= 0x7fu)
        {
            if (first == 0u)
                return 0;
            continue;
        }

        if (first >= 0xc2u && first <= 0xdfu)
        {
            if (index >= value_bytes ||
                value[index] < 0x80u || value[index] > 0xbfu)
                return 0;
            index++;
            continue;
        }

        if (first >= 0xe0u && first <= 0xefu)
        {
            if (value_bytes - index < 2u)
                return 0;
            uint8_t second = value[index];
            uint8_t third = value[index + 1u];
            if ((first == 0xe0u && (second < 0xa0u || second > 0xbfu)) ||
                (first == 0xedu && (second < 0x80u || second > 0x9fu)) ||
                (first != 0xe0u && first != 0xedu &&
                    (second < 0x80u || second > 0xbfu)) ||
                third < 0x80u || third > 0xbfu)
                return 0;
            index += 2u;
            continue;
        }

        if (first >= 0xf0u && first <= 0xf4u)
        {
            if (value_bytes - index < 3u)
                return 0;
            uint8_t second = value[index];
            uint8_t third = value[index + 1u];
            uint8_t fourth = value[index + 2u];
            if ((first == 0xf0u && (second < 0x90u || second > 0xbfu)) ||
                (first == 0xf4u && (second < 0x80u || second > 0x8fu)) ||
                (first != 0xf0u && first != 0xf4u &&
                    (second < 0x80u || second > 0xbfu)) ||
                third < 0x80u || third > 0xbfu ||
                fourth < 0x80u || fourth > 0xbfu)
                return 0;
            index += 3u;
            continue;
        }

        return 0;
    }
    return 1;
}

static int mff_options_are_valid(const MffDecoderOptions* options)
{
    return options->maximum_width >= 1 && options->maximum_width <= 4096 &&
        options->maximum_height >= 1 && options->maximum_height <= 2160 &&
        options->maximum_frame_bytes >= 3u &&
        options->maximum_frame_bytes <= (16u * 1024u * 1024u) &&
        options->decoder_threads >= 1 && options->decoder_threads <= 64 &&
        options->flags == MFF_OUTPUT_UPRIGHT_DISPLAY_RGB24 &&
        options->open_timeout_ms >= 1u &&
        options->open_timeout_ms <= 300000u &&
        options->read_timeout_ms >= 1u &&
        options->read_timeout_ms <= 300000u &&
        options->maximum_probe_bytes >= 1024u &&
        options->maximum_probe_bytes <= (64u * 1024u * 1024u) &&
        options->maximum_analyze_duration_ms >= 1u &&
        options->maximum_analyze_duration_ms <= 30000u;
}

static void mff_copy_text(char* destination, size_t capacity, const char* text)
{
    size_t length = strlen(text);
    if (length >= capacity)
        length = capacity - 1u;
    memcpy(destination, text, length);
    destination[length] = '\0';
}

#if defined(MFF_TEST_SEAMS)
static void mff_release_pending(MffDecoder* handle)
{
    if (handle->pending_frame != 0u)
    {
        handle->pending_frame = 0u;
        memset(&handle->pending_info, 0, sizeof(handle->pending_info));
        memset(handle->pending_pixels, 0, sizeof(handle->pending_pixels));
        (void)mff_increment(&test_pending_releases);
    }
}

static void mff_create_test_pending(MffDecoder* handle)
{
    static const uint8_t first[MFF_TEST_FRAME_BYTES] = {
        0x11u, 0x12u, 0x13u, 0x21u, 0x22u, 0x23u
    };
    static const uint8_t second[MFF_TEST_FRAME_BYTES] = {
        0x31u, 0x32u, 0x33u, 0x41u, 0x42u, 0x43u
    };

    const uint8_t* pixels = handle->next_frame == 0u ? first : second;
    memset(&handle->pending_info, 0, sizeof(handle->pending_info));
    handle->pending_info.abi_version = MAOMI_FFMPEG_ABI_VERSION;
    handle->pending_info.struct_size = (uint32_t)sizeof(MffFrameInfo);
    handle->pending_info.pts_raw = handle->next_frame == 0u ? -17 : 23;
    handle->pending_info.pts_epoch = handle->next_frame == 0u ? -9 : 31;
    handle->pending_info.flags = MFF_FRAME_HAS_PTS;
    if (handle->next_frame == 0u)
        handle->pending_info.flags |= MFF_FRAME_IS_KEY_FRAME;
    handle->pending_info.decoded_width = 2;
    handle->pending_info.decoded_height = 1;
    handle->pending_info.stride_bytes = 6;
    handle->pending_info.pixel_bytes = MFF_TEST_FRAME_BYTES;
    memcpy(handle->pending_pixels, pixels, sizeof(handle->pending_pixels));
    handle->pending_frame = 1u;
}

static int32_t mff_open_for_test(MffDecoder* handle, MffSourceInfo* info)
{
    if ((handle->test_scenario & MFF_TEST_OPEN_FAILURE) != 0u)
    {
        mff_set_error(handle, "injected open failure");
        (void)mff_exchange(&handle->state, MFF_STATE_PARTIAL);
        return MFF_UNSUPPORTED;
    }

    if ((handle->test_scenario & MFF_TEST_OPEN_SYNTHETIC) == 0u)
    {
        mff_set_error(handle, "FFmpeg decoding is unavailable in Task 4");
        (void)mff_exchange(&handle->state, MFF_STATE_PARTIAL);
        return MFF_UNSUPPORTED;
    }

    info->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    info->struct_size = (uint32_t)sizeof(MffSourceInfo);
    info->codec = MFF_CODEC_H264;
    info->flags = MFF_SOURCE_HAS_DURATION | MFF_SOURCE_HAS_NOMINAL_FPS;
    info->encoded_width = 2;
    info->encoded_height = 1;
    info->display_width = 2;
    info->display_height = 1;
    info->decoded_width = 2;
    info->decoded_height = 1;
    info->stride_bytes = 6;
    info->rotation_degrees = 0;
    info->sar_numerator = 1;
    info->sar_denominator = 1;
    info->time_base_numerator = 1;
    info->time_base_denominator = 1000;
    info->duration_ticks = 32;
    info->nominal_fps_numerator = 30;
    info->nominal_fps_denominator = 1;
    info->frame_bytes = MFF_TEST_FRAME_BYTES;
    mff_set_error(handle, "no error");
    (void)mff_exchange(&handle->state, MFF_STATE_OPENED);
    return MFF_OK;
}
#endif

static int32_t mff_open_common(
    MffDecoder* handle, const uint8_t* value, uint32_t value_bytes,
    MffSourceInfo* info)
{
    int32_t status = mff_begin_operation(handle);
    if (status != MFF_OK)
        return status;

    if (info != NULL)
        memset(info, 0, sizeof(*info));
    if (handle->state != MFF_STATE_CREATED)
    {
        mff_set_error(handle, "invalid state");
        mff_end_operation(handle);
        return MFF_INVALID_STATE;
    }
    if (mff_load(&handle->cancelled) != 0)
    {
        (void)mff_exchange(&handle->state, MFF_STATE_PARTIAL);
        mff_set_error(handle, "cancelled");
        mff_end_operation(handle);
        return MFF_CANCELLED;
    }
    if (info == NULL || !mff_is_valid_utf8_argument(value, value_bytes))
    {
        (void)mff_exchange(&handle->state, MFF_STATE_PARTIAL);
        mff_set_error(handle, "invalid UTF-8 input");
        mff_end_operation(handle);
        return MFF_INVALID_ARGUMENT;
    }

#if defined(MFF_TEST_SEAMS)
    status = mff_open_for_test(handle, info);
#else
    mff_set_error(handle, "FFmpeg decoding is unavailable in Task 4");
    (void)mff_exchange(&handle->state, MFF_STATE_PARTIAL);
    status = MFF_UNSUPPORTED;
#endif
    mff_end_operation(handle);
    return status;
}

MFF_EXPORT int32_t MFF_CALL mff_get_build_info(MffBuildInfo* info)
{
    if (info == NULL)
        return MFF_INVALID_ARGUMENT;

    memset(info, 0, sizeof(*info));
    info->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    info->struct_size = (uint32_t)sizeof(MffBuildInfo);
    info->shim_major = 1u;
    info->shim_minor = 0u;
    info->shim_patch = 0u;
    mff_copy_text(info->ffmpeg_version, sizeof(info->ffmpeg_version),
        "task4-no-ffmpeg");
    mff_copy_text(info->source_revision, sizeof(info->source_revision),
        "task4-working-tree");
#if defined(_MSC_VER)
    (void)snprintf(info->compiler_id, sizeof(info->compiler_id),
        "MSVC %d", (int)_MSC_VER);
#elif defined(__clang__)
    mff_copy_text(info->compiler_id, sizeof(info->compiler_id),
        "Clang " __clang_version__);
#elif defined(__GNUC__)
    mff_copy_text(info->compiler_id, sizeof(info->compiler_id),
        "GCC " __VERSION__);
#else
    mff_copy_text(info->compiler_id, sizeof(info->compiler_id), "unknown");
#endif
    memset(info->build_profile_sha256, '0', 64u);
    info->build_profile_sha256[64] = '\0';
    info->flags = MFF_BUILD_LGPL_SHARED |
        MFF_BUILD_NO_PROGRAMS | MFF_BUILD_REPRODUCIBLE;
    return MFF_OK;
}

MFF_EXPORT int32_t MFF_CALL mff_create(
    const MffDecoderOptions* options, MffDecoder** handle)
{
    if (handle == NULL)
        return MFF_INVALID_ARGUMENT;
    *handle = NULL;
    if (options == NULL)
        return MFF_INVALID_ARGUMENT;
    if (options->abi_version != MAOMI_FFMPEG_ABI_VERSION ||
        options->struct_size != sizeof(MffDecoderOptions))
        return MFF_ABI_MISMATCH;
    if (!mff_options_are_valid(options))
        return MFF_INVALID_ARGUMENT;

    MffDecoder* created = (MffDecoder*)calloc(1u, sizeof(MffDecoder));
    if (created == NULL)
        return MFF_INTERNAL_ERROR;
    created->options = *options;
    mff_set_error(created, "no error");
    *handle = created;
    return MFF_OK;
}

MFF_EXPORT int32_t MFF_CALL mff_open_file(
    MffDecoder* handle, const uint8_t* path_utf8,
    uint32_t path_bytes, MffSourceInfo* info)
{
    return mff_open_common(handle, path_utf8, path_bytes, info);
}

MFF_EXPORT int32_t MFF_CALL mff_open_rtsp(
    MffDecoder* handle, const uint8_t* uri_utf8,
    uint32_t uri_bytes, MffSourceInfo* info)
{
    return mff_open_common(handle, uri_utf8, uri_bytes, info);
}

MFF_EXPORT int32_t MFF_CALL mff_read_rgb24(
    MffDecoder* handle, uint8_t* destination,
    uint64_t destination_bytes, MffFrameInfo* info)
{
    if (info == NULL || (destination == NULL && destination_bytes != 0u))
        return MFF_INVALID_ARGUMENT;

    int32_t status = mff_begin_operation(handle);
    if (status != MFF_OK)
        return status;

    memset(info, 0, sizeof(*info));
    if (handle->state != MFF_STATE_OPENED)
    {
        mff_set_error(handle, "invalid state");
        mff_end_operation(handle);
        return MFF_INVALID_STATE;
    }
    if (mff_load(&handle->cancelled) != 0)
    {
#if defined(MFF_TEST_SEAMS)
        mff_release_pending(handle);
#endif
        mff_set_error(handle, "cancelled");
        mff_end_operation(handle);
        return MFF_CANCELLED;
    }

#if defined(MFF_TEST_SEAMS)
    if (handle->pending_frame == 0u)
    {
        if (handle->next_frame >= 2u)
        {
            mff_set_error(handle, "no error");
            mff_end_operation(handle);
            return MFF_END_OF_STREAM;
        }
        mff_create_test_pending(handle);
    }

    *info = handle->pending_info;
    if (destination_bytes < handle->pending_info.pixel_bytes)
    {
        mff_set_error(handle, "buffer too small");
        mff_end_operation(handle);
        return MFF_BUFFER_TOO_SMALL;
    }
    memcpy(destination, handle->pending_pixels,
        (size_t)handle->pending_info.pixel_bytes);
    handle->pending_frame = 0u;
    handle->next_frame++;
    mff_set_error(handle, "no error");
    mff_end_operation(handle);
    return MFF_OK;
#else
    mff_set_error(handle, "no decoder in Task 4");
    mff_end_operation(handle);
    return MFF_END_OF_STREAM;
#endif
}

MFF_EXPORT int32_t MFF_CALL mff_cancel(MffDecoder* handle)
{
    if (handle == NULL)
        return MFF_INVALID_ARGUMENT;
    (void)mff_exchange(&handle->cancelled, 1);

    if (mff_compare_exchange(
            &handle->gate, MFF_GATE_CONTROL, MFF_GATE_IDLE) == MFF_GATE_IDLE)
    {
#if defined(MFF_TEST_SEAMS)
        mff_release_pending(handle);
#endif
        mff_set_error(handle, "cancelled");
        (void)mff_exchange(&handle->gate, MFF_GATE_IDLE);
    }
    return MFF_OK;
}

MFF_EXPORT int32_t MFF_CALL mff_close(MffDecoder* handle)
{
    if (handle == NULL)
        return MFF_INVALID_ARGUMENT;

#if defined(MFF_TEST_SEAMS)
    (void)mff_increment(&test_close_attempts);
#endif
    if (mff_compare_exchange(
            &handle->gate, MFF_GATE_CONTROL, MFF_GATE_IDLE) != MFF_GATE_IDLE)
    {
#if defined(MFF_TEST_SEAMS)
        (void)mff_increment(&test_close_rejections);
#endif
        return MFF_INVALID_STATE;
    }

    long state = handle->state;
    if (state == MFF_STATE_CLOSED)
    {
#if defined(MFF_TEST_SEAMS)
        test_close_sequence = mff_increment(&test_event_sequence);
        (void)mff_increment(&test_close_successes);
#endif
        mff_end_operation(handle);
        return MFF_OK;
    }
    if (state != MFF_STATE_CREATED && state != MFF_STATE_OPENED &&
        state != MFF_STATE_PARTIAL)
    {
        mff_set_error(handle, "invalid state");
        mff_end_operation(handle);
        return MFF_INVALID_STATE;
    }

#if defined(MFF_TEST_SEAMS)
    mff_release_pending(handle);
#endif
    int32_t status = MFF_OK;
#if defined(MFF_TEST_SEAMS)
    if ((handle->test_scenario & MFF_TEST_CLOSE_FAILURE) != 0u)
        status = MFF_INTERNAL_ERROR;
#endif
    (void)mff_exchange(&handle->state, MFF_STATE_CLOSED);
    if (status == MFF_OK)
        mff_set_error(handle, "no error");
    else
        mff_set_error(handle, "injected close failure");
#if defined(MFF_TEST_SEAMS)
    test_close_sequence = mff_increment(&test_event_sequence);
    (void)mff_increment(&test_close_successes);
#endif
    mff_end_operation(handle);
    return status;
}

MFF_EXPORT void MFF_CALL mff_destroy(MffDecoder* handle)
{
    if (handle == NULL)
        return;
#if defined(MFF_TEST_SEAMS)
    (void)mff_increment(&test_destroy_attempts);
#endif
    if (mff_compare_exchange(
            &handle->gate, MFF_GATE_CONTROL, MFF_GATE_IDLE) != MFF_GATE_IDLE)
    {
#if defined(MFF_TEST_SEAMS)
        (void)mff_increment(&test_destroy_rejections);
#endif
        return;
    }
    if (handle->state != MFF_STATE_CLOSED)
    {
#if defined(MFF_TEST_SEAMS)
        (void)mff_increment(&test_destroy_rejections);
#endif
        (void)mff_exchange(&handle->gate, MFF_GATE_IDLE);
        return;
    }
#if defined(MFF_TEST_SEAMS)
    test_destroy_sequence = mff_increment(&test_event_sequence);
    (void)mff_increment(&test_destroy_successes);
#endif
    memset(handle, 0, sizeof(*handle));
    free(handle);
}

MFF_EXPORT int32_t MFF_CALL mff_last_error(
    MffDecoder* handle, uint8_t* destination,
    uint32_t destination_bytes, uint32_t* required_bytes, uint32_t* written_bytes)
{
    if (handle == NULL || required_bytes == NULL || written_bytes == NULL ||
        (destination == NULL && destination_bytes != 0u))
        return MFF_INVALID_ARGUMENT;

    *required_bytes = 0u;
    *written_bytes = 0u;
    int32_t status = mff_begin_operation(handle);
    if (status != MFF_OK)
        return status;

    uint32_t required = (uint32_t)(strlen(handle->last_error) + 1u);
    *required_bytes = required;
    if (destination == NULL || destination_bytes < required)
    {
        mff_end_operation(handle);
        return MFF_BUFFER_TOO_SMALL;
    }

    memcpy(destination, handle->last_error, required);
    *written_bytes = required;
    mff_end_operation(handle);
    return MFF_OK;
}

#if defined(MFF_TEST_SEAMS)
MFF_EXPORT int32_t MFF_CALL mff_test_configure(
    MffDecoder* handle, uint32_t scenario)
{
    int32_t status = mff_begin_operation(handle);
    if (status != MFF_OK)
        return status;
    if (handle->state != MFF_STATE_CREATED ||
        (scenario & ~(MFF_TEST_OPEN_SYNTHETIC |
            MFF_TEST_OPEN_FAILURE | MFF_TEST_CLOSE_FAILURE)) != 0u)
    {
        mff_end_operation(handle);
        return MFF_INVALID_STATE;
    }
    handle->test_scenario = scenario;
    mff_end_operation(handle);
    return MFF_OK;
}

MFF_EXPORT int32_t MFF_CALL mff_test_enter_active(MffDecoder* handle)
{
    return mff_begin_operation(handle);
}

MFF_EXPORT int32_t MFF_CALL mff_test_leave_active(MffDecoder* handle)
{
    if (handle == NULL || handle->gate != MFF_GATE_OPERATION)
        return MFF_INVALID_STATE;
    mff_end_operation(handle);
    return MFF_OK;
}

MFF_EXPORT uint32_t MFF_CALL mff_test_get_state(MffDecoder* handle)
{
    if (handle == NULL)
        return UINT32_MAX;
    return (uint32_t)handle->state;
}

MFF_EXPORT uint32_t MFF_CALL mff_test_get_pending(MffDecoder* handle)
{
    if (handle == NULL)
        return UINT32_MAX;
    return handle->pending_frame;
}

MFF_EXPORT void MFF_CALL mff_test_reset_counters(void)
{
    (void)mff_exchange(&test_close_attempts, 0);
    (void)mff_exchange(&test_close_successes, 0);
    (void)mff_exchange(&test_close_rejections, 0);
    (void)mff_exchange(&test_destroy_attempts, 0);
    (void)mff_exchange(&test_destroy_successes, 0);
    (void)mff_exchange(&test_destroy_rejections, 0);
    (void)mff_exchange(&test_pending_releases, 0);
    (void)mff_exchange(&test_event_sequence, 0);
    (void)mff_exchange(&test_close_sequence, 0);
    (void)mff_exchange(&test_destroy_sequence, 0);
}

MFF_EXPORT void MFF_CALL mff_test_get_counters(
    uint32_t* close_attempts, uint32_t* close_successes,
    uint32_t* close_rejections, uint32_t* destroy_attempts,
    uint32_t* destroy_successes, uint32_t* destroy_rejections,
    uint32_t* pending_releases, uint32_t* close_sequence,
    uint32_t* destroy_sequence)
{
    if (close_attempts != NULL)
        *close_attempts = (uint32_t)test_close_attempts;
    if (close_successes != NULL)
        *close_successes = (uint32_t)test_close_successes;
    if (close_rejections != NULL)
        *close_rejections = (uint32_t)test_close_rejections;
    if (destroy_attempts != NULL)
        *destroy_attempts = (uint32_t)test_destroy_attempts;
    if (destroy_successes != NULL)
        *destroy_successes = (uint32_t)test_destroy_successes;
    if (destroy_rejections != NULL)
        *destroy_rejections = (uint32_t)test_destroy_rejections;
    if (pending_releases != NULL)
        *pending_releases = (uint32_t)test_pending_releases;
    if (close_sequence != NULL)
        *close_sequence = (uint32_t)test_close_sequence;
    if (destroy_sequence != NULL)
        *destroy_sequence = (uint32_t)test_destroy_sequence;
}
#endif
