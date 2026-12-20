#include "maomi_ffmpeg.h"

#include <string.h>

#if defined(_WIN32)
#  define MFF_PROBE_EXPORT __declspec(dllexport)
#else
#  define MFF_PROBE_EXPORT __attribute__((visibility("default")))
#endif

static void probe_copy_text(char* destination, size_t capacity, const char* text)
{
    size_t length = strlen(text);
    if (length >= capacity)
        length = capacity - 1u;
    memcpy(destination, text, length);
    destination[length] = '\0';
}

static int probe_bytes_are_zero(const void* value, size_t size)
{
    const uint8_t* bytes = (const uint8_t*)value;
    for (size_t index = 0u; index < size; index++)
    {
        if (bytes[index] != 0u)
            return 0;
    }
    return 1;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_fill_decoder_options(
    MffDecoderOptions* value)
{
    if (value == NULL)
        return 0;
    memset(value, 0, sizeof(*value));
    value->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    value->struct_size = (uint32_t)sizeof(MffDecoderOptions);
    value->maximum_width = -8192;
    value->maximum_height = 2160;
    value->maximum_frame_bytes = UINT64_MAX;
    value->decoder_threads = -64;
    value->flags = MFF_OUTPUT_UPRIGHT_DISPLAY_RGB24;
    value->open_timeout_ms = UINT64_C(0x0102030405060708);
    value->read_timeout_ms = UINT64_C(0x1112131415161718);
    value->maximum_probe_bytes = UINT64_C(0x2122232425262728);
    value->maximum_analyze_duration_ms = UINT64_MAX - 5u;
    return 1;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_check_decoder_options(
    const MffDecoderOptions* value)
{
    if (value == NULL)
        return 0;
    return value->abi_version == MAOMI_FFMPEG_ABI_VERSION &&
        value->struct_size == sizeof(MffDecoderOptions) &&
        value->maximum_width == -8192 &&
        value->maximum_height == 2160 &&
        value->maximum_frame_bytes == UINT64_MAX &&
        value->decoder_threads == -64 &&
        value->flags == MFF_OUTPUT_UPRIGHT_DISPLAY_RGB24 &&
        value->open_timeout_ms == UINT64_C(0x0102030405060708) &&
        value->read_timeout_ms == UINT64_C(0x1112131415161718) &&
        value->maximum_probe_bytes == UINT64_C(0x2122232425262728) &&
        value->maximum_analyze_duration_ms == UINT64_MAX - 5u;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_fill_source_info(
    MffSourceInfo* value)
{
    if (value == NULL)
        return 0;
    memset(value, 0, sizeof(*value));
    value->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    value->struct_size = (uint32_t)sizeof(MffSourceInfo);
    value->codec = MFF_CODEC_HEVC;
    value->flags = MFF_SOURCE_HAS_DURATION | MFF_SOURCE_HAS_NOMINAL_FPS;
    value->encoded_width = -4096;
    value->encoded_height = 2160;
    value->display_width = 1920;
    value->display_height = 1080;
    value->decoded_width = 960;
    value->decoded_height = 540;
    value->stride_bytes = 2880;
    value->rotation_degrees = -270;
    value->sar_numerator = -16;
    value->sar_denominator = 9;
    value->time_base_numerator = 1001;
    value->time_base_denominator = 30000;
    value->duration_ticks = INT64_MIN;
    value->nominal_fps_numerator = -30000;
    value->nominal_fps_denominator = 1001;
    value->frame_bytes = UINT64_MAX;
    return 1;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_check_source_info(
    const MffSourceInfo* value)
{
    if (value == NULL)
        return 0;
    return value->abi_version == MAOMI_FFMPEG_ABI_VERSION &&
        value->struct_size == sizeof(MffSourceInfo) &&
        value->codec == MFF_CODEC_HEVC &&
        value->flags == (MFF_SOURCE_HAS_DURATION | MFF_SOURCE_HAS_NOMINAL_FPS) &&
        value->encoded_width == -4096 && value->encoded_height == 2160 &&
        value->display_width == 1920 && value->display_height == 1080 &&
        value->decoded_width == 960 && value->decoded_height == 540 &&
        value->stride_bytes == 2880 && value->rotation_degrees == -270 &&
        value->sar_numerator == -16 && value->sar_denominator == 9 &&
        value->time_base_numerator == 1001 &&
        value->time_base_denominator == 30000 &&
        value->duration_ticks == INT64_MIN &&
        value->nominal_fps_numerator == -30000 &&
        value->nominal_fps_denominator == 1001 &&
        value->frame_bytes == UINT64_MAX;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_fill_frame_info(
    MffFrameInfo* value)
{
    if (value == NULL)
        return 0;
    memset(value, 0, sizeof(*value));
    value->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    value->struct_size = (uint32_t)sizeof(MffFrameInfo);
    value->pts_raw = INT64_MIN;
    value->pts_epoch = -9876543210LL;
    value->flags = MFF_FRAME_HAS_PTS | MFF_FRAME_IS_KEY_FRAME;
    value->decoded_width = -320;
    value->decoded_height = 180;
    value->stride_bytes = 1080;
    value->pixel_bytes = UINT64_MAX;
    return 1;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_check_frame_info(
    const MffFrameInfo* value)
{
    if (value == NULL)
        return 0;
    return value->abi_version == MAOMI_FFMPEG_ABI_VERSION &&
        value->struct_size == sizeof(MffFrameInfo) &&
        value->pts_raw == INT64_MIN &&
        value->pts_epoch == -9876543210LL &&
        value->flags == (MFF_FRAME_HAS_PTS | MFF_FRAME_IS_KEY_FRAME) &&
        value->decoded_width == -320 && value->decoded_height == 180 &&
        value->stride_bytes == 1080 && value->pixel_bytes == UINT64_MAX;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_fill_build_info(
    MffBuildInfo* value)
{
    if (value == NULL)
        return 0;
    memset(value, 0, sizeof(*value));
    value->abi_version = MAOMI_FFMPEG_ABI_VERSION;
    value->struct_size = (uint32_t)sizeof(MffBuildInfo);
    value->shim_major = 0x01020304u;
    value->shim_minor = 0x05060708u;
    value->shim_patch = 0x090a0b0cu;
    value->reserved = 0u;
    probe_copy_text(value->ffmpeg_version, sizeof(value->ffmpeg_version),
        "probe-ffmpeg-\xE2\x82\xAC");
    probe_copy_text(value->source_revision, sizeof(value->source_revision),
        "probe-source-\xC2\xB5");
    probe_copy_text(value->compiler_id, sizeof(value->compiler_id),
        "probe-compiler");
    probe_copy_text(value->build_profile_sha256,
        sizeof(value->build_profile_sha256),
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
    ((uint8_t*)value)[281] = 0xa5u;
    ((uint8_t*)value)[282] = 0xb6u;
    ((uint8_t*)value)[283] = 0xc7u;
    value->flags = MFF_BUILD_LGPL_SHARED |
        MFF_BUILD_NO_PROGRAMS | MFF_BUILD_REPRODUCIBLE;
    return 1;
}

MFF_PROBE_EXPORT int32_t MFF_CALL maomi_probe_check_build_info(
    const MffBuildInfo* value)
{
    if (value == NULL)
        return 0;
    const uint8_t* bytes = (const uint8_t*)value;
    return value->abi_version == MAOMI_FFMPEG_ABI_VERSION &&
        value->struct_size == sizeof(MffBuildInfo) &&
        value->shim_major == 0x01020304u &&
        value->shim_minor == 0x05060708u &&
        value->shim_patch == 0x090a0b0cu &&
        value->reserved == 0u &&
        memcmp(value->ffmpeg_version, "probe-ffmpeg-\xE2\x82\xAC", 16u) == 0 &&
        value->ffmpeg_version[16] == '\0' &&
        probe_bytes_are_zero(value->ffmpeg_version + 17, 47u) &&
        memcmp(value->source_revision, "probe-source-\xC2\xB5", 15u) == 0 &&
        value->source_revision[15] == '\0' &&
        probe_bytes_are_zero(value->source_revision + 16, 48u) &&
        strcmp(value->compiler_id, "probe-compiler") == 0 &&
        probe_bytes_are_zero(value->compiler_id + 15, 49u) &&
        strcmp(value->build_profile_sha256,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") == 0 &&
        bytes[281] == 0xa5u && bytes[282] == 0xb6u && bytes[283] == 0xc7u &&
        value->flags == (MFF_BUILD_LGPL_SHARED |
            MFF_BUILD_NO_PROGRAMS | MFF_BUILD_REPRODUCIBLE);
}
