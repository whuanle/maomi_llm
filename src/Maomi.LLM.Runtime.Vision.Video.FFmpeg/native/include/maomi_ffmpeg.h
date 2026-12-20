#ifndef MAOMI_FFMPEG_H
#define MAOMI_FFMPEG_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define MFF_EXPORT __declspec(dllexport)
#  define MFF_CALL __cdecl
#else
#  define MFF_EXPORT __attribute__((visibility("default")))
#  define MFF_CALL
#endif

#define MAOMI_FFMPEG_ABI_VERSION 1

#define MFF_OUTPUT_UPRIGHT 0x1u
#define MFF_OUTPUT_RGB24 0x2u
#define MFF_OUTPUT_UPRIGHT_DISPLAY_RGB24 0x3u

#define MFF_CODEC_H264 1
#define MFF_CODEC_HEVC 2

#define MFF_SOURCE_HAS_DURATION 0x1u
#define MFF_SOURCE_HAS_NOMINAL_FPS 0x2u

#define MFF_FRAME_HAS_PTS 0x1u
#define MFF_FRAME_IS_KEY_FRAME 0x2u

#define MFF_BUILD_LGPL_SHARED 0x1u
#define MFF_BUILD_NO_PROGRAMS 0x2u
#define MFF_BUILD_REPRODUCIBLE 0x4u

typedef struct MffDecoder MffDecoder;

typedef enum MffStatus {
    MFF_OK = 0,
    MFF_END_OF_STREAM = 1,
    MFF_BUFFER_TOO_SMALL = 2,
    MFF_CANCELLED = -1,
    MFF_INVALID_ARGUMENT = -2,
    MFF_ABI_MISMATCH = -3,
    MFF_INVALID_STATE = -4,
    MFF_IO_ERROR = -5,
    MFF_AUTHENTICATION_ERROR = -6,
    MFF_UNSUPPORTED = -7,
    MFF_FORMAT_ERROR = -8,
    MFF_DECODE_ERROR = -9,
    MFF_TIMEOUT = -10,
    MFF_LIMIT_EXCEEDED = -11,
    MFF_INTERNAL_ERROR = -12
} MffStatus;

typedef struct MffDecoderOptions {
    uint32_t abi_version;                         /* 0 */
    uint32_t struct_size;                         /* 4 */
    int32_t maximum_width;                        /* 8 */
    int32_t maximum_height;                       /* 12 */
    uint64_t maximum_frame_bytes;                 /* 16 */
    int32_t decoder_threads;                      /* 24 */
    uint32_t flags;                               /* 28 */
    uint64_t open_timeout_ms;                     /* 32 */
    uint64_t read_timeout_ms;                     /* 40 */
    uint64_t maximum_probe_bytes;                 /* 48 */
    uint64_t maximum_analyze_duration_ms;          /* 56 */
} MffDecoderOptions;                              /* 64 */

typedef struct MffSourceInfo {
    uint32_t abi_version;                         /* 0 */
    uint32_t struct_size;                         /* 4 */
    int32_t codec;                                /* 8 */
    uint32_t flags;                               /* 12 */
    int32_t encoded_width;                        /* 16 */
    int32_t encoded_height;                       /* 20 */
    int32_t display_width;                        /* 24 */
    int32_t display_height;                       /* 28 */
    int32_t decoded_width;                        /* 32 */
    int32_t decoded_height;                       /* 36 */
    int32_t stride_bytes;                         /* 40 */
    int32_t rotation_degrees;                     /* 44 */
    int32_t sar_numerator;                        /* 48 */
    int32_t sar_denominator;                      /* 52 */
    int32_t time_base_numerator;                  /* 56 */
    int32_t time_base_denominator;                /* 60 */
    int64_t duration_ticks;                       /* 64 */
    int32_t nominal_fps_numerator;                /* 72 */
    int32_t nominal_fps_denominator;              /* 76 */
    uint64_t frame_bytes;                         /* 80 */
} MffSourceInfo;                                  /* 88 */

typedef struct MffFrameInfo {
    uint32_t abi_version;                         /* 0 */
    uint32_t struct_size;                         /* 4 */
    int64_t pts_raw;                              /* 8 */
    int64_t pts_epoch;                            /* 16 */
    uint32_t flags;                               /* 24 */
    int32_t decoded_width;                        /* 28 */
    int32_t decoded_height;                       /* 32 */
    int32_t stride_bytes;                         /* 36 */
    uint64_t pixel_bytes;                         /* 40 */
} MffFrameInfo;                                   /* 48 */

typedef struct MffBuildInfo {
    uint32_t abi_version;                         /* 0 */
    uint32_t struct_size;                         /* 4 */
    uint32_t shim_major;                          /* 8 */
    uint32_t shim_minor;                          /* 12 */
    uint32_t shim_patch;                          /* 16 */
    uint32_t reserved;                            /* 20 */
    char ffmpeg_version[64];                      /* 24 */
    char source_revision[64];                     /* 88 */
    char compiler_id[64];                         /* 152 */
    char build_profile_sha256[65];                /* 216 */
    uint32_t flags;                               /* 284; padding at 281-283 */
} MffBuildInfo;                                   /* 288 */

_Static_assert(sizeof(MffDecoderOptions) == 64, "MffDecoderOptions size");
_Static_assert(offsetof(MffDecoderOptions, abi_version) == 0, "abi_version");
_Static_assert(offsetof(MffDecoderOptions, struct_size) == 4, "struct_size");
_Static_assert(offsetof(MffDecoderOptions, maximum_width) == 8, "maximum_width");
_Static_assert(offsetof(MffDecoderOptions, maximum_height) == 12, "maximum_height");
_Static_assert(offsetof(MffDecoderOptions, maximum_frame_bytes) == 16, "maximum_frame_bytes");
_Static_assert(offsetof(MffDecoderOptions, decoder_threads) == 24, "decoder_threads");
_Static_assert(offsetof(MffDecoderOptions, flags) == 28, "flags");
_Static_assert(offsetof(MffDecoderOptions, open_timeout_ms) == 32, "open_timeout_ms");
_Static_assert(offsetof(MffDecoderOptions, read_timeout_ms) == 40, "read_timeout_ms");
_Static_assert(offsetof(MffDecoderOptions, maximum_probe_bytes) == 48, "maximum_probe_bytes");
_Static_assert(offsetof(MffDecoderOptions, maximum_analyze_duration_ms) == 56,
    "maximum_analyze_duration_ms");

_Static_assert(sizeof(MffSourceInfo) == 88, "MffSourceInfo size");
#define ASSERT_SOURCE(field, offset) \
    _Static_assert(offsetof(MffSourceInfo, field) == offset, #field)
ASSERT_SOURCE(abi_version, 0);
ASSERT_SOURCE(struct_size, 4);
ASSERT_SOURCE(codec, 8);
ASSERT_SOURCE(flags, 12);
ASSERT_SOURCE(encoded_width, 16);
ASSERT_SOURCE(encoded_height, 20);
ASSERT_SOURCE(display_width, 24);
ASSERT_SOURCE(display_height, 28);
ASSERT_SOURCE(decoded_width, 32);
ASSERT_SOURCE(decoded_height, 36);
ASSERT_SOURCE(stride_bytes, 40);
ASSERT_SOURCE(rotation_degrees, 44);
ASSERT_SOURCE(sar_numerator, 48);
ASSERT_SOURCE(sar_denominator, 52);
ASSERT_SOURCE(time_base_numerator, 56);
ASSERT_SOURCE(time_base_denominator, 60);
ASSERT_SOURCE(duration_ticks, 64);
ASSERT_SOURCE(nominal_fps_numerator, 72);
ASSERT_SOURCE(nominal_fps_denominator, 76);
ASSERT_SOURCE(frame_bytes, 80);
#undef ASSERT_SOURCE

_Static_assert(sizeof(MffFrameInfo) == 48, "MffFrameInfo size");
#define ASSERT_FRAME(field, offset) \
    _Static_assert(offsetof(MffFrameInfo, field) == offset, #field)
ASSERT_FRAME(abi_version, 0);
ASSERT_FRAME(struct_size, 4);
ASSERT_FRAME(pts_raw, 8);
ASSERT_FRAME(pts_epoch, 16);
ASSERT_FRAME(flags, 24);
ASSERT_FRAME(decoded_width, 28);
ASSERT_FRAME(decoded_height, 32);
ASSERT_FRAME(stride_bytes, 36);
ASSERT_FRAME(pixel_bytes, 40);
#undef ASSERT_FRAME

_Static_assert(sizeof(MffBuildInfo) == 288, "MffBuildInfo size");
#define ASSERT_BUILD(field, offset) \
    _Static_assert(offsetof(MffBuildInfo, field) == offset, #field)
ASSERT_BUILD(abi_version, 0);
ASSERT_BUILD(struct_size, 4);
ASSERT_BUILD(shim_major, 8);
ASSERT_BUILD(shim_minor, 12);
ASSERT_BUILD(shim_patch, 16);
ASSERT_BUILD(reserved, 20);
ASSERT_BUILD(ffmpeg_version, 24);
ASSERT_BUILD(source_revision, 88);
ASSERT_BUILD(compiler_id, 152);
ASSERT_BUILD(build_profile_sha256, 216);
ASSERT_BUILD(flags, 284);
#undef ASSERT_BUILD

MFF_EXPORT int32_t MFF_CALL mff_get_build_info(MffBuildInfo* info);
MFF_EXPORT int32_t MFF_CALL mff_create(
    const MffDecoderOptions* options, MffDecoder** handle);
MFF_EXPORT int32_t MFF_CALL mff_open_file(
    MffDecoder* handle, const uint8_t* path_utf8,
    uint32_t path_bytes, MffSourceInfo* info);
MFF_EXPORT int32_t MFF_CALL mff_open_rtsp(
    MffDecoder* handle, const uint8_t* uri_utf8,
    uint32_t uri_bytes, MffSourceInfo* info);
MFF_EXPORT int32_t MFF_CALL mff_read_rgb24(
    MffDecoder* handle, uint8_t* destination,
    uint64_t destination_bytes, MffFrameInfo* info);
MFF_EXPORT int32_t MFF_CALL mff_cancel(MffDecoder* handle);
MFF_EXPORT int32_t MFF_CALL mff_close(MffDecoder* handle);
MFF_EXPORT void MFF_CALL mff_destroy(MffDecoder* handle);
MFF_EXPORT int32_t MFF_CALL mff_last_error(
    MffDecoder* handle, uint8_t* destination,
    uint32_t destination_bytes, uint32_t* required_bytes, uint32_t* written_bytes);

#endif
