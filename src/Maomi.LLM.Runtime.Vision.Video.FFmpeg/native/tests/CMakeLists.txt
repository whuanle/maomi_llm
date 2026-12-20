add_library(maomi_ffmpeg_layout_probe SHARED
    ../src/maomi_ffmpeg.c
    maomi_ffmpeg_layout_probe.c)

target_include_directories(maomi_ffmpeg_layout_probe PRIVATE ../include)
target_compile_definitions(maomi_ffmpeg_layout_probe PRIVATE MFF_TEST_SEAMS=1)
set_target_properties(maomi_ffmpeg_layout_probe PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    PREFIX "")

if(MSVC)
    target_compile_options(maomi_ffmpeg_layout_probe PRIVATE
        /W4 /WX /permissive- /sdl /utf-8)
    target_compile_definitions(maomi_ffmpeg_layout_probe PRIVATE
        _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(maomi_ffmpeg_layout_probe PRIVATE
        -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)
endif()
