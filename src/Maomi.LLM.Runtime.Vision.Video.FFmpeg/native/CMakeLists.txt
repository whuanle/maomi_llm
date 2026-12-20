cmake_minimum_required(VERSION 3.24)

project(maomi_ffmpeg LANGUAGES C)

add_library(maomi_ffmpeg SHARED src/maomi_ffmpeg.c)
target_include_directories(maomi_ffmpeg PUBLIC include)
set_target_properties(maomi_ffmpeg PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    PREFIX "")

if(MSVC)
    target_compile_options(maomi_ffmpeg PRIVATE /W4 /WX /permissive- /sdl /utf-8)
    target_compile_definitions(maomi_ffmpeg PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(maomi_ffmpeg PRIVATE
        -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)
endif()

enable_testing()
add_subdirectory(tests)
