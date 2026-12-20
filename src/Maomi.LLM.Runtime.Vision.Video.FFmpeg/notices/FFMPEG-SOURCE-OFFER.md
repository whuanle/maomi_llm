# FFmpeg written offer for corresponding source

## Covered distribution

This written offer applies to the FFmpeg 7.1.1 Windows x64 shared libraries in
every distributed release of NuGet package
`Maomi.LLM.Runtime.Vision.Video.FFmpeg` that carries the exact payload identity
recorded below, regardless of the Maomi package release version.

The binary archive is:

- vendor package: `ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1.zip`
- vendor release: https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2025-03-31-12-55
- vendor download: https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2025-03-31-12-55/ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1.zip
- vendor package SHA-256: `A5B24188A1A7C3D4A7A1295BD597F35AD5EF7757796E6A8DB1CC1B922FF84E16`
- embedded build identity: `n7.1.1-5-g276bd388f3-20250331`
- full corresponding FFmpeg revision: `276bd388f33b5071799691aee6e0cd99c7133d61`
- upstream tag relation: five commits after `n7.1.1`
- PE timestamp: `2025-03-31T12:34:34Z`
- license reported by the archive and DLLs: `LGPL-3.0-or-later`
- configuration SHA-256: `59B7885BC436F304CF5DD14D0E67BEDCFECF6153E95566817E3659C9BBD22344`

Official upstream source locations for the exact revision are:

- repository: https://git.ffmpeg.org/ffmpeg.git
- commit: https://git.ffmpeg.org/gitweb/ffmpeg.git/commit/?id=276bd388f33b5071799691aee6e0cd99c7133d61
- snapshot: https://git.ffmpeg.org/gitweb/ffmpeg.git/snapshot/276bd388f33b5071799691aee6e0cd99c7133d61.tar.gz

## Exact configure command

The 1,881-byte configure command embedded in the approved binary build is:

```text
--prefix=/ffbuild/prefix --pkg-config-flags=--static --pkg-config=pkg-config --cross-prefix=x86_64-w64-mingw32- --arch=x86_64 --target-os=mingw32 --enable-version3 --disable-debug --enable-shared --disable-static --disable-w32threads --enable-pthreads --enable-iconv --enable-zlib --enable-libfreetype --enable-libfribidi --enable-gmp --enable-libxml2 --enable-lzma --enable-fontconfig --enable-libharfbuzz --enable-libvorbis --enable-opencl --disable-libpulse --enable-libvmaf --disable-libxcb --disable-xlib --enable-amf --enable-libaom --enable-libaribb24 --disable-avisynth --enable-chromaprint --enable-libdav1d --disable-libdavs2 --disable-libdvdread --disable-libdvdnav --disable-libfdk-aac --enable-ffnvcodec --enable-cuda-llvm --disable-frei0r --enable-libgme --enable-libkvazaar --enable-libaribcaption --enable-libass --enable-libbluray --enable-libjxl --enable-libmp3lame --enable-libopus --enable-librist --enable-libssh --enable-libtheora --enable-libvpx --enable-libwebp --enable-libzmq --enable-lv2 --enable-libvpl --enable-openal --enable-libopencore-amrnb --enable-libopencore-amrwb --enable-libopenh264 --enable-libopenjpeg --enable-libopenmpt --enable-librav1e --disable-librubberband --enable-schannel --enable-sdl2 --enable-libsnappy --enable-libsoxr --enable-libsrt --enable-libsvtav1 --enable-libtwolame --enable-libuavs3d --disable-libdrm --enable-vaapi --disable-libvidstab --enable-vulkan --enable-libshaderc --enable-libplacebo --enable-libvvenc --disable-libx264 --disable-libx265 --disable-libxavs2 --disable-libxvid --enable-libzimg --enable-libzvbi --extra-cflags=-DLIBTWOLAME_STATIC --extra-cxxflags= --extra-libs=-lgomp --extra-ldflags=-pthread --extra-ldexeflags= --cc=x86_64-w64-mingw32-gcc --cxx=x86_64-w64-mingw32-g++ --ar=x86_64-w64-mingw32-gcc-ar --ranlib=x86_64-w64-mingw32-gcc-ranlib --nm=x86_64-w64-mingw32-gcc-nm --extra-version=20250331
```

The embedded configuration identifies the selected options and enables the
configuration fingerprint above. It does not by itself prove the revisions of
every dependency, cross-compiler, linker, assembler, script, patch, or other
toolchain input used to produce the shared libraries. A source fulfillment must
therefore identify and preserve the exact dependency and toolchain revisions and
other complete build inputs; they must not be inferred from this command alone.

## Written three-year offer

For the covered non-source distributions, the distributor offers to provide to
any person who possesses the corresponding object code, at no charge, the
complete Corresponding Source needed to regenerate, install, and run the covered
libraries under their applicable GPLv3/LGPLv3 terms. This offer remains valid for
at least three years after each applicable distribution of a package release of
`Maomi.LLM.Runtime.Vision.Video.FFmpeg` carrying the exact payload identity
recorded above, and remains valid for as long as spare parts or customer support
are offered for an applicable product model distributed with that payload.

Submit a corresponding-source request at:

https://github.com/whuanle/maomi_llm/issues

The request should identify package `Maomi.LLM.Runtime.Vision.Video.FFmpeg`, the
build identity, and the full revision above. The source fulfillment must include
the exact FFmpeg source, project and vendor build scripts, modifications and
patches, complete configure/build instructions, verified dependency and toolchain
revisions, generated build inputs, applicable license and copyright notices, and
the installation information required to replace and use the libraries. Network
source access is provided without charge. If physical transfer is required and
permitted by the applicable license, the charge may be no more than the
reasonable cost of physically performing that transfer.

This offer covers the FFmpeg libraries distributed in this package. It does not
assign LGPLv3 or GPLv3 to independently written Maomi C# code.

## Shared-library replacement boundary

The application uses separate `avformat-61.dll`, `avcodec-61.dll`,
`avutil-59.dll`, `swscale-8.dll`, and `swresample-5.dll` shared libraries. A
consumer may replace the complete closed dependency set with ABI-compatible
Windows x64 shared libraries under the same runtime directory. Replacement must
preserve the locked ABI constants, public interfaces, dependency graph, runtime
behavior, and applicable license obligations. It is not supported to replace only
part of the set or to resolve any admitted library from `PATH`, the Windows system
directory, or an arbitrary location.

The exact binary identity, hashes, ABI constants, legal paths, and manifest are
recorded by `tools/video/ffmpeg-vendor.lock.json` and
`runtimes/win-x64/native/FFMPEG-VENDOR-MANIFEST.json`.
