# FFmpeg Linux x64 written offer for corresponding source

## Covered distribution

This written offer applies to the FFmpeg 7.1.1 Linux x86-64 shared libraries in
every distributed release of NuGet package
`Maomi.LLM.Runtime.Vision.Video.FFmpeg` that carries the exact payload identity
recorded below, regardless of the Maomi package release version.

The binary archive is:

- vendor package: `ffmpeg-n7.1.1-5-g276bd388f3-linux64-lgpl-shared-7.1.tar.xz`
- vendor release: https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2025-03-31-12-55
- vendor download: https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2025-03-31-12-55/ffmpeg-n7.1.1-5-g276bd388f3-linux64-lgpl-shared-7.1.tar.xz
- vendor package SHA-256: `2D3E7E1C5E960EE9424037F4A94BB17E3B1BAEAE5B948F8C1991B66C0843398D`
- embedded build identity: `n7.1.1-5-g276bd388f3-20250331`
- full corresponding FFmpeg revision: `276bd388f33b5071799691aee6e0cd99c7133d61`
- upstream tag relation: five commits after `n7.1.1`
- license reported by the archive and shared libraries: `LGPL-3.0-or-later`
- configuration SHA-256: `FA28C2287F448FBC2DFBACE58DC53B32106A311C6BF5039403E4C2890E5CA900`

Official upstream source locations for the exact revision are:

- repository: https://git.ffmpeg.org/ffmpeg.git
- commit: https://git.ffmpeg.org/gitweb/ffmpeg.git/commit/?id=276bd388f33b5071799691aee6e0cd99c7133d61
- snapshot: https://git.ffmpeg.org/gitweb/ffmpeg.git/snapshot/276bd388f33b5071799691aee6e0cd99c7133d61.tar.gz

## Exact configure command

The 1,952-byte configure command embedded in the approved Linux binary build is:

```text
--prefix=/ffbuild/prefix --pkg-config-flags=--static --pkg-config=pkg-config --cross-prefix=x86_64-ffbuild-linux-gnu- --arch=x86_64 --target-os=linux --enable-version3 --disable-debug --enable-shared --disable-static --enable-iconv --enable-zlib --enable-libfreetype --enable-libfribidi --enable-gmp --enable-libxml2 --enable-openssl --enable-lzma --enable-fontconfig --enable-libharfbuzz --enable-libvorbis --enable-opencl --enable-libpulse --enable-libvmaf --enable-libxcb --enable-xlib --enable-amf --enable-libaom --enable-libaribb24 --disable-avisynth --enable-chromaprint --enable-libdav1d --disable-libdavs2 --disable-libdvdread --disable-libdvdnav --disable-libfdk-aac --enable-ffnvcodec --enable-cuda-llvm --disable-frei0r --enable-libgme --enable-libkvazaar --enable-libaribcaption --enable-libass --enable-libbluray --enable-libjxl --enable-libmp3lame --enable-libopus --enable-librist --enable-libssh --enable-libtheora --enable-libvpx --enable-libwebp --enable-libzmq --enable-lv2 --enable-libvpl --enable-openal --enable-libopencore-amrnb --enable-libopencore-amrwb --enable-libopenh264 --enable-libopenjpeg --enable-libopenmpt --enable-librav1e --disable-librubberband --disable-schannel --enable-sdl2 --enable-libsnappy --enable-libsoxr --enable-libsrt --enable-libsvtav1 --enable-libtwolame --enable-libuavs3d --enable-libdrm --enable-vaapi --disable-libvidstab --enable-vulkan --enable-libshaderc --enable-libplacebo --enable-libvvenc --disable-libx264 --disable-libx265 --disable-libxavs2 --disable-libxvid --enable-libzimg --enable-libzvbi --extra-cflags=-DLIBTWOLAME_STATIC --extra-cxxflags= --extra-libs='-ldl -lgomp' --extra-ldflags=-pthread --extra-ldexeflags='-pie -Wl,-rpath=\$$ORIGIN -Wl,-rpath=\$$ORIGIN/../lib' --cc=x86_64-ffbuild-linux-gnu-gcc --cxx=x86_64-ffbuild-linux-gnu-g++ --ar=x86_64-ffbuild-linux-gnu-gcc-ar --ranlib=x86_64-ffbuild-linux-gnu-gcc-ranlib --nm=x86_64-ffbuild-linux-gnu-gcc-nm --extra-version=20250331
```

The embedded configuration identifies selected options and enables the
configuration fingerprint above. It does not by itself prove the revisions of
every dependency, cross-compiler, linker, assembler, script, patch, or other
toolchain input used to produce the shared libraries. Source fulfillment must
therefore preserve the exact dependency and toolchain evidence instead of
inferring it from this command alone.

## Written three-year offer

For the covered non-source distributions, the distributor offers to provide to
any person who possesses the corresponding object code, at no charge, the
complete Corresponding Source needed to regenerate, install, and run the covered
libraries under their applicable LGPLv3 terms. This offer remains valid for at
least three years after each applicable distribution of a package release of
`Maomi.LLM.Runtime.Vision.Video.FFmpeg` carrying the exact payload identity
recorded above.

Submit a corresponding-source request at:

https://github.com/whuanle/maomi_llm/issues

The request should identify package `Maomi.LLM.Runtime.Vision.Video.FFmpeg`,
the Linux build identity, and the full revision above. The source fulfillment
must include the exact FFmpeg source, project and vendor build scripts,
modifications and patches, complete configure/build instructions, verified
dependency and toolchain revisions, generated build inputs, applicable license
and copyright notices, and the installation information required to replace and
use the libraries. Network source access is provided without charge. Any
permitted physical-transfer charge must not exceed the reasonable cost of
performing that transfer.

## Shared-library replacement boundary

The application uses separate `libavformat.so.61`, `libavcodec.so.61`,
`libavutil.so.59`, `libswscale.so.8`, and `libswresample.so.5` shared libraries.
A consumer may replace the complete closed dependency set with ABI-compatible
Linux x86-64 shared libraries under the same runtime directory. Replacement must
preserve the locked SONAMEs, `DT_NEEDED` graph, public interfaces, export set,
runtime behavior, and applicable license obligations. It is not supported to
replace only part of the set or to resolve an admitted library from an arbitrary
location outside the package runtime directory.

The exact archive identity, hashes, ELF metadata, export allowlist, legal paths,
and runtime manifest are recorded by
`tools/video/ffmpeg-vendor-linux-x64.lock.json` and
`runtimes/linux-x64/native/FFMPEG-VENDOR-MANIFEST.json`.
