# FFmpeg source and relink notice

## Pinned binary identity

The Windows x64 shared libraries are from this vendor archive:

- package: `ffmpeg-n7.1.1-5-g276bd388f3-win64-lgpl-shared-7.1.zip`
- archive SHA-256: `A5B24188A1A7C3D4A7A1295BD597F35AD5EF7757796E6A8DB1CC1B922FF84E16`
- embedded build identity: `n7.1.1-5-g276bd388f3-20250331`
- upstream tag relation: five commits after `n7.1.1`
- reported source revision fragment: `276bd388f3`
- PE timestamp: `2025-03-31T12:34:34Z`
- license reported by the archive and DLLs: `LGPL-3.0-or-later`

The public upstream repository is `https://git.ffmpeg.org/ffmpeg.git`. The
archive reports only the abbreviated revision above; this notice does not claim
that the fragment is an independently verified full commit identifier.

## Corresponding-source status

The approved binary archive supplies no source tree, build scripts, configure
invocation, toolchain manifest, SBOM, per-file third-party notices, or separate
source-offer archive. It consequently cannot by itself prove the complete
corresponding source, optional dependencies, and build inputs used for the shared
libraries. The archive also does not include a separate copy of the GNU GPL
version 3 text referenced by LGPL version 3.

No maintainer should distribute this payload as a complete LGPL source-offer
package until the exact 40-character corresponding revision, complete source and
build inputs, configuration, dependency provenance, required license notices,
and a valid source-delivery mechanism have been independently supplied and
verified. The frozen `LGPL-2.1-or-later.txt` filename is historical; its contents
are the LGPL version 3 document delivered by this archive.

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
