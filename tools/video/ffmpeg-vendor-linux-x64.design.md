# Linux x64 FFmpeg vendor payload

This profile is independent of the Windows v4 lock. It consumes the verified BtbN Linux shared archive and materializes each canonical archive object under its SONAME filename; archive symlinks are never installed into the package.

## Lock and ingest extensions

- Add an archive format discriminator with separate readers for ZIP and `tar.xz`; do not teach the existing ZIP verifier to treat tar members as ZIP entries.
- Verify archive length and SHA-256 before extracting. Compare the exact 242-member path list, reject duplicates, traversal, absolute paths, hardlinks, devices, unexpected symlinks, and mismatched link targets.
- Extract only the five locked canonical regular files plus `LICENSE.txt`. Do not follow archive symlinks. Stage the byte stream under the locked SONAME destination and verify length/hash after materialization.
- Parse ELF64 little-endian headers and dynamic entries without requiring the host ELF toolchain: enforce `ET_DYN`, `EM_X86_64`, exact `DT_SONAME`, exact `DT_NEEDED`, no `DT_RPATH`/`DT_RUNPATH`, and the complete dynamic symbol set digest.
- Validate configuration and license markers as exact, unique embedded ASCII strings. Treat the lock's exact configuration text and SHA-256 as authoritative.
- Generate the runtime manifest from the lock, stage all files transactionally, and verify the staged tree before replacement. Keep Windows and Linux destination roots disjoint.
- Treat system dependencies as external runtime prerequisites. This payload vendors only the FFmpeg-to-FFmpeg SONAME graph; glibc, loader, pthread, libdl, libm, libgcc, OpenCL, and other plugin-provided dependencies remain outside this payload.

## Manifest shape

The Linux runtime manifest records archive/build identity, each materialized filename, length, SHA-256, SONAME, `DT_NEEDED`, dynamic export count, export-set digest, configuration digest/tokens, and license markers. The exact dynamic symbol set encoding is documented in the lock and manifest so the digest is reproducible. `export-ffmpeg-vendor-linux-exports.ps1` is a read-only analysis helper that regenerates the 984-row combined allowlist from the five payload files with `readelf`.

## Runtime integration

- NuGet packs the five canonical SO files and Linux manifest beside the unchanged Windows graph.
  The transitive target selects only `win-x64` or `linux-x64` during RID publication.
- `FfmpegLinuxNativeLibrary` locks the admitted files, validates the ELF graph, loads through
  `/proc/self/fd/N`, canonicalizes `dladdr`, installs the exact import resolver handles, and keeps
  the terminal lifetime contract used by the Windows loader.
- ELF inspection alone is not the compatibility claim. Ubuntu 26.04 x64/glibc 2.43 JIT and AOT
  runs also qualify file, RTSP, package-consumer, and benchmark execution.
- GPL-incompatible configuration drift remains forbidden. LGPL-3.0-or-later and both Windows and
  Linux corresponding-source offers accompany every dual-RID package.
