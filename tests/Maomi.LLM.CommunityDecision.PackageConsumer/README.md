# Package-only consumer

This executable has only PackageReferences to the three model packages. It compiles the same public task benchmark source as the project consumer, uses a fresh restore cache, checks independent routing probabilities and resource cleanup, and can publish/run as Windows x64 AVX2 AOT. It uses no ProjectReference or internal API. Model files and immutable independent fixtures remain external test inputs.

Pack Core, Common, JevOS.V5, VerdictSmall and WattFlash to a session-owned local feed, then build/publish using that feed and nuget.org for platform packages; source mapping admits Maomi packages only from the selected local feed. Exact commands and observed results are in the report（本地资料）. The initial metadata-policy failure is retained; the corrected caller uses each series' explicit engine options, including JevOS tokenizer metadata allowance.

Central dependency versions are exact0.2 release-train references. Current package-only commands and actual bindings are in docs/models/community-decision-integration-2026-12-09.md.

For exact-package full qualification, set -p:DecisionQualification=true at build/publish and run --suite all. This compiles the existing public-API community fixtures/conformance against PackageReferences only (no friend identity or ProjectReference), including both raw-container and GGUF extended paths. Keep benchmark and qualification artifacts paths separate. Current final feed version is0.2.0-alpha.20261209.1a259a1.9.
