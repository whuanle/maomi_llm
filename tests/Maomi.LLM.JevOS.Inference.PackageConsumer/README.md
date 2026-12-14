# JevOS Inference package-only consumer

This session-specific consumer checks that the production NuGet exposes the new program/session/request API and resolves the matching Core capability, without ProjectReference or friend access. It runs a frozen independent tokenizer/binary probe, token snapshot/diagnostics, the synchronous CPU-permit guard, two logical session slots without legacy arena, no KV, and final four-counter cleanup.

The solution and central pack now register this consumer and all decision modules. tools/jevos-reference/package_consumer.ps1 runs this package-only project rather than linking an incomplete list of old test sources. Exact central0.2 dependency versions and a new isolated cache prevent stale alpha Core reuse.

Build/restore uses the local migration feed, a fresh package cache, and an isolated artifacts path. Actual commands and hashes are recorded in `docs/migrations/Maomi.LLM.Runtime.Jev.JevOS.md`. Run from the repository root so `artifacts/jevos-reference/reference.json` is available. Windows x64 AOT is also executed; it does not inherit portable or Linux qualification.

Current commands and exact payload bindings are in docs/models/community-decision-integration-2026-12-09.md.
