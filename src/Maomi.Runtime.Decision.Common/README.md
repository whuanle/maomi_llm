# Maomi.Runtime.Decision.Common

Bounded immutable text-decision inputs, owned outputs, frozen tokenizer implementations and synchronous CPU borrow helpers shared by the closed Verdict Small and Watt Flash modules. This is a utility dependency, not a universal model loader or a generic computation graph. Core remains responsible for sessions, tasks, CPU admission and scratch. Source protocols and model-specific rendering/calibration are qualified separately in `docs/models/community-decision-models-2026-12-09.md`.

Core now admits per-input workspace/state before operation construction. CpuDecisionMath delegates segment/local attention and bounded BF16 tiles to Core; it owns no arena. Tokenize declares zero workspace and at least 2 MiB input-dependent bounded state. Outputs remain owned snapshots. Exact package dependencies use the central 0.2 release train; use a fresh cache and matched packages. Current integration evidence: docs/models/community-decision-integration-2026-12-09.md.
