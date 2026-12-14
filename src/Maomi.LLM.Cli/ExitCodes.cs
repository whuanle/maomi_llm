using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Cli;

internal static class ExitCodes
{
    internal static int For(EngineError code) => code switch
    {
        EngineError.LimitExceeded or EngineError.BudgetExceeded or EngineError.InputLimitExceeded => 4,
        EngineError.UnsupportedVersion or EngineError.UnsupportedEndian or EngineError.UnsupportedSplitModel or
        EngineError.UnsupportedTensorType or EngineError.UnsupportedQuantizationVersion or
        EngineError.UnsupportedArchitecture or EngineError.UnsupportedProfile or EngineError.UnsupportedInstructionSet => 3,
        EngineError.Cancelled => 5,
        _ => 1
    };

    internal static int For(CapabilityReport report)
    {
        int[] codes = report.Issues.Select(i => For(i.Code)).ToArray();
        if (codes.Contains(1) || report.Format == FormatStatus.Invalid) return 1;
        if (codes.Contains(4)) return 4;
        if (codes.Contains(5)) return 5;
        return codes.Contains(3) || report.Format != FormatStatus.Valid ||
            report.Architecture != SupportStatus.Supported || report.Compute != SupportStatus.Supported ? 3 : 0;
    }
}
