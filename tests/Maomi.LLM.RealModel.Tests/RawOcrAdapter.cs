using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using FixedGraphConstants = Maomi.LLM.Runtime.Models.Ocr.PaddleCtc.FixedGraphConstants;
namespace Maomi.LLM.RealModel.Tests;
// Test-only registration preserves raw detector tensor acceptance while public image support waits for G.
internal sealed class RawOcrAdapter() : ModelAdapter<FixedGraphPlanProfile,FixedGraphConstants>("maomippocrv4",PpOcrV4Runtime.Adapter.ValidationAllowanceBytes,512)
{
    internal static RawOcrAdapter Instance { get; }=new();
    protected override FixedGraphPlanProfile? Validate(ModelValidationContext context,CancellationToken ct)=>FixedGraphPlanProfile.Validate(context,context.Diagnostics,ct);
    protected override FixedGraphConstants BuildConstants(FixedGraphPlanProfile profile,ModelLoadContext context,CancellationToken ct)=>profile.BuildConstants(context, ct);
}
