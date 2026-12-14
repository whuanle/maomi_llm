using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Models.Ocr;
using Maomi.Runtime.Models.Ocr.PpOcrV4;
using FixedGraphConstants = Maomi.Runtime.Models.Ocr.PaddleCtc.FixedGraphConstants;
namespace Maomi.RealModel.Tests;
// Test-only registration preserves raw detector tensor acceptance while public image support waits for G.
internal sealed class RawOcrAdapter() : ModelAdapter<FixedGraphPlanProfile,FixedGraphConstants>("maomippocrv4",PpOcrV4Runtime.Adapter.ValidationAllowanceBytes,512)
{
    internal static RawOcrAdapter Instance { get; }=new();
    protected override FixedGraphPlanProfile? Validate(ModelValidationContext context,CancellationToken ct)=>FixedGraphPlanProfile.Validate(context,context.Diagnostics,ct);
    protected override FixedGraphConstants BuildConstants(FixedGraphPlanProfile profile,ModelLoadContext context,CancellationToken ct)=>profile.BuildConstants(context, ct);
}
