using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

// Test-only public-extension adapter delegates to the actual implementation while
// recording entry. It proves admission timing without any Core test hooks.
internal sealed class ObservingAdapter() : ModelAdapter<HunyuanProfile, HunyuanConstants>("maomihunyuan", 2 * 1024 * 1024, 1)
{
    internal int Validations, Builds;
    internal Action? BeforeBuild;
    public override string SafetensorsModelType => "hunyuan_v1_dense";
    protected override HunyuanProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        Validations++;
        return HunyuanProfile.Validate(context, cancellationToken);
    }
    protected override HunyuanConstants BuildConstants(HunyuanProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        Builds++;
        BeforeBuild?.Invoke();
        return new(profile, context, cancellationToken);
    }
}
