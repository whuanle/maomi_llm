using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

// Test-only public-extension adapter delegates to the actual implementation while
// recording entry. It proves admission timing without any Core test hooks.
internal sealed class ObservingAdapter() : ModelAdapter<PlamoProfile, PlamoConstants>("maomiplamo", 2 * 1024 * 1024, 1)
{
    internal int Validations, Builds;
    internal Action? BeforeBuild;
    public override string SafetensorsModelType => "plamo3";
    protected override PlamoProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        Validations++;
        return PlamoProfile.Validate(context, cancellationToken);
    }
    protected override PlamoConstants BuildConstants(PlamoProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        Builds++;
        BeforeBuild?.Invoke();
        return new(profile, context, cancellationToken);
    }
}


