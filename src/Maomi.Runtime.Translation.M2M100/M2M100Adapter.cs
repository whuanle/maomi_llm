using Maomi.Runtime.Extensibility;

namespace Maomi.Runtime.Models.Translation.M2M100;

/// <summary>Registers the native CPU M2M100 family with the host's model loader.</summary>
public static partial class M2M100TranslationRuntime
{
    internal static readonly M2M100Adapter Instance = new();
    public static ModelAdapter Adapter => Instance;
}

internal sealed class M2M100Adapter() : ModelAdapter<M2M100Profile, M2M100Constants>("maomim2m100", 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "m2m_100";

    protected override M2M100Profile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        M2M100Profile.Validate(context, cancellationToken);

    protected override M2M100Constants BuildConstants(M2M100Profile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}
