using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Memory;
namespace Maomi.Runtime.Models.Jev;

public static class JevRuntime
{
    internal static readonly JevAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static JevSession CreateJevSession(this LoadedModel model) => JevSession.Create(model);
    public static ValidatedJevProfile GetJevProfile(this LoadedModel model) => model.Descriptor.GetJevProfile() ?? throw new EngineException(EngineError.UnsupportedProfile,"Model does not contain a validated JEV profile.","maomi.profile");
    public static ValidatedJevProfile? GetJevProfile(this ModelDescriptor descriptor) => (descriptor.ValidatedProfile as JevValidatedModelProfile)?.Profile;
}
internal sealed class JevValidatedModelProfile(ValidatedJevProfile profile) : ValidatedModelProfile(profile.Tensors,320,2048) { internal ValidatedJevProfile Profile { get; } = profile; }
internal sealed class JevConstants : LoadedModelConstants { public override void Dispose() { } }
internal sealed class JevAdapter() : ModelAdapter<JevValidatedModelProfile,JevConstants>("maomijev", 262144, 512)
{
    // Six bindings plus LUT(1024-byte read/256 retained), 256 possible LUT issues and schema diagnostics.
    protected override JevValidatedModelProfile? Validate(ModelValidationContext context,CancellationToken ct) => JevProfile.Validate(context,context.Diagnostics,ct) is { } profile ? new(profile) : null;
    protected override JevConstants BuildConstants(JevValidatedModelProfile profile,ModelLoadContext context,CancellationToken ct) { ct.ThrowIfCancellationRequested(); return new(); }
}
