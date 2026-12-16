namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>A trusted host adapter selected by an explicit immutable registry. Model files cannot supply code.</summary>
/// <remarks>Validation is synchronous and receives bounded diagnostics and tensor reads. Constant building follows resident admission.</remarks>
public abstract class ModelAdapter
{
    private protected ModelAdapter(string architecture, long validationAllowanceBytes, int maximumIssues)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(architecture);
        if (architecture.Any(c => c is not (>= 'a' and <= 'z') and not (>= '0' and <= '9')))
            throw new ArgumentException("Architecture must be lower-alphanumeric.", nameof(architecture));
        ArgumentOutOfRangeException.ThrowIfNegative(validationAllowanceBytes);
        ArgumentOutOfRangeException.ThrowIfLessThan(maximumIssues, 1);
        Architecture = architecture;
        ValidationAllowanceBytes = validationAllowanceBytes;
        MaximumIssues = maximumIssues;
    }
    public string Architecture { get; }
    /// <summary>Explicit Hugging Face config model_type recognized by this adapter; null disables native safetensors.</summary>
    public virtual string? SafetensorsModelType => null;
    /// <summary>Additional GGUF architecture names explicitly accepted by this adapter.</summary>
    public virtual IReadOnlyList<string> GgufAliases => Array.Empty<string>();
    public long ValidationAllowanceBytes { get; }
    public int MaximumIssues { get; }
    internal abstract ValidatedModelProfile? ValidateCore(ModelValidationContext context, CancellationToken cancellationToken);
    internal abstract LoadedModelConstants BuildConstantsCore(ValidatedModelProfile profile, ModelLoadContext context, CancellationToken cancellationToken);
}
/// <summary>Typed adapter bridge. Core verifies the profile type before entering the builder.</summary>
/// <typeparam name="TProfile">An immutable profile whose schema-order bindings and accounting are frozen at construction.</typeparam>
/// <typeparam name="TConstants">The model-owned disposable constants type, borrowed through a typed lease.</typeparam>
public abstract class ModelAdapter<TProfile, TConstants> : ModelAdapter
    where TProfile : ValidatedModelProfile
    where TConstants : LoadedModelConstants
{
    protected ModelAdapter(string architecture, long validationAllowanceBytes, int maximumIssues)
        : base(architecture, validationAllowanceBytes, maximumIssues) { }
    protected abstract TProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken);
    protected abstract TConstants BuildConstants(TProfile profile, ModelLoadContext context, CancellationToken cancellationToken);
    internal sealed override ValidatedModelProfile? ValidateCore(ModelValidationContext context, CancellationToken cancellationToken) =>
        Validate(context, cancellationToken);
    internal sealed override LoadedModelConstants BuildConstantsCore(
        ValidatedModelProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        profile is TProfile typed
            ? BuildConstants(typed, context, cancellationToken)
            : throw new EngineException(EngineError.UnsupportedProfile, "Adapter profile type mismatch.", "maomi.profile");
}
