namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Host-owned immutable registration; architecture names never resolve code from a model file.</summary>
public sealed class ModelAdapterRegistry
{
    private readonly Dictionary<string, ModelAdapter> _adapters = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ModelAdapter> _safetensors = new(StringComparer.Ordinal);
    public static ModelAdapterRegistry Empty { get; } = new();
    public ModelAdapterRegistry(params ModelAdapter[] adapters)
    {
        ArgumentNullException.ThrowIfNull(adapters);
        foreach (ModelAdapter? adapter in adapters.ToArray())
        {
            ArgumentNullException.ThrowIfNull(adapter);
            if (!_adapters.TryAdd(adapter.Architecture, adapter)) throw new ArgumentException("Duplicate adapter or architecture.", nameof(adapters));
            foreach (var alias in adapter.GgufAliases)
                if (string.IsNullOrWhiteSpace(alias) || alias.Any(c => c is not (>= 'a' and <= 'z') and not (>= '0' and <= '9')) ||
                    !_adapters.TryAdd(alias, adapter))
                    throw new ArgumentException("Duplicate or invalid GGUF architecture.", nameof(adapters));
            if (adapter.SafetensorsModelType is { } modelType &&
                (string.IsNullOrWhiteSpace(modelType) || !_safetensors.TryAdd(modelType, adapter)))
                throw new ArgumentException("Duplicate or invalid safetensors model_type.", nameof(adapters));
        }
    }
    internal bool TryGet(string architecture, out ModelAdapter? adapter) => _adapters.TryGetValue(architecture, out adapter);
    internal bool TryGetSafetensors(string modelType, out ModelAdapter? adapter) => _safetensors.TryGetValue(modelType, out adapter);
}
