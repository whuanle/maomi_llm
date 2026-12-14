namespace Maomi.LLM.Runtime.Extensibility;

/// <summary>Loaded-model-owned derived data. Access only within a typed lease borrow.</summary>
public abstract class LoadedModelConstants : IDisposable
{
    protected LoadedModelConstants() { }
    public abstract void Dispose();
}
public delegate void ModelConstantsAction<TConstants, TArg>(TConstants constants, TArg argument)
#if NET9_0_OR_GREATER
    where TConstants : LoadedModelConstants where TArg : allows ref struct;
#else
    where TConstants : LoadedModelConstants;
#endif
