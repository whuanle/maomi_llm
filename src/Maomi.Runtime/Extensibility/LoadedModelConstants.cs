namespace Maomi.Runtime.Extensibility;

/// <summary>Loaded-model-owned derived data. Access only within a typed lease borrow.</summary>
public abstract class LoadedModelConstants : IDisposable
{
    protected LoadedModelConstants() { }
    public abstract void Dispose();
}
public delegate void ModelConstantsAction<TConstants, TArg>(TConstants constants, TArg argument) where TConstants : LoadedModelConstants where TArg : allows ref struct;
