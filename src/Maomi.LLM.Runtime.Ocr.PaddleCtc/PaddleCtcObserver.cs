namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>Optional synchronous diagnostics under the task's CPU/context borrow. Spans must not escape.
/// Callbacks may throw or cancel but must not synchronously wait for nested work on the same session/scheduler.</summary>
public abstract class PaddleCtcObserver : IFixedGraphTrace, IImagePreprocessCheckpoint, IOcrCtcCheckpoint
{
    public virtual void Input(ReadOnlySpan<float> values) { }
    public virtual void AfterPreprocess() { }
    public virtual void Probabilities(ReadOnlySpan<float> values) { }
    public virtual void Node(string name, ReadOnlySpan<float> values) { }
    public virtual void Row(int row) { }
    public virtual void Step(int timestep) { }
    public virtual void BeforePublish() { }
}
