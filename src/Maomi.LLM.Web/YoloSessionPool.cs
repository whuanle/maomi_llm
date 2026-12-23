using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

// All callers hold a global permit, including video jobs that create their own session.
// A cached session still owns a MemoryBudget reservation. Evict before switching models
// so an idle workspace cannot permanently exclude a video or another set of weights.
internal sealed class YoloSessionPool : IDisposable
{
    private readonly List<(YoloModel Model, YoloSession Session)> _idle = [];
    private bool _closed;

    internal YoloSession Rent(YoloModel model)
    {
        lock (_idle)
        {
            ObjectDisposedException.ThrowIf(_closed, this);
            int match = _idle.FindLastIndex(entry => ReferenceEquals(entry.Model, model));
            if (match >= 0)
                return Remove(match);
        }
        try
        {
            return model.CreateSession();
        }
        catch (EngineException error) when (error.Code == EngineError.BudgetExceeded)
        {
            lock (_idle)
            {
                // A different model can have several much smaller workspaces.
                // Retry only after actually freeing a reservation.
                if (_idle.Count == 0) throw;
                ClearIdle();
            }
            return model.CreateSession();
        }
    }

    internal void PrepareVideo()
    {
        lock (_idle)
            ClearIdle();
    }

    internal void Return(YoloModel model, YoloSession session)
    {
        lock (_idle)
        {
            if (!_closed)
            {
                _idle.Add((model, session));
                return;
            }
        }
        session.Dispose();
    }

    private YoloSession Remove(int index)
    {
        var session = _idle[index].Session;
        _idle.RemoveAt(index);
        return session;
    }

    private void ClearIdle()
    {
        while (_idle.Count > 0)
            Remove(_idle.Count - 1).Dispose();
    }

    public void Dispose()
    {
        lock (_idle)
        {
            _closed = true;
            ClearIdle();
        }
    }
}
