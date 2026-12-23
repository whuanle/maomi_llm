using System.Buffers;

namespace Maomi.LLM.Web;

// Binary OCR requests borrow only the declared prefix. Bound both concurrent
// reads (including slow senders) and idle memory, independently of the CPU gate.
internal sealed class OcrUpload
{
    private const int Limit = 4 << 20;
    private readonly ArrayPool<byte> _pool;
    private readonly SemaphoreSlim _slots;

    internal OcrUpload(int limit = 16, ArrayPool<byte>? pool = null)
    {
        _slots = new(limit, limit);
        _pool = pool ?? ArrayPool<byte>.Create(Limit, 4);
    }

    internal async Task<IResult> Read(HttpRequest request, Func<ReadOnlyMemory<byte>, Task<IResult>> consume)
    {
        if (request.ContentType is not string type ||
            !(type.Equals("application/octet-stream", StringComparison.OrdinalIgnoreCase) ||
              type.Equals("image/jpeg", StringComparison.OrdinalIgnoreCase) ||
              type.Equals("image/png", StringComparison.OrdinalIgnoreCase)))
            return Results.StatusCode(StatusCodes.Status415UnsupportedMediaType);
        if (request.ContentLength is not long length)
            return Results.StatusCode(StatusCodes.Status411LengthRequired);
        if (length <= 0) return Results.BadRequest();
        if (length > Limit) return Results.StatusCode(StatusCodes.Status413PayloadTooLarge);

        var ct = request.HttpContext.RequestAborted;
        if (!_slots.Wait(0, ct)) return Results.StatusCode(StatusCodes.Status429TooManyRequests);
        try
        {
            byte[] buffer = _pool.Rent((int)length);
            try
            {
                var data = buffer.AsMemory(0, (int)length);
                try { await request.Body.ReadExactlyAsync(data, ct); }
                catch (EndOfStreamException) { return Results.BadRequest(); }
                ct.ThrowIfCancellationRequested();
                // The handler must finish decoding before returning. Its result
                // contains only owned OCR boxes or text, never encoded bytes.
                return await consume(data);
            }
            finally
            {
                buffer.AsSpan(0, (int)length).Clear();
                _pool.Return(buffer);
            }
        }
        finally { _slots.Release(); }
    }
}
