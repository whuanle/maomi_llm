namespace Maomi.LLM.Web;

// Endpoint metadata is shared by requests to this route. This outer limit runs
// after authentication but before JSON binding allocates the Base64 string.
internal sealed class YoloImageAdmission
{
    internal const int BodyLimit = 6 << 20;
    private const int MaximumRequests = 36;
    private const long MaximumBytes = 96L << 20;
    private readonly object _gate = new();
    private int _requests;
    private long _bytes;

    public async Task InvokeAsync(HttpContext context, RequestDelegate next)
    {
        long length = context.Request.ContentLength ?? BodyLimit;
        if (length > BodyLimit)
        {
            context.Response.StatusCode = StatusCodes.Status413PayloadTooLarge;
            return;
        }

        lock (_gate)
        {
            if (_requests >= MaximumRequests || _bytes + length > MaximumBytes)
            {
                context.Response.StatusCode = StatusCodes.Status429TooManyRequests;
                return;
            }
            _requests++;
            _bytes += length;
        }
        try
        {
            await next(context);
        }
        finally
        {
            lock (_gate)
            {
                _requests--;
                _bytes -= length;
            }
        }
    }
}
