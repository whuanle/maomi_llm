namespace Maomi.LLM.Cli;

// LF separates physical records; one immediately preceding CR is removed. Empty records are errors.
// 16KiB excludes that CR and LF. A final unterminated record is accepted. No BOM stripping.
internal sealed class BoundedEventReader(Stream input)
{
    internal const int MaxLineBytes = 16 * 1024;
    internal const int MaxLines = 10_000;
    private readonly byte[] _readBuffer = new byte[4096];
    private readonly byte[] _lineBuffer = new byte[MaxLineBytes + 1];
    private int _position, _available, _lines;

    internal async ValueTask<ReadOnlyMemory<byte>?> ReadAsync(CancellationToken ct)
    {
        int length = 0;
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            if (_position == _available)
            {
                _available = await input.ReadAsync(_readBuffer, ct);
                _position = 0;
                if (_available == 0)
                {
                    if (length == 0) return null;
                    return Complete(length, false);
                }
            }
            if (_lines == MaxLines) throw Limit("At most 10000 physical event records are allowed.");
            byte value = _readBuffer[_position++];
            if (value == 10) return Complete(length, true);
            if (length == _lineBuffer.Length || length == MaxLineBytes && value != 13)
                throw Limit("Event record exceeds 16384 UTF-8 bytes (excluding CRLF).");
            _lineBuffer[length++] = value;
        }
    }

    private ReadOnlyMemory<byte> Complete(int length, bool terminated)
    {
        if (terminated && length > 0 && _lineBuffer[length - 1] == 13) length--;
        if (length > MaxLineBytes) throw Limit("Event record exceeds 16384 UTF-8 bytes.");
        _lines++;
        return _lineBuffer.AsMemory(0, length);
    }

    private static CliInputException Limit(string message) => new("InputLimitExceeded", message, 4);
}
