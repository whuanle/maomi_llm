using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal enum ScriptedRtspServerMode
{
    Recover,
    InitialAuthenticationFailure,
    HoldAfterFirstSegment,
    ReconnectOpenTimeout,
}

internal sealed class ScriptedRtspServer : IAsyncDisposable
{
    private readonly FfmpegRtspFixture _fixture;
    private readonly ScriptedRtspServerMode _mode;
    private readonly TcpListener _listener;
    private readonly CancellationTokenSource _cancellation = new();
    private readonly List<TcpClient> _clients = [];
    private readonly Task _serverTask;
    private int _acceptedConnections;
    private bool _disposed;

    private ScriptedRtspServer(
        FfmpegRtspFixture fixture,
        ScriptedRtspServerMode mode)
    {
        _fixture = fixture;
        _mode = mode;
        _listener = new TcpListener(IPAddress.Loopback, 0);
        _listener.Start();
        int port = ((IPEndPoint)_listener.LocalEndpoint).Port;
        Uri = new Uri($"rtsp://127.0.0.1:{port}/video");
        _serverTask = RunAsync();
    }

    internal Uri Uri { get; }

    internal int AcceptedConnections => Volatile.Read(ref _acceptedConnections);

    internal static ScriptedRtspServer Start(
        FfmpegRtspFixture fixture,
        ScriptedRtspServerMode mode = ScriptedRtspServerMode.Recover)
    {
        ArgumentNullException.ThrowIfNull(fixture);
        fixture.VerifyBeforeStreaming();
        return new ScriptedRtspServer(fixture, mode);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;
        _disposed = true;
        _cancellation.Cancel();
        _listener.Stop();
        lock (_clients)
        {
            foreach (TcpClient client in _clients)
                client.Dispose();
        }
        try
        {
            await _serverTask.ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        finally
        {
            _cancellation.Dispose();
        }
    }

    private async Task RunAsync()
    {
        while (!_cancellation.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await _listener.AcceptTcpClientAsync(_cancellation.Token)
                    .ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (SocketException) when (_cancellation.IsCancellationRequested)
            {
                break;
            }

            lock (_clients)
                _clients.Add(client);
            int connection = Interlocked.Increment(ref _acceptedConnections);
            await HandleClientAsync(client, connection).ConfigureAwait(false);
        }
    }

    private async Task HandleClientAsync(TcpClient client, int connection)
    {
        try
        {
            if (_mode == ScriptedRtspServerMode.ReconnectOpenTimeout && connection > 1)
            {
                await Task.Delay(Timeout.InfiniteTimeSpan, _cancellation.Token)
                    .ConfigureAwait(false);
                return;
            }

            using NetworkStream stream = client.GetStream();
            using var reader = new StreamReader(
                stream,
                Encoding.ASCII,
                detectEncodingFromByteOrderMarks: false,
                bufferSize: 4096,
                leaveOpen: true);

            while (!_cancellation.IsCancellationRequested)
            {
                RtspRequest? request = await ReadRequestAsync(reader, _cancellation.Token)
                    .ConfigureAwait(false);
                if (request is null)
                    return;
                if (_mode == ScriptedRtspServerMode.InitialAuthenticationFailure)
                {
                    await WriteResponseAsync(
                        stream, request, "401 Unauthorized",
                        [("WWW-Authenticate", "Basic realm=maomi")]).ConfigureAwait(false);
                    continue;
                }

                switch (request.Method)
                {
                    case "OPTIONS":
                        await WriteResponseAsync(
                            stream,
                            request,
                            "200 OK",
                            [("Public", "OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN")])
                            .ConfigureAwait(false);
                        break;

                    case "DESCRIBE":
                        string sdp = BuildSdp();
                        await WriteResponseAsync(
                            stream,
                            request,
                            "200 OK",
                            [
                                ("Content-Base", Uri.AbsoluteUri + "/"),
                                ("Content-Type", "application/sdp"),
                            ],
                            Encoding.ASCII.GetBytes(sdp)).ConfigureAwait(false);
                        break;

                    case "SETUP":
                        await WriteResponseAsync(
                            stream,
                            request,
                            "200 OK",
                            [
                                ("Session", "maomi-rtsp"),
                                ("Transport", "RTP/AVP/TCP;unicast;interleaved=0-1"),
                            ]).ConfigureAwait(false);
                        break;

                    case "PLAY":
                        await StartPlaybackAsync(stream, request, connection)
                            .ConfigureAwait(false);
                        return;

                    case "TEARDOWN":
                        await WriteResponseAsync(stream, request, "200 OK")
                            .ConfigureAwait(false);
                        return;

                    default:
                        await WriteResponseAsync(stream, request, "405 Method Not Allowed")
                            .ConfigureAwait(false);
                        return;
                }
            }
        }
        catch (IOException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (SocketException)
        {
        }
        finally
        {
            client.Dispose();
        }
    }

    private async Task StartPlaybackAsync(
        NetworkStream stream,
        RtspRequest request,
        int connection)
    {
        int firstFrame = connection == 1 ? 0 : _fixture.ReconnectStartFrame;
        int lastFrame = connection == 1
            ? _fixture.DisconnectAfterFrame
            : _fixture.FrameCount - 1;
        ScriptedRtpPacket firstPacket = _fixture.Packets.First(item =>
            item.SourceFrame == firstFrame);
        await WriteResponseAsync(
            stream,
            request,
            "200 OK",
            [
                ("Session", "maomi-rtsp"),
                ("Range", "npt=0-"),
                ("RTP-Info", $"url=trackID=0;seq={firstPacket.Sequence};rtptime={firstPacket.Timestamp}"),
            ]).ConfigureAwait(false);

        await stream.WriteAsync(BuildSenderReport(firstPacket.Timestamp))
            .ConfigureAwait(false);
        await _fixture.WritePacketsAsync(
            stream, firstFrame, lastFrame, _cancellation.Token).ConfigureAwait(false);
        if (_mode == ScriptedRtspServerMode.HoldAfterFirstSegment)
        {
            await Task.Delay(Timeout.InfiniteTimeSpan, _cancellation.Token)
                .ConfigureAwait(false);
        }
    }

    private static byte[] BuildSenderReport(uint timestamp)
    {
        byte[] report = new byte[32];
        report[0] = 0x24;
        report[1] = 1;
        report[2] = 0;
        report[3] = 28;
        report[4] = 0x80;
        report[5] = 200;
        report[6] = 0;
        report[7] = 6;
        BinaryPrimitives.WriteUInt32BigEndian(report.AsSpan(8), 0x5a17c0de);
        BinaryPrimitives.WriteUInt64BigEndian(report.AsSpan(12), 0x0000000100000000);
        BinaryPrimitives.WriteUInt32BigEndian(report.AsSpan(20), timestamp);
        return report;
    }

    private string BuildSdp() =>
        "v=0\r\n" +
        "o=- 0 0 IN IP4 127.0.0.1\r\n" +
        "s=Maomi scripted RTSP fixture\r\n" +
        "c=IN IP4 127.0.0.1\r\n" +
        "t=0 0\r\n" +
        "a=control:*\r\n" +
        "a=range:npt=0-\r\n" +
        "m=video 0 RTP/AVP 96\r\n" +
        "a=rtpmap:96 H264/90000\r\n" +
        $"a=fmtp:96 packetization-mode=1;profile-level-id={_fixture.ProfileLevelId};" +
        $"sprop-parameter-sets={_fixture.SpropParameterSets}\r\n" +
        "a=control:trackID=0\r\n" +
        "a=framerate:30\r\n";

    private static async Task<RtspRequest?> ReadRequestAsync(
        StreamReader reader,
        CancellationToken cancellationToken)
    {
        string? requestLine = await reader.ReadLineAsync(cancellationToken)
            .ConfigureAwait(false);
        if (requestLine is null)
            return null;
        string[] parts = requestLine.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != 3 || parts[2] != "RTSP/1.0")
            throw new IOException("Malformed scripted RTSP request.");
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        while (true)
        {
            string? line = await reader.ReadLineAsync(cancellationToken)
                .ConfigureAwait(false);
            if (line is null)
                throw new IOException("Incomplete scripted RTSP request.");
            if (line.Length == 0)
                break;
            int separator = line.IndexOf(':');
            if (separator <= 0)
                throw new IOException("Malformed scripted RTSP header.");
            headers[line[..separator]] = line[(separator + 1)..].Trim();
        }
        if (!headers.TryGetValue("CSeq", out string? sequence))
            throw new IOException("Scripted RTSP request has no CSeq.");
        return new RtspRequest(parts[0], parts[1], sequence);
    }

    private static async Task WriteResponseAsync(
        Stream stream,
        RtspRequest request,
        string status,
        IReadOnlyList<(string Name, string Value)>? headers = null,
        ReadOnlyMemory<byte> body = default)
    {
        var response = new StringBuilder()
            .Append("RTSP/1.0 ").Append(status).Append("\r\n")
            .Append("CSeq: ").Append(request.CSeq).Append("\r\n")
            .Append("Server: Maomi-Scripted-RTSP/1.0\r\n");
        if (headers is not null)
        {
            foreach ((string name, string value) in headers)
                response.Append(name).Append(": ").Append(value).Append("\r\n");
        }
        if (!body.IsEmpty)
            response.Append("Content-Length: ").Append(body.Length).Append("\r\n");
        response.Append("\r\n");
        await stream.WriteAsync(Encoding.ASCII.GetBytes(response.ToString()))
            .ConfigureAwait(false);
        if (!body.IsEmpty)
            await stream.WriteAsync(body).ConfigureAwait(false);
        await stream.FlushAsync().ConfigureAwait(false);
    }

    private sealed record RtspRequest(string Method, string Target, string CSeq);
}

internal sealed class FfmpegRtspFixture
{
    private readonly byte[] _capture;
    private readonly ScriptedRtpPacket[] _packets;

    private FfmpegRtspFixture(
        FfmpegFixtureManifest manifest,
        byte[] capture,
        ScriptedRtpPacket[] packets,
        string spropParameterSets,
        string profileLevelId,
        int disconnectAfterFrame,
        int reconnectStartFrame,
        int interleavedChannel,
        byte payloadType,
        uint ssrc,
        int clockRate,
        ushort sequenceStart,
        uint timestampOrigin,
        int timestampStep)
    {
        Manifest = manifest;
        _capture = capture;
        _packets = packets;
        SpropParameterSets = spropParameterSets;
        ProfileLevelId = profileLevelId;
        DisconnectAfterFrame = disconnectAfterFrame;
        ReconnectStartFrame = reconnectStartFrame;
        InterleavedChannel = interleavedChannel;
        PayloadType = payloadType;
        Ssrc = ssrc;
        ClockRate = clockRate;
        SequenceStart = sequenceStart;
        TimestampOrigin = timestampOrigin;
        TimestampStep = timestampStep;
    }

    internal FfmpegFixtureManifest Manifest { get; }
    internal int FrameCount => Manifest.FrameCount;
    internal IReadOnlyList<ScriptedRtpPacket> Packets => _packets;
    internal string SpropParameterSets { get; }
    internal string ProfileLevelId { get; }
    internal int DisconnectAfterFrame { get; }
    internal int ReconnectStartFrame { get; }
    internal int InterleavedChannel { get; }
    internal byte PayloadType { get; }
    internal uint Ssrc { get; }
    internal int ClockRate { get; }
    internal ushort SequenceStart { get; }
    internal uint TimestampOrigin { get; }
    internal int TimestampStep { get; }

    internal static FfmpegRtspFixture Load(FfmpegFixtureManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        byte[] capture = File.ReadAllBytes(manifest.MediaPath);
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(
            Path.Combine(Path.GetDirectoryName(manifest.MediaPath)!, manifest.Name + ".manifest.json")));
        JsonElement rtsp = document.RootElement.GetProperty("rtsp");

        int channel = rtsp.GetProperty("interleavedChannel").GetInt32();
        byte payloadType = checked((byte)rtsp.GetProperty("payloadType").GetInt32());
        uint ssrc = checked((uint)rtsp.GetProperty("ssrc").GetInt64());
        int clockRate = rtsp.GetProperty("clockRate").GetInt32();
        ushort sequenceStart = checked((ushort)rtsp.GetProperty("sequenceStart").GetInt32());
        uint timestampOrigin = checked((uint)rtsp.GetProperty("timestampOrigin").GetInt64());
        int timestampStep = rtsp.GetProperty("timestampStep").GetInt32();
        int disconnectAfterFrame = rtsp.GetProperty("disconnectAfterFrame").GetInt32();
        int reconnectStartFrame = rtsp.GetProperty("reconnectStartFrame").GetInt32();
        string captureHash = rtsp.GetProperty("captureSha256").GetString()!;
        string spropParameterSets = rtsp.GetProperty("spropParameterSets").GetString()!;
        string profileLevelId = rtsp.GetProperty("profileLevelId").GetString()!;

        JsonElement packetJson = rtsp.GetProperty("packets");
        Check(packetJson.GetArrayLength() == rtsp.GetProperty("packetCount").GetInt32(),
            "RTSP packet count matches frozen metadata.");
        var packets = new ScriptedRtpPacket[packetJson.GetArrayLength()];
        for (int index = 0; index < packets.Length; index++)
        {
            JsonElement item = packetJson[index];
            packets[index] = new ScriptedRtpPacket(
                item.GetProperty("ordinal").GetInt32(),
                item.GetProperty("offset").GetInt32(),
                item.GetProperty("tcpLength").GetInt32(),
                item.GetProperty("rtpLength").GetInt32(),
                item.GetProperty("sourceFrame").GetInt32(),
                checked((ushort)item.GetProperty("sequence").GetInt32()),
                checked((uint)item.GetProperty("timestamp").GetInt64()),
                item.GetProperty("marker").GetBoolean(),
                item.GetProperty("sha256").GetString()!);
        }

        VerifyFrames(rtsp.GetProperty("frames"), packets);
        FfmpegFixtureManifestTests.Check(
            Convert.ToHexStringLower(SHA256.HashData(capture)) == captureHash,
            "RTSP capture SHA-256 matches its manifest.");
        FfmpegFixtureManifestTests.Check(
            rtsp.GetProperty("transport").GetString() == "tcp" &&
            rtsp.GetProperty("maximumRtpPayloadBytes").GetInt32() == 1400 &&
            clockRate == 90_000 &&
            spropParameterSets.Split(',').Length == 2,
            "RTSP transport and H.264 SDP metadata are frozen.");

        var fixture = new FfmpegRtspFixture(
            manifest, capture, packets, spropParameterSets, profileLevelId,
            disconnectAfterFrame, reconnectStartFrame, channel, payloadType, ssrc,
            clockRate, sequenceStart, timestampOrigin, timestampStep);
        fixture.VerifyBeforeStreaming();
        return fixture;
    }

    internal void VerifyBeforeStreaming()
    {
        Check(FrameCount == 60 && DisconnectAfterFrame == 29 && ReconnectStartFrame == 30,
            "RTSP disconnect and recovery boundaries are frozen.");
        Check(_packets.Length == 2583 && _capture.Length == 3_614_037 &&
            InterleavedChannel == 0 && PayloadType == 96 && Ssrc == 0x5a17c0de,
            "RTSP capture shape is frozen.");
        Check(SequenceStart == 65_520 && TimestampOrigin == 0xffff8000 &&
            TimestampStep == 3_000 && ClockRate == 90_000,
            "RTSP sequence and timestamp origin are frozen.");

        int expectedOffset = 0;
        for (int index = 0; index < _packets.Length; index++)
        {
            ScriptedRtpPacket packet = _packets[index];
            Check(packet.Ordinal == index && packet.Offset == expectedOffset &&
                packet.TcpLength == packet.RtpLength + 4,
                "RTSP packet ordinal, offset, and framing are frozen.");
            ReadOnlySpan<byte> record = _capture.AsSpan(packet.Offset, packet.TcpLength);
            Check(record[0] == 0x24 && record[1] == InterleavedChannel &&
                ((record[2] << 8) | record[3]) == packet.RtpLength,
                "RTSP TCP interleaving header.");
            ReadOnlySpan<byte> rtp = record[4..];
            Check((rtp[0] >> 6) == 2 && (rtp[1] & 0x7f) == PayloadType,
                "RTP version and payload type.");
            ushort sequence = (ushort)((rtp[2] << 8) | rtp[3]);
            uint timestamp = ReadUInt32(rtp[4..8]);
            uint ssrc = ReadUInt32(rtp[8..12]);
            bool marker = (rtp[1] & 0x80) != 0;
            Check(sequence == packet.Sequence && timestamp == packet.Timestamp &&
                ssrc == Ssrc && marker == packet.Marker,
                "RTP sequence, timestamp, SSRC, and marker.");
            Check(Convert.ToHexStringLower(SHA256.HashData(record)) == packet.Sha256,
                "RTSP packet SHA-256.");
            expectedOffset += packet.TcpLength;
        }
        Check(expectedOffset == _capture.Length, "RTSP capture has no trailing or missing bytes.");
        Check(_packets.Any(item => item.Sequence == ushort.MaxValue) &&
            _packets.Any(item => item.Sequence == 0) &&
            _packets.Any(item => item.Timestamp == unchecked(TimestampOrigin + 30_000)) &&
            _packets.Any(item => item.Timestamp == 232),
            "RTSP 16-bit sequence and 32-bit timestamp wraps are present.");
    }

    internal async ValueTask WritePacketsAsync(
        Stream stream,
        int firstFrame,
        int lastFrame,
        CancellationToken cancellationToken)
    {
        ScriptedRtpPacket first = _packets.First(item => item.SourceFrame == firstFrame);
        ScriptedRtpPacket last = _packets.Last(item => item.SourceFrame == lastFrame);
        int length = checked(last.Offset + last.TcpLength - first.Offset);
        byte[] bytes = _capture.AsSpan(first.Offset, length).ToArray();
        await stream.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    private static void VerifyFrames(
        JsonElement frameJson,
        IReadOnlyList<ScriptedRtpPacket> packets)
    {
        Check(frameJson.GetArrayLength() == 60, "RTSP access-unit metadata count.");
        for (int index = 0; index < frameJson.GetArrayLength(); index++)
        {
            JsonElement frame = frameJson[index];
            int firstPacket = frame.GetProperty("firstPacket").GetInt32();
            int lastPacket = frame.GetProperty("lastPacket").GetInt32();
            uint timestamp = checked((uint)frame.GetProperty("timestamp").GetInt64());
            Check(frame.GetProperty("number").GetInt32() == index &&
                frame.GetProperty("epochTimestamp").GetInt32() == index * 3_000 &&
                packets[firstPacket].SourceFrame == index &&
                packets[lastPacket].SourceFrame == index &&
                packets[lastPacket].Marker &&
                packets[firstPacket].Timestamp == timestamp &&
                packets[lastPacket].Timestamp == timestamp,
                "RTSP access unit packet, timestamp, marker, and ordinal metadata.");
        }
    }

    private static uint ReadUInt32(ReadOnlySpan<byte> bytes) =>
        (uint)((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]);

    private static void Check(bool condition, string message) =>
        FfmpegFixtureManifestTests.Check(condition, message);
}

internal readonly record struct ScriptedRtpPacket(
    int Ordinal,
    int Offset,
    int TcpLength,
    int RtpLength,
    int SourceFrame,
    ushort Sequence,
    uint Timestamp,
    bool Marker,
    string Sha256);
