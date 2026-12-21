using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe class FfmpegRtspFixtureGenerator
{
    private const byte PayloadType = 96;
    private const byte InterleavedChannel = 0;
    private const int ClockRate = 90_000;
    private const int FramesPerSecond = 30;
    private const int TimestampStep = ClockRate / FramesPerSecond;
    private const int MaximumRtpPayloadBytes = 1400;
    private const int FrameCount = 60;
    private const ushort InitialSequence = 65_520;
    private const uint InitialTimestamp = 0xffff8000;
    private const uint Ssrc = 0x5a17c0de;
    private const int AvErrorEof = -541478725;

    internal static void Run(string repositoryRoot)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repositoryRoot);
        string fixtureRoot = Path.Combine(
            repositoryRoot, "tests", "Maomi.LLM.Video.Tests", "fixtures", "video");
        string sourcePath = Path.Combine(fixtureRoot, "h264-1080p.mp4");
        string sourceManifestPath = Path.Combine(fixtureRoot, "h264-1080p.manifest.json");
        Check(File.Exists(sourcePath), "RTSP source MP4 exists.");
        Check(File.Exists(sourceManifestPath), "RTSP source manifest exists.");

        var packets = new List<CapturePacket>();
        var frames = new List<CaptureAccessUnit>(FrameCount);
        byte[] capture;
        byte[] extradata;
        using (var output = new MemoryStream())
        {
            Demux(sourcePath, output, packets, frames, out extradata);
            capture = output.ToArray();
        }

        Check(frames.Count == FrameCount, "RTSP source demux contains exactly 60 access units.");
        Check(frames[0].KeyFrame && frames[30].KeyFrame,
            "RTSP source IDRs are at access units 0 and 30.");
        Check(frames.Where(item => item.KeyFrame).Select(item => item.Number)
                .SequenceEqual([0, 30]),
            "RTSP source contains exactly the frozen IDR access units.");

        (string spropParameterSets, string profileLevelId) = ParseAvcc(extradata);
        Check(spropParameterSets.Split(',').Length == 2,
            "RTSP source advertises one SPS and one PPS.");

        string capturePath = Path.Combine(fixtureRoot, "h264-rtsp-60.rtp.bin");
        string manifestPath = Path.Combine(fixtureRoot, "h264-rtsp-60.manifest.json");
        string captureHash = Convert.ToHexStringLower(SHA256.HashData(capture));
        File.WriteAllBytes(capturePath, capture);

        JsonObject root = JsonNode.Parse(File.ReadAllText(sourceManifestPath))!.AsObject();
        root["name"] = "h264-rtsp-60";
        root["container"] = "rtp-over-tcp";
        root["timing"]!["timeBaseNumerator"] = 1;
        root["timing"]!["timeBaseDenominator"] = ClockRate;
        root["timing"]!["nominalFramesPerSecond"] = FramesPerSecond;
        root["media"] = new JsonObject
        {
            ["file"] = Path.GetFileName(capturePath),
            ["bytes"] = capture.LongLength,
            ["sha256"] = captureHash,
        };
        root["rtsp"] = BuildRtspMetadata(
            capture, packets, frames, spropParameterSets, profileLevelId);

        byte[] manifestBytes = Encoding.UTF8.GetBytes(root.ToJsonString(
            new JsonSerializerOptions { WriteIndented = true }).ReplaceLineEndings("\n") + "\n");
        File.WriteAllBytes(manifestPath, manifestBytes);
        File.WriteAllText(manifestPath + ".sha256",
            Convert.ToHexStringLower(SHA256.HashData(manifestBytes)) + "\n",
            new UTF8Encoding(false));

        Console.WriteLine($"Generated {Path.GetFileName(capturePath)}: " +
            $"{capture.LongLength} bytes, {packets.Count} packets, {captureHash}.");
    }

    private static void Demux(
        string sourcePath,
        Stream capture,
        List<CapturePacket> packets,
        List<CaptureAccessUnit> frames,
        out byte[] extradata)
    {
        using AvFormatContextHandle context = AvFormatContextHandle.Allocate();
        Check(!context.IsInvalid, "RTSP source format context allocation.");
        byte[] pathBytes = Encoding.UTF8.GetBytes(sourcePath + '\0');
        int status;
        fixed (byte* path = pathBytes)
        {
            status = context.OpenInput(path, 0, 0);
        }
        Check(status == 0, "RTSP source format opens through direct libav.");
        status = AvFormatNative.FindStreamInfo(context, 0);
        Check(status >= 0, "RTSP source stream info probes through direct libav.");

        AvFormatContext* format = (AvFormatContext*)context.DangerousGetHandle();
        Check(format->NbStreams is > 0 and < int.MaxValue && format->Streams != 0,
            "RTSP source exposes a bounded stream array.");
        int streamIndex = -1;
        AvCodecParameters parameters = default;
        nint* streams = (nint*)format->Streams;
        for (uint index = 0; index < format->NbStreams; index++)
        {
            Check(streams[index] != 0, "RTSP source stream pointer.");
            AvStream stream = *(AvStream*)streams[index];
            if (stream.CodecParameters == 0)
                continue;
            AvCodecParameters candidate = *(AvCodecParameters*)stream.CodecParameters;
            if (candidate.CodecType != AvMediaType.Video || candidate.CodecId != AvCodecId.H264)
                continue;
            Check(streamIndex < 0, "RTSP source contains one H.264 stream.");
            streamIndex = stream.Index;
            parameters = candidate;
        }
        Check(streamIndex >= 0, "RTSP source contains an H.264 stream.");
        Check(parameters.ExtraDataSize is > 0 and <= 64 * 1024 && parameters.ExtraData != 0,
            "RTSP source H.264 extradata is bounded.");
        extradata = new Span<byte>((void*)parameters.ExtraData, parameters.ExtraDataSize).ToArray();

        using AvPacketHandle packetHandle = AvPacketHandle.Allocate();
        Check(!packetHandle.IsInvalid, "RTSP source packet allocation.");
        ushort sequence = InitialSequence;
        int frameNumber = 0;
        int ordinal = 0;
        while ((status = AvFormatNative.ReadFrame(context, packetHandle)) >= 0)
        {
            AvPacket packet = *(AvPacket*)packetHandle.DangerousGetHandle();
            if (packet.StreamIndex != streamIndex)
            {
                AvCodecNative.UnrefPacket(packetHandle);
                continue;
            }
            Check(frameNumber < FrameCount, "RTSP source does not exceed 60 access units.");
            Check(packet.Data != 0 && packet.Size > 0 && packet.Size <= 16L << 20,
                "RTSP source packet bytes are bounded.");
            byte[] accessUnit = new Span<byte>((void*)packet.Data, packet.Size).ToArray();
            List<byte[]> nalUnits = ParseNalUnits(accessUnit);
            Check(nalUnits.Count > 0, "RTSP access unit contains NAL units.");
            uint timestamp = unchecked(InitialTimestamp + (uint)(frameNumber * TimestampStep));
            bool keyFrame = (packet.Flags & 0x0001) != 0;
            int firstPacket = ordinal;
            for (int nalIndex = 0; nalIndex < nalUnits.Count; nalIndex++)
            {
                IReadOnlyList<byte[]> rtpPayloads = Packetize(nalUnits[nalIndex]);
                for (int payloadIndex = 0; payloadIndex < rtpPayloads.Count; payloadIndex++)
                {
                    bool marker = nalIndex == nalUnits.Count - 1 &&
                        payloadIndex == rtpPayloads.Count - 1;
                    WritePacket(
                        capture, packets, rtpPayloads[payloadIndex], timestamp, sequence++, marker,
                        frameNumber, ordinal++);
                }
            }
            int lastPacket = ordinal - 1;
            Check(lastPacket >= firstPacket, "RTSP access unit produces packets.");
            frames.Add(new CaptureAccessUnit(
                frameNumber, timestamp, firstPacket, lastPacket, keyFrame,
                accessUnit, nalUnits.Count));
            frameNumber++;
            AvCodecNative.UnrefPacket(packetHandle);
        }
        Check(status == AvErrorEof, "RTSP source demux reaches a clean EOF.");
    }

    private static List<byte[]> ParseNalUnits(byte[] accessUnit)
    {
        var units = new List<byte[]>();
        int offset = 0;
        while (offset < accessUnit.Length)
        {
            Check(accessUnit.Length - offset >= 4, "AVCC NAL length prefix is complete.");
            int length = (accessUnit[offset] << 24) | (accessUnit[offset + 1] << 16) |
                (accessUnit[offset + 2] << 8) | accessUnit[offset + 3];
            offset += 4;
            Check(length is > 0 and <= 16 * 1024 * 1024,
                "AVCC NAL length is bounded.");
            Check(length <= accessUnit.Length - offset,
                "AVCC NAL bytes are complete.");
            units.Add(accessUnit.AsSpan(offset, length).ToArray());
            offset += length;
        }
        return units;
    }

    private static IReadOnlyList<byte[]> Packetize(byte[] nal)
    {
        if (nal.Length <= MaximumRtpPayloadBytes)
            return [nal];

        var packets = new List<byte[]>();
        int fragmentOffset = 1;
        while (fragmentOffset < nal.Length)
        {
            int dataLength = Math.Min(MaximumRtpPayloadBytes - 2,
                nal.Length - fragmentOffset);
            byte[] payload = new byte[2 + dataLength];
            payload[0] = (byte)((nal[0] & 0xe0) | 28);
            payload[1] = (byte)(nal[0] & 0x1f);
            if (fragmentOffset == 1)
                payload[1] |= 0x80;
            if (fragmentOffset + dataLength == nal.Length)
                payload[1] |= 0x40;
            nal.AsSpan(fragmentOffset, dataLength).CopyTo(payload.AsSpan(2));
            packets.Add(payload);
            fragmentOffset += dataLength;
        }
        return packets;
    }

    private static void WritePacket(
        Stream output,
        List<CapturePacket> packets,
        byte[] payload,
        uint timestamp,
        ushort sequence,
        bool marker,
        int frame,
        int ordinal)
    {
        Check(payload.Length is > 0 and <= MaximumRtpPayloadBytes,
            "RTP payload remains within the frozen MTU.");
        int rtpLength = 12 + payload.Length;
        Check(rtpLength <= ushort.MaxValue, "Interleaved RTP length is representable.");
        byte[] record = new byte[4 + rtpLength];
        record[0] = 0x24;
        record[1] = InterleavedChannel;
        record[2] = (byte)(rtpLength >> 8);
        record[3] = (byte)rtpLength;
        record[4] = 0x80;
        record[5] = (byte)(PayloadType | (marker ? 0x80 : 0));
        WriteUInt16(record.AsSpan(6, 2), sequence);
        WriteUInt32(record.AsSpan(8, 4), timestamp);
        WriteUInt32(record.AsSpan(12, 4), Ssrc);
        payload.CopyTo(record, 16);
        int offset = checked((int)output.Position);
        output.Write(record);
        packets.Add(new CapturePacket(
            ordinal, offset, record.Length, rtpLength, frame, sequence,
            timestamp, marker, Convert.ToHexStringLower(SHA256.HashData(record))));
    }

    private static JsonObject BuildRtspMetadata(
        byte[] capture,
        IReadOnlyList<CapturePacket> packets,
        IReadOnlyList<CaptureAccessUnit> frames,
        string spropParameterSets,
        string profileLevelId)
    {
        var packetArray = new JsonArray();
        foreach (CapturePacket packet in packets)
            packetArray.Add((JsonNode?)packet.ToJson());
        var frameArray = new JsonArray();
        foreach (CaptureAccessUnit frame in frames)
            frameArray.Add((JsonNode?)frame.ToJson());

        return new JsonObject
        {
            ["transport"] = "tcp",
            ["interleavedChannel"] = InterleavedChannel,
            ["payloadType"] = PayloadType,
            ["ssrc"] = Ssrc,
            ["clockRate"] = ClockRate,
            ["sequenceStart"] = InitialSequence,
            ["timestampOrigin"] = InitialTimestamp,
            ["timestampStep"] = TimestampStep,
            ["maximumRtpPayloadBytes"] = MaximumRtpPayloadBytes,
            ["spropParameterSets"] = spropParameterSets,
            ["profileLevelId"] = profileLevelId,
            ["disconnectAfterFrame"] = 29,
            ["reconnectStartFrame"] = 30,
            ["packetCount"] = packets.Count,
            ["captureSha256"] = Convert.ToHexStringLower(SHA256.HashData(capture)),
            ["packets"] = packetArray,
            ["frames"] = frameArray,
        };
    }

    private static (string SpropParameterSets, string ProfileLevelId) ParseAvcc(byte[] bytes)
    {
        Check(bytes.Length >= 7 && bytes[0] == 1, "RTSP source uses AVCC configuration.");
        Check((bytes[4] & 0xfc) == 0xfc, "RTSP AVCC length field is marked.");
        int lengthSize = (bytes[4] & 3) + 1;
        Check(lengthSize == 4, "RTSP AVCC source uses four-byte NAL lengths.");
        string profileLevelId = $"{bytes[1]:x2}{bytes[2]:x2}{bytes[3]:x2}";
        int offset = 5;
        int spsCount = bytes[offset++] & 0x1f;
        Check(spsCount == 1, "RTSP AVCC has one SPS.");
        Check(bytes.Length - offset >= 2, "RTSP SPS length prefix.");
        int spsLength = (bytes[offset] << 8) | bytes[offset + 1];
        offset += 2;
        Check(spsLength > 0 && spsLength <= bytes.Length - offset, "RTSP SPS bounds.");
        byte[] sps = bytes.AsSpan(offset, spsLength).ToArray();
        offset += spsLength;
        Check(offset < bytes.Length && bytes[offset++] == 1, "RTSP AVCC has one PPS.");
        Check(bytes.Length - offset >= 2, "RTSP PPS length prefix.");
        int ppsLength = (bytes[offset] << 8) | bytes[offset + 1];
        offset += 2;
        Check(ppsLength > 0 && ppsLength <= bytes.Length - offset, "RTSP PPS bounds.");
        byte[] pps = bytes.AsSpan(offset, ppsLength).ToArray();
        return (Convert.ToBase64String(sps) + "," + Convert.ToBase64String(pps),
            profileLevelId);
    }

    private static void WriteUInt16(Span<byte> destination, ushort value)
    {
        destination[0] = (byte)(value >> 8);
        destination[1] = (byte)value;
    }

    private static void WriteUInt32(Span<byte> destination, uint value)
    {
        destination[0] = (byte)(value >> 24);
        destination[1] = (byte)(value >> 16);
        destination[2] = (byte)(value >> 8);
        destination[3] = (byte)value;
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("RTSP fixture generation failed: " + message);
    }

    private sealed record CapturePacket(
        int Ordinal,
        int Offset,
        int TcpLength,
        int RtpLength,
        int SourceFrame,
        ushort Sequence,
        uint Timestamp,
        bool Marker,
        string Sha256)
    {
        internal JsonObject ToJson() => new()
        {
            ["ordinal"] = Ordinal,
            ["offset"] = Offset,
            ["tcpLength"] = TcpLength,
            ["rtpLength"] = RtpLength,
            ["sourceFrame"] = SourceFrame,
            ["sequence"] = Sequence,
            ["timestamp"] = Timestamp,
            ["marker"] = Marker,
            ["sha256"] = Sha256,
        };
    }

    private sealed record CaptureAccessUnit(
        int Number,
        uint Timestamp,
        int FirstPacket,
        int LastPacket,
        bool KeyFrame,
        byte[] AvccBytes,
        int NalCount)
    {
        internal JsonObject ToJson() => new()
        {
            ["number"] = Number,
            ["timestamp"] = Timestamp,
            ["epochTimestamp"] = Number * TimestampStep,
            ["firstPacket"] = FirstPacket,
            ["lastPacket"] = LastPacket,
            ["keyFrame"] = KeyFrame,
            ["nalCount"] = NalCount,
            ["avccLength"] = AvccBytes.Length,
            ["avccSha256"] = Convert.ToHexStringLower(SHA256.HashData(AvccBytes)),
        };
    }
}
