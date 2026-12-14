using System.Buffers.Binary;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>A single evidence-owned sparse container: real auxiliary bytes and zero neural data.
/// The real model and source directory are always read-only. This fixture is retained on failure.</summary>
internal sealed class SparseFixture : IDisposable
{
    private readonly string _export;
    private readonly Dictionary<string, byte[]> _auxiliary = new(StringComparer.Ordinal);
    private const int HeaderBytes = 65536;
    internal JsonObject Header { get; }
    internal string Root { get; }
    internal string ModelPath => Path.Combine(Root, "model.safetensors");
    internal SparseFixture(string export, string evidence)
    {
        _export = export;
        Root = Directory.CreateDirectory(Path.Combine(evidence, "negative-fixture")).FullName;
        using var source = File.OpenRead(Path.Combine(export, "model.safetensors"));
        Span<byte> lengthBytes = stackalloc byte[8]; source.ReadExactly(lengthBytes);
        int headerLength = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(lengthBytes));
        byte[] header = new byte[headerLength]; source.ReadExactly(header);
        Header = JsonNode.Parse(header)!.AsObject();
        foreach (var spec in HunyuanProfile.Auxiliary)
        {
            var offsets = Header[spec.Name]!["data_offsets"]!;
            long start = offsets[0]!.GetValue<long>(), end = offsets[1]!.GetValue<long>();
            source.Position = 8 + headerLength + start;
            byte[] data = new byte[checked((int)(end - start))]; source.ReadExactly(data);
            _auxiliary.Add(spec.Name, data);
        }
    }

    internal void Write(Action<JsonObject>? mutation = null, string? duplicateName = null)
    {
        var header = Header.DeepClone().AsObject();
        mutation?.Invoke(header);
        string json = header.ToJsonString();
        if (duplicateName is not null)
        {
            string key = JsonValue.Create(duplicateName)!.ToJsonString();
            json = json.Insert(1, key + ":" + header[duplicateName]!.ToJsonString() + ",");
        }
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Check.True(bytes.Length <= HeaderBytes, "bounded test header");
        long dataLength = Header.Where(x => x.Key != "__metadata__").Max(x => x.Value!["data_offsets"]![1]!.GetValue<long>());
        using var file = new FileStream(ModelPath, FileMode.Create, FileAccess.ReadWrite, FileShare.None);
        if (OperatingSystem.IsWindows())
        {
            if (!DeviceIoControl(file.SafeFileHandle, 0x000900c4, IntPtr.Zero, 0, IntPtr.Zero, 0, out _, IntPtr.Zero))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Could not mark the negative fixture sparse.");
        }
        file.SetLength(8 + HeaderBytes + dataLength);
        Span<byte> lengthBytes = stackalloc byte[8]; BinaryPrimitives.WriteUInt64LittleEndian(lengthBytes, HeaderBytes);
        file.Write(lengthBytes); file.Write(bytes);
        file.Write(Enumerable.Repeat((byte)' ', HeaderBytes - bytes.Length).ToArray());
        foreach (var entry in _auxiliary)
        {
            file.Position = 8 + HeaderBytes + Header[entry.Key]!["data_offsets"]![0]!.GetValue<long>();
            file.Write(entry.Value);
        }
        File.Copy(Path.Combine(_export, "config.json"), Path.Combine(Root, "config.json"), true);
        File.Copy(Path.Combine(_export, "export-manifest.json"), Path.Combine(Root, "export-manifest.json"), true);
    }

    internal void FlipAuxiliary(string name)
    {
        using var file = new FileStream(ModelPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        long offset = 8 + HeaderBytes + Header[name]!["data_offsets"]![0]!.GetValue<long>();
        file.Position = offset;
        int value = file.ReadByte(); file.Position = offset; file.WriteByte((byte)(value ^ 1));
    }

    internal byte[] AuxiliaryCopy(string name) => _auxiliary[name].ToArray();

    public void Dispose() { } // Preserve test fixture as evidence, including all failures.

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DeviceIoControl(SafeFileHandle file, uint control, IntPtr input, uint inputBytes,
        IntPtr output, uint outputBytes, out uint returned, IntPtr overlapped);
}
