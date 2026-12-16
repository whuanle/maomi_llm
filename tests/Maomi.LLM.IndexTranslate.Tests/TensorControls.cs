using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;
using Maomi.LLM.Runtime;

static partial class Suite
{
    [DllImport("kernel32.dll",SetLastError=true)]
    [return:MarshalAs(UnmanagedType.Bool)]
    private static extern bool DeviceIoControl(SafeFileHandle file,uint code,IntPtr input,uint inputSize,IntPtr output,uint outputSize,out uint returned,IntPtr overlapped);
    private static void TensorControls(string export,string output)
    {
        string original=Path.Combine(export,"model.safetensors");
        using var stream=File.OpenRead(original);Span<byte> prefix=stackalloc byte[8];stream.ReadExactly(prefix);
        int length=checked((int)BinaryPrimitives.ReadUInt64LittleEndian(prefix));byte[] headerBytes=new byte[length];stream.ReadExactly(headerBytes);
        var originalHeader=JsonNode.Parse(headerBytes)!.AsObject();long originalData=length+8L;
        using var cfg=Read(export,"config.json");var auxiliary=cfg.RootElement.GetProperty("maomi_indextranslate").GetProperty("auxiliarySchema");
        var auxBytes=new Dictionary<string,byte[]>();
        foreach(var spec in auxiliary.EnumerateObject())
        {long offset=originalHeader[spec.Name]!["data_offsets"]![0]!.GetValue<long>();byte[] bytes=new byte[spec.Value.GetProperty("bytes").GetInt32()];stream.Position=originalData+offset;stream.ReadExactly(bytes);auxBytes.Add(spec.Name,bytes);}
        var controls=new List<string>();
        void Reject(string name,Action<JsonObject> mutate,string? badAux=null,bool wholeHash=false)
        {
            string directory=Path.Combine(output,"tensor-controls",name);Directory.CreateDirectory(directory);
            File.Copy(Path.Combine(export,"config.json"),Path.Combine(directory,"config.json"));File.Copy(Path.Combine(export,"export-manifest.json"),Path.Combine(directory,"export-manifest.json"));
            var header=originalHeader.DeepClone().AsObject();mutate(header);
            byte[] encoded=JsonSerializer.SerializeToUtf8Bytes(header);int padded=(encoded.Length+7)&~7;long data=padded+8L;
            string filePath=Path.Combine(directory,"model.safetensors");
            using(var file=new FileStream(filePath,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None))
            {
                Check.True(DeviceIoControl(file.SafeFileHandle,0x900c4,IntPtr.Zero,0,IntPtr.Zero,0,out _,IntPtr.Zero),"mark owned tensor control sparse");
                file.SetLength(data+stream.Length-originalData);byte[] size=new byte[8];BinaryPrimitives.WriteUInt64LittleEndian(size,(ulong)padded);file.Write(size);file.Write(encoded);file.Write(Enumerable.Repeat((byte)32,padded-encoded.Length).ToArray());
                foreach(var pair in auxBytes)
                {
                    if(header[pair.Key] is not JsonObject spec)continue;
                    long offset=spec["data_offsets"]![0]!.GetValue<long>();file.Position=data+offset;
                    if(pair.Key==badAux){byte[] bad=(byte[])pair.Value.Clone();bad[bad.Length/2]^=1;file.Write(bad);}else file.Write(pair.Value);
                }
            }
            var loader=Loader();var report=loader.Inspect(filePath);
            Check.True(report.Capability.Compute!=SupportStatus.Supported,"tensor mutation rejected "+name);
            Check.Equal(0L,loader.Budget.ReservedBytes,"tensor control rollback");
            if(wholeHash)Check.True(report.Capability.Issues.Any(x=>x.ObjectName=="integrity.sha256"),"all aux valid but neural/source whole SHA fails");
            controls.Add(name);
        }
        string neural=originalHeader.First(p=>p.Key.StartsWith("model.",StringComparison.Ordinal)).Key;
        Reject("missing-neural",h=>h.Remove(neural));
        Reject("unknown-extra",h=>h.Add("unknown.extra",h[neural]!.DeepClone()));
        Reject("neural-f32",h=>h[neural]!["dtype"]="F32");
        Reject("neural-shape-changed",h=>h[neural]!["shape"]![0]=2049);
        Reject("neural-shape-decimal",h=>h[neural]!["shape"]![0]=2048.0);
        Reject("neural-shape-bool",h=>h[neural]!["shape"]![0]=true);
        Reject("neural-range-changed",h=>h[neural]!["data_offsets"]![1]=h[neural]!["data_offsets"]![1]!.GetValue<long>()-2);
        Reject("vision-extra",h=>h.Add("model.visual.patch_embed.proj.weight",h[neural]!.DeepClone()));
        Reject("mtp-extra",h=>h.Add("mtp.layers.0.weight",h[neural]!.DeepClone()));
        foreach(string aux in auxBytes.Keys)Reject("aux-byte-"+aux.Replace('.','_'),_=>{},aux);
        Reject("neural-byte-and-whole-source-hash",_=>{},wholeHash:true);
        File.WriteAllText(Path.Combine(output,"tensor-control-results.json"),JsonSerializer.Serialize(new{rejected=controls,count=controls.Count,neuralCopies="zero-filled sparse files retain all original auxiliaries; whole-file hash check rejects substituted neural bytes"},new JsonSerializerOptions{WriteIndented=true}));
        string originalDirectory=Path.GetFullPath(Path.Combine(export,"../.."));
        if (File.Exists(Path.Combine(originalDirectory, "model.safetensors")))
        {
            var source = Loader().Inspect(originalDirectory);
            Check.True(source.Capability.Compute == SupportStatus.Supported, "pinned original checkpoint accepted");
            Check.Equal(632, source.Tensors.Count, "upstream tensor count");
            Check.Equal(320, source.ValidatedProfile!.Tensors.Count, "only language tensors bound");
        }
        Console.WriteLine("PASS complete tensor schema/vision/MTP/unknown/missing/dtype/shape/range,all12 aux bytes,and mandatory neural whole-file SHA controls");
    }
}
