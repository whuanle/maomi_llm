using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    [return:MarshalAs(UnmanagedType.Bool)]
    private static extern bool CreateHardLink(string fileName,string existingFile,IntPtr reserved);
    private static string Sandbox(string export,string output,string name)
    {
        string dir=Path.Combine(output,name);Directory.CreateDirectory(dir);
        File.Copy(Path.Combine(export,"config.json"),Path.Combine(dir,"config.json"));
        File.Copy(Path.Combine(export,"export-manifest.json"),Path.Combine(dir,"export-manifest.json"));
        string fixture=Path.GetFullPath(Path.Combine(output,"../model-fixture/model.safetensors"));
        Directory.CreateDirectory(Path.GetDirectoryName(fixture)!);
        if(!File.Exists(fixture))File.Copy(Path.Combine(export,"model.safetensors"),fixture);
        if(!CreateHardLink(Path.Combine(dir,"model.safetensors"),fixture,IntPtr.Zero))throw new Exception("Owned sandbox hardlink failed: "+Marshal.GetLastPInvokeError());
        return dir;
    }
    private static void ConfigControls(string export,string source,string output)
    {
        string dir=Sandbox(export,output,"config-controls");var loader=Loader();
        string path=Path.Combine(dir,"model.safetensors"),config=Path.Combine(dir,"config.json");
        byte[] original=File.ReadAllBytes(config);
        using var archive=ZipFile.OpenRead(Path.Combine(source,"typed-semantics-v1/rejected-configs.zip"));
        int count=0;
        foreach(var entry in archive.Entries)
        {
            using(var stream=entry.Open())using(var file=File.Create(config))stream.CopyTo(file);
            var report=loader.Inspect(path);
            if(entry.FullName=="007131.json")
            {
                // This source harness control changes the EXPECTED fixture, with canonical
                // input bytes. Its input must pass our independently pinned embedded contract.
                Check.Equal(SupportStatus.Supported,report.Capability.Compute,"canonical input from expected-fixture control");
                Check.Sequence(original,File.ReadAllBytes(config),"expected-fixture control input is canonical");
                continue;
            }
            Check.True(report.Capability.Compute!=SupportStatus.Supported,"actual public ModelLoader config control "+entry.FullName);
            Check.True(report.Capability.Issues.Count>0,"public rejection diagnostic "+entry.FullName);
            Check.Equal(0L,loader.Budget.ReservedBytes,"control cleanup");count++;
        }
        void Reject(string json,string label)
        {
            File.WriteAllText(config,json,new UTF8Encoding(false));
            Check.True(loader.Inspect(path).Capability.Compute!=SupportStatus.Supported,"public config rejected: "+label);
            Check.Equal(0L,loader.Budget.ReservedBytes,"public config cleanup");
        }
        string canonical=Encoding.UTF8.GetString(original);
        Reject("{\"model_type\":\"qwen3_5\","+canonical[1..],"duplicate root");
        Reject(canonical.Replace("1e-06","0.00000100000000000000001",StringComparison.Ordinal),"exact tiny epsilon");
        Reject(canonical.Replace("1e-06","1e-9999999999999999999999999999999999999999999999999999",StringComparison.Ordinal),"huge exponent bounded");
        Reject(new string(' ',65537)+canonical,"config byte bound");
        Reject(new string('[',17)+"0"+new string(']',17),"config depth bound");
        File.WriteAllBytes(config,[0xff,0xfe]);Check.True(loader.Inspect(path).Capability.Compute!=SupportStatus.Supported,"invalid UTF8");
        // Exact decimal rational equality retains integer-vs-decimal lexical kinds.
        var node=JsonNode.Parse(original)!;
        string compact=node.ToJsonString();File.WriteAllText(config,compact);
        Check.Equal(SupportStatus.Supported,loader.Inspect(path).Capability.Compute,"equivalent JSON format accepted");
        File.WriteAllText(config,canonical.Replace("1e-06","0.00000100000000000000000",StringComparison.Ordinal));
        Check.Equal(SupportStatus.Supported,loader.Inspect(path).Capability.Compute,"exact equal decimal spelling accepted");
        File.WriteAllBytes(config,original);
        using var canceled=new CancellationTokenSource();canceled.Cancel();
        Check.Throws<OperationCanceledException>(()=>loader.Inspect(path,canceled.Token),"inspect pre-cancellation");
        Check.Throws<OperationCanceledException>(()=>loader.Load(path,canceled.Token),"load pre-cancellation");
        Check.Equal(0L,loader.Budget.ReservedBytes,"pre-cancel cleanup");
        Console.WriteLine("PASS actual public ModelLoader "+count+" authenticated rejected typed/closure/value/list controls,1 canonical expected-fixture input,and duplicates,limits,UTF8,tiny decimal and equivalent format controls");
    }
}
