"""Single-core depthwise ablation. Identical dense arrays, warm L2/L3, no scheduling."""
from bench import *
from trials import tiny
def micro():
    p=ROOT/'layer'
    p.mkdir(exist_ok=True)
    (p/'Layer.csproj').write_text('''<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>
    <TargetFramework>net11.0</TargetFramework><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <ImplicitUsings>enable</ImplicitUsings><OutputType>Exe</OutputType>
    </PropertyGroup></Project>''')
    for label,f in [('Old',B/'ninth/baseline/Depthwise5.cs.txt'),('Wide',A/'nine-ten-src'/tiny/'Depthwise5.cs')]:
        (p/(label+'.cs')).write_text(f.read_text().replace('Depthwise5',label))
    (p/'Program.cs').write_text('''using System.Diagnostics;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;
if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException();
Process.GetCurrentProcess().ProcessorAffinity=4;
var random=new Random(1);
float[] Source(int n)=>Enumerable.Range(0,n).Select(_=>random.NextSingle()-.5f).ToArray();
Console.WriteLine("width,round,variant,ms");
foreach(int width in new[]{80,160})
{
    var weights=Source(25*64);
    var biases=Source(64);
    var x=Source(width*width*64);
    var a=new float[x.Length];
    var b=new float[x.Length];
    var slow=new Old(width,weights,biases);
    var fast=new Wide(width,weights,biases);
    void Run(int key) {
        if(key==0)slow.Run(x,a,0,64,default);
        else fast.Run(x,b,0,64,default);
    }
    for(int i=0;i<20;i++) Run(i%2);
    if(!a.AsSpan().SequenceEqual(b)) throw new InvalidDataException();
    for(int r=0;r<9;r++)
    for(int order=0;order<2;order++) {
        int key=(order+r)%2;
        int n=width==80?192:48;
        var t=Stopwatch.StartNew();
        for(int i=0;i<n;i++) Run(key);
        Console.WriteLine($"{width},{r},{key},{t.Elapsed.TotalMilliseconds/n}");
    }
}''')
    subprocess.run(['dotnet','build',p,'-c','Release','-p:NuGetAudit=false'],check=True)
    import os
    result=subprocess.check_output(['dotnet',p/'bin/Release/net11.0/Layer.dll'],env={**os.environ,'DOTNET_TieredCompilation':'0','DOTNET_ReadyToRun':'0'})
    rows=list(csv.DictReader(result.decode().splitlines()))
    save('layer',rows)
    for w in ('80','160'):
        print(w,[median(float(x['ms']) for x in rows if x['width']==w and x['variant']==k) for k in ('0','1')])
if __name__=='__main__':micro()
