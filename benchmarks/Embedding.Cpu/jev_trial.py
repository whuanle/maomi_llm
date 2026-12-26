"""Evaluate packing 16 output channels per call before reserving additional model memory."""
from run import *
import psutil
psutil.Process().cpu_affinity([14])
from trial import trial
trial()
directory=lab/'trial-tree'
tree=directory/'src/Maomi.LLM.Runtime.Embedding.JevEmbed'
shutil.copytree('../../src/Maomi.LLM.Runtime.Embedding.JevEmbed',tree,dirs_exist_ok=True,ignore=shutil.ignore_patterns('bin','obj'))
p=tree/'Maomi.LLM.Runtime.Embedding.JevEmbed.csproj'
p.write_text(p.read_text().replace('    <Compile Include="../Maomi.LLM.Runtime.Embedding.Shared/EmbeddingProjection','    <Compile Include="../Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs" Link="Shared/PackedProjection.cs" />\n    <Compile Include="../Maomi.LLM.Runtime.Embedding.Shared/EmbeddingProjection'))
p=tree/'JevEmbedProjection.cs'
p.write_text(p.read_text().replace('        if (rows == 1', '''        if (rows >= 48 && count % 16 == 0 && cpu.UsesFp32Fma)
        {
            var tile = System.Buffers.ArrayPool<float>.Shared.Rent(16*width);
            try
            {
                var panel = tile.AsSpan(0, 16*width);
                for (int c=0;c<count;c+=16)
                {
                    PackedProjection.Pack(weights.Slice(c*width,16*width),panel,width,ct);
                    PackedProjection.Project(panel,input,output[c..],rows,width,stride,ct);
                }
            }
            finally { System.Buffers.ArrayPool<float>.Shared.Return(tile); }
            return;
        }
        if (rows == 1'''))
subprocess.run(['dotnet','build','-c','Release','-m:1','-p:NuGetAudit=false','-p:Candidate=true',f'-p:Tree={directory}','-o',lab/'jevtrial'],check=True)
for i in [10,11]:
    for v in ['previous','jevtrial']:
        execute(models[i],'length',v,1,1,n=15,mask='4000',flags=['packed'],tag='-ab')
