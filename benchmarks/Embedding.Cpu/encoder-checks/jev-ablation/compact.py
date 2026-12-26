from pathlib import Path
gen=Path("generated")
s=(gen/'JevPanel.cs').read_text()
intro=s[:s.index('internal static class JevPanel')]
tile=s[s.index('    private readonly struct One;'):s.index('    // Reuse')]
reduce=s[s.index('    [MethodImpl(MethodImplOptions.AggressiveInlining)]\n    private static Vector128<float> Reduce'):]
tile=tile.replace('Tile<T>(ref float w0','Tile<T,F>(ref ushort w0').replace('where T : struct','where T : struct where F:struct')
tile=tile[:tile.index('        ref float w1')] +tile[tile.index('        ref float x1'):]
for i in range(4):
    tile=tile.replace(f'Vector256.LoadUnsafe(ref w{i}, k)',f'Decode<F>(ref w0,4*k+{8*i})')
head="""
internal static class Compact {
    private readonly struct BF;
    private readonly struct HalfBits;
    internal static float[] Pack(ReadOnlySpan<float> original,int width, bool bf) {
        var a = GC.AllocateUninitializedArray<float>(original.Length/2);
        var dst=MemoryMarshal.Cast<float,ushort>(a);
        var src=MemoryMarshal.Cast<float,uint>(original);
        int n=0;
        for(int block=0;block<src.Length;block+=width*4)
        for(int col=0;col<width;col+=8)
        for(int row=0;row<4;row++)
        for(int j=0;j<8;j++) {
            uint x=src[block+row*width+col+j];
            ushort code;
            if (bf) {
                if((x & 65535)!=0) throw new Exception("Not BF16");
                code=(ushort)(x>>16);
            }
            else {
                code=(ushort)(((x>>13)&32767)|((x>>16)&32768));
                uint y=(uint)(code&32767);
                uint decoded=((uint)(code&32768)<<16) | (y==0?0:((y<<13)|0x30000000));
                if (decoded!=x) throw new Exception($"Not lossless: {x:X8} {decoded:X8}");
            }
            dst[n++]=code;
        }
        return a;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Decode<F>(ref ushort w, nuint k) where F:struct {
        var d=Avx2.ConvertToVector256Int32(Vector128.LoadUnsafe(ref w,k));
        if(typeof(F)==typeof(BF))return (d<<16).AsSingle();
        var sign=(d<<16)&Vector256.Create(int.MinValue);
        var abs=d&Vector256.Create(32767);
        var exponent=Avx2.CompareGreaterThan(abs,Vector256<int>.Zero)&Vector256.Create(0x30000000);
        return (sign|exponent|(abs<<13)).AsSingle();
    }
    internal static void Run(float[] p, ReadOnlySpan<float> input,Span<float> output,int rows,int width,int cols,bool fold,bool bf,CancellationToken ct) {
        if(bf) RunCore<BF>(p,input,output,rows,width,cols,fold,ct);
        else RunCore<HalfBits>(p,input,output,rows,width,cols,fold,ct);
    }
    private static void RunCore<F>(float[] p, ReadOnlySpan<float> input,Span<float> output,int rows,int width,int cols,bool fold,CancellationToken ct) where F:struct {
        var w=MemoryMarshal.Cast<float,ushort>(p);
        Span<float> temp=stackalloc float[4*rows];
        ref float x=ref MemoryMarshal.GetReference(input);
        for(int c=0;c<cols;c+=4) {
            ct.ThrowIfCancellationRequested();
            ref ushort a=ref w[c*width];
            ref float y=ref (fold ? ref temp[0] : ref output[c]);
            int stride=fold?4:cols;
            int r=0;
            for(;r<=rows-3;r+=3) Tile<Three,F>(ref a,ref Unsafe.Add(ref x,r*width),ref Unsafe.Add(ref y,r*stride),width,stride);
            if(rows-r==2) Tile<Two,F>(ref a,ref Unsafe.Add(ref x,r*width),ref Unsafe.Add(ref y,r*stride),width,stride);
            if(rows-r==1) Tile<One,F>(ref a,ref Unsafe.Add(ref x,r*width),ref Unsafe.Add(ref y,r*stride),width,stride);
            if(fold) for(int j=0;j<rows;j++) {
                var g=output.Slice(j*cols+c,4);
                Embedding.JevEmbed.JevEmbedMath.GatedSilu(g,temp.Slice(j*4,4),g,ct);
            }
        }
    }
"""
(gen/'Compact.cs').write_text(intro+head+tile+reduce)
p=gen/'JevEmbedProjection.cs'
s=p.read_text().replace('if (Trial.Mode != "base") {','''if (Trial.Mode == "compact") {
            bool q3 = panels.Length>300;
            if((slot-2)%(q3?11:12) is >=5 and <=8) {
                var p = panels[slot]??=Compact.Pack(MemoryMarshal.Cast<byte,float>(weights),width,q3);
                Compact.Run(p,input,output,rows,width,columns,fold,q3,ct);
                return;
            }
        }
        else if (Trial.Mode!="base") {''')
s=s.replace('if (Trial.Mode!="base") {\n            PackedProjection.Project','if (Trial.Mode!="base" && Trial.Mode!="compact") {\n            PackedProjection.Project')
p.write_text(s)
p=gen/'JevEmbedProfile.cs'
s=p.read_text().replace('0UL : (spec.IsQwen3','0UL : Trial.Mode=="compact" ? (spec.IsQwen3?616UL:636UL) : (spec.IsQwen3')
p.write_text(s)
