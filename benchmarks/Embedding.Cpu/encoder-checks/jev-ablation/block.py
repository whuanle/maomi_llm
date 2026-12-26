from pathlib import Path
p=Path("generated/PackedProjection.cs")
s=p.read_text()
body=s[s.index("        for (int col = 0; col < packed.Length"):s.index("    [MethodImpl(MethodImplOptions.AggressiveOptimization)]\n    private static void Six")]
six=s[s.index("    [MethodImpl(MethodImplOptions.AggressiveOptimization)]\n    private static void Six"):s.index("    private static void Three")]
data=""
for i in range(6):
    data+=f"            a{i} = Vector256.LoadUnsafe(ref y, (nuint)({i}*stride)); b{i} = Vector256.LoadUnsafe(ref y, (nuint)({i}*stride+8));\n"
six=six.replace("void Six(", "void Block(").replace("nint width, int stride)", "nint width, int stride, int len, bool reload)").replace("        for (int k = 0; k < width; k++)","        if(reload){\n"+data+"        }\n        for (int k=0; k<len; k++)")
code="""            if(Trial.Mode=="block" && rows>=6) {
                int step=width==896 ? 224 : 256;
                for(int kb=0;kb<width;kb+=step) {
                    for (r=0;r<=rows-6;r+=6) {
                        ct.ThrowIfCancellationRequested();
                        Block(ref Unsafe.Add(ref w,kb*16),ref Unsafe.AsRef(in input[r*width+kb]),ref output[r*stride+col],width,stride,step,kb!=0);
                    }
                }
            }
            else """
s=s.replace(body,body.replace("            for (; r <= rows",code+"for (; r <= rows"))[:-2]+"\n"+six+"}\n"
p.write_text(s)
