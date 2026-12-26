from pathlib import Path
p=Path("generated/JevEmbedProjection.cs")
s=p.read_text().replace('else if (Trial.Mode!="base") {','else if (Trial.Mode!="base" && Trial.Mode!="simd") {')
s=s.replace('Trial.Mode!="base" && Trial.Mode!="compact"', 'Trial.Mode!="base" && Trial.Mode!="compact" && Trial.Mode!="simd"')
s=s.replace('JevEmbedMath.GatedSilu(gate, up.Slice(r * chunk, chunk), gate, ct);','''if (Trial.Mode=="simd") {
                    for (int z=0;z<chunk;z+=8) {
                        var x=Vector256.Create(gate[z..]);
                        var v=Vector256.Create<float>(up[(r*chunk+z)..]);
                        var exp=Vector256.Exp(-Vector256.Abs(x));
                        var num=Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(x,Vector256<float>.Zero),Vector256<float>.One,exp);
                        var sigmoid=num/(Vector256<float>.One+exp);
                        ((x*sigmoid)*v).CopyTo(gate[z..]);
                    }
                }
                else JevEmbedMath.GatedSilu(gate, up.Slice(r * chunk, chunk), gate, ct);''')
p.write_text(s)
p=Path("generated/JevEmbedProfile.cs")
s=p.read_text().replace('Trial.Mode=="base" ?','Trial.Mode is "base" or "simd" ?')
p.write_text(s)
