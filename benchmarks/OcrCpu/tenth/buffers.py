"""Evaluate the memory cost of staging the last 32 NCHW planes."""
def vary(s,k):
    if 'small' in k or 'direct' in k:
        s=s.replace('const int Pitch = 164, Size = Pitch * 32;', 'const int Pitch = 28, Size = Pitch * 32;')
        s=s.replace('            Pack(a, src, start - 1);\n            Pack(b, src, start);\n','').replace('                Pack(c, src, r + 1);\n','')
        s=s.replace('                float* t = a; a = b; b = c; c = t;\n','')
        call='                    Project(a + left, b + left, c + left, weights, second + left, dst + r * Side + left, 32, 64, Pitch);'
        pre='''                    if (left > 0 && left + 24 < Side && r > 0 && r + 1 < Side)
                    {
                        float* line = src + 32 * Plane + r * Side + left - 1;
                        Project(line - Side, line, line + Side, weights, second + left, dst + r * Side + left, 32, 64, Plane);
                        continue;
                    }
''' if 'direct' in k else ''
        s=s.replace(call,pre+'''                    Pack(a, src, r - 1, left);
                    Pack(b, src, r, left);
                    Pack(c, src, r + 1, left);
                    Project(a, b, c, weights, second + left, dst + r * Side + left, 32, 64, Pitch);''')
        lo=s.index('    private static unsafe void Pack(')
        hi=s.index('    // A nearest',lo)
        s=s[:lo]+'''    private static unsafe void Pack(float* dst, float* src, int row, int left)
    {
        const int Pitch = 28;
        if ((uint)row >= Side) { new Span<float>(dst, 32 * Pitch).Clear(); return; }
        for (int i = 32; i < 64; i++, dst += Pitch)
        {
            float* p = src + i * Plane + row * Side + left;
            dst[0] = left == 0 ? 0 : p[-1];
            Avx.Store(dst + 1, Avx.LoadVector256(p));
            Avx.Store(dst + 9, Avx.LoadVector256(p + 8));
            Avx.Store(dst + 17, Avx.LoadVector256(p + 16));
            dst[25] = left + 24 == Side ? 0 : p[24];
        }
    }

'''+s[hi:]
    if 'scalar' in k:
        s=s.replace('Avx2.GatherVector256(p, idx, 4)', 'Vector256.Create(p[0], p[scale], p[2*scale], p[3*scale], p[4*scale], p[5*scale], p[6*scale], p[7*scale])')
    if 'pad' in k:s=s.replace('Pitch = 164','Pitch = 176')
    return s
