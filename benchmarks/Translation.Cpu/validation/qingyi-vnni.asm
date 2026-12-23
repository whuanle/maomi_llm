; Maomi.LLM.Runtime.Translation.QingYi.dll SHA256 b97496187ab0fbbccf4203d12d13fccac0e02dcbdc3a7ccbbad0300cbe327119
; Assembly listing for method Maomi.LLM.Runtime.Models.Translation.QingYi.Linear:ProjectPacked(System.ReadOnlySpan`1[float],System.Span`1[float],int,int[],System.Threading.CancellationToken,int,int):this (FullOpts)
; Emitting BLENDED_CODE for x64 + VEX on Windows
; FullOpts code
; optimized code
; rbp based frame
; fully interruptible
; No PGO data
; 6 inlinees with PGO data; 23 single block inlinees; 4 inlinees without PGO data

G_M000_IG01:                ;; offset=0x0000
       push     rbp
       push     r15
       push     r14
       push     r13
       push     r12
       push     rdi
       push     rsi
       push     rbx
       sub      rsp, 424
       vmovaps  xmmword ptr [rsp+0x190], xmm6
       vmovaps  xmmword ptr [rsp+0x180], xmm7
       vmovaps  xmmword ptr [rsp+0x170], xmm8
       vmovaps  xmmword ptr [rsp+0x160], xmm9
       vmovaps  xmmword ptr [rsp+0x150], xmm10
       vmovaps  xmmword ptr [rsp+0x140], xmm11
       vmovaps  xmmword ptr [rsp+0x130], xmm12
       vmovaps  xmmword ptr [rsp+0x120], xmm13
       vmovaps  xmmword ptr [rsp+0x110], xmm14
       lea      rbp, [rsp+0x20]
       xor      eax, eax
       mov      qword ptr [rbp+0x78], rax
       vxorps   xmm4, xmm4, xmm4
       vmovdqu  ymmword ptr [rbp+0x80], ymm4
       vmovdqu  ymmword ptr [rbp+0xA0], ymm4
       vmovdqa  xmmword ptr [rbp+0xC0], xmm4
       mov      rax, 0x339AB9166CF0
       mov      qword ptr [rbp+0xE8], rax
       mov      ebx, dword ptr [rbp+0x208]
 
G_M000_IG02:                ;; offset=0x00A2
       mov      esi, dword ptr [rbp+0x200]
       mov      dword ptr [rbp+0x74], esi
       mov      rax, gword ptr [rbp+0x1F8]
       mov      gword ptr [rbp+0x78], rax
       mov      rdi, gword ptr [rbp+0x1F0]
       mov      gword ptr [rbp+0x10], rdi
       mov      r14d, r9d
       mov      dword ptr [rbp+0x80], r14d
       mov      r15, rdx
       mov      bword ptr [rbp+0x18], r15
       mov      r13, rcx
       mov      r12d, dword ptr [r15+0x08]
       mov      dword ptr [rbp+0xB0], r12d
       mov      rax, bword ptr [r8]
       mov      bword ptr [rbp+0x20], rax
       mov      r8d, dword ptr [r8+0x08]
       mov      dword ptr [rbp+0xAC], r8d
       test     r14d, r14d
       jl       G_M000_IG48
       mov      edx, r14d
       mov      r10d, dword ptr [r13+0x20]
       mov      dword ptr [rbp+0x84], r10d
       movsxd   rcx, r10d
       imul     rdx, rcx
       mov      ecx, r12d
       cmp      rdx, rcx
       jg       G_M000_IG48
       mov      rdx, gword ptr [r13+0x08]
       mov      ecx, dword ptr [rdx+0x08]
       mov      r9d, r14d
       imul     rcx, r9
       mov      r9d, r8d
       cmp      rcx, r9
       jg       G_M000_IG48
       test     esi, esi
       jl       G_M000_IG48
       cmp      dword ptr [rdx+0x08], ebx
       jl       G_M000_IG48
       cmp      esi, ebx
       jg       G_M000_IG48
       mov      dword ptr [rbp+0x208], ebx
       mov      ecx, esi
       or       ecx, ebx
       test     cl, 15
       jne      G_M000_IG48
 
G_M000_IG03:                ;; offset=0x0162
       mov      r9d, r10d
       shl      r9d, 4
       js       G_M000_IG49
 
G_M000_IG04:                ;; offset=0x016F
       mov      ecx, r9d
       mov      r11, rcx
       test     r11, r11
       je       SHORT G_M000_IG06
       add      r11, 15
       shr      r11, 4
       add      rsp, 32
 
G_M000_IG05:                ;; offset=0x0186
       push     0
       push     0
       dec      r11
       jne      SHORT G_M000_IG05
       sub      rsp, 32
       lea      r11, [rsp+0x20]
 
G_M000_IG06:                ;; offset=0x0198
       mov      bword ptr [rbp+0x38], r11
       mov      dword ptr [rbp+0xB4], r9d
       test     dword ptr [rsp], esp
       sub      rsp, 64
       lea      rcx, [rsp+0x20]
       vxorps   ymm0, ymm0, ymm0
       vmovdqu  ymmword ptr [rcx], ymm0
       vmovdqu  ymmword ptr [rcx+0x20], ymm0
       mov      bword ptr [rbp+0x30], rcx
       mov      edx, dword ptr [rdx+0x08]
       mov      dword ptr [rbp+0xE4], edx
       sar      r10d, 31
       and      r10d, 3
       add      r10d, dword ptr [rbp+0x84]
       sar      r10d, 2
       mov      dword ptr [rbp+0xE0], r10d
       mov      bword ptr [rbp+0x68], r11
       lea      rsi, bword ptr [r13+0x28]
       mov      bword ptr [rbp+0x48], rsi
       xor      rsi, rsi
       mov      bword ptr [rbp+0x50], rsi
       mov      rsi, bword ptr [rbp+0x48]
       mov      rsi, gword ptr [rsi]
       mov      gword ptr [rbp+0x40], rsi
       test     rsi, rsi
       je       SHORT G_M000_IG09
 
G_M000_IG07:                ;; offset=0x0205
       mov      rsi, qword ptr [rsi]
       test     dword ptr [rsi], 0xFFFFFFFF80000000
       je       G_M000_IG50
       mov      rsi, gword ptr [rbp+0x40]
       add      rsi, 16
       mov      bword ptr [rbp+0x50], rsi
       mov      rsi, gword ptr [rbp+0x40]
       mov      esi, dword ptr [rsi+0x08]
       mov      dword ptr [rbp+0xD4], esi
 
G_M000_IG08:                ;; offset=0x022D
       mov      rsi, bword ptr [rbp+0x48]
       mov      esi, dword ptr [rsi+0x08]
       and      esi, 0x7FFFFFFF
       mov      qword ptr [rbp+0xB8], rsi
       mov      rsi, bword ptr [rbp+0x48]
       mov      esi, dword ptr [rsi+0x0C]
       add      rsi, qword ptr [rbp+0xB8]
       mov      qword ptr [rbp+0x08], rsi
       mov      esi, dword ptr [rbp+0xD4]
       cmp      qword ptr [rbp+0x08], rsi
       ja       G_M000_IG49
       mov      rsi, bword ptr [rbp+0x50]
       add      rsi, bword ptr [rbp+0xB8]
       mov      bword ptr [rbp+0x50], rsi
 
G_M000_IG09:                ;; offset=0x0272
       mov      rsi, bword ptr [rbp+0x50]
       mov      bword ptr [rbp+0x60], rsi
       xor      r9d, r9d
       cmp      r9d, r14d
       jl       SHORT G_M000_IG11
       jmp      G_M000_IG45
 
G_M000_IG10:                ;; offset=0x0287
       mov      rdi, gword ptr [rbp+0x10]
 
G_M000_IG11:                ;; offset=0x028B
       cmp      gword ptr [rbp+0x78], 0
       jne      G_M000_IG39
 
G_M000_IG12:                ;; offset=0x0296
       mov      esi, r14d
       sub      esi, r9d
       cmp      esi, 16
       jl       G_M000_IG40
 
G_M000_IG13:                ;; offset=0x02A5
       mov      esi, 16
 
G_M000_IG14:                ;; offset=0x02AA
       mov      dword ptr [rbp+0xD8], esi
       xor      r14d, r14d
       test     esi, esi
       jle      G_M000_IG41
 
G_M000_IG15:                ;; offset=0x02BB
       mov      rcx, bword ptr [rbp+0x30]
       lea      r15, bword ptr [rcx+4*r14]
       mov      bword ptr [rbp+0x58], r15
       mov      dword ptr [rbp+0xDC], r9d
       lea      r12d, [r9+r14]
       mov      r11d, dword ptr [r13+0x20]
       imul     r12d, r11d
       mov      ebx, r11d
       mov      r15d, r12d
       mov      qword ptr [rbp+0x08], r15
       mov      r15d, ebx
       add      r15, qword ptr [rbp+0x08]
       mov      qword ptr [rbp+0x08], r15
       mov      r15d, dword ptr [rbp+0xB0]
       cmp      qword ptr [rbp+0x08], r15
       ja       G_M000_IG49
       mov      r15, bword ptr [rbp+0x18]
       mov      r15, bword ptr [r15]
       lea      r15, bword ptr [r15+4*r12]
       mov      bword ptr [rbp+0x28], r15
       mov      r12d, r14d
       imul     r12d, r11d
       mov      r15d, r12d
       mov      qword ptr [rbp+0x08], r15
       mov      r15d, r11d
       add      r15, qword ptr [rbp+0x08]
       mov      qword ptr [rbp+0x08], r15
       mov      r15d, dword ptr [rbp+0xB4]
       cmp      qword ptr [rbp+0x08], r15
       ja       G_M000_IG49
       mov      r15d, r12d
       add      r15, bword ptr [rbp+0x68]
       mov      r12, bword ptr [rbp+0x28]
       mov      bword ptr [rbp+0x98], r12
       mov      dword ptr [rbp+0xA0], ebx
       mov      bword ptr [rbp+0x88], r15
       mov      dword ptr [rbp+0x90], r11d
       lea      rcx, [rbp+0x98]
       lea      rdx, [rbp+0x88]
       call     [Maomi.LLM.Runtime.Models.Translation.QingYi.Linear:Quantize(System.ReadOnlySpan`1[float],System.Span`1[byte]):float]
       mov      r15, bword ptr [rbp+0x58]
       vmovss   dword ptr [r15], xmm0
       inc      r14d
       cmp      r14d, esi
       jge      G_M000_IG42
 
G_M000_IG16:                ;; offset=0x0388
       mov      r9d, dword ptr [rbp+0xDC]
       jmp      G_M000_IG15
       align    [0 bytes for IG24]
 
G_M000_IG17:                ;; offset=0x0394
       mov      edi, esi
       mov      esi, dword ptr [rbp+0xAC]
       mov      r12d, dword ptr [rbp+0xE0]
 
G_M000_IG18:                ;; offset=0x03A3
       add      ecx, 16
       mov      r15d, dword ptr [rbp+0x208]
       cmp      ecx, r15d
       jge      G_M000_IG44
 
G_M000_IG19:                ;; offset=0x03B6
       mov      dword ptr [rbp+0x208], r15d
       mov      esi, edi
       mov      rdi, gword ptr [rbp+0x10]
 
G_M000_IG20:                ;; offset=0x03C3
       mov      eax, ecx
       imul     eax, dword ptr [r13+0x20]
       cdqe     
       add      rax, bword ptr [rbp+0x60]
       cmp      ecx, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       mov      edx, ecx
       vmovups  ymm0, ymmword ptr [rdi+4*rdx+0x10]
       lea      r8d, [rcx+0x08]
       cmp      r8d, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       mov      r10d, r8d
       vmovups  ymm1, ymmword ptr [rdi+4*r10+0x10]
       xor      r9d, r9d
       test     esi, esi
       jle      SHORT G_M000_IG17
       jmp      G_M000_IG33
 
G_M000_IG21:                ;; offset=0x0405
       cmp      r15d, 3
       jne      SHORT G_M000_IG22
       lea      r14d, [r12+r12]
       jmp      SHORT G_M000_IG23
 
G_M000_IG22:                ;; offset=0x0411
       lea      r14d, [r12+2*r12]
 
G_M000_IG23:                ;; offset=0x0415
       movsxd   r14, r14d
       lea      r14, bword ptr [r11+4*r14]
       xor      ebx, ebx
       cmp      ebx, r12d
       jge      SHORT G_M000_IG25
 
G_M000_IG24:                ;; offset=0x0423
       movsxd   rdi, ebx
       mov      rsi, rdi
       shl      rsi, 6
       vmovups  ymm10, ymmword ptr [rax+rsi]
       vmovups  ymm11, ymmword ptr [rax+rsi+0x20]
       vpbroadcastd ymm12, dword ptr [r11+4*rdi]
       vpdpbusd ymm2, ymm12, ymm10
       vpdpbusd ymm3, ymm12, ymm11
       lea      esi, [rbx+r12]
       movsxd   rsi, esi
       vpbroadcastd ymm12, dword ptr [r11+4*rsi]
       vpdpbusd ymm4, ymm12, ymm10
       vpdpbusd ymm5, ymm12, ymm11
       lea      esi, [rbx+2*r12]
       movsxd   rsi, esi
       vpbroadcastd ymm12, dword ptr [r11+4*rsi]
       vpdpbusd ymm6, ymm12, ymm10
       vpdpbusd ymm7, ymm12, ymm11
       vpbroadcastd ymm12, dword ptr [r14+4*rdi]
       vpdpbusd ymm8, ymm12, ymm10
       vpdpbusd ymm9, ymm12, ymm11
       inc      ebx
       cmp      ebx, r12d
       jl       SHORT G_M000_IG24
 
G_M000_IG25:                ;; offset=0x048D
       mov      r11d, r9d
       add      r11d, dword ptr [rbp+0xDC]
       imul     r11d, dword ptr [rbp+0xE4]
       add      r11d, ecx
       cmp      r9d, 16
       jae      G_M000_IG52
       mov      r14, bword ptr [rbp+0x30]
       vbroadcastss ymm10, dword ptr [r14+4*r9]
       vcvtdq2ps ymm2, ymm2
       vmulps   ymm2, ymm10, ymm2
       mov      rdi, gword ptr [r13+0x08]
       mov      rsi, rdi
       mov      r14d, dword ptr [rsi+0x08]
       cmp      ecx, r14d
       jae      G_M000_IG52
       vdivps   ymm2, ymm2, ymmword ptr [rsi+4*rdx+0x10]
       vcvtdq2ps ymm3, ymm3
       vmulps   ymm3, ymm10, ymm3
       cmp      r8d, r14d
       jae      G_M000_IG52
       vdivps   ymm3, ymm3, ymmword ptr [rdi+4*r10+0x10]
       mov      rsi, gword ptr [r13+0x10]
       cmp      ecx, dword ptr [rsi+0x08]
       jae      G_M000_IG52
       vaddps   ymm2, ymm2, ymmword ptr [rsi+4*rdx+0x10]
       mov      esi, dword ptr [rbp+0xAC]
       cmp      r11d, esi
       jae      G_M000_IG52
       mov      edi, r11d
       mov      r14, bword ptr [rbp+0x20]
       vmovups  ymmword ptr [r14+4*rdi], ymm2
       mov      rdi, gword ptr [r13+0x10]
       cmp      r8d, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       vaddps   ymm2, ymm3, ymmword ptr [rdi+4*r10+0x10]
       lea      edi, [r11+0x08]
       cmp      edi, esi
       jae      G_M000_IG52
       vmovups  ymmword ptr [r14+4*rdi], ymm2
       cmp      r15d, 1
       jle      G_M000_IG27
 
G_M000_IG26:                ;; offset=0x0550
       mov      edi, r11d
       add      edi, dword ptr [rbp+0xE4]
       lea      ebx, [r9+0x01]
       cmp      ebx, 16
       jae      G_M000_IG52
       lea      ebx, [r9+0x01]
       mov      r14, bword ptr [rbp+0x30]
       vbroadcastss ymm2, dword ptr [r14+4*rbx]
       vcvtdq2ps ymm3, ymm4
       vmulps   ymm3, ymm3, ymm2
       mov      rbx, gword ptr [r13+0x08]
       mov      r14, rbx
       cmp      ecx, dword ptr [r14+0x08]
       jae      G_M000_IG52
       vdivps   ymm3, ymm3, ymmword ptr [r14+4*rdx+0x10]
       vcvtdq2ps ymm4, ymm5
       vmulps   ymm2, ymm4, ymm2
       cmp      r8d, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vdivps   ymm2, ymm2, ymmword ptr [rbx+4*r10+0x10]
       mov      rbx, gword ptr [r13+0x10]
       cmp      ecx, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vaddps   ymm3, ymm3, ymmword ptr [rbx+4*rdx+0x10]
       cmp      edi, esi
       jae      G_M000_IG52
       mov      ebx, edi
       mov      r14, bword ptr [rbp+0x20]
       vmovups  ymmword ptr [r14+4*rbx], ymm3
       mov      rbx, gword ptr [r13+0x10]
       cmp      r8d, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vaddps   ymm2, ymm2, ymmword ptr [rbx+4*r10+0x10]
       lea      ebx, [rdi+0x08]
       cmp      ebx, esi
       jae      G_M000_IG52
       add      edi, 8
       mov      ebx, edi
       vmovups  ymmword ptr [r14+4*rbx], ymm2
 
G_M000_IG27:                ;; offset=0x05FF
       cmp      r15d, 2
       jle      G_M000_IG29
 
G_M000_IG28:                ;; offset=0x0609
       mov      edi, dword ptr [rbp+0xE4]
       lea      edi, [r11+2*rdi]
       lea      ebx, [r9+0x02]
       cmp      ebx, 16
       jae      G_M000_IG52
       lea      ebx, [r9+0x02]
       mov      r14, bword ptr [rbp+0x30]
       vbroadcastss ymm2, dword ptr [r14+4*rbx]
       vcvtdq2ps ymm3, ymm6
       vmulps   ymm3, ymm3, ymm2
       mov      rbx, gword ptr [r13+0x08]
       mov      r14, rbx
       cmp      ecx, dword ptr [r14+0x08]
       jae      G_M000_IG52
       vdivps   ymm3, ymm3, ymmword ptr [r14+4*rdx+0x10]
       vcvtdq2ps ymm4, ymm7
       vmulps   ymm2, ymm4, ymm2
       cmp      r8d, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vdivps   ymm2, ymm2, ymmword ptr [rbx+4*r10+0x10]
       mov      rbx, gword ptr [r13+0x10]
       cmp      ecx, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vaddps   ymm3, ymm3, ymmword ptr [rbx+4*rdx+0x10]
       cmp      edi, esi
       jae      G_M000_IG52
       mov      ebx, edi
       mov      r14, bword ptr [rbp+0x20]
       vmovups  ymmword ptr [r14+4*rbx], ymm3
       mov      rbx, gword ptr [r13+0x10]
       cmp      r8d, dword ptr [rbx+0x08]
       jae      G_M000_IG52
       vaddps   ymm2, ymm2, ymmword ptr [rbx+4*r10+0x10]
       lea      ebx, [rdi+0x08]
       cmp      ebx, esi
       jae      G_M000_IG52
       add      edi, 8
       mov      ebx, edi
       vmovups  ymmword ptr [r14+4*rbx], ymm2
 
G_M000_IG29:                ;; offset=0x06B9
       cmp      r15d, 3
       jle      G_M000_IG31
 
G_M000_IG30:                ;; offset=0x06C3
       mov      edi, dword ptr [rbp+0xE4]
       lea      r15d, [rdi+2*rdi]
       add      r11d, r15d
       lea      r15d, [r9+0x03]
       cmp      r15d, 16
       jae      G_M000_IG52
       lea      r15d, [r9+0x03]
       mov      rdi, bword ptr [rbp+0x30]
       vbroadcastss ymm2, dword ptr [rdi+4*r15]
       vcvtdq2ps ymm3, ymm8
       vmulps   ymm3, ymm3, ymm2
       mov      r15, gword ptr [r13+0x08]
       mov      rdi, r15
       cmp      ecx, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       vdivps   ymm3, ymm3, ymmword ptr [rdi+4*rdx+0x10]
       vcvtdq2ps ymm4, ymm9
       vmulps   ymm2, ymm4, ymm2
       cmp      r8d, dword ptr [r15+0x08]
       jae      G_M000_IG52
       vdivps   ymm2, ymm2, ymmword ptr [r15+4*r10+0x10]
       mov      rdi, gword ptr [r13+0x10]
       cmp      ecx, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       vaddps   ymm3, ymm3, ymmword ptr [rdi+4*rdx+0x10]
       cmp      r11d, esi
       jae      G_M000_IG52
       mov      edi, r11d
       mov      r14, bword ptr [rbp+0x20]
       vmovups  ymmword ptr [r14+4*rdi], ymm3
       mov      rdi, gword ptr [r13+0x10]
       cmp      r8d, dword ptr [rdi+0x08]
       jae      G_M000_IG52
       vaddps   ymm2, ymm2, ymmword ptr [rdi+4*r10+0x10]
       lea      edi, [r11+0x08]
       cmp      edi, esi
       jae      G_M000_IG52
       add      r11d, 8
       vmovups  ymmword ptr [r14+4*r11], ymm2
 
G_M000_IG31:                ;; offset=0x0779
       add      r9d, 4
       mov      edi, dword ptr [rbp+0xD8]
       cmp      r9d, edi
       jge      G_M000_IG18
 
G_M000_IG32:                ;; offset=0x078C
       mov      esi, edi
 
G_M000_IG33:                ;; offset=0x078E
       mov      r12d, dword ptr [rbp+0xE0]
       mov      r11d, r9d
       imul     r11d, r12d
       movsxd   r11, r11d
       mov      rbx, bword ptr [rbp+0x38]
       lea      r11, bword ptr [rbx+4*r11]
       vmovaps  ymm2, ymm0
       vmovaps  ymm3, ymm1
       vmovaps  ymm4, ymm2
       vmovaps  ymm5, ymm3
       vmovaps  ymm6, ymm2
       vmovaps  ymm7, ymm3
       vmovaps  ymm8, ymm2
       vmovaps  ymm9, ymm3
       mov      r15d, esi
       sub      r15d, r9d
       cmp      r15d, 2
       jg       G_M000_IG21
 
G_M000_IG34:                ;; offset=0x07D7
       vxorps   ymm9, ymm9, ymm9
       vxorps   ymm8, ymm8, ymm8
       vxorps   ymm7, ymm7, ymm7
       vxorps   ymm6, ymm6, ymm6
       xor      r14d, r14d
       cmp      r14d, r12d
       jge      G_M000_IG38
       align    [0 bytes for IG35]
 
G_M000_IG35:                ;; offset=0x07F5
       movsxd   rdi, r14d
       mov      rbx, rdi
       shl      rbx, 6
       vmovups  ymm10, ymmword ptr [rax+rbx]
       vmovups  ymm11, ymmword ptr [rax+rbx+0x20]
       vmovups  ymm12, ymmword ptr [rax+rbx+0x40]
       vmovups  ymm13, ymmword ptr [rax+rbx+0x60]
       vpbroadcastd ymm14, dword ptr [r11+4*rdi]
       vpdpbusd ymm2, ymm14, ymm10
       vpdpbusd ymm3, ymm14, ymm11
       lea      ebx, [r14+0x01]
       movsxd   rbx, ebx
       vpbroadcastd ymm14, dword ptr [r11+4*rbx]
       vpdpbusd ymm6, ymm14, ymm12
       vpdpbusd ymm7, ymm14, ymm13
       cmp      r15d, 2
       jne      SHORT G_M000_IG37
 
G_M000_IG36:                ;; offset=0x0843
       lea      ebx, [r14+r12]
       movsxd   rdi, ebx
       vpbroadcastd ymm14, dword ptr [r11+4*rdi]
       vpdpbusd ymm4, ymm14, ymm10
       vpdpbusd ymm5, ymm14, ymm11
       inc      ebx
       movsxd   rbx, ebx
       vpbroadcastd ymm10, dword ptr [r11+4*rbx]
       vpdpbusd ymm8, ymm10, ymm12
       vpdpbusd ymm9, ymm10, ymm13
 
G_M000_IG37:                ;; offset=0x086F
       add      r14d, 2
       cmp      r14d, r12d
       jl       G_M000_IG35
 
G_M000_IG38:                ;; offset=0x087C
       vpaddd   ymm2, ymm2, ymm6
       vpaddd   ymm3, ymm3, ymm7
       vpaddd   ymm4, ymm8, ymm4
       vpaddd   ymm5, ymm9, ymm5
       jmp      G_M000_IG25
 
G_M000_IG39:                ;; offset=0x0891
       mov      rsi, gword ptr [rbp+0x78]
       cmp      dword ptr [rsi+0x20], 0
       je       G_M000_IG12
       jmp      G_M000_IG51
 
G_M000_IG40:                ;; offset=0x08A4
       jmp      G_M000_IG14
 
G_M000_IG41:                ;; offset=0x08A9
       mov      dword ptr [rbp+0xDC], r9d
 
G_M000_IG42:                ;; offset=0x08B0
       mov      ebx, dword ptr [rbp+0x74]
       mov      ecx, ebx
       cmp      ecx, dword ptr [rbp+0x208]
       jl       G_M000_IG20
 
G_M000_IG43:                ;; offset=0x08C1
       mov      esi, dword ptr [rbp+0xAC]
       mov      r12d, dword ptr [rbp+0xE0]
       mov      r15d, dword ptr [rbp+0x208]
 
G_M000_IG44:                ;; offset=0x08D5
       mov      ebx, dword ptr [rbp+0xDC]
       add      ebx, 16
       mov      edi, dword ptr [rbp+0x80]
       cmp      ebx, edi
       mov      dword ptr [rbp+0x208], r15d
       mov      r9d, ebx
       mov      r14d, edi
       jl       G_M000_IG10
 
G_M000_IG45:                ;; offset=0x08F9
       mov      r9, 0x339AB9166CF0
       cmp      qword ptr [rbp+0xE8], r9
       je       SHORT G_M000_IG46
       call     CORINFO_HELP_FAIL_FAST
 
G_M000_IG46:                ;; offset=0x0911
       nop      
 
G_M000_IG47:                ;; offset=0x0912
       vzeroupper 
       vmovaps  xmm6, xmmword ptr [rbp+0x170]
       vmovaps  xmm7, xmmword ptr [rbp+0x160]
       vmovaps  xmm8, xmmword ptr [rbp+0x150]
       vmovaps  xmm9, xmmword ptr [rbp+0x140]
       vmovaps  xmm10, xmmword ptr [rbp+0x130]
       vmovaps  xmm11, xmmword ptr [rbp+0x120]
       vmovaps  xmm12, xmmword ptr [rbp+0x110]
       vmovaps  xmm13, xmmword ptr [rbp+0x100]
       vmovaps  xmm14, xmmword ptr [rbp+0xF0]
       lea      rsp, [rbp+0x188]
       pop      rbx
       pop      rsi
       pop      rdi
       pop      r12
       pop      r13
       pop      r14
       pop      r15
       pop      rbp
       ret      
 
G_M000_IG48:                ;; offset=0x0971
       mov      rcx, 0x7FFD3FD3F458
       call     CORINFO_HELP_NEWSFAST
       mov      rbx, rax
       mov      rcx, rbx
       mov      rdx, 0x1604A1FA188
       call     [System.ArgumentException:.ctor(System.String):this]
       mov      rcx, rbx
       call     CORINFO_HELP_THROW
       int3     
 
G_M000_IG49:                ;; offset=0x099F
       call     [System.ThrowHelper:ThrowArgumentOutOfRangeException()]
       int3     
 
G_M000_IG50:                ;; offset=0x09A6
       lea      rdx, [rbp+0xC0]
       mov      rcx, gword ptr [rbp+0x40]
       mov      rsi, qword ptr [rcx]
       mov      rsi, qword ptr [rsi+0x40]
       call     [rsi+0x28]System.Buffers.MemoryManager`1[byte]:GetSpan():System.Span`1[byte]:this
       mov      rsi, bword ptr [rbp+0xC0]
       mov      ecx, dword ptr [rbp+0xC8]
       mov      dword ptr [rbp+0xD4], ecx
       mov      bword ptr [rbp+0x50], rsi
       jmp      G_M000_IG08
 
G_M000_IG51:                ;; offset=0x09D7
       lea      rcx, [rbp+0x78]
       call     [System.Threading.CancellationToken:ThrowOperationCanceledException():this]
       int3     
 
G_M000_IG52:                ;; offset=0x09E2
       call     CORINFO_HELP_RNGCHKFAIL
       int3     
 
; Total bytes of code 2536
