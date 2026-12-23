; Assembly listing for method Maomi.LLM.Runtime.Models.Translation.TranslationQ8:Multiply[Maomi.LLM.Runtime.Models.Translation.TranslationQ8+Three](System.ReadOnlySpan`1[byte],System.ReadOnlySpan`1[float],System.Span`1[float],int,int,System.Threading.CancellationToken) (FullOpts)
; Emitting BLENDED_CODE for x64 + VEX on Windows
; FullOpts code
; optimized code
; rsp based frame
; fully interruptible
; No PGO data
; 7 inlinees with PGO data; 73 single block inlinees; 2 inlinees without PGO data

G_M000_IG01:                ;; offset=0x0000
       push     r15
       push     r14
       push     r13
       push     r12
       push     rdi
       push     rsi
       push     rbp
       push     rbx
       sub      rsp, 152
       vmovaps  xmmword ptr [rsp+0x80], xmm6
       vmovaps  xmmword ptr [rsp+0x70], xmm7
       vmovaps  xmmword ptr [rsp+0x60], xmm8
       vmovaps  xmmword ptr [rsp+0x50], xmm9
       vmovaps  xmmword ptr [rsp+0x40], xmm10
       vmovaps  xmmword ptr [rsp+0x30], xmm11
       xor      eax, eax
       mov      qword ptr [rsp+0x28], rax
       mov      dword ptr [rsp+0xF8], r9d
       mov      eax, dword ptr [rsp+0x100]
 
G_M000_IG02:                ;; offset=0x0050
       mov      r10, bword ptr [r8]
       mov      r8d, dword ptr [r8+0x08]
       mov      r11d, dword ptr [rdx+0x08]
       mov      ebx, 0xAAAAAAAB
       imul     r11, rbx
       shr      r11, 33
       mov      ebx, r11d
       sar      ebx, 31
       and      ebx, 31
       add      ebx, r11d
       sar      ebx, 5
       imul     ebx, ebx, 34
       mov      rdx, bword ptr [rdx]
       movsxd   rsi, r11d
       shl      rsi, 2
       lea      rdi, bword ptr [rdx+rsi]
       add      rsi, rdi
       xor      rbp, rbp
       cmp      dword ptr [rcx+0x08], 0
       cmovne   rbp, bword ptr [rcx]
       mov      bword ptr [rsp+0x28], rbp
       xor      ecx, ecx
       mov      dword ptr [rsp+0x100], eax
       test     eax, eax
       jle      G_M000_IG23
 
G_M000_IG03:                ;; offset=0x00AB
       cmp      gword ptr [rsp+0x108], 0
       jne      G_M000_IG26
 
G_M000_IG04:                ;; offset=0x00BA
       vxorps   ymm0, ymm0, ymm0
       vxorps   ymm1, ymm1, ymm1
       vxorps   ymm2, ymm2, ymm2
       vxorps   ymm3, ymm3, ymm3
       vxorps   ymm4, ymm4, ymm4
       vxorps   ymm5, ymm5, ymm5
       xor      r14d, r14d
       mov      r15d, ecx
       imul     r15d, ebx
       cmp      r14d, r11d
       jge      G_M000_IG20
 
G_M000_IG05:                ;; offset=0x00E5
       movsxd   r13, r15d
       add      r13, rbp
       movsxd   r12, ebx
       add      r12, r13
       mov      rax, r13
       movzx    rax, word  ptr [rax]
       mov      r9d, eax
       and      r9d, 0x7FFF
       cmp      r9d, 0x400
       jl       SHORT G_M000_IG08
 
G_M000_IG06:                ;; offset=0x010A
       cmp      r9d, 0x7C00
       jge      SHORT G_M000_IG07
       and      eax, 0x8000
       shl      eax, 16
       shl      r9d, 13
       add      r9d, 0x38000000
       or       eax, r9d
       vmovd    xmm6, eax
       jmp      SHORT G_M000_IG11
       align    [0 bytes for IG18]
 
G_M000_IG07:                ;; offset=0x012F
       movzx    rax, ax
       vmovd    xmm6, eax
       vcvtph2ps xmm6, xmm6
       jmp      SHORT G_M000_IG11
 
G_M000_IG08:                ;; offset=0x013D
       vxorps   xmm6, xmm6, xmm6
       vcvtsi2ss xmm6, xmm6, r9d
       test     eax, 0x8000
       jne      SHORT G_M000_IG09
       vmovss   xmm7, dword ptr [reloc @RWD00]
       jmp      SHORT G_M000_IG10
 
G_M000_IG09:                ;; offset=0x0157
       vmovss   xmm7, dword ptr [reloc @RWD04]
 
G_M000_IG10:                ;; offset=0x015F
       vmulss   xmm6, xmm6, xmm7
 
G_M000_IG11:                ;; offset=0x0163
       vbroadcastss ymm6, ymm6
       mov      rax, r12
       movzx    rax, word  ptr [rax]
       mov      r9d, eax
       and      r9d, 0x7FFF
       cmp      r9d, 0x400
       jl       SHORT G_M000_IG14
 
G_M000_IG12:                ;; offset=0x0181
       cmp      r9d, 0x7C00
       jge      SHORT G_M000_IG13
       and      eax, 0x8000
       shl      eax, 16
       shl      r9d, 13
       add      r9d, 0x38000000
       or       eax, r9d
       vmovd    xmm7, eax
       jmp      SHORT G_M000_IG17
 
G_M000_IG13:                ;; offset=0x01A6
       movzx    rax, ax
       vmovd    xmm7, eax
       vcvtph2ps xmm7, xmm7
       jmp      SHORT G_M000_IG17
 
G_M000_IG14:                ;; offset=0x01B4
       vxorps   xmm7, xmm7, xmm7
       vcvtsi2ss xmm7, xmm7, r9d
       test     eax, 0x8000
       jne      SHORT G_M000_IG15
       vmovss   xmm8, dword ptr [reloc @RWD00]
       jmp      SHORT G_M000_IG16
 
G_M000_IG15:                ;; offset=0x01CE
       vmovss   xmm8, dword ptr [reloc @RWD04]
 
G_M000_IG16:                ;; offset=0x01D6
       vmulss   xmm7, xmm8, xmm7
 
G_M000_IG17:                ;; offset=0x01DA
       vbroadcastss ymm7, ymm7
       xor      eax, eax
 
G_M000_IG18:                ;; offset=0x01E1
       movsxd   r9, eax
       vpmovsxbd ymm8, qword ptr [r13+r9+0x02]
       vcvtdq2ps ymm8, ymm8
       vmulps   ymm8, ymm8, ymm6
       vpmovsxbd ymm9, qword ptr [r12+r9+0x02]
       vcvtdq2ps ymm9, ymm9
       vmulps   ymm9, ymm9, ymm7
       lea      r9d, [r14+rax]
       movsxd   r9, r9d
       shl      r9, 2
       vmovups  ymm10, ymmword ptr [rdx+r9]
       vmovups  ymm11, ymmword ptr [rdi+r9]
       vfmadd231ps ymm0, ymm10, ymm8
       vfmadd231ps ymm1, ymm10, ymm9
       vfmadd231ps ymm2, ymm11, ymm8
       vfmadd231ps ymm3, ymm11, ymm9
       vmovups  ymm10, ymmword ptr [rsi+r9]
       vfmadd231ps ymm4, ymm10, ymm8
       vfmadd213ps ymm9, ymm10, ymm5
       vmovaps  ymm5, ymm9
       add      eax, 8
       cmp      eax, 32
       jl       SHORT G_M000_IG18
 
G_M000_IG19:                ;; offset=0x024C
       add      r14d, 32
       add      r15d, 34
       cmp      r14d, r11d
       jl       G_M000_IG05
 
G_M000_IG20:                ;; offset=0x025D
       cmp      ecx, r8d
       jae      G_M000_IG28
       lea      rax, bword ptr [r10+4*rcx]
       vmovaps  ymm6, ymm0
       vxorps   xmm7, xmm7, xmm7
       vaddss   xmm6, xmm6, xmm7
       vmovaps  xmm7, xmm0
       vmovshdup xmm7, xmm7
       vaddss   xmm6, xmm6, xmm7
       vmovaps  xmm7, xmm0
       vunpckhps xmm7, xmm7, xmm7
       vaddss   xmm6, xmm6, xmm7
       vmovaps  xmm7, xmm0
       vshufps  xmm7, xmm7, xmm7, -1
       vaddss   xmm6, xmm6, xmm7
       vextractf128 xmm7, ymm0
       vaddss   xmm6, xmm6, xmm7
       vextractf128 xmm7, ymm0
       vmovshdup xmm7, xmm7
       vaddss   xmm6, xmm6, xmm7
       vextractf128 xmm7, ymm0
       vunpckhps xmm7, xmm7, xmm7
       vaddss   xmm6, xmm6, xmm7
       vextractf128 xmm0, ymm0
       vshufps  xmm0, xmm0, xmm0, -1
       vaddss   xmm0, xmm6, xmm0
       vmovss   dword ptr [rax], xmm0
       lea      eax, [rcx+0x01]
       cmp      eax, r8d
       jae      G_M000_IG28
       lea      eax, [rcx+0x01]
       lea      rax, bword ptr [r10+4*rax]
       vmovaps  ymm0, ymm1
       vxorps   xmm6, xmm6, xmm6
       vaddss   xmm0, xmm0, xmm6
       vmovaps  xmm6, xmm1
       vmovshdup xmm6, xmm6
       vaddss   xmm0, xmm0, xmm6
       vmovaps  xmm6, xmm1
       vunpckhps xmm6, xmm6, xmm6
       vaddss   xmm0, xmm0, xmm6
       vmovaps  xmm6, xmm1
       vshufps  xmm6, xmm6, xmm6, -1
       vaddss   xmm0, xmm0, xmm6
       vextractf128 xmm6, ymm1
       vaddss   xmm0, xmm0, xmm6
       vextractf128 xmm6, ymm1
       vmovshdup xmm6, xmm6
       vaddss   xmm0, xmm0, xmm6
       vextractf128 xmm6, ymm1
       vunpckhps xmm6, xmm6, xmm6
       vaddss   xmm0, xmm0, xmm6
       vextractf128 xmm1, ymm1
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rax], xmm0
       mov      r9d, dword ptr [rsp+0xF8]
       lea      eax, [rcx+r9]
       cmp      eax, r8d
       jae      G_M000_IG28
       mov      r14d, eax
       lea      r14, bword ptr [r10+4*r14]
       vmovaps  ymm0, ymm2
 
G_M000_IG21:                ;; offset=0x0371
       vxorps   xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [r14], xmm0
       inc      eax
       cmp      eax, r8d
       jae      G_M000_IG28
       lea      rax, bword ptr [r10+4*rax]
       vmovaps  ymm0, ymm3
       vxorps   xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rax], xmm0
       lea      eax, [rcx+2*r9]
       mov      r14d, eax
       cmp      r14d, r8d
       jae      G_M000_IG28
       lea      r14, bword ptr [r10+4*r14]
       vmovaps  ymm0, ymm4
       vxorps   xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm4
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm4
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
 
G_M000_IG22:                ;; offset=0x0489
       vmovaps  xmm1, xmm4
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm4
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm4
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm4
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm4
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [r14], xmm0
       inc      eax
       cmp      eax, r8d
       jae      G_M000_IG28
       lea      rax, bword ptr [r10+4*rax]
       vmovaps  ymm0, ymm5
       vxorps   xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm5
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm5
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm5
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm5
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm5
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm5
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm5
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rax], xmm0
       add      ecx, 2
       mov      eax, dword ptr [rsp+0x100]
       cmp      ecx, eax
       mov      dword ptr [rsp+0xF8], r9d
       mov      dword ptr [rsp+0x100], eax
       jl       G_M000_IG03
 
G_M000_IG23:                ;; offset=0x056A
       xor      ecx, ecx
       mov      bword ptr [rsp+0x28], rcx
       cmp      gword ptr [rsp+0x108], 0
       jne      SHORT G_M000_IG25
 
G_M000_IG24:                ;; offset=0x057C
       vzeroupper 
       vmovaps  xmm6, xmmword ptr [rsp+0x80]
       vmovaps  xmm7, xmmword ptr [rsp+0x70]
       vmovaps  xmm8, xmmword ptr [rsp+0x60]
       vmovaps  xmm9, xmmword ptr [rsp+0x50]
       vmovaps  xmm10, xmmword ptr [rsp+0x40]
       vmovaps  xmm11, xmmword ptr [rsp+0x30]
       add      rsp, 152
       pop      rbx
       pop      rbp
       pop      rsi
       pop      rdi
       pop      r12
       pop      r13
       pop      r14
       pop      r15
       ret      
 
G_M000_IG25:                ;; offset=0x05BA
       mov      rcx, gword ptr [rsp+0x108]
       cmp      dword ptr [rcx+0x20], 0
       je       SHORT G_M000_IG24
       jmp      SHORT G_M000_IG27
 
G_M000_IG26:                ;; offset=0x05CA
       mov      r14, gword ptr [rsp+0x108]
       cmp      dword ptr [r14+0x20], 0
       je       G_M000_IG04
 
G_M000_IG27:                ;; offset=0x05DD
       lea      rcx, [rsp+0x108]
       call     [System.Threading.CancellationToken:ThrowOperationCanceledException():this]
       int3     
 
G_M000_IG28:                ;; offset=0x05EC
       call     CORINFO_HELP_RNGCHKFAIL
       int3     
 
RWD00  	dd	33800000h		; 5.96046e-08
RWD04  	dd	B3800000h		; -5.96046e-08

; Total bytes of code 1522

; Assembly listing for method Maomi.LLM.Runtime.Models.Translation.TranslationQ8:Multiply[Maomi.LLM.Runtime.Models.Translation.TranslationQ8+Two](System.ReadOnlySpan`1[byte],System.ReadOnlySpan`1[float],System.Span`1[float],int,int,System.Threading.CancellationToken) (FullOpts)
; Emitting BLENDED_CODE for x64 + VEX on Windows
; FullOpts code
; optimized code
; rsp based frame
; fully interruptible
; No PGO data
; 7 inlinees with PGO data; 73 single block inlinees; 2 inlinees without PGO data

G_M000_IG01:                ;; offset=0x0000
       push     r15
       push     r14
       push     r13
       push     r12
       push     rdi
       push     rsi
       push     rbp
       push     rbx
       sub      rsp, 120
       vmovaps  xmmword ptr [rsp+0x60], xmm6
       vmovaps  xmmword ptr [rsp+0x50], xmm7
       vmovaps  xmmword ptr [rsp+0x40], xmm8
       vmovaps  xmmword ptr [rsp+0x30], xmm9
       xor      eax, eax
       mov      qword ptr [rsp+0x28], rax
       mov      eax, dword ptr [rsp+0xE0]
 
G_M000_IG02:                ;; offset=0x0036
       mov      r10, bword ptr [r8]
       mov      r8d, dword ptr [r8+0x08]
       mov      r11d, dword ptr [rdx+0x08]
       shr      r11d, 1
       mov      ebx, r11d
       sar      ebx, 31
       and      ebx, 31
       add      ebx, r11d
       sar      ebx, 5
       imul     ebx, ebx, 34
       mov      rdx, bword ptr [rdx]
       movsxd   rsi, r11d
       lea      rsi, bword ptr [rdx+4*rsi]
       xor      rdi, rdi
       cmp      dword ptr [rcx+0x08], 0
       cmovne   rdi, bword ptr [rcx]
       mov      bword ptr [rsp+0x28], rdi
       xor      ecx, ecx
       mov      dword ptr [rsp+0xE0], eax
       test     eax, eax
       jle      G_M000_IG22
 
G_M000_IG03:                ;; offset=0x0080
       cmp      gword ptr [rsp+0xE8], 0
       jne      G_M000_IG25
 
G_M000_IG04:                ;; offset=0x008F
       vxorps   ymm0, ymm0, ymm0
       vxorps   ymm1, ymm1, ymm1
       vxorps   ymm2, ymm2, ymm2
       vxorps   ymm3, ymm3, ymm3
       xor      ebp, ebp
       mov      r14d, ecx
       imul     r14d, ebx
       cmp      ebp, r11d
       jge      G_M000_IG20
 
G_M000_IG05:                ;; offset=0x00B1
       movsxd   r15, r14d
       add      r15, rdi
       movsxd   r13, ebx
       add      r13, r15
       mov      r12, r15
       movzx    r12, word  ptr [r12]
       mov      eax, r12d
       and      eax, 0x7FFF
       cmp      eax, 0x400
       jl       SHORT G_M000_IG08
 
G_M000_IG06:                ;; offset=0x00D4
       cmp      eax, 0x7C00
       jge      SHORT G_M000_IG07
       and      r12d, 0x8000
       shl      r12d, 16
       shl      eax, 13
       add      eax, 0x38000000
       or       eax, r12d
       vmovd    xmm4, eax
       jmp      SHORT G_M000_IG11
       align    [0 bytes for IG18]
 
G_M000_IG07:                ;; offset=0x00F7
       movzx    rax, r12w
       vmovd    xmm4, eax
       vcvtph2ps xmm4, xmm4
       jmp      SHORT G_M000_IG11
 
G_M000_IG08:                ;; offset=0x0106
       vxorps   xmm4, xmm4, xmm4
       vcvtsi2ss xmm4, xmm4, eax
       test     r12d, 0x8000
       jne      SHORT G_M000_IG09
       vmovss   xmm5, dword ptr [reloc @RWD00]
       jmp      SHORT G_M000_IG10
 
G_M000_IG09:                ;; offset=0x0121
       vmovss   xmm5, dword ptr [reloc @RWD04]
 
G_M000_IG10:                ;; offset=0x0129
       vmulss   xmm4, xmm4, xmm5
 
G_M000_IG11:                ;; offset=0x012D
       vbroadcastss ymm4, ymm4
       mov      rax, r13
       movzx    rax, word  ptr [rax]
       mov      r12d, eax
       and      r12d, 0x7FFF
       cmp      r12d, 0x400
       jl       SHORT G_M000_IG14
 
G_M000_IG12:                ;; offset=0x014B
       cmp      r12d, 0x7C00
       jge      SHORT G_M000_IG13
       and      eax, 0x8000
       shl      eax, 16
       shl      r12d, 13
       add      r12d, 0x38000000
       or       eax, r12d
       vmovd    xmm5, eax
       jmp      SHORT G_M000_IG17
 
G_M000_IG13:                ;; offset=0x0170
       movzx    rax, ax
       vmovd    xmm5, eax
       vcvtph2ps xmm5, xmm5
       jmp      SHORT G_M000_IG17
 
G_M000_IG14:                ;; offset=0x017E
       vxorps   xmm5, xmm5, xmm5
       vcvtsi2ss xmm5, xmm5, r12d
       test     eax, 0x8000
       jne      SHORT G_M000_IG15
       vmovss   xmm6, dword ptr [reloc @RWD00]
       jmp      SHORT G_M000_IG16
 
G_M000_IG15:                ;; offset=0x0198
       vmovss   xmm6, dword ptr [reloc @RWD04]
 
G_M000_IG16:                ;; offset=0x01A0
       vmulss   xmm5, xmm5, xmm6
 
G_M000_IG17:                ;; offset=0x01A4
       vbroadcastss ymm5, ymm5
       xor      eax, eax
 
G_M000_IG18:                ;; offset=0x01AB
       movsxd   r12, eax
       vpmovsxbd ymm6, qword ptr [r15+r12+0x02]
       vcvtdq2ps ymm6, ymm6
       vmulps   ymm6, ymm6, ymm4
       vpmovsxbd ymm7, qword ptr [r13+r12+0x02]
       vcvtdq2ps ymm7, ymm7
       vmulps   ymm7, ymm7, ymm5
       lea      r12d, [rax+rbp]
       movsxd   r12, r12d
       shl      r12, 2
       vmovups  ymm8, ymmword ptr [rdx+r12]
       vmovups  ymm9, ymmword ptr [rsi+r12]
       vfmadd231ps ymm0, ymm8, ymm6
       vfmadd231ps ymm1, ymm8, ymm7
       vfmadd231ps ymm2, ymm9, ymm6
       vfmadd213ps ymm7, ymm9, ymm3
       vmovaps  ymm3, ymm7
       add      eax, 8
       cmp      eax, 32
       jl       SHORT G_M000_IG18
 
G_M000_IG19:                ;; offset=0x0203
       add      ebp, 32
       add      r14d, 34
       cmp      ebp, r11d
       jl       G_M000_IG05
 
G_M000_IG20:                ;; offset=0x0213
       cmp      ecx, r8d
       jae      G_M000_IG27
       lea      rax, bword ptr [r10+4*rcx]
       vmovaps  ymm4, ymm0
       vxorps   xmm5, xmm5, xmm5
       vaddss   xmm4, xmm4, xmm5
       vmovaps  xmm5, xmm0
       vmovshdup xmm5, xmm5
       vaddss   xmm4, xmm4, xmm5
       vmovaps  xmm5, xmm0
       vunpckhps xmm5, xmm5, xmm5
       vaddss   xmm4, xmm4, xmm5
       vmovaps  xmm5, xmm0
       vshufps  xmm5, xmm5, xmm5, -1
       vaddss   xmm4, xmm4, xmm5
       vextractf128 xmm5, ymm0
       vaddss   xmm4, xmm4, xmm5
       vextractf128 xmm5, ymm0
       vmovshdup xmm5, xmm5
       vaddss   xmm4, xmm4, xmm5
       vextractf128 xmm5, ymm0
       vunpckhps xmm5, xmm5, xmm5
       vaddss   xmm4, xmm4, xmm5
       vextractf128 xmm0, ymm0
       vshufps  xmm0, xmm0, xmm0, -1
       vaddss   xmm0, xmm4, xmm0
       vmovss   dword ptr [rax], xmm0
       lea      eax, [rcx+0x01]
       cmp      eax, r8d
       jae      G_M000_IG27
       lea      eax, [rcx+0x01]
       lea      rax, bword ptr [r10+4*rax]
       vmovaps  ymm0, ymm1
       vxorps   xmm4, xmm4, xmm4
       vaddss   xmm0, xmm0, xmm4
       vmovaps  xmm4, xmm1
       vmovshdup xmm4, xmm4
       vaddss   xmm0, xmm0, xmm4
       vmovaps  xmm4, xmm1
       vunpckhps xmm4, xmm4, xmm4
       vaddss   xmm0, xmm0, xmm4
       vmovaps  xmm4, xmm1
       vshufps  xmm4, xmm4, xmm4, -1
       vaddss   xmm0, xmm0, xmm4
       vextractf128 xmm4, ymm1
       vaddss   xmm0, xmm0, xmm4
       vextractf128 xmm4, ymm1
       vmovshdup xmm4, xmm4
       vaddss   xmm0, xmm0, xmm4
       vextractf128 xmm4, ymm1
       vunpckhps xmm4, xmm4, xmm4
       vaddss   xmm0, xmm0, xmm4
       vextractf128 xmm1, ymm1
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rax], xmm0
       lea      eax, [rcx+r9]
       cmp      eax, r8d
       jae      G_M000_IG27
       mov      ebp, eax
       lea      rbp, bword ptr [r10+4*rbp]
       vmovaps  ymm0, ymm2
       vxorps   xmm1, xmm1, xmm1
 
G_M000_IG21:                ;; offset=0x0322
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm2
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm2
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rbp], xmm0
       inc      eax
       cmp      eax, r8d
       jae      G_M000_IG27
       lea      rax, bword ptr [r10+4*rax]
       vmovaps  ymm0, ymm3
       vxorps   xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vmovaps  xmm1, xmm3
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vmovshdup xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vunpckhps xmm1, xmm1, xmm1
       vaddss   xmm0, xmm0, xmm1
       vextractf128 xmm1, ymm3
       vshufps  xmm1, xmm1, xmm1, -1
       vaddss   xmm0, xmm0, xmm1
       vmovss   dword ptr [rax], xmm0
       add      ecx, 2
       mov      eax, dword ptr [rsp+0xE0]
       cmp      ecx, eax
       mov      dword ptr [rsp+0xE0], eax
       jl       G_M000_IG03
 
G_M000_IG22:                ;; offset=0x0417
       xor      ecx, ecx
       mov      bword ptr [rsp+0x28], rcx
       cmp      gword ptr [rsp+0xE8], 0
       jne      SHORT G_M000_IG24
 
G_M000_IG23:                ;; offset=0x0429
       vzeroupper 
       vmovaps  xmm6, xmmword ptr [rsp+0x60]
       vmovaps  xmm7, xmmword ptr [rsp+0x50]
       vmovaps  xmm8, xmmword ptr [rsp+0x40]
       vmovaps  xmm9, xmmword ptr [rsp+0x30]
       add      rsp, 120
       pop      rbx
       pop      rbp
       pop      rsi
       pop      rdi
       pop      r12
       pop      r13
       pop      r14
       pop      r15
       ret      
 
G_M000_IG24:                ;; offset=0x0455
       mov      rcx, gword ptr [rsp+0xE8]
       cmp      dword ptr [rcx+0x20], 0
       je       SHORT G_M000_IG23
       jmp      SHORT G_M000_IG26
 
G_M000_IG25:                ;; offset=0x0465
       mov      rbp, gword ptr [rsp+0xE8]
       cmp      dword ptr [rbp+0x20], 0
       je       G_M000_IG04
 
G_M000_IG26:                ;; offset=0x0477
       lea      rcx, [rsp+0xE8]
       call     [System.Threading.CancellationToken:ThrowOperationCanceledException():this]
       int3     
 
G_M000_IG27:                ;; offset=0x0486
       call     CORINFO_HELP_RNGCHKFAIL
       int3     
 
RWD00  	dd	33800000h		; 5.96046e-08
RWD04  	dd	B3800000h		; -5.96046e-08

; Total bytes of code 1164

