# JEV 参考夹具来源

- 项目：[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)。
- 提交：`31ec3af03ce17c3179488357e24adcf0b3db738e`。
- 本地来源：`F:\sourcecode\llm.asm`；复制前后 `git status --porcelain` 均为空。
- 原模型：`05-ebpf-jev/ml/out/ebpf_jev_model.bin`。
- 原向量：`05-ebpf-jev/ml/out/parity_vectors.json`。
- 数学协议：`05-ebpf-jev/SPEC_CONTRACT.md`、`05-ebpf-jev/ml/fixed_point.py`、`05-ebpf-jev/bpf/ebpf_jev_common.h`。
- 许可：原仓库根目录 MIT License，原样复制为 [llm-asm-LICENSE.txt](llm-asm-LICENSE.txt)，保留 Copyright (c) 2026 Alexey Fateev (alesha-pro)。
- 导入日期：2026-12-08（Asia/Shanghai）；仅复制现成文件，没有运行训练或导出脚本。
- 用途：验证文件名嵌入、32 维循环状态、4 维 logits 和 LUT 输出的整数一致性。
- 边界：合成事件工作流的参考权重；不是通用异常检测能力的质量承诺。

以下为导入后 `Get-FileHash -Algorithm SHA256` 的实测值，模型和向量与实施计划记录一致。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `ebpf_jev_model.bin` | 21,280 | `AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313` |
| `parity_vectors.json` | 200,786 | `BEBEC1D8E5138A02CE662F0C2F3E6A2E81D27AB6A9C06D863D1BD278CA15AF51` |
| `llm-asm-LICENSE.txt` | 1,104 | `9BF2B2EA73C5E96FA94A198CD370B331824D0F62624EB3B171280EE14095CED7` |
