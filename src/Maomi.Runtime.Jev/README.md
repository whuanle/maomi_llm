# Maomi.Runtime.Jev

Version `0.1.0-alpha.1`; depends only on `Maomi.Runtime`. Host applications explicitly compose `JevRuntime.Adapter` in a `ModelAdapterRegistry`. Core-only loaders register no models.

Migration and API contract（本地资料）.

当前实现仅支持 GGUF `general.architecture=maomijev`、`maomi.profile=jev.int8-recurrent.v1`、schema 1 的事件递归模型；输入为 16 项结构化事件特征与文件名，输出四项整数分数及递归状态。文本决策 JevOS（`llama`）与 JevEmbed（Safetensors）需要另外的适配器，不能直接使用 `CreateJevSession()`。

JevOS v4 Q8_0 使用独立的 [Maomi.Runtime.Jev.JevOS](../Maomi.Runtime.Jev.JevOS/README.md)，宿主显式注册该包的 `JevOsRuntime.Adapter`。本事件包不增加其他系列的加载或算法分支。

[独立 JEV ben / 兼容性命令](../../benchmarks/Maomi.Jev.Benchmarks/README.md) · 2026-12-08 实测报告（本地资料）。
