# IndexTranslate 连续批处理的 Web 验证

## 使用方式

设置 `MAOMI_INDEX_TRANSLATE_CONTINUOUS=1`，保持 `MAOMI_TRANSLATION_BATCH=3` 或改为 2，重启 Web 并启用 `index-translate-2b`。请求仍发往 `POST /v1/translations`。开关默认 0。设为 0 或把合批上限设为 1 并重启可恢复原行为。详见[服务配置](../../../src/Maomi.LLM.Web/README.md)和[独立请求会话](../round9/README.md)。

## 四核八路 HTTP 对照

两组共 100 次请求均成功，译文与参考完全一致。连续模式吞吐分别提高 15.40% 和 6.19%，整句 P95 分别降低 33.82% 和 16.42%。按 50 句合并，两项分别改善 10.79% 和 16.42%，队列 P95 降低 17.23%，每句 CPU 时间降低 10.60%，平均占核从 3.62 变为 3.59。样本只覆盖两组各 25 句，不足以预测长期表现。

| 种子 | 连续补位 | 成功句/秒 | 整句 P95 秒 | 队列 P95 秒 | CPU 毫秒/句 | 进程峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| [20261227](results/20261227.0.json) | 关 | 0.8703 | 13.068 | 10.807 | 4176.9 | 4002 |
| [20261227](results/20261227.1.json) | 开 | 1.0043 | 8.648 | 6.481 | 3593.8 | 3873 |
| [20261228](results/20261228.1.json) | 开 | 1.0022 | 9.771 | 7.333 | 3555.0 | 3873 |
| [20261228](results/20261228.0.json) | 关 | 0.9438 | 11.690 | 8.467 | 3819.4 | 4024 |
| 合并 | 关 | 0.9056 | 11.691 | 8.468 | 3998.1 | 4024 |
| 合并 | 开 | 1.0033 | 9.771 | 7.010 | 3574.4 | 3873 |

- Windows x64、i5-13600KF、.NET 11 Release JIT，关闭分层编译，Web 子进程固定逻辑核 0、2、4、6，四个 CPU 许可。各组重新启动相同的 Web 二进制，预热三句。测量时其余本轮推理基准已结束。进程峰值工作集含载入和预热，吞吐与延迟不含。服务使用隔离的本地模型目录和回环端口，直接调用 Kestrel。
- 按关、开、开、关的顺序运行。每组从[同一 FLORES dev 英译中语料](../reference/README.md)的五个长度组各抽五句。相同种子使用相同的输入列表。八个线程各自收到完整响应后继续发请求，实际到达次序由网络与调度决定。工作量共 100 个计时请求，覆盖 43 条不同原文。按 ID 对照[历史 FIFO 译文](../round6/results/index.8.fifo.json)，另有[公开接口逐词元回放](../round9/README.md)。
- 两边的共享队列容量均为 32，合批上限均为 3，排队超时均设为 120 秒，以便计入长时间等待。服务默认 30 秒。吞吐为成功句数除以整组墙钟时间，CPU 为服务进程消耗的 CPU 时间。整句延迟从发送到完整 HTTP 响应，包含本地传输和排队。最近秩 P95 每组取第 24 条，合并后取第 48 条。原始结果含三份程序集的 SHA-256 和逐请求延迟。
- 默认模式收集合适的同语言对、相近长度的请求并整批交付。连续模式逐条拉取、独立交付并复用清零后的状态，允许混合方向。已经拉取但需等待 KV 排空的请求占用一个空位，等待计入整句延迟，不计入共享队列时间。首个翻译任务及其取消令牌可能被保留到本次连续处理结束，其他已回收的槽位可继续复用。持续有流量时该时间可能较长。
- [四策略消融](../ablation/README.md)单独区分缓存预留和状态池。其样本、CPU 组、排队计时点和服务驱动均与 HTTP 对照不同。

## 功能检查

- 连续模式上限为 2 时，长句运行期间拒绝无效语言，反向翻译的短句提前返回，空出的槽位接纳下一句。断开客户端后其余请求仍能成功。跨模型队首为 QingYi 时，后续 IndexTranslate 等待切换。
- 卸载时六条旧代请求返回 409，重载后恢复相同译文。容量 1、队列超时 600 毫秒时分别触发 429 和 504，已进入计算的请求正常完成。合批上限 1 时两句各自返回批宽 1。另测订单号列表，80 个编号触发输入过长 400，51 个编号触发生成上限 422。
- [本地包消费端](consumer/Program.cs)在 .NET 8.0.30、9.0.19、10.0.11、11.0.0 上用原始 BF16 核对单句、双句批量和连续三请求。在 .NET 11 上另测 Q4_K、Q4_K_M、Q8_0，连续模式返回 UnsupportedProfile，原单句与原子批量输出一致。每次使用固定短句、最多四个生成词元，结束时受控预算和会话数归零。该项仅检查兼容性。

## 复现

仓库根目录执行。第一行命令只复核存档。实际运行需要 Python 3.11+、psutil、.NET 11 SDK、模型目录和项目要求的本地包源。`MT_MODELS` 指向包含 `index-translate-2b` 的父目录。功能测试还使用 `MT_ASSETS/mt-small-test-1215/more/qingyi` 下的 QingYi 文件。脚本只在构建目录下准备临时数据，Windows 同盘可用硬链接。

```powershell
python -B benchmarks/Translation.Cpu/continuous-web/check.py audit
$r = "benchmarks/Translation.Cpu/continuous-web"
dotnet build src/Maomi.LLM.Web -c Release --artifacts-path artifacts/web
python -B "$r/check.py" test --mask 0xf00
python -B "$r/check.py" measure --mask 0x55 --out artifacts/web-comparison
```

本地包消费端使用隔离的 NuGet 缓存和包含本次构建的 IndexTranslate 及其依赖的本地源。指定同版本旧缓存可能加载旧 API。

```powershell
$env:NUGET_PACKAGES = "$PWD/artifacts/consumer-cache"
dotnet build "$r/consumer" -c Release --configfile artifacts/fourth/nuget.config
$bf16 = "$env:MT_MODELS/index-translate-2b/model.safetensors"
foreach ($v in 8,9,10,11) {
    dotnet "$r/consumer/bin/Release/net$v.0/Consumer.dll" $bf16
}
dotnet "$r/consumer/bin/Release/net11.0/Consumer.dll" "$ggdir/q4_k.gguf" "$ggdir/q4_k_m.gguf" "$ggdir/q8_0.gguf"
```

上面的配置文件需指向本机打包目录，`$ggdir` 为对应 GGUF 文件夹。原始权重和量化文件均由适配器按固定版本校验。
