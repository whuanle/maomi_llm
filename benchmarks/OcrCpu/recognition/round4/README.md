# SVTR 识别第四轮

基线 d7aa3d8，候选 c7a52eb，Windows x64，i5-13600KF，.NET 11 Release。保留 Medium 和 Small 共用的 80 列投影。Medium 四会话的四轮中，每轮都用了更少的 CPU 时间，吞吐和 P95 也都改善。Small 的变化较小，未观察到稳定提速。[零分配断言与单核取消复测](allocation.md)单独记录。

## 复用范围

上一版先查第一行的最长重复段，其他行有任一列不相同就放弃复用。首行的平坦区域有时比其余行宽。新版逐行检查，遇到差异时只在已经验证过的区间内重新选取连续相同的子段。保留的区间对先前各行始终成立。按位比较可以区分正负零。跳过的列数向下取整，使每块仍有完整的 24 个像素，保留原 FP32 FMA 累加顺序。外层打包循环也使用首次调用即优化编译。

[非计时统计](count4.csv)依据每次投影的输入通道 × 输出通道 × 高度 × (80 − 跳过列数) 计算标量乘加次数。Medium 在 4,400 次投影中的 755 次多跳过了列，没有减少复用，投影乘加次数降低 6.29%。Small 在 4,576 次中只有 2 次改善，减少约 0.035%。这些数字只覆盖本算子。该方法保证找到的区间有效，未穷举所有可能的重复区间。

## Safetensors 实测

每轮各版独立启动进程，每个会话预热十行。使用[既有 176 行](../round2/README.md)语料，四会话仍合计 176 行，连续测试每次重复十遍。按 AB、BA 交替，分别取各项逐轮中位数。CPU 秒为测量期间整批进程时间，峰值工作集含初始化。并行的其他任务会影响共享缓存、频率和内存带宽。

| 模型 | 会话和轮数 | 行/秒 | P95 毫秒 | CPU 秒 | 峰值 MiB |
|---|---|---:|---:|---:|---:|
| Medium | [单会话三轮](refine4.csv) | 9.54 → 10.13 | 142.12 → 126.69 | 17.23 → 15.97 | 164.71 → 165.09 |
| Medium | [四会话四轮](multi4.csv) | 39.22 → 41.43 | 121.56 → 115.98 | 16.55 → 15.89 | 475.00 → 475.10 |
| Small | [单会话三轮](refine4.csv) | 40.82 → 42.81 | 34.40 → 32.49 | 4.23 → 3.89 | 94.79 → 94.77 |
| Small | [四会话四轮](multi4.csv) | 169.59 → 167.22 | 31.86 → 29.23 | 3.60 → 3.51 | 207.64 → 205.20 |
| Small | [四会话连续三轮](long4.csv) | 190.18 → 188.10 | 25.57 → 26.12 | 35.50 → 35.20 | 207.47 → 207.43 |

Medium 单会话第三轮 P95 从 142.12 上升至 187.19 毫秒。Small 四会话吞吐中位数分别下降 1.4% 和 1.1%，连续测试 P95 增加 2.2%。两款保留同一套实现，Small 的回退幅度在 5% 容限内，仍需在独占机器上确认尾延迟。

[其余六种格式](formats4.csv)另用四能效核各跑一轮，主要验证输出，不能和表中性能核数字直接比较。各格式内部两版本的逐行结果完全一致。[整页](eq4-pages.csv)两款 Safetensors 各测四页、53 个框，检测框及识别结果一致。八款路径通过预取消、取消后复用、空白、超宽、窄行和重放。后续增加空输入拒绝、输出哨兵和预热零分配测试，未重新计时。未覆盖其他架构或长时间线上并发。

## 复现

从本工作树根目录执行，$A 指向基线工作树，$m 和 $d 分别指向与第二轮相同的模型及语料目录。逻辑核 8 为单会话，0、2、4、6 为四会话，12–15 为格式检查。驱动启用分层编译。单独的 count.py 从源码生成插桩副本，不修改运行库源文件。

~~~powershell
$dir='benchmarks/OcrCpu/recognition/round2'
$r='benchmarks/OcrCpu/recognition/round4'
$env:DOTNET_PROCESSOR_COUNT=2
dotnet build "$A/$dir/Lines.csproj" -c Release -o artifacts/r4-original
dotnet build "$dir/Lines.csproj" -c Release -o artifacts/r4-refine
$pair=@($m,$d,'artifacts/r4-original/Lines.dll','artifacts/r4-refine/Lines.dll')
$s='pp-ocrv6-small-rec-safetensors'
$b='pp-ocrv6-medium-rec-safetensors'
$more=@('pp-ocrv6-small-rec-onnx','pp-ocrv6-small-rec-gguf-f16','pp-ocrv6-small-rec-gguf-f32')
$cases=$more+@($more -replace '-small-', '-medium-')
$all=@($s,$b)+$cases
python -B "$dir/run.py" @pair artifacts/refine4 $s $b --sessions 1 --rounds 3 --affinity 100
python -B "$dir/run.py" @pair artifacts/multi4 $b $s --sessions 4 --rounds 4 --affinity 55
python -B "$dir/run.py" @pair artifacts/long4 $s --mode steady --sessions 4 --rounds 3 --affinity 55
python -B "$dir/run.py" @pair artifacts/formats4 @cases --sessions 4 --rounds 1 --affinity F000
python -B "$dir/run.py" @pair artifacts/eq4-check @all --mode check --sessions 1 --rounds 1 --affinity 400
python -B "$dir/run.py" @pair artifacts/eq4-pages $s $b --mode pages --sessions 1 --rounds 1 --affinity 400
python -B "$dir/report.py" artifacts/refine4 artifacts/multi4 artifacts/long4 artifacts/formats4 artifacts/eq4-check artifacts/eq4-pages
python -B "$r/count.py" $m $d artifacts/count4
~~~
