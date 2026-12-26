# PP-OCRv6 Small 行识别复测

相对 `1def772`，`846b11d` 将已有的 NCHW 1×1 投影用于通过权重校验的 Small 图。只在支持 FP32 FMA 的路径绑定 80 列、3/6/12 行且输入输出通道至少 96 的无偏置卷积。Medium 仍要求至少 256 通道。Small 与 Medium 都跳过 CTC 丢弃的空白类置信度计算。没有调整权重、标签、输入或非空白类分数定义。

## 四会话结果

i5-13600KF，Windows x64，.NET 11 Release，逻辑核 0、2、4、6。表内是每个指标的逐轮中位数。CPU 为整批进程时间，峰值为包含加载的工作集。每轮均独立进程，交替 AB 和 BA，先按会话预热十行，四个会话按行号轮转，整批共处理 176 行。连续测试在同一进程中重复这批数据十次。

| Small 格式与负载 | 轮数 | 行/秒 | P95 毫秒 | CPU 秒 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| [Safetensors，连续 1,760 行](steady3.csv) | 4 | 181.61 → 209.43 | 23.99 → 21.57 | 37.12 → 32.02 | 207.13 → 207.44 |
| [Safetensors，初测](main3.csv) | 5 | 159.37 → 188.39 | 31.24 → 24.66 | 4.14 → 3.45 | 209.52 → 207.63 |
| [Safetensors，追加](repeat3.csv) | 10 | 169.87 → 188.15 | 28.03 → 25.71 | 3.88 → 3.40 | 209.36 → 207.28 |
| [Safetensors，停止其他基准后](quiet3.csv) | 10 | 169.56 → 191.77 | 26.29 → 23.84 | 3.80 → 3.30 | 205.15 → 205.31 |
| [GGUF F16](multi3.csv) | 3 | 165.07 → 186.33 | 27.52 → 26.30 | 3.98 → 3.48 | 219.88 → 217.80 |
| [GGUF F32](multi3.csv) | 3 | 151.03 → 181.22 | 29.62 → 25.27 | 4.17 → 3.48 | 219.68 → 217.82 |
| [ONNX](multi3.csv) | 3 | 163.91 → 181.35 | 27.28 → 24.70 | 3.98 → 3.56 | 192.58 → 192.68 |

[合并每条请求的延迟](pooled.csv)后，连续测试每版 7,040 行，P95 为 24.37 → 21.48 毫秒，P99 为 29.65 → 26.15 毫秒，四轮分别都更快。计时段托管分配中位数两版均为 579,376 字节。追加短测两版均为 58,960 字节。

**短批负载有异常慢轮。** 初测和追加期间有其他核上的编译及模型任务。候选分别有一轮和两轮 P95 达到 58–79 毫秒，未剔除。合并全体请求后，初测 P95 为 32.59 → 37.08 毫秒，追加为 28.76 → 36.90 毫秒，后者总吞吐 164.67 → 163.95 行/秒。追加的最慢一轮 4 个任务在 1.97 秒里合计消耗 4.50 CPU 秒，未充分占用四核。无法单凭该数字判断停顿原因。在停止其他专项基准后按相同配置复测十轮，合并 P95 为 26.75 → 24.06 毫秒，P99 为 39.79 → 34.90 毫秒。保留优化，同时将并行负载下的尾延迟列为待查风险。

## 单会话与一致性

- [Small Safetensors](main3.csv) 五轮从 44.51 提高到 51.87 行/秒，P95 从 25.60 降至 22.14 毫秒。逻辑核 10 上另测[三种格式](formats3.csv)，各三轮，GGUF F16、F32、ONNX 吞吐分别提高 17.2%、10.6%、15.8%。逻辑核 8 的 [Medium Safetensors](medium3.csv) 三轮吞吐下降 2.1%，P95 增加 2.2%。
- [Small 四种格式](eq3-lines.csv)每种 176 行、1,035 字符，逐格式两版输出完全一致。165 行全对，12 个字符编辑，CER 1.1594%。Medium Safetensors 为 171 行全对，6 个编辑。连续测试逐次检查同一行文本和分数，使用相同语料，不能算作新增独立样本。
- [整页](eq3-pages.csv)用 Tiny 检测器加两款 Safetensors 识别器，各跑 4 页、53 个框，框与识别结果一致。八款 Small 和 Medium 路径通过预取消、取消后复用、超宽、空白、窄行和重放检查。内核测试补充 96、192、384、768 通道及不同位置的重复列。没有测 ARM、Linux 或持续服务延迟。

## 复现

输入沿用[第二轮语料与模型目录](../round2/README.md)。令 $A 为 1def772 工作树，$m 为模型目录，$d 为包含 rows.tsv 的数据目录。从当前工作树运行。连续测试用同一新版驱动加载各自的运行库。run.py 开启分层编译。目录每次使用新路径。

~~~powershell
$dir = 'benchmarks/OcrCpu/recognition/round2'
$r = 'benchmarks/OcrCpu/recognition/round3'
$env:DOTNET_PROCESSOR_COUNT = 2
dotnet build "$A/$dir/Lines.csproj" -c Release -o artifacts/a
dotnet build "$dir/Lines.csproj" -c Release -o artifacts/b
Copy-Item artifacts/b/Lines.dll artifacts/a/
$pair = @($m,$d,'artifacts/a/Lines.dll','artifacts/b/Lines.dll')
$small = 'pp-ocrv6-small-rec-safetensors'
$more = @('pp-ocrv6-small-rec-onnx','pp-ocrv6-small-rec-gguf-f16','pp-ocrv6-small-rec-gguf-f32')
$medium = 'pp-ocrv6-medium-rec-safetensors'
$all = @($small,$medium) + $more + @($more -replace '-small-', '-medium-')
python -B "$dir/run.py" @pair artifacts/main3 $small --sessions 4 1 --rounds 5
python -B "$dir/run.py" @pair artifacts/repeat3 $small --sessions 4 --rounds 10
python -B "$dir/run.py" @pair artifacts/steady3 $small --mode steady --sessions 4 --rounds 4
python -B "$dir/run.py" @pair artifacts/quiet3 $small --sessions 4 --rounds 10
python -B "$dir/run.py" @pair artifacts/multi3 @more --sessions 4
python -B "$dir/run.py" @pair artifacts/formats3 @more --sessions 1 --affinity 400
python -B "$dir/run.py" @pair artifacts/medium3 $medium --sessions 1 --affinity 100
python -B "$dir/run.py" @pair artifacts/eq3-check @all --mode check --rounds 1 --sessions 1
python -B "$dir/run.py" @pair artifacts/eq3-pages $small $medium --mode pages --rounds 1 --sessions 1
python -B "$dir/run.py" @pair artifacts/eq3-lines $small @more --rounds 1 --sessions 1
$sets = @('artifacts/main3','artifacts/repeat3','artifacts/steady3','artifacts/quiet3')
python -B "$dir/report.py" @sets artifacts/multi3 artifacts/formats3 artifacts/medium3 artifacts/eq3-check artifacts/eq3-pages artifacts/eq3-lines
python -B "$r/pool.py" @sets
~~~
