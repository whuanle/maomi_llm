# OCR CPU 实验进度 · 2026-12-22

独立工作树 `F:\workspace\maomi_llm_ocr_cpu`，起点 47ab2cc 加主工作树 388 个变更文件项。文件摘要在 `artifacts/ocr-cpu/inherited.json`。不提交、不推送、不发包、不部署。原有修改同在 diff 中，不能把整个工作树当作本次补丁。

## 已复测的阶段

1. `base` 和 `base-net` 是继承版本。诊断见 `diag-crop`、`diag-pixels` 及 `diag-r2r-*`，初期诊断含预热。恢复正常 JIT 的向量指数后，95 行单核耗时下降；单独保留开关影响。主测两侧均用 `DOTNET_ReadyToRun=0`、`DOTNET_TieredCompilation=0`。
2. `fusion` 将 v4 FP32 NHWC 的七节点激活按原运算次序融合。调优集 4 核吞吐从 211.99 至 281.07 行/秒。`compact` 在最后一次读取的 1×1 卷积前逐位验证相邻 HWC 像素，原地压紧，逆序回填。调优集 302.21 行/秒。各跑三次，数据在 `tune`。48、96、192 像素分块复测见 `tile`，收益与波动接近，保留原分块。
3. 留出集见 `results`、`one`、`all`、`ref`、`numerics`、`aligned-test`。四核同像素裁剪识别从 233.11 提升至 352.55 行/秒，整页从 6.59 提升至 10.38 页/秒。主集 100 页共 2953 框，框、顺序、文本、置信度相同。外部同包装器首选 ORT 与 OV。95 行的完整 25,175,000 个概率值在 C# 新旧构建中逐位相同。独立 SROIE 100 页检测 F1 66.49%，1,000 行 CER 33.99%。主集包含 40 页生成控制和 23 页统一等比缩放，具体许可和分组见 [数据说明](data/README.md)。
4. `sweep` 是 v3、v5、v6 Tiny 的独立试点。共享 PaddleCtc 家族层提供同一等价变换，每个固定模型包显式选通，其他图默认关闭。未改通用 Runtime。v6 检测另有终端 Sigmoid 消费实验，须独立复核。
5. [生产 Web 检测](http/README.md)单模型互斥时由忙拒绝改成有界排队。整页并发用单独的本机 Kestrel 测试宿主，不能把它的能力写为线上接口。

## 可复算入口

在工作树根目录执行 `python benchmarks/OcrCpu/acceptance.py`、`python benchmarks/OcrCpu/reference/score.py`。HTTP 见 `service.py`，单进程矩阵见 `matrix.py`，外部纯网络和同包装器分别见 `reference_matrix.py` 与 `host_matrix.py`。原始清单、模型、诊断和逐请求记录在 `artifacts/ocr-cpu`。复测需要独立输出目录和当前模型哈希。

## 最终阶段

6. v6 Tiny 终端 Sigmoid 的全背景向量剪枝保留。ReadyToRun 开启时单核 20.98→24.64 页/s，关闭后 24.84→24.98。完整概率仍执行原网络。v3 英中、v5 Mobile 和 v6 Tiny 分别提升约 12.5%、9.0%、7.7%、5.3%。多型号和调优版本复核见 trials.csv、families.csv、variance.csv。
7. 独立测量 14 个空间 1×1 卷积，压紧少做 22.06% MAC。尝试 v4 通道门控 double 权重预展开与激活后回填。1,000 行三轮配对 354.44→365.13 行/s，合并到 v4 显式 FP32，常驻预算增加 1.14 MiB。完整 25,175,000 个概率与旧 FP32 逐位相同。严格路径三轮 164.46→164.35 无收益。保留默认 Load。
8. 最终 A/ship-test、A/ship-one。四核裁剪 232.14→363.26 行/s，单核 58.16→89.25 行/s。整页四核新旧 11.28 / 6.86 页/s。ORT、OV 增补 4×1 后为 6.98 / 9.78。纯识别网络 340.06，对照 OV 341.08。检测网络仍落后。详见 README.md。
9. HTTP 8 路整页 7.20→11.58 页/s，P95 2174→1269 ms。ORT 7.32、OV 10.27。第一次 ORT 附带事件记录，改用 reference/Engines.cs 重新构建两侧，正式用 final-ort-clean 和 final-ov-clean。1,200 页 103.19 秒全部通过，峰值 796.71 MiB。过载、取消与恢复通过。分桶加批量领取和像素预算在固定画布调优集变慢，保留选项。线上 Web 路由只改 PP-OCR 许可。
10. 最终工程记录在 A/validation/check2，旧版在 check1。站点独立内容库 04-ocr.md 与 12 张 SVG、9 份数据，离线站点 37 项测试通过。报告附逐轮脚本。复算使用 README 最后一个命令块，干净复测用 replay.py --name 新名称。继续优化先测 64→16 检测卷积与缓存带宽、超宽行独立质量实验。未得到全局上限证据。


11. 最终 check2 全部通过，322 项单测、8 组集成、112 份构建、14 包、60 项独立加载检查，98 条验证命令零失败。replay.py --name reproducibility --quick 已从源重建并比对。probe.ps1 记录独立 FMA、打包卷积及四档复制带宽。14 层空间点卷积在预展开前的诊断中达到独立 FMA 有效速率的约 88%。下一轮应分别跟踪检测端与超宽行精度。

