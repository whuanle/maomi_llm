import argparse,json,re,statistics
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);r=ap.parse_args().root.resolve()
repo=Path(__file__).resolve().parents[2];m=json.loads((r/'qualified-artifacts.json').read_text('utf8'))
for s in m['stages']:
 for log in s['logs']:
  if log['status']!='passed':raise RuntimeError('Incomplete: '+s['stage']+' '+log['path'])
if len(m['stages'])!=10:raise RuntimeError('Missing stage')
read=lambda n:(r/n).read_text(encoding='utf-8-sig')
def count(f,s):
 return int(re.findall(r'^PASS (\d+) community decision checks',read('package9-'+f+'-'+s+'.log'),re.M)[0])
out='\n## 最终实际验收\n\n全部使用交付版实际二进制；七个 suite 覆盖集合等于 all，分进程输出目录隔离。包消费者仅PackageReference，无friend身份和ProjectReference。\n\n| 验收 | Release JIT | Windows x64 AVX2 AOT |\n|---|---:|---:|\n| Core独立回归（保留原186，新增5） | 191/191 | 191/191 |\n'
for suite,label in [('tokenizer','分词/HF decode/错误输入'),('native','Verdict/Watt各61独立原始权重请求'),('edges','391-token local window、marker/裁剪/复用'),('facades','真实命名Choose/Score'),('resources','并发、Busy、归属、取消/超时/异常、关闭/归零'),('v5','JevOS v5完整161案例及hidden'),('extended','JSON/chunk、504/505、512/513/1024三题/8192、双容器')]:
 out+='| '+label+' | '+str(count('jit',suite))+' | '+str(count('aot',suite))+' |\n'
out+='| 原有CLI回归 | 54/54 | 54/54 |\n| 新决策CLI（四profile及取消/超时/拒绝/NUL） | 21 | 21 |\n| v4包消费者独立19-token/tokenizer/归零probe | 通过 | 通过 |\n| 三模型生产包first+3warm和独立概率/归零 | 通过 | 通过 |\n'
out+='\nbasic9-lane.log 实际通过无模型回归并明确 SKIP real-model；real-lane-final-missing/lane-result.json 为预期失败的负向预检，逐项报告三个缺少参考。真实模型资格来自上表实际执行的包消费者矩阵，不把缺模型或缺参考当通过。远程 CI 未触发。\n'
out+='\n原阈值未放宽：logits≤.01，P≤.002，hidden≤.003且cosine≥.99999，JevOS embedding≤1e-6。新独立参考在reference-v4，含3026条HF decode、14个JSON/长文/504与505边界state，以及Watt512/513/1024三题(Choose/Noul/Score)/8192；来自原始权重和固定上游协议，未读取C#预测。额外两个上游文件匹配固定Git tree blob。原模型、旧oracle、通知原文未改写。\n'
out+='\nindependent-reference-v4-manifest.json 绑定最终生成器、固定上游文件及 reference-v4 的全部 JSON；生成时再次核对上游 Git blob 与已记录的源码 SHA。旧 independent-reference-manifest.json 保留原阶段含义。qualified-artifacts.json 的 referenceProvenance 另绑定最终清单及生成脚本。\n'
out+='\n### 资产与实际产物SHA256\n\n| 原始/派生模型 | 字节数 | SHA256 |\n|---|---:|---|\n'
for x in m['assets']:out+=f'| {x["path"]} | {x["bytes"]} | {x["sha256"]} |\n'
out+='\n| 最终包 | nupkg SHA256 | 包内DLL SHA256 |\n|---|---|---|\n'
for x in m['packages']:out+=f'| {Path(x["path"]).name} | {x["sha256"]} | {x["dllSha256"]} |\n'
out+='\n| 实际运行阶段 | 实际DLL/EXE SHA256 |\n|---|---|\n'
for s in m['stages']:out+=f'| {s["stage"]} | {s["binary"]["sha256"]} |\n'
out+=f'\n{m["bindingCount"]}项builder/消费者DLL逐项相等，恢复archive与feed另逐项相等。compiled-source-binding.json校验DLL/PDB GUID及源文档checksum，440项匹配、drift=0（含重复引用产物）。完整路径、字节数、源码、独立参考和日志摘要见qualified-artifacts.json。每项资格绑定实际二进制，不把另一目录JIT DLL摘要当native EXE，也不继承历史报告。\n'
out+='\n### 性能与分配\n\n| 模型/包入口 | load ms | first ms | warm中位数[min,max] ms | first managed B | warm managed B[min,max] | 最大采样RSS MiB |\n|---|---:|---:|---|---:|---|---:|\n'
for f in ['jit','aot']:
 for x in json.loads(read('benchmark9-'+f+'.json'))['models']:
  first=x['runs'][0];warm=x['runs'][1:];ts=[a['elapsedMs'] for a in warm];alloc=[a['managedAllocatedBytes'] for a in warm]
  out+=f'| {x["model"]} {f.upper()} | {x["loadMs"]:.2f} | {first["elapsedMs"]:.2f} | {statistics.median(ts):.2f}[{min(ts):.2f},{max(ts):.2f}] | {first["managedAllocatedBytes"]} | [{min(alloc)},{max(alloc)}] | {max(a["workingSetBytes"] for a in x["runs"])/1048576:.1f} |\n'
out+='\n| 长输入入口 | tokens | workspace B | ms | managed allocation B | 完成后controlled B | 采样RSS B |\n|---|---:|---:|---:|---:|---:|---:|\n'
pattern=r'WATT EXT native=(True|False) watt-(\d+): tokens=(\d+), workspace=(\d+), ms=([\d.]+), allocated=(\d+), controlled=(\d+), RSS=(\d+)'
for f in ['jit','aot']:
 rows=re.findall(pattern,read('package9-'+f+'-extended.log'))
 if len(rows)!=8:raise RuntimeError('Missing long resource rows')
 for native,_,tokens,workspace,ms,allocated,controlled,rss in rows:
  origin='原始BF16' if native=='True' else 'F32 GGUF'
  out+=f'| {f.upper()} {origin} | {tokens} | {workspace} | {ms} | {allocated} | {controlled} | {rss} |\n'
out+='\n共享i5-13600KF（14物理核/20逻辑处理器）、约64GiB Windows主机。host-load/process-load快照、reference-environment.txt、dotnet-info.txt记录现场。其他模型/ILC/CPU工作有重叠；仅3个warm样本，不能宣称稳定提速、隔离吞吐、P95容量或AOT必然更快。模型神经工作量也不同。\n\nmanaged allocation为进程全线程累计增量，不是峰值/RSS；长输入controlled为完成后值（含可复用arena），执行中还需operation额度；输入上界布局可大于tokens乘最小行宽。映射页、JIT/AOT、tokenizer和调用方结果也影响RSS。归零指Core账本，不是操作系统RSS=0。\n'
out+='\n### 完成边界\n\n本轮集中整合、资源准入、共享attention/错误元数据、Verdict JSON/chunk、Watt8192、固定原始safetensors/BF16、可选全文件SHA、JIT/AOT及全新缓存包消费与文档均已落实并按表实跑。JSON深度/字节/有限浮点约束、option512门槛、固定checkpoint范围保持明确。未引入跨请求缓存或假KV。\n\n完整类型化图、统一准备和图解释执行仍未完成，按要求不纳入本轮重写。无远程CI、Linux/ARM、任意checkpoint、隔离容量或长时服务资格；operation/attention primitive不是完整图迁移。未发布远程包。\n'
doc=repo/'docs/models/community-decision-integration-2026-12-09.md'
prefix=doc.read_text('utf8').split('## 本轮验收记录')[0].split('## 实际命令、版本与修复记录')[0].split('## 最终实际验收')[0]
prefix=prefix.replace('0.2.0-alpha.20261209.1a259a1.8',m['version'])
extra=(r/'execution-notes.md').read_text('utf8')
doc.write_text(prefix+extra+out,encoding='utf8')
(r/'REPORT.md').write_text('# 集中整合交付证据\n\n版本：'+m['version']+'\n\n[完整报告：实现、命令、结果、修复、SHA、测量限制](../../../docs/models/community-decision-integration-2026-12-09.md)。\n\nqualified-artifacts.json绑定实际包、DLL、EXE、源码、参考与日志；compiled-source-binding.json核对DLL/PDB/源；delivery-v9-packages/manifest.json为最终6包清单。开发产物保留各自阶段，不混用资格。\n',encoding='utf8')
print('FINAL REPORT COMPLETE',doc)
