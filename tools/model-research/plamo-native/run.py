"""Run once under pinned Python -I -S -B; each failure is preserved in a unique attempt."""
if not __debug__:
    raise RuntimeError("PLaMo qualification rejects optimized Python before task I/O")
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import uuid

if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    raise RuntimeError("Use -I -S -B")
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    require(Path.cwd().resolve() == ROOT,"Run in repository root")
    require(not (OUT/"reference-v1").exists(),"Frozen reference already exists; append a new revision")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = OUT/"attempts"/(stamp+"-"+uuid.uuid4().hex[:8])
    work.mkdir(parents=True)
    shutil.copytree(TOOLS,work/"tools")
    print("ATTEMPT",work,flush=True)
    dump(work/"command.json",dict(argv=[sys.executable,"-I","-S","-B",str(Path(__file__).resolve())],cwd=str(ROOT),started=stamp))
    try:
        row = source_lock()
        print("All 13 originals and immutable corpus verified before copying/imports",flush=True)
        stage = work/"source"
        snapshot(row,stage)
        prep = RESEARCH/"plamo-dependencies-v1"
        require(identity(prep/"preparation-lock.json")["sha256"] == PREP_SHA,"Preparation lock changed")
        expected = json.loads((prep/"preparation-lock.json").read_bytes())["files"]
        require(inventory(prep/"runtime") == expected,"Preparation runtime changed")
        overlay = work/"runtime"
        shutil.copytree(prep/"runtime",overlay)
        require(inventory(overlay) == expected,"Private overlay copy differs")
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",CUDA_VISIBLE_DEVICES="",
                          OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",NUMBA_NUM_THREADS="2",NUMBA_CACHE_DIR=str(work/"numba-cache"))
        sys.path[:0] = [str(overlay),str(ENV/"Lib/site-packages")]
        roots = {"overlay":overlay,"venv-site":ENV/"Lib/site-packages","stdlib":Path(sys.base_prefix)/"Lib",
                 "python-dlls":Path(sys.base_prefix)/"DLLs","tools":TOOLS,"source":stage}
        trees = {}
        for key,p in roots.items():
            trees[key] = inventory(p,key == "stdlib")
            print("Prospectively pinned",key,len(trees[key]),flush=True)
        external = {Path(sys.executable),Path(sys.base_prefix)/"python.exe",ENV/"pyvenv.cfg"}
        for root in (Path(sys.base_prefix),ENV):
            external.update(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".dll",".pyd",".py",".pyc",".zip",".pth","._pth"))
        receipt = dict(roots={k:str(p.resolve()) for k,p in roots.items()},trees=trees,
                       externalFiles={str(p.resolve()):identity(p) for p in external},python=sys.version,
                       source=row,corpus=identity(CORPUS),preparationLock=identity(prep/"preparation-lock.json"),
                       chronology="Whole implementation inventories captured before third-party/custom imports; loaded native image inventory is captured after warmup and before reference output generation.")
        dump(work/"prospective-implementation.json",receipt)
        import torch
        import transformers
        import numba
        import numpy
        import sacrebleu
        import safetensors
        require((torch.__version__,transformers.__version__,numba.__version__,numpy.__version__) ==
                ("2.15.0+cpu","4.57.1","0.68.1","2.5.5"),"Dependency version drift")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        modeling,tokenization = load_modules(stage)
        cls = getattr(tokenization,json.loads((stage/"tokenizer_config.json").read_bytes())["tokenizer_class"])
        tok = cls.from_pretrained(stage,local_files_only=True)
        config = modeling.Plamo3Config.from_pretrained(stage,local_files_only=True)
        model,diagnostics = modeling.Plamo3ForCausalLM.from_pretrained(stage,config=config,local_files_only=True,
                    dtype=torch.float32,attn_implementation="eager",output_loading_info=True)
        require(not any(diagnostics.values()),"Unexpected loading diagnostics "+str(diagnostics))
        require(len(list(model.named_parameters())) == 163 and sum(p.numel() for p in model.parameters()) == 890344960,"Neural schema")
        require(all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters()),"Oracle precision")
        require(model.lm_head.weight is not model.model.embed_tokens.weight,"Untied output head")
        model.eval()
        import reference
        names = languages(stage)
        with torch.inference_mode():
            reference.predict(tok,model,names,"Hello, world!",limit=2)
            for metric in (sacrebleu.metrics.BLEU(tokenize="zh"),sacrebleu.metrics.CHRF(word_order=0)):
                metric.corpus_score(["测试。"],[["测试。"]])
        observed = origins()
        receipt["externalFiles"].update({p:identity(Path(p)) for p in observed["images"]})
        attest(observed,receipt)
        receipt.update(actualWarmupOrigins=observed,torchConfig=torch.__config__.show(),torchVersion=str(torch.__version__),
                       transformers=transformers.__version__,numba=numba.__version__,numpy=numpy.__version__,
                       sacrebleu=sacrebleu.__version__,safetensors=safetensors.__version__,threads=2,interopThreads=1,
                       matmulPrecision="highest",loadingDiagnostics={k:sorted(v) for k,v in diagnostics.items()})
        dump(work/"dependency-receipt.json",receipt)
        candidate = work/"reference-v1"
        candidate.mkdir()
        with torch.inference_mode():
            reference.build(candidate,stage,tok,model,modeling,tokenization,names,receipt,work)
        final_origins = origins()
        attest(final_origins,receipt)
        dump(candidate/"actual-final-origins.json",final_origins)
        # Recheck loaded implementations and every entire dependency tree before publication.
        for key,p in roots.items():
            require(inventory(p,key == "stdlib") == trees[key],"Dependency mutated during qualification: "+key)
        for p,meta in receipt["externalFiles"].items():
            require(identity(Path(p)) == meta,"Loaded image changed")
        shutil.copyfile(work/"dependency-receipt.json",candidate/"dependency-receipt.json")
        shutil.copyfile(work/"command.json",candidate/"command.json")
        files = {p.relative_to(candidate).as_posix():identity(p) for p in candidate.rglob("*") if p.is_file()}
        dump(candidate/"index.json",dict(schema="maomi-plamo-reference-v1",source=row,files=files,
                    tools={p.name:identity(p) for p in TOOLS.iterdir() if p.is_file()},attempt=str(work),
                    corpus=identity(CORPUS),status="Independent source reference; native implementation not started; controller reviews pending"))
        os.rename(candidate,OUT/"reference-v1")
        dump(work/"result.json",dict(exitCode=0,index=identity(OUT/"reference-v1/index.json")))
        print("REFERENCE PUBLISHED",json.dumps(identity(OUT/"reference-v1/index.json")),flush=True)
    except BaseException:
        dump(work/"failure.json",dict(traceback=traceback.format_exc(),exitCode=1))
        raise

if __name__ == "__main__":
    main()
