"""Execute with the original interpreter -I -S -B. Failed attempts are immutable."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
import datetime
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
    require(not (OUT/"reference-v1").exists(),"Reference exists; preserve it")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = OUT/"attempts"/(stamp+"-"+uuid.uuid4().hex[:8])
    work.mkdir(parents=True)
    shutil.copytree(TOOLS,work/"tools")
    print("ATTEMPT",work,flush=True)
    dump(work/"command.json",dict(argv=[sys.executable,"-I","-S","-B",str(Path(__file__).resolve())],cwd=str(ROOT),started=stamp))
    try:
        row = source_lock()
        print("All ten originals, corpus and official client authenticated",flush=True)
        stage = work/"source"
        snapshot(row,stage)
        shutil.copyfile(RESEARCH/"index-client-source-v1/translate.py",stage/"official-client.py")
        runtime = work/"modern-runtime"
        # Owned dependency allowlist snapshot, including distribution metadata.
        expected_runtime = inventory(RESEARCH/"modern-runtime")
        shutil.copytree(RESEARCH/"modern-runtime",runtime)
        require(inventory(runtime) == expected_runtime,"Owned runtime snapshot")
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",CUDA_VISIBLE_DEVICES="",
                          OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
        def offline(event,args):
            if event in ("socket.connect","socket.connect_ex","socket.getaddrinfo","socket.gethostbyname","urllib.Request"):
                raise RuntimeError("Offline oracle blocks network: "+event)
        sys.addaudithook(offline)
        sys.path[:0] = [str(runtime),str(ENV/"Lib/site-packages")]
        roots = dict(runtime=runtime,venv_site=ENV/"Lib/site-packages",stdlib=Path(sys.base_prefix)/"Lib",
                     python_dlls=Path(sys.base_prefix)/"DLLs",tools=TOOLS,source=stage)
        trees = {}
        for key,p in roots.items():
            trees[key] = inventory(p,key == "stdlib")
            print("Prospectively pinned",key,len(trees[key]),flush=True)
        external = {Path(sys.executable),Path(sys.base_prefix)/"python.exe",ENV/"pyvenv.cfg",CATALOG,CORPUS}
        for root in (Path(sys.base_prefix),ENV):
            external.update(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".dll",".pyd",".py",".pyc",".zip",".pth","._pth"))
        # Pin possible system images prospectively, before third-party imports.
        external.update(p for p in (Path(os.environ["SystemRoot"])/"System32").glob("*.dll") if p.is_file())
        external.update(p for p in (Path(sys.base_prefix)/"Library").rglob("*") if p.is_file() and p.suffix.lower() in (".dll",".pyd"))
        external.update(Path(p) for p in images())
        receipt = dict(roots={k:str(v.resolve()) for k,v in roots.items()},trees=trees,
                       externalFiles={str(p.resolve()):identity(p) for p in sorted(external)},source=row,corpus=identity(CORPUS),
                       python=sys.version,chronology="All implementation trees, interpreter, stdlib and possible native images hashed before third-party import and any source forward. No network and no remote source code.")
        dump(work/"prospective-implementation.json",receipt)
        print("Prospective implementation receipt sealed",flush=True)
        import torch
        import transformers
        import tokenizers
        import tokenizers.tokenizers as native
        import sacrebleu
        import safetensors
        from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
        require((torch.__version__,transformers.__version__,tokenizers.__version__) == ("2.15.0+cpu","5.6.0","0.22.2"),"Dependency versions")
        require(identity(native.__file__)["sha256"] == "7acb83f5b89136597e0d14b788d82917bf2870df94575bf77e12731c4e49c4df","Tokenizers implementation")
        require(not modeling.is_fast_path_available,"Unexpected fast path")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        tok = AutoTokenizer.from_pretrained(stage,local_files_only=True,trust_remote_code=False)
        model,diagnostics = Qwen3_5ForConditionalGeneration.from_pretrained(stage,local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager",output_loading_info=True)
        model.eval()
        import reference
        import schema
        import codec
        client = client_namespace(stage/"official-client.py")
        candidate = work/"reference-v1"
        candidate.mkdir()
        schema.qualify(stage,model,diagnostics,candidate)
        observed = origins()
        attest(observed,receipt)
        receipt.update(actualBeforeFirstForwardOrigins=observed,torchConfig=torch.__config__.show(),torchVersion=str(torch.__version__),
                       transformers=transformers.__version__,tokenizers=tokenizers.__version__,sacrebleu=sacrebleu.__version__,
                       safetensors=safetensors.__version__,threads=2,interopThreads=1,matmulPrecision="highest")
        dump(work/"dependency-receipt.json",receipt)
        with torch.inference_mode():
            reference.build(candidate,stage,tok,model,modeling,client,receipt,work)
        final = origins()
        attest(final,receipt)
        dump(candidate/"actual-final-origins.json",final)
        for key,p in roots.items():
            require(inventory(p,key == "stdlib") == trees[key],"Implementation tree mutated "+key)
        for p,meta in receipt["externalFiles"].items():
            require(identity(p) == meta,"External implementation drift "+p)
        shutil.copyfile(work/"dependency-receipt.json",candidate/"dependency-receipt.json")
        shutil.copyfile(work/"prospective-implementation.json",candidate/"prospective-implementation.json")
        shutil.copyfile(work/"command.json",candidate/"command.json")
        files = {p.relative_to(candidate).as_posix():identity(p) for p in candidate.rglob("*") if p.is_file()}
        dump(candidate/"index.json",dict(schema="maomi-indextranslate-reference-v1",source=row,files=files,
             tools={p.name:identity(p) for p in TOOLS.iterdir() if p.is_file()},attempt=str(work),catalog=identity(CATALOG),corpus=identity(CORPUS),
             status="Source oracle only; source output never establishes native support; controller SPEC and QUALITY pending"))
        os.rename(candidate,OUT/"reference-v1")
        dump(work/"result.json",dict(exitCode=0,index=identity(OUT/"reference-v1/index.json")))
        print("REFERENCE PUBLISHED",json.dumps(identity(OUT/"reference-v1/index.json")),flush=True)
    except BaseException:
        dump(work/"failure.json",dict(traceback=traceback.format_exc(),exitCode=1))
        raise

if __name__ == "__main__":
    main()
