"""BEIR NFCorpus graded subset. Keep text, archive and vectors under a local lab root."""
from base64 import b64encode
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
import numpy as np

lab = Path(sys.argv[1]).resolve()
work = lab / "nfc-graded"
weights = lab / "models/minilm-l6-v2/model.safetensors"
archive = work / "nfcorpus.zip"
here = Path(__file__).parent
def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def key(name):
    return sha256(("1226:" + name).encode()).digest()

def dump(name, rows):
    with (here / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def prepare():
    assert digest(weights) == "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
    assert digest(archive) == "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b"
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return {r["_id"]: r for r in map(json.loads, z.read("nfcorpus/" + name + ".jsonl").splitlines())}
        queries = read("queries")
        corpus = read("corpus")
        rel = {}
        for x in csv.DictReader(io.StringIO(z.read("nfcorpus/qrels/test.tsv").decode()), delimiter="\t"):
            labels = rel.setdefault(x["query-id"], {})
            assert x["corpus-id"] not in labels
            labels[x["corpus-id"]] = int(x["score"])
    assert (len(rel), len(corpus)) == (323, 3633)
    # Include unjudged candidates as well as all judged passages, without cutting qrels.
    choices = sorted((q for q in rel if 2 <= len(rel[q]) <= 24),
                     key=lambda q: (-len(set(rel[q].values())), key(q)))
    ids, seen = [], set()
    for q in choices:
        if queries[q]["text"] not in seen:
            seen.add(queries[q]["text"])
            ids.append(q)
        if len(ids) == 100:
            break
    available = {d for q in ids for d in rel[q]}
    selected = sorted(available | set(sorted(set(corpus) - available, key=key)[:1000-len(available)]))
    assert len(selected) == 1000 and len(ids) == 100 and len(available) == 849
    texts = [(d, (corpus[d]["title"] + " " + corpus[d]["text"]).strip()) for d in selected]
    texts += [(q, queries[q]["text"]) for q in ids]
    assert len({t for _, t in texts[:1000]}) == 994  # Preserve distinct source IDs and judgments for duplicate texts.
    dump("qrels.csv", [dict(query=q, document=d, grade=rel[q][d]) for q in ids for d in sorted(rel[q])])
    dump("rows.csv", [dict(row=i, id=k, role="doc" if i < 1000 else "query",
                           sha256=sha256(s.encode()).hexdigest()) for i, (k, s) in enumerate(texts)])
    warmups = [("warm", x["text"]) for x in json.loads((lab / "warm-en.json").read_bytes()).values()]
    p = work / "input.tsv"
    p.write_bytes(b"".join(k.encode() + b"\t" + b64encode(s.encode()) + b"\n" for k, s in warmups + texts))
    print("docs", len(selected), "queries", len(ids), "judged", len(available), "mixed", sum(len(set(rel[q].values())) == 2 for q in ids), flush=True)
    return p

def run():
    p = prepare()
    for version in ("base", "fast"):
        dest = work / version / "nfc"
        dll = dest.parent / "Embedding.Cpu.dll"
        command = ["dotnet", dll, "minilm-l6-v2", weights, p, "1", "1", dest, "100"]
        if version == "fast":
            command.append("packed")
        print("Running", version, flush=True)
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
        (here / (version + ".time")).write_bytes(result.stdout)
        shutil.copyfile(dest.with_suffix(".csv"), here / (version + ".csv"))

def load_csv(stem):
    with (here / (stem + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def score():
    rows = load_csv("rows")
    docs = [x["id"] for x in rows[:1000]]
    queries = [x["id"] for x in rows[1000:]]
    assert len(queries) == len(set(queries)) == 100 and sorted(set(docs)) == docs
    qi, di = ({key: i for i, key in enumerate(ids)} for ids in [queries, docs])
    labels = np.zeros((len(queries), len(docs)), dtype=int)
    for x in load_csv("qrels"):
        labels[qi[x["query"]], di[x["document"]]] = int(x["grade"])
    grades = Counter(map(int, labels[labels > 0]))
    assert grades == {1:886,2:171} and ((labels > 0).sum(axis=1) >= 2).all()
    def vectors(version):
        logs = load_csv(version)
        assert [x["key"] for x in logs] == docs + queries
        assert all(int(x["dim"]) == 384 for x in logs)
        vectors = np.fromfile(work / version / "nfc.bin", "<f4").reshape(len(rows), 384).astype(np.float64)
        assert np.isfinite(vectors).all()
        return logs, vectors

    before, u = vectors("base")
    after, v = vectors("fast")
    assert all((a["tokens"],a["truncated"]) == (b["tokens"],b["truncated"]) for a,b in zip(before,after))
    norms = [np.linalg.norm(matrix, axis=1) for matrix in (u,v)]
    assert all((n > 0).all() for n in norms)
    normerr = max(np.abs(n - 1).max() for n in norms)
    err = np.abs(u-v)
    u /= norms[0][:,None]
    v /= norms[1][:,None]
    cos = np.sum(u*v, axis=1)
    numeric = [dict(id=row["id"], role=row["role"], tokens=before[i]["tokens"], truncated=before[i]["truncated"],
                    max_abs=err[i].max(), mae=err[i].mean(), cosine=cos[i], old_norm=norms[0][i], new_norm=norms[1][i])
               for i,row in enumerate(rows)]
    dump("vectors.csv",numeric)
    accepted = bool(normerr <= 1e-4 and err.max() <= 1e-4 and cos.min() >= .99999)
    assets = [archive, weights, work / "input.tsv", here / "rows.csv", here / "qrels.csv", here.parent / "Program.cs",
              here / "Graded.csproj", here / "graded.py", here / "run.ps1"]
    for version in ("base", "fast"):
        assets.extend(work/version/p for p in ("Embedding.Cpu.dll", "Maomi.LLM.Runtime.dll",
                                               "Maomi.LLM.Runtime.Embedding.MiniLM.dll", "nfc.bin"))
    dump("hashes.csv", [dict(file=f"{p.parent.name}/{p.name}", sha256=digest(p), bytes=p.stat().st_size)
                        for p in assets])
    print("grades", dict(grades), "maxAbs", err.max(), "minCos", cos.min(), "maxNormError", normerr)
    samples = []
    output = []
    mixed = np.where((np.arange(1000)%2==1)[:,None], v[:1000], u[:1000])
    metrics = ["r1","r5","r10","mrr10","ndcg10","linear_ndcg10","overlap10","changed","margin","margin10"]
    for pair, q, d in [("OO",u[1000:],u[:1000]), ("NO",v[1000:],u[:1000]), ("ON",u[1000:],v[:1000]),
                       ("NN",v[1000:],v[:1000]), ("NM",v[1000:],mixed)]:
        similarity = q @ d.T
        ranking = np.argsort(-similarity,kind="stable")[:,:11]
        if pair == "OO":
            original = ranking.copy()
        for i, query in enumerate(queries):
            rel = labels[i]
            top = ranking[i,:10]
            found = rel[top]
            ideal = np.sort(rel)[::-1][:10]
            denom = np.log2(np.arange(2,12))
            positive = np.count_nonzero(rel)
            best = np.flatnonzero(found)
            scores = similarity[i, top]
            truncated = [before[j]["truncated"] == "True" for j in np.flatnonzero(rel)]
            tokens = int(before[1000+i]["tokens"])
            samples.append(dict(pair=pair, query=query, positives=positive,
                mixed_grade=int((rel==1).any() and (rel==2).any()),
                truncated_gold=int(any(truncated)), all_gold_truncated=int(all(truncated)),
                tokens=tokens, query_le8=int(tokens<=8), query_gt8=int(tokens>8),
                r1=np.count_nonzero(found[:1])/positive,
                r5=np.count_nonzero(found[:5])/positive,
                r10=np.count_nonzero(found)/positive, mrr10=1/(best[0]+1) if best.size else 0,
                ndcg10=np.sum((2.**found-1)/denom)/np.sum((2.**ideal-1)/denom),
                linear_ndcg10=np.sum(found/denom)/np.sum(ideal/denom),
                overlap10=len(set(top)&set(original[i,:10]))/10,
                changed=int(top[0]!=original[i,0]), margin=scores[0]-scores[1],
                margin10=scores[9]-similarity[i,ranking[i,10]], eleventh=docs[ranking[i,10]],
                scores=" ".join(map(str,scores)), order=" ".join(docs[x] for x in top)))
        for group in ["all","mixed_grade","truncated_gold","all_gold_truncated","query_le8","query_gt8"]:
            subset = [s for s in samples if s["pair"] == pair and (group == "all" or s[group])]
            assert subset and (group != "mixed_grade" or len(subset) == 53)
            summary = dict(pair=pair, group=group, queries=len(subset))
            summary.update({m:float(np.mean([s[m] for s in subset])) for m in metrics})
            baseline = next((x for x in output if x["group"]==group),summary)
            delta = min(summary[m] - baseline[m] for m in metrics[:6])
            summary["worst_metric_delta"] = delta
            output.append(summary)
            if delta < -.0100000001:
                accepted = False
    dump("queries.csv",samples)
    dump("summary.csv",output)
    print("quality gate", accepted)
    if not accepted:
        raise RuntimeError("Numeric or retrieval gate failed. Inspect the saved records.")

if __name__ == "__main__":
    if "--score" not in sys.argv:
        run()
    score()
