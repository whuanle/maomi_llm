"""Run two independent complete greedy loops against one isolated upstream checkpoint."""
from common import (CORPUS, CORP_SHA, EOS, EXACT, LIMIT, OUT, REF, SOURCE, TOL, check, decode,
                    digest, identity, jsonload, language_map, load, lock, prompt, runtime, snapshot, write_json)
import json
import platform
import sys
import sacrebleu
import torch


def generation(limit):
    check(1 <= limit <= LIMIT, "max_new_tokens out of range")
    return dict(num_beams=1, do_sample=False, repetition_penalty=1.05, forced_eos_token_id=EOS,
                max_new_tokens=limit, use_cache=True)


def choose(logits, seen):
    check(logits.dtype == torch.float32 and bool(torch.isfinite(logits).all()), "Nonfinite or non-F32 logits")
    # Each distinct ID from the full formatted prompt and already emitted suffix is penalized once.
    scores = logits.clone()
    ids = torch.tensor(sorted(set(seen)), dtype=torch.int64)
    values = scores[ids]
    scores[ids] = torch.where(values < 0, values * 1.05, values / 1.05)
    return int(scores.argmax())


def predict(tok, model, names, text, src, target, limit=LIMIT):
    row = prompt(tok, names, text, src, target)
    ids = row["promptIds"].copy()
    n = len(ids)
    inputs = torch.tensor([ids])
    hf = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), **generation(limit))[0].tolist()
    cache = None
    forwarded = []
    for step in range(limit):
        result = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        forwarded.extend(inputs[0].tolist())
        check(int(cache.get_seq_length()) == len(forwarded), "Actual causal cache length")
        choice = choose(result.logits[0, -1], ids)
        forced = step + 1 == limit
        emitted = EOS if forced else choice
        ids.append(emitted)
        check(hf[:len(ids)] == ids, f"Manual/HF generation differs at generated step {step+1}")
        if emitted == EOS:
            break
        inputs = torch.tensor([[emitted]])
    check(ids == hf and forwarded == ids[:-1] and ids[-1] == EOS, "Incomplete generation or cache")
    return dict(**row, tokenIds=ids, generatedTokenIds=ids[n:], forwardIds=forwarded,
                inputCount=n, sourceTokenCount=len(row["sourceIds"]), generatedCount=len(ids)-n,
                cacheCount=int(cache.get_seq_length()), output=decode(tok, ids[n:]), forcedEosProcessorApplied=forced,
                lastUnforcedChoice=choice, hfGenerateExact=True)


def main():
    env = runtime()
    source_lock = lock()
    check(digest(CORPUS) == CORP_SHA, "Corpus changed")
    corpus = [json.loads(line) for line in CORPUS.read_bytes().splitlines()]
    check(len(corpus) == len({r["id"] for r in corpus}) == 56, "Unexpected corpus cardinality")
    with snapshot(SOURCE, source_lock["files"], OUT) as staged, torch.inference_mode():
        names = language_map(staged)
        tok, model, diagnostics = load(staged)
        original = jsonload(staged / "generation_config.json")
        check(original["repetition_penalty"] == model.generation_config.repetition_penalty == 1.05
              and original["do_sample"] and original["eos_token_id"] == model.generation_config.eos_token_id == EOS,
              "Source generation settings")
        write_json(REF / "environment.json", dict(**env, python=sys.version, executable=sys.executable,
                   platform=platform.platform(), sacrebleu=sacrebleu.__version__, loadingDiagnostics=diagnostics,
                   source=source_lock, originalGeneration=original, greedyOverrides=generation(LIMIT),
                   numericMaxAbs=TOL, exactCompleteSequence=EXACT, corpus=identity(CORPUS)))
        translations = []
        for number, original_row in enumerate(corpus, 1):
            prediction = predict(tok, model, names, original_row["source"], "en", "zh")
            translations.append(dict(original_row, **{k:v for k,v in prediction.items() if k != "source"}))
            print(number, original_row["id"], prediction["generatedCount"], flush=True)
        multi = []
        for target in ("en", "ja", "fr", "de"):
            multi.append(predict(tok, model, names, corpus[-1]["reference"], "zh", target))
            print("zh->" + target, multi[-1]["generatedCount"], flush=True)
        forced = predict(tok, model, names, "Hello, world!", "en", "zh", limit=1)
        check(forced["generatedTokenIds"] == [EOS] and forced["forcedEosProcessorApplied"], "Single-token forced EOS")
        scored = [r for r in translations if r["id"].startswith("flores200-devtest-")]
        boundary = [{"id": r["id"], "checks": {t: t in r["output"] for t in r["checks"]}}
                    for r in translations if r["checks"]]
        check(len(scored) == 48 and len(boundary) == 8, "Quality subset")
        def score(metric):
            result = metric.corpus_score([r["output"] for r in scored], [[r["reference"] for r in scored]])
            return {"score": result.score, "signature": str(metric.get_signature())}
        write_json(REF / "predictions.json", dict(translations=translations, multilingualParityOnly=multi,
                   corpus=identity(CORPUS), generation=generation(LIMIT), forcedEosLimitOne=forced,
                   sacreBLEU_zh_48=score(sacrebleu.metrics.BLEU(tokenize="zh")),
                   chrF_48=score(sacrebleu.metrics.CHRF(word_order=0)), boundaryChecks=boundary))


if __name__ == "__main__":
    main()
