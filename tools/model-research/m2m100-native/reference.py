"""Generate independent F32 outputs with the pinned original Hugging Face checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
import platform
import sys

from common import (CORPUS, REF, PROFILES, check, checked_source, digest, fix_cpu, load_model,
                    select_languages, specials, tokenizer_pair, write_bytes, write_json)
import sacrebleu
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2
import torch
import transformers

LIMIT = 160
GATE = 0.003


def generation(tok, profile, target):
    return dict(num_beams=1, do_sample=False, max_new_tokens=LIMIT, forced_eos_token_id=2,
                forced_bos_token_id=None if profile == "small100" else tok.get_lang_id(target),
                use_cache=True, early_stopping=False)


def token_row(tok, profile, text, source="en", target="zh"):
    select_languages(tok, profile, source, target)
    pieces = tok.tokenize(text)
    result = tok(text, add_special_tokens=True)
    prefix = tok.get_lang_id(target if profile == "small100" else source)
    check(result["input_ids"] == [prefix, *tok.convert_tokens_to_ids(pieces), 2], "Unexpected input formatting")
    return dict(text=text, source_language=source, target_language=target,
                normalized=tok.sp_model.normalize(text), sp_pieces=tok.sp_model.encode(text, out_type=str),
                pieces=pieces, input_ids=result["input_ids"], attention_mask=result["attention_mask"])


def extract_sp(directory):
    path = directory / "sentencepiece.bpe.model"
    proto = sentencepiece_model_pb2.ModelProto.FromString(path.read_bytes())
    trainer = proto.trainer_spec
    normalizer = proto.normalizer_spec
    types = Counter(p.type for p in proto.pieces)
    check(trainer.ModelType.Name(trainer.model_type) == "BPE", "Unexpected segmentation")
    write_bytes(REF / "sentencepiece/normalizer.charsmap.bin", normalizer.precompiled_charsmap)
    write_json(REF / "sentencepiece/profile.json", {
        "source_sha256": digest(path), "model_type": trainer.ModelType.Name(trainer.model_type),
        "vocab_size": trainer.vocab_size, "piece_count": len(proto.pieces), "type_counts": dict(types),
        "unk_id": trainer.unk_id, "unk_piece": trainer.unk_piece, "unk_surface": trainer.unk_surface,
        "bos_id": trainer.bos_id, "eos_id": trainer.eos_id, "pad_id": trainer.pad_id,
        "byte_fallback": trainer.byte_fallback, "treat_whitespace_as_suffix": trainer.treat_whitespace_as_suffix,
        "normalizer": {"name": normalizer.name, "add_dummy_prefix": normalizer.add_dummy_prefix,
                       "remove_extra_whitespaces": normalizer.remove_extra_whitespaces, "escape_whitespaces": normalizer.escape_whitespaces,
                       "charsmap_bytes": len(normalizer.precompiled_charsmap),
                       "charsmap_sha256": hashlib.sha256(normalizer.precompiled_charsmap).hexdigest()},
    })
    # Indexed array in SentencePiece id order, with model ids available via original vocab.json.
    write_json(REF / "sentencepiece/pieces.json", [[p.piece, p.score, p.type] for p in proto.pieces])


def tokenizer_fixtures(out, tok, stock, profile, gold):
    probes = [g["text"] for g in gold] + ["Hello, world!", "<s><pad></s><unk>__zh____en__",
        "A<unk>B", "🙂<unk>🦙", "__unknown__ __en__x", "\t__en__\n", "Ａ__zh__Ｂ", "𠀀  e\u0301"]
    cases = []
    for text in dict.fromkeys(probes):
        row = token_row(tok, profile, text)
        stock.src_lang = "zh" if profile == "small100" else "en"
        stock_ids = stock(text)["input_ids"]
        if stock_ids != row["input_ids"]:
            row["stock_hf_with_same_prefix_ids"] = stock_ids
        cases.append(row)
    check(all(("stock_hf_with_same_prefix_ids" not in r or "<unk>" in r["text"]) for r in cases),
          "Unexpected SMALL tokenizer drift")
    decode_sets = [[i] for i in [0, 1, 2, 3, 128004, 128102, 128104, 128110, 128111]]
    decode_sets += [[58, key, 92] for key in [0, 1, 2, 3, 128022, 128104, 128111]]
    decode_cases = [{"ids": ids, "skip_special_tokens": True,
                     "text": tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)} for ids in decode_sets]
    write_json(out / "tokenizer-golden.json", {
        "profile": profile, "specials": specials(profile, tok), "cases": cases, "decode_cases": decode_cases,
        "normalized_semantics": "Whole-string raw SentencePiece normalization; Hugging Face splits literal special strings before normalizing each ordinary segment.",
        "invalid_input": {"unsupported_language": {"value": "zz", "error": "KeyError"}, "null_text": {"error": "ValueError"}},
    })
    for call, expected in [(lambda: tok.get_lang_id("zz"), KeyError), (lambda: tok(None), ValueError)]:
        try:
            call()
        except expected:
            continue
        raise ValueError("Boundary error not raised")


def tensor_file(out, key, tensor):
    array = tensor.detach().cpu().float().contiguous().numpy()
    path = out / (key + ".f32")
    write_bytes(path, memoryview(array).cast("B"))
    return {"file": path.name, "shape": list(array.shape), "dtype": "float32_le",
            "bytes": array.nbytes, "sha256": digest(path)}


def checkpoints(out, model, tok, profile):
    select_languages(tok, profile, "en", "zh")
    inputs = tok("Hello, world!", return_tensors="pt")
    enc = model.model.encoder(**inputs, output_hidden_states=True, return_dict=True)
    options = generation(tok, profile, "zh")
    ids = [2]
    generated = model.generate(**inputs, **options).tolist()[0]
    fixed = dict(encoder_outputs=enc, attention_mask=inputs.attention_mask, return_dict=True)
    captured = {}
    cache = None
    for step in range(LIMIT):
        current = torch.tensor([[ids[-1]]])
        res = model(**fixed, decoder_input_ids=current, past_key_values=cache, use_cache=True,
                    output_hidden_states=step == 0)
        cache = res.past_key_values
        if step < 2:
            which = ("first", "second")[step]
            captured["decoder-" + which + "-logits"] = res.logits
            for i in [0, len(cache) - 1]:
                for kind, tensor in zip(("self-k", "self-v", "cross-k", "cross-v"), cache[i]):
                    if step == 0 or kind.startswith("self-"):
                        captured[f"decoder-{which}-layer{i}-{kind}"] = tensor[0].transpose(0, 1)
        if step == 0:
            captured["decoder-first-hidden"] = res.decoder_hidden_states[-1]
        if step == 1:
            full = model(**fixed, decoder_input_ids=torch.tensor([ids]), use_cache=False)
            final_logits = full.logits[:, -1:, :]
            diff = float((res.logits - final_logits).abs().max())
            check(diff <= GATE and int(res.logits.argmax()) == int(final_logits.argmax()), "Cache prefix mismatch")
            captured["decoder-second-full-prefix-logits"] = final_logits
        token = int(res.logits[0, -1].argmax())
        if step == 0 and options["forced_bos_token_id"] is not None:
            token = options["forced_bos_token_id"]
        if step == LIMIT - 1:
            token = 2
        ids.append(token)
        if token == 2:
            break
    check(ids == generated, "Manual cached sequence differs from generate()")
    captured.update({"encoder-embedding-position": enc.hidden_states[0], "encoder-layer0": enc.hidden_states[1],
                     "encoder-final": enc.last_hidden_state})
    write_json(out / "fixture.json", {
        "profile": profile, "source": "Hello, world!", "source_language": "en", "target_language": "zh",
        "input_ids": inputs.input_ids[0].tolist(), "attention_mask": inputs.attention_mask[0].tolist(),
        "manual_cached_ids": ids, "generate_ids": generated, "output": tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "cache_second_full_prefix_max_abs": diff, "numeric_max_abs_gate": GATE,
        "cache_layout": "[tokens, heads=16, head_width=64], contiguous little-endian F32",
        "checkpoints": {name: tensor_file(out, name, value) for name, value in captured.items()},
        "generation": options})


def predict(model, tok, profile, text, source, target):
    row = token_row(tok, profile, text, source, target)
    inputs = tok(text, return_tensors="pt")
    ids = model.generate(**inputs, **generation(tok, profile, target)).tolist()[0]
    return {**row, "output_ids": ids, "output": tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)}


@torch.inference_mode()
def reference_profile(profile, directory, lock):
    corpus_file = CORPUS / "evaluation-corpus.jsonl"
    golden_file = CORPUS / "tokenizer-golden.json"
    check(digest(corpus_file) == "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2", "Corpus changed")
    check(digest(golden_file) == "7ac71cf38d1693507b09b04179144708503d54173e38ec63353632b7ec864a86", "Tokenizer input set changed")
    rows = [json.loads(line) for line in corpus_file.read_text("utf8").splitlines()]
    check(len(rows) == 56, "Unexpected corpus size")
    tok, stock = tokenizer_pair(profile, directory)
    out = REF / profile
    extract_sp(directory)
    tokenizer_fixtures(out, tok, stock, profile, json.loads(golden_file.read_text("utf8")))
    model = load_model(directory)
    checkpoints(out, model, tok, profile)
    print(profile, "numeric and tokenizer fixtures saved", flush=True)
    results = []
    for n, row in enumerate(rows, 1):
        prediction = predict(model, tok, profile, row["source"], "en", "zh")
        results.append({**row, **prediction})
        print(profile, n, row["id"], len(prediction["output_ids"]), flush=True)
    out_of_direction = [predict(model, tok, profile, rows[-1]["reference"], "zh", target) for target in ("en", "ja", "fr", "de")]
    scored = [r for r in results if r["id"].startswith("flores200-devtest-")]
    check(len(scored) == 48, "Unexpected quality corpus subset")
    boundary = [dict(id=r["id"], checks={t: t in r["output"] for t in r["checks"]}) for r in results if r["checks"]]
    bleu = sacrebleu.metrics.BLEU(tokenize="zh")
    chrf = sacrebleu.metrics.CHRF(word_order=0)
    def score(metric):
        value = metric.corpus_score([r["output"] for r in scored], [[r["reference"] for r in scored]])
        return {"score": value.score, "signature": str(metric.get_signature())}
    write_json(out / "predictions.json", {"profile": profile, "precision": "F32", "source": lock["revision"],
               "corpus_sha256": digest(corpus_file), "generation": generation(tok, profile, "zh"),
               "translations": results, "multilingual": out_of_direction, "complete_sequence_gate": 1.0,
               "sacreBLEU_zh_48": score(bleu), "chrF_48": score(chrf), "boundary_checks": boundary})
    write_json(out / "environment.json", {"python": sys.version, "platform": platform.platform(),
               "torch": torch.__version__, "torch_config": torch.__config__.show(), "transformers": transformers.__version__,
               "sentencepiece": spm.__version__, "sacrebleu": sacrebleu.__version__, "threads": torch.get_num_threads(),
               "interop_threads": torch.get_num_interop_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
               "attention": "eager", "device": "CPU", "arithmetic": "F32 weights/activations/logits; CPU vectorized kernels may contract multiply-adds and change reduction order.",
               "inputs": lock["files"], "numeric_max_abs_gate": GATE, "complete_sequence_gate": 1.0})
    print(profile, "finished", flush=True)


def run(profile):
    with checked_source(profile) as (directory, lock):
        reference_profile(profile, directory, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    fix_cpu()
    run(parser.parse_args().profile)
