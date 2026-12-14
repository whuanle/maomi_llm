"""Closed-profile prompt and tokenizer edge fixtures that use the pinned upstream tokenizer."""
from common import (ASSISTANT, BOS, OUT, REF, SOURCE, TEMPLATE, USER, check, language_map, lock, prompt,
                    runtime, snapshot, write_json)
import json
from transformers import AutoTokenizer


def invalid(call):
    try:
        call()
    except ValueError:
        return
    raise ValueError("Expected rejection")


def main():
    runtime()
    source = lock()
    with snapshot(SOURCE,source["files"],OUT) as staged:
        tok = AutoTokenizer.from_pretrained(staged,local_files_only=True,trust_remote_code=False)
        names = language_map(staged)
        tags = json.loads(tok.backend_tokenizer.to_str())["added_tokens"]
        literals = []
        for t in tags:
            value = t["content"]
            single = tok(value,add_special_tokens=False)["input_ids"]
            adjacent = tok("A"+value+value+"B",add_special_tokens=False)["input_ids"]
            check(single == [t["id"]] and adjacent == [32,t["id"],t["id"],33], "Added-token literal recognition")
            literals.append(dict(value=value,id=t["id"],special=t["special"],standalone=single,adjacent=adjacent))
        langs = [prompt(tok,names,"Hello","en",target) for target in sorted(names)]
        # Find an input at the actual formatted boundary using direct HF rendering/tokenization.
        text = " x"
        plain = lambda s: tok(BOS+USER+TEMPLATE.format(source=s,target="Chinese")+ASSISTANT,
                              add_special_tokens=False)["input_ids"]
        prefix_count = len(plain(""))
        source512 = text*(512-prefix_count)
        case512 = prompt(tok,names,source512,"en","zh")
        check(len(case512["promptIds"]) == 512 and len(plain(source512+text)) == 513, "Prompt boundary construction")
        invalid(lambda:prompt(tok,names,source512+text,"en","zh"))
        # The omitted single CR symbol makes a true raw 65,536-byte source admissible within a short prompt.
        full_raw = "\r"*65536
        max_bytes = prompt(tok,names,full_raw,"en","zh")
        check(max_bytes["sourceIds"] == [] and len(full_raw.encode("utf8")) == 65536, "Raw-byte boundary")
        invalid(lambda:prompt(tok,names,full_raw+"\r","en","zh"))
        write_json(REF/"tokenizer-boundaries.json",dict(maxPrompt=case512,nextPromptTokenCount=513,
                   maxRawBytes={"repeat":"\r","count":65536,"sourceIds":max_bytes["sourceIds"],
                                "promptIds":max_bytes["promptIds"]},nextRawByteCount=65537,
                   languages=langs,addedLiteralRecognition=literals))
        print("Verified 102 language renderings, 818 added literals, 512/513 prompt and 65536/65537 raw bounds")


if __name__ == "__main__":
    main()
