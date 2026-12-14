"""Owned scalar scanner/BPE and complete Unicode primitive qualification."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
from common import *
from bisect import bisect_right
from collections import Counter
import random
from tokenizers import Regex,pre_tokenizers,decoders
from unicode_tables import derive

def categories(out):
    patterns = {}
    for name,expression in [(n,rf"\p{{{n}}}") for n in "LMNPS"]+[("Whitespace",r"\s")]:
        split = pre_tokenizers.Split(Regex(expression),"removed")
        ranges = []
        for first,last in ((0,0xd7ff),(0xe000,0x10ffff)):
            text = "".join(map(chr,range(first,last+1)))
            position = 0
            for segment,(start,end) in split.pre_tokenize_str(text):
                require(segment == text[start:end] and start >= position and end > start,"Scalar regex offset")
                if start > position:
                    ranges.append([first+position,first+start-1])
                position = end
            if position < len(text):
                ranges.append([first+position,last])
        patterns[name] = dict(pattern=expression,ranges=ranges,scalarCount=sum(b-a+1 for a,b in ranges))
    dump(out/"scalar-categories.json",dict(patterns=patterns,scalarCount=1112064,rangesAreInclusive=True))
    def has(name,c):
        ranges = patterns[name]["ranges"]
        i = bisect_right(ranges,[ord(c),0x110000])-1
        return i >= 0 and ranges[i][0] <= ord(c) <= ranges[i][1]
    return has

def split_scalar(text,has):
    # Ordered alternatives of the actual pinned Split Regex, expressed over
    # Unicode scalars instead of Python/.NET ambient regex category databases.
    result = []
    i,n = 0,len(text)
    def letter(c): return has("L",c)
    # The actual qualified Qwen2Tokenizer constructor rebuilds the original
    # tokenizer.json pattern WITHOUT M in its letter/punctuation alternatives.
    def mark(c): return False
    def number(c): return has("N",c)
    def white(c): return has("Whitespace",c)
    while i < n:
        start = i
        if text[i] == "'":
            for suffix in ("s","t","re","ve","m","ll","d"):
                if text[i+1:i+1+len(suffix)].casefold() == suffix:
                    i += 1+len(suffix)
                    break
        if i == start:
            j = i
            if text[j] not in "\r\n" and not letter(text[j]) and not number(text[j]):
                j += 1
            k = j
            while k < n and (letter(text[k]) or mark(text[k])):
                k += 1
            if k > j:
                i = k
            elif letter(text[i]) or mark(text[i]):
                i += 1
                while i < n and (letter(text[i]) or mark(text[i])):
                    i += 1
        if i == start and number(text[i]):
            i += 1
        if i == start:
            j = i+(text[i] == " ")
            k = j
            while k < n and not (white(text[k]) or letter(text[k]) or mark(text[k]) or number(text[k])):
                k += 1
            if k > j:
                while k < n and text[k] in "\r\n":
                    k += 1
                i = k
        if i == start and white(text[i]):
            j = i
            last_newline = -1
            while j < n and white(text[j]):
                if text[j] in "\r\n":
                    last_newline = j
                j += 1
            if last_newline >= 0:
                i = last_newline+1
            elif j == n:
                i = j
            elif j-i > 1:
                i = j-1
            else:
                i = j
        require(i > start,"Unmatched scalar pattern")
        result.append(text[start:i])
    return result

def byte_alphabet():
    mapping = {b:chr(b) for b in list(range(33,127))+list(range(161,173))+list(range(174,256))}
    index = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256+index)
            index += 1
    require(len(mapping) == len(set(mapping.values())) == 256,"Byte alphabet")
    return mapping

def build(out,stage,tok,client):
    has = categories(out)
    nfc_tables,normalize = derive(out)
    data = json.loads((stage/"tokenizer.json").read_bytes())
    effective = json.loads(tok.backend_tokenizer.to_str())
    expected_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    actual_regex = effective["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    require(actual_regex == expected_regex,"Actual effective constructor regex")
    require(len(data["model"]["vocab"]) == 248044 and len(data["model"]["merges"]) == 247587,"BPE cardinality")
    require(len(data["added_tokens"]) == 22 and len(effective["added_tokens"]) == 33 and len(tok) == 248077,"Effective added tokens")
    require(sum(v["special"] for v in effective["added_tokens"]) == 21,"Effective special count")
    require(all(not any(v[k] for k in ("single_word","lstrip","rstrip","normalized")) for v in effective["added_tokens"]),"Reviewed literal added flags")
    require(effective["normalizer"] == {"type":"NFC"} and effective["model"]["dropout"] is None,"Effective codec mode")
    dump(out/"effective-tokenizer.json",effective)
    dump(out/"original-effective-tokenizer-difference.json",dict(originalPreTokenizer=data["pre_tokenizer"],effectivePreTokenizer=effective["pre_tokenizer"],
         className=type(tok).__name__,meaning="Qualified Transformers5.6 constructor rebuilds regex without M; native target is actual effective tokenizer, not raw JSON descriptor"))
    # Freeze all scalar equivalence inputs relevant to contractions and codes.
    contraction_classes = {}
    scalar_texts = ["".join(map(chr,range(a,b+1))) for a,b in ((0,0xd7ff),(0xe000,0x10ffff))]
    for letter in "strev mld".replace(" ",""):
        splitter = pre_tokenizers.Split(Regex("(?i:"+letter+")"),"removed")
        removed = []
        for text in scalar_texts:
            retained = splitter.pre_tokenize_str(text)
            prior = 0
            for _,(start,end) in retained:
                removed.extend(ord(c) for c in text[prior:start])
                prior = end
            removed.extend(ord(c) for c in text[prior:])
        require(removed == [i for i in range(0x110000) if not 0xd800 <= i <= 0xdfff and chr(i).casefold() == letter],"Rust contraction case-equivalence differs")
        contraction_classes[letter] = removed
    lower_inputs = {}
    for i in range(0x110000):
        if 0xd800 <= i <= 0xdfff:
            continue
        lowered = chr(i).lower()
        if lowered in "abcdefghijklmnopqrstuvwxyz_" and len(lowered) == 1:
            lower_inputs[str(i)] = lowered
    dump(out/"scalar-case-maps.json",dict(contractionRegexClasses=contraction_classes,languageLowerToAscii=lower_inputs,
         scope="Complete1112064 scalar inputs; accepted code lower results are ASCII inventory strings; no ambient OrdinalIgnoreCase",
         pythonLowerKelvin=chr(0x212a).lower(),pythonLowerLongS=chr(0x017f).lower()))
    alphabet = byte_alphabet()
    vocab = data["model"]["vocab"]
    require(all(type(p) is str for p in data["model"]["merges"]),"Pinned string-form merge rows")
    merges = [p.split(" ") for p in data["model"]["merges"]]
    require(all(len(p) == 2 and all(s in vocab for s in (*p,"".join(p))) for p in merges),"Merge closed vocabulary")
    require(all(alphabet[b] in vocab for b in range(256)),"Complete initial byte coverage")
    ranks = {tuple(p):i for i,p in enumerate(merges)}
    require(len(ranks) == len(merges),"Unique merge pairs")
    emitted = Counter("".join(p) for p in merges)
    initial = set(vocab)-set(emitted)
    dump(out/"bpe-inventory.json",dict(vocabularyCount=len(vocab),mergeCount=len(merges),uniqueMergeOutputCount=len(emitted),
         duplicateMergeOutputIds={str(vocab[s]):n for s,n in emitted.items() if n > 1},initialUnmergedTokens={s:vocab[s] for s in sorted(initial)},
         initialUnmergedCount=len(initial),singleScalarVocabularyCount=sum(len(s) == 1 for s in vocab),
         byteAlphabet={str(b):dict(spelling=alphabet[b],id=vocab[alphabet[b]]) for b in range(256)},
         warning="Do not infer alphabet size from vocabulary minus merge count; merge outputs need not be unique"))
    def bpe(piece):
        words = [alphabet[b] for b in piece.encode("utf8")]
        while len(words) > 1:
            candidates = [(ranks[(a,b)],i) for i,(a,b) in enumerate(zip(words,words[1:])) if (a,b) in ranks]
            if not candidates:
                break
            _,i = min(candidates)
            words[i:i+2] = [words[i]+words[i+1]]
        return [vocab[s] for s in words]
    added = {v["content"]:v["id"] for v in effective["added_tokens"]}
    def independent(text):
        result = []
        while text:
            hits = [(text.find(s),-len(s),s) for s in added if s in text]
            if hits:
                start,_,spelling = min(hits)
                plain,text = text[:start],text[start+len(spelling):]
            else:
                plain,text,spelling = text,"",None
            for piece in split_scalar(normalize(plain),has):
                result.extend(bpe(piece))
            if spelling:
                result.append(added[spelling])
        return result
    corpus = [json.loads(v) for v in CORPUS.read_bytes().splitlines()]
    probes = ["","Hello, world!","it's I'S I'ſ I'RE","a1b22"," e\u0301 ","\u0344","a\u0345\u0334","\u1100\u1161\u11a8", "𠮷😀𐐀𝟘", "a\x1cb", "a\x00b", "a\r\n  b", "a   b", " \n \r\n  ","\u200d\ufe0f", "\U0010ffff", "\u0334"*1000]
    probes += [r["source"] for r in corpus]
    probes += list(added)+["L"+s+"R" for s in added]
    probes += ["L"+s+"R" for s,i in sorted(vocab.items(),key=lambda p:p[1])[::977]]
    rng = random.Random(10122026)
    pool = "aAé\u0301\u0345\u0334日中𠮷😀𐐀𝟘 \r\n\t\x00\x1c\u200d\u00a0'ſ"
    probes += ["".join(rng.choice(pool) for _ in range(rng.randrange(1,70))) for _ in range(256)]
    fixtures = []
    source_split = pre_tokenizers.Split(Regex(actual_regex),"isolated")
    from tokenizers import Tokenizer
    raw_original = Tokenizer.from_file(str(stage/"tokenizer.json"))
    for text in probes:
        actual = tok.encode(text,add_special_tokens=False)
        ours = independent(text)
        normalized = normalize(text)
        scalar_pieces = split_scalar(normalized,has)
        require(scalar_pieces == [s for s,_ in source_split.pre_tokenize_str(normalized)],"Scalar ordered regex mismatch")
        require(actual == ours,"Independent contextual scalar/BPE mismatch "+repr(text))
        fixtures.append(dict(text=text,normalized=normalized,ids=actual,pieces=scalar_pieces,
                             originalRawTokenizerIds=raw_original.encode(text,add_special_tokens=False).ids,
                             keep=tok.decode(actual,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                             skip=tok.decode(actual,skip_special_tokens=True,clean_up_tokenization_spaces=False)))
    controls = []
    for v in effective["added_tokens"]:
        i = v["id"]
        controls.append(dict(**v,keep=tok.decode([i],skip_special_tokens=False),skip=tok.decode([i],skip_special_tokens=True)))
    padded = []
    for i in range(248077,248320):
        keep,skip = tok.decode([i],skip_special_tokens=False),tok.decode([i],skip_special_tokens=True)
        require(keep == skip == "" and tok.decode([32,i,33],skip_special_tokens=False) == "AB" and tok.decode([32,i,33],skip_special_tokens=True) == "AB","Padded output semantics")
        padded.append(dict(id=i,keep=keep,skip=skip,betweenAB="AB"))
    decoder = decoders.ByteLevel()
    byte_fixtures = []
    sequences = [b""]+[bytes([i]) for i in range(256)]+[bytes([a,b]) for a in range(256) for b in range(256)]
    rng = random.Random(10122026)
    sequences += [bytes(rng.randrange(256) for _ in range(rng.randrange(3,33))) for _ in range(10000)]
    for sequence in sequences:
        text = decoder.decode(["".join(alphabet[b] for b in sequence)])
        require(text == sequence.decode("utf8",errors="replace"),"ByteLevel replacement differential")
        byte_fixtures.append(dict(hex=sequence.hex(),text=text))
    dump(out/"bytelevel-fixtures.json",dict(cases=byte_fixtures,count=len(byte_fixtures),randomSeed=10122026))
    languages = []
    for code in client["LANG_NAMES"]:
        for variant in (code,code.upper()):
            languages.append(prompt(tok,client," \x1cHello\r\n",variant,variant))
    for src in (None,"auto","AUTO",""):
        languages.append(prompt(tok,client,"Hello",src,"ja"))
    languages.append(prompt(tok,client,"Hello","\u212aO","\u212aO"))
    cleanups = [dict(input=s,output=client["strip_think"](s)) for s in (" x ","<think> reasoning </think>  result \x1c","a</think>b</think>c","  <think>x ","<think><think>x", "\x1c\x1d\x1e\x1fx\x1c")]
    errors = []
    for label,fn in [("blank",lambda:prompt(tok,client,"\x1c\t\n")),("raw65537",lambda:prompt(tok,client,"a"*65537)),
                     ("formatted513plus",lambda:prompt(tok,client,"a b "*600)),("sourceFallbackRejected",lambda:prompt(tok,client,"Hello","English","zh")),
                     ("targetUnknown",lambda:prompt(tok,client,"Hello","en","Chinese")),("longSNotCode",lambda:prompt(tok,client,"Hello","en","eſ")),
                     ("dottedIRejected",lambda:prompt(tok,client,"Hello","en","\u0130D")),
                     ("unpairedSurrogate",lambda:prompt(tok,client,"\ud800"))]:
        try:
            fn()
        except (ValueError,UnicodeError) as e:
            errors.append(dict(test=label,error=str(e)))
        else:
            raise ValueError("Invalid request accepted "+label)
    try:
        client["trans_prompt"]("Hello","unknown","en")
    except SystemExit as e:
        require(e.code == 2,"Official target exit")
        errors.append(dict(test="officialUnknownTarget",exitCode=e.code))
    else:
        raise ValueError("Official target accepted")
    dump(out/"tokenizer-fixtures.json",dict(fixtures=fixtures,addedTokens=controls,paddedIds=padded,languages=languages,
         cleanup=cleanups,rejections=errors,pythonWhitespaceScalars=[i for i in range(0x110000) if not 0xd800 <= i <= 0xdfff and chr(i).isspace()],
         unknownOfficialSourceExample=client["trans_prompt"]("Hello","zh","English"),
         coverage="All Unicode scalar category/NFC primitives; all bytes and pairs plus10000 random decodes; selected contextual BPE cases, not exhaustive vocabulary sequences"))
    print("Codec qualified",len(fixtures),"contextual cases; all243 padded IDs; byte cases",len(byte_fixtures),flush=True)
    return nfc_tables
