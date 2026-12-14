import hashlib, importlib.util, json, pathlib, re
from tokenizers import Tokenizer
import gguf
ROOT=pathlib.Path(__file__).resolve().parents[2]
p=ROOT/'artifacts/jevos-reference/llama-b11239/unicode-data.cpp'
s=p.read_text(); ranges=[(int(a,16),int(b,16)) for a,b in re.findall(r'\{0x([0-9A-F]+), 0x([0-9A-F]+)\}',s.split('unicode_set_whitespace')[0])]
white={int(x,16) for x in re.findall(r'0x([0-9A-F]+)',s.split('unicode_set_whitespace = {')[1].split('};')[0])}
points=sorted(set([p for p,f in ranges]+list(white)+[x+1 for x in white]))
packed=[]; i=0; prev=-1
for cp in points:
 while i+1<len(ranges) and ranges[i+1][0]<=cp:i+=1
 flags=((1 if ranges[i][1]&2 else 0)|(2 if ranges[i][1]&4 else 0)|(4 if cp in white else 0))
 if flags!=prev:packed.append((cp<<3)|flags); prev=flags
prod=ROOT/'src/Maomi.LLM.Runtime.Jev.JevOS/JevOsTokenizer.cs'
out='\n'+ '\n'.join('        '+', '.join('0x%Xu'%x for x in packed[i:i+12])+',' for i in range(0,len(packed),12))+'\n    '
code=prod.read_text(encoding='utf8')
code, replacements=re.subn(r'(private static ReadOnlySpan<uint> UnicodeRanges => \[).*?(\];)',lambda m:m.group(1)+out+m.group(2),code,flags=re.S)
assert replacements==1, 'expected exactly one production Unicode range table'
prod.write_text(code,encoding='utf8')
print('unicode boundaries',len(packed),'source sha256',hashlib.sha256(p.read_bytes()).hexdigest())
model=pathlib.Path('G:/models/maomi-bench/jevos-v4/model/tokenizer.json');tok=Tokenizer.from_file(str(model));reader=gguf.GGUFReader('G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf')
def strings(key):
 f=reader.fields[key];return [bytes(f.parts[i]).decode('utf8') for i in f.data]
f=reader.fields['tokenizer.ggml.token_type'];types=[int(f.parts[i].item()) for i in f.data]
metadata={'tokens':strings('tokenizer.ggml.tokens'),'merges':strings('tokenizer.ggml.merges'),'types':types}
path=ROOT/'artifacts/jevos-tokenizer-selftest';path.mkdir(exist_ok=True)
(path/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False),encoding='utf8')
spec=importlib.util.spec_from_file_location('corpus',ROOT/'artifacts/jevos-reference/tests/tokenizer_corpus.py');corpus=importlib.util.module_from_spec(spec);spec.loader.exec_module(corpus)
texts=corpus.corpus();gold=json.loads((ROOT/'artifacts/jevos-reference/tests/golden/tokens.json').read_text())
fixtures=[];bad=[];too_large=0
for i,text in enumerate(texts):
 ids=tok.encode(text,add_special_tokens=False).ids
 digest=hashlib.sha256(' '.join(map(str,ids)).encode()).hexdigest()
 if digest!=gold['digests'][i]:bad.append(i)
 if len(text.encode())<=32768:
  fixtures.append({'name':f'upstream-{i}','text':text,'addBos':False,'maxTokens':512,'ids':ids if len(ids)<=512 else None,'upstreamDigest':gold['digests'][i]})
 else:too_large+=1
extras=['𐐀𐐨𐐯 𐐐𐐲𐑌','𝟘𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡','甲𠀀乙𠮷','ABC1234567890DEF','<s></s><think></think><|im_start|>/no_think<unused_token_477>','  \r\n\t\u2028A\v\f  B','pneumonoultramicroscopicsilicovolcanoconiosis'*3,'😀\u200d🚀\u0301🇨🇳']
for i,text in enumerate(extras):
 for bos in [False,True]:fixtures.append({'name':f'extra-{i}-{bos}','text':text,'addBos':bos,'maxTokens':512,'ids':tok.encode(text,add_special_tokens=bos).ids})
fixture={'source':'feder-cr/jev f764b70be2fc7d1ac9ef0cfddc5ccc0a41db7965; HF tokenizer.json (frozen checkpoint)','hfSha256':hashlib.sha256(model.read_bytes()).hexdigest(),'unicodeSourceSha256':hashlib.sha256(p.read_bytes()).hexdigest(),'upstreamCorpusCompared':len(texts),'upstreamDigestDifferences':bad,'excludedInputByteLimit':too_large,'cases':fixtures}
(ROOT/'tools/jevos-reference/tokenizer_goldens.json').write_text(json.dumps(fixture,ensure_ascii=True,indent=1),encoding='utf8')
print('HF versus upstream',len(texts)-len(bad),'/',len(texts),'differences',bad[:20],'fixtures',len(fixtures),'byte excluded',too_large)
