"""Offline independent goldens. Uses frozen local HF tokenizer, never Runtime code.
Run with explicit --model-dir and --output using tools/model-export/minilm-win-py312.lock.
No downloads; original research/reference assets are not modified.
"""
from pathlib import Path
import argparse, hashlib, json, importlib.metadata
from tokenizers import Tokenizer
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model-dir',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
source=args.model_dir.resolve()/'tokenizer.json'
data=source.read_bytes()
if len(data)!=466247 or hashlib.sha256(data).hexdigest()!='be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037':
 raise ValueError(f'Source length/SHA256 mismatch: {source}')
if args.output.exists(): raise FileExistsError(f'Refusing overwrite: {args.output}')
tokenizer=Tokenizer.from_file(str(source)); tokenizer.no_padding(); tokenizer.no_truncation()
samples=[('word100','a'*100),('word101','a'*101),('content254',' '.join(['hello']*254)),('content255',' '.join(['hello']*255)),('supplementary','a\U00020000b'),('controls','a\0b\u0001c\u200dd\tE\nF\rG\ufffdH'),('accents','É\u0301 Café naïve résumé'),('case','İ Σ ΟΣ ΟΣΑ'),('specials','x[CLS]y [PAD][UNK][SEP][MASK] [cls]'),('cleaned-special','[CL\0S] [MA\u200dSK]'),('whitespace','a\u00a0b\u2003c\u2028d\t\n\re'),('unmatched-word','a\U0001f600b')]
records=[]
for name,text in samples:
 tokenizer.no_truncation(); full=tokenizer.encode(text)
 tokenizer.enable_truncation(max_length=256); limited=tokenizer.encode(text)
 records.append({'name':name,'text':text,'ids':limited.ids,'pieces':limited.tokens,'full_ids':full.ids,'truncated':len(full.ids)>256})
result={'generator':'tools/generate_embedding_tokenizer_goldens.py','generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source':'artifacts/models/embedding/tokenizer.json','source_sha256':hashlib.sha256(data).hexdigest(),'tokenizers_version':importlib.metadata.version('tokenizers'),'records':records}
dest=args.output.resolve();dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(f'{len(records)} independent cases written: {dest}')
for r in records:
 print(r['name'],len(r['ids']),r['truncated'],r['ids'] if len(r['ids'])<40 else r['ids'][:5])
