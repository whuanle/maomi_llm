"""Generate opt-in instrumentation in an external directory. The source tree stays intact."""
import argparse
import pathlib
import subprocess

here = pathlib.Path(__file__).resolve().parent
root = here.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("out", type=pathlib.Path)
parser.add_argument("--original-tree", type=pathlib.Path)
args = parser.parse_args()
out = args.out.resolve()
source = args.original_tree.resolve() if args.original_tree else root
out.mkdir(parents=True, exist_ok=True)
targets = ['<Project>']
for family in ('Marian', 'M2M100'):
    project = 'Maomi.LLM.Runtime.Translation.' + family
    src = source / 'src' / project
    targets.append(f"""<ItemGroup Condition="'$(MSBuildProjectName)' == '{project}'">
        <Compile Include="{here / 'Timers.cs.in'}" />""")
    for suffix in ('Model', 'TranslationProgram'):
        file = src / f'{family}{suffix}.cs'
        if not file.exists():
            continue
        code = file.read_text(encoding='utf-8-sig')

        def insert(marker, stage, *, after=False):
            global code
            if code.count(marker) != 1:
                raise RuntimeError(f'{marker}: {code.count(marker)} matches')
            line = 'Probe.Mark(' + stage + ');'
            code = code.replace(marker, marker + '\n' + line if after else line + '\n' + marker)

        if suffix == 'TranslationProgram':
            if family == 'Marian':
                insert('operation._source = tokenizer.Encode', '"tokenize"')
                insert('math.Encode(arena', '"encoder"')
                decode = 'int next = operation._awaitingToken'
                insert(decode if decode in code else 'int next = math.Decode', 'step == 0 ? "first" : "later"')
                insert('string text = tokenizer.Decode', '"publish"')
            else:
                insert('var source = tokenizer.Encode', '"tokenize"')
                insert('encoder.Encode(source);', '"encoder"')
                insert('int next = decoder.Decode', 'position == 0 ? "first" : "later"')
                insert('var text = constants.Tokenizer.Decode', '"publish"')
            insert('var output = new ' + family + 'TranslationResult', '"return"')
            insert('public override void Dispose()\n        {', '"finish"', after=True)
        elif suffix == 'Model':
            if family == 'Marian':
                insert('var projected = work[..count];', '"cross"')
                insert('var logits = scratch[..65001]; Affine(14, 13, hidden,', '"vocabulary"')
                insert('int best = 0;', '"select"')
            else:
                insert('var projected = hidden;', '"cross"')
                insert('Multiply(weights.Shared, normalized[^HiddenSize..], logits, 1);', '"vocabulary"')
                insert('int next = project ?', 'project ? "select" : "forced"')
        output = out / file.name
        output.write_text(code, encoding='utf-8')
        targets.append(f'<Compile Remove="{file.name}" /><Compile Include="{output}" />')
    targets.append('</ItemGroup>')
targets.append('</Project>')
target = out / 'profile.targets'
target.write_text('\n'.join(targets), encoding='utf-8')
command = ['dotnet', 'build', str(here), '-c', 'Release', '--artifacts-path', str(out),
           '-p:NuGetAudit=false', f'-p:CustomAfterMicrosoftCommonTargets={target}']
if args.original_tree:
    command.append(f'-p:OriginalTree={source}')
subprocess.run(command, check=True, cwd=root)
