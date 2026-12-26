$ErrorActionPreference='Stop'
$env:PYTHONPATH=if($env:EMBED_LAB){"$env:EMBED_LAB/py"}else{"G:/embed-lab/py"}
python -u extended.py single
if ($LASTEXITCODE) {throw 'Single session runs failed'}
python -u parallel_reference.py
if ($LASTEXITCODE) {throw 'ORT concurrent runs failed'}
python -u extended.py ort other bert
if ($LASTEXITCODE) {throw 'Extended reference runs failed'}
Remove-Item Env:PYTHONPATH
& 'F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/reference-venv/Scripts/python.exe' -u extended.py modern
if ($LASTEXITCODE) {throw 'Modern reference runs failed'}
python -u extended.py bulk
if ($LASTEXITCODE) {throw 'Large corpus benchmark failed'}
