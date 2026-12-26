$ErrorActionPreference='Stop'
$env:PYTHONPATH="$env:EMBED_LAB/py"
if (!$env:EMBED_LAB){ $env:PYTHONPATH="G:/embed-lab/py" }
python -u reference.py export 0 1 2 3 4 5
python -u reference.py ort 0 1 2 3 4 5
python -u reference.py torch 0 1 2 3 4 5 6 7 10 11
Remove-Item Env:PYTHONPATH
& 'F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/reference-venv/Scripts/python.exe' -u reference.py torch 8 9
