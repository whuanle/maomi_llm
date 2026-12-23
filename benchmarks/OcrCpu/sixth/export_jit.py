import torch, shutil
from pathlib import Path
from torch_net import recognizer
from torch_det import detector
torch.set_num_threads(1)
out=Path("G:/ocr-six/jit")
out.mkdir(exist_ok=True,parents=True)
rec=Path("../maomi_llm/artifacts/model-research/ocr")
shutil.copyfile(rec/"ctc-characters.json",out/"ctc-characters.json")
torch.jit.save(recognizer(torch,rec/"rec-static.onnx"),str(out/"rec.pt"))
torch.jit.save(detector(torch,Path("artifacts/ocr-cpu/models/det.onnx")),str(out/"det.pt"))
