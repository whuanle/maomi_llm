"""Offline PyTorch oracle for packed Marian arithmetic; never used by Runtime.

Run with artifacts/model-research/translation/venv/Scripts/python.exe.
Reads source checkpoint, independently rounds weights, writes new fixtures only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import MarianMTModel, MarianTokenizer

    source = args.source.resolve()
    with (source / "pytorch_model.bin").open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if source_sha != "69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5":
        raise ValueError("Source checkpoint hash mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    tokenizer = MarianTokenizer.from_pretrained(source, local_files_only=True)
    report = {"torch": torch.__version__, "transformers": transformers.__version__, "source_sha256": source_sha, "precisions": {}}
    for precision in ["f16", "q8_0"]:
        model = MarianMTModel.from_pretrained(source, local_files_only=True, attn_implementation="eager").float().eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.ndim != 2 or "embed_positions" in name:
                    continue
                if precision == "f16":
                    parameter.copy_(parameter.half().float())
                else:
                    blocks = parameter.reshape(-1, 32)
                    scale = blocks.abs().amax(1) / 127
                    inverse = torch.where(scale != 0, 1 / scale, 0)
                    scaled = blocks * inverse[:, None]
                    quantized = scaled.sign() * torch.floor(scaled.abs() + .5)
                    parameter.copy_((quantized * scale.half().float()[:, None]).reshape(parameter.shape))
        with torch.inference_mode():
            inputs = tokenizer(">>cmn_Hans<< Hello, world!", return_tensors="pt")
            encoder = model.model.encoder(**inputs, output_hidden_states=True, return_dict=True)
            first = model(encoder_outputs=encoder, attention_mask=inputs["attention_mask"], decoder_input_ids=torch.tensor([[65000]]), use_cache=True, output_hidden_states=True, return_dict=True)
            chosen = int(first.logits[0, 0].argmax())
            cached = model(encoder_outputs=encoder, attention_mask=inputs["attention_mask"], decoder_input_ids=torch.tensor([[chosen]]), past_key_values=first.past_key_values, use_cache=True, return_dict=True)
            full = model(encoder_outputs=encoder, attention_mask=inputs["attention_mask"], decoder_input_ids=torch.tensor([[65000, chosen]]), use_cache=False, return_dict=True)
            tensors = {"encoder-embedding-position": encoder.hidden_states[0], "encoder-layer0": encoder.hidden_states[1], "encoder-final": encoder.last_hidden_state,
                       "decoder-first-hidden": first.decoder_hidden_states[-1], "decoder-first-logits": first.logits, "decoder-second-logits": cached.logits}
            record = {"input_ids": inputs["input_ids"][0].tolist(), "second_step_full_vs_cached_max_abs": float((cached.logits[:, -1] - full.logits[:, -1]).abs().max()), "arrays": {}}
            for name, value in tensors.items():
                payload = value.numpy().astype("<f4").tobytes()
                filename = f"{precision}.{name}.f32"
                (args.output / filename).write_bytes(payload)
                record["arrays"][name] = {"file": filename, "elements": value.numel(), "sha256": hashlib.sha256(payload).hexdigest()}
            report["precisions"][precision] = record
        del model
        print(precision, "numeric fixtures written", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
