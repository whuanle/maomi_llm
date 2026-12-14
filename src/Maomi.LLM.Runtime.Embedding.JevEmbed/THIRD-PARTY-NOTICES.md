# Third-party sources and model data

The package implements an independently written C# inference and tokenizer path. Model weights and tokenizer files are supplied separately by the caller and are not redistributed in this NuGet package. No new license is assigned here to Maomi's own code.

Audited upstream JevEmbed sources: HITsz-TMG/JevEmbed, local audited snapshot under `artifacts/community-reference/source/JevEmbed`. Its LICENSE is Apache License 2.0 (text shipped as LICENSE-APACHE-2.0.txt). Model cards declare `apache-2.0`:

* HIT-TMG/JevEmbed-KaLM-Embedding-V2.5, revision f23f17857e6a55b164eab868ce21e8a57970371a. Base: KaLM-Embedding/KaLM-embedding-multilingual-mini-instruct-v2.5. Its custom Qwen2 modeling.py states Copyright 2024 The GTE team, Alibaba Group; Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. It also credits EleutherAI's GPT-NeoX and the GPT-NeoX/OPT implementations; see upstream source notices for the complete attribution.
* HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B, revision e4a71aacd9b47ae6106fe57b7bf1c39992dc7ab1. Base: Qwen/Qwen3-Embedding-0.6B. Qwen3 architecture was audited against Transformers 4.51.0's Qwen3 implementation and Hugging Face rotary implementation.

The small embedded unicode-categories.json is a generated table of scalar category ranges independently probed from tokenizers 0.21.4's Oniguruma behavior. It pins tokenizer compatibility rather than using the host's changing Unicode tables; its SHA-256 is bb81774dfc7e7a5df9ac8796c2a7b6a7b760a0fee4dba39deb913ee45cb7c673. No Oniguruma library or Hugging Face library is linked or redistributed. Source/model provenance digests are recorded in the closed profile and original offline export manifest. These notices do not imply endorsement by upstream projects or a completed distribution license audit beyond the named local sources.
