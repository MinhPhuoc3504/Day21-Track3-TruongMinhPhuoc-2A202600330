# LoRA Adapter — r=16 (Best Rank)

**Model**: unsloth/Qwen2.5-3B-bnb-4bit  
**Student**: Trương Minh Phước — 2A202600330  
**Lab**: Lab 21 — AICB-P2T3

## Config

| Param | Value |
|-------|-------|
| rank (r) | 16 |
| lora_alpha | 32 |
| target_modules | q_proj, v_proj |
| lora_dropout | 0.0 |
| trainable_params | 3,686,400 (0.119%) |

## Results

| Metric | Value |
|--------|-------|
| Train time | 4.3 min |
| Peak VRAM | 6.6 GB |
| Eval loss | 1.5161 |
| Perplexity | 4.554 |

## Usage

```python
from unsloth import FastLanguageModel
from peft import PeftModel

model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen2.5-3B-bnb-4bit",
    max_seq_length=1024,
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, "./adapters/r16")
```

> Note: `adapter_model.safetensors` not included in repo (file size ~14MB).
> Run the notebook `notebooks/Lab21_LoRA_Finetuning_T4.ipynb` on Google Colab T4 to generate it.
