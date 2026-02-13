import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from .config import BASE_MODEL_NAME, LORA_PATH


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    )

    # 直接加载 LoRA（支持 HuggingFace repo 自动下载）
    model = PeftModel.from_pretrained(model, LORA_PATH)

    model = model.merge_and_unload()
    model.eval()

    return tokenizer, model

