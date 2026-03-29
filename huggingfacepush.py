import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import login, HfApi

BASE_MODEL_ID = "typhoon-ai/typhoon-7b"
ADAPTER_PATH = "./typhoon-7b-cpt-thai-toxic/checkpoint-57"
HF_REPO = "Datchthana/typhoon-7b-thai-toxic-cpt"

login()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map={"": 0}
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)

print("Pushing to Hugging Face Hub...")
model.push_to_hub(HF_REPO)
tokenizer.push_to_hub(HF_REPO)

api = HfApi()
api.upload_file(
    path_or_fileobj="./README.md",
    path_in_repo="README.md",
    repo_id=HF_REPO,
    repo_type="model"
)

print(f"Done! https://huggingface.co/{HF_REPO}")
