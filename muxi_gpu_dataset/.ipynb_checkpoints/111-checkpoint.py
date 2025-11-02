# check_modules_v2.py：打印完整模块路径，找到正确的target_modules
from transformers import AutoModelForCausalLM
import torch

model_path = "/root/notebook/dataset/Qwen/Qwen-7B"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.float16,
    device_map="auto",
    use_safetensors=True
)

# 打印包含 "proj" 的完整模块路径（关键：保留层级，找到如q_proj的模块）
print("模型中含 'proj' 的完整模块路径：")
unique_modules = set()  # 去重，只保留唯一的模块名（如q_proj只显示一次）
for name, _ in model.named_parameters():
    if "proj" in name:
        # 提取模块名（如 "transformer.layers.0.self_attn.q_proj.weight" → "q_proj"）
        # 分割路径，找到含"proj"的那一层
        parts = name.split(".")
        for part in parts:
            if "proj" in part:
                unique_modules.add(part)
                break

# 输出去重后的模块名（这些就是LoRA需要的target_modules）
for module in sorted(unique_modules):
    print(f"- {module}")