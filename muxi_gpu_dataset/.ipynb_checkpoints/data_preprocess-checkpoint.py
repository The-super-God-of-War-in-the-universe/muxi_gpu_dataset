# 作业要求：基于教材蓝色画勾部分，适配Unsloth格式
from unsloth import to_packed_dataset
import json
import torch

# 验证沐曦GPU是否被识别
print(f"沐曦GPU是否可用：{torch.cuda.is_available()}")
print(f"GPU数量：{torch.cuda.device_count()}")

# 1. 加载你的GPU问答数据（确保来自教材蓝色画勾章节：2、3、7章）
with open("muxi_gpu_qna_optimized.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# 2. 转换为Unsloth要求的（input, output）格式
formatted_data = [
    {"input": item["question"], "output": item["answer"]}
    for item in raw_data
]

# 3. 打包为Unsloth训练数据集（适配沐曦GPU训练）
dataset = to_packed_dataset(
    formatted_data,
    input_column="input",
    output_column="output",
    max_seq_length=2048
)

# 4. 保存数据集
dataset.save_to_disk("./unsloth_gpu_dataset_muxi")
print("✅ 数据集预处理完成（适配沐曦GPU+Unsloth框架）")