# preprocess_llama_data.py
from datasets import load_dataset
import json

# 1. 加载数据集
dataset = load_dataset(
    "json",
    data_files="muxi_gpu_qna_optimized.json",
    split="train",
    batch_size=500
)
print(f"数据集总量: {len(dataset)} 条")

# 2. 定义Llama-2格式转换函数（关键：用INST标签）
def format_llama_conversation(example):
    """转换为Llama-2要求的格式：<s>[INST] 问题 [/INST] 答案 </s>"""
    # Llama-2的system prompt需嵌入到user指令中（无单独字段）
    system_prompt = "你是精通GPU编程的助手，基于《Programming Massively Parallel Processors》教材回答问题，确保准确简洁。"
    user_query = f"{system_prompt}\n{example['question'].strip()}"  # 合并system和question
    example["text"] = f"<s>[INST] {user_query} [/INST] {example['answer'].strip()} </s>"  # 完整格式
    return example

# 3. 应用转换并保存
formatted_dataset = dataset.map(
    format_llama_conversation,
    remove_columns=["question", "answer"],  # 仅保留text字段
    num_proc=2
)

# 4. 划分训练/验证集
split_dataset = formatted_dataset.train_test_split(test_size=0.2, seed=42)
split_dataset["train"].save_to_disk("./llama_train_data")
split_dataset["test"].save_to_disk("./llama_val_data")
print("✅ 数据预处理完成（Llama-2格式）")

# 5. 验证示例
print("转换后数据示例：")
print(split_dataset["train"][0]["text"][:200] + "...")  # 显示前200字符