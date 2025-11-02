# 作业要求：用Unsloth框架+LoRA微调Qwen模型
from unsloth import FastLanguageModel, training_args
from trl import SFTTrainer

# 1. 加载Qwen-7B模型（Unsloth优化，4-bit量化降低显存）
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/root/notebook/dataset/Qwen/Qwen-7B",  # 你的基础模型路径
    load_in_4bit=True,  # 关键优化：显存占用从13GB→4GB
    max_seq_length=2048,
    trust_remote_code=True,  # 支持Qwen自定义模型
)

# 2. 配置LoRA（作业要求：低秩适应，冻结原模型参数）
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # 低秩矩阵的秩（作业补充资料推荐8-32）
    lora_alpha=32,  # 缩放因子=2*r
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],  # 仅训练注意力层Q/V矩阵（作业推荐）
    use_gradient_checkpointing="unsloth",  # Unsloth专属优化
    random_state=42,
)

# 查看可训练参数（验证LoRA效果，仅约0.01%参数训练）
print(f"可训练参数：{model.print_trainable_parameters()}")

# 3. 加载预处理后的数据集
dataset = dataset.load_from_disk("./unsloth_gpu_dataset")

# 4. 配置训练参数（适配低资源环境）
train_args = training_args(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,  # LoRA学习率（作业补充资料推荐）
    num_train_epochs=3,
    fp16=True,  # GPU加速训练
    logging_steps=10,
    output_dir="./qwen_muxi_finetuned_unsloth",  # 保存微调模型（Hugging Face格式）
)

# 5. 开始微调（作业要求：用SFTTrainer训练）
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=model.peft_config,
    dataset_text_field="text",
    max_seq_length=2048,
    tokenizer=tokenizer,
    args=train_args,
)
trainer.train()

# 6. 保存微调模型（作业要求：输出Hugging Face标准格式）
model.save_pretrained("qwen_muxi_finetuned_unsloth")
tokenizer.save_pretrained("qwen_muxi_finetuned_unsloth")
print("✅ LoRA微调完成，模型已保存！")