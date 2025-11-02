from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch

# 1. 加载训练集
dataset = load_dataset("json", data_files="muxi_gpu_qna_optimized.json", split="train")

# 2. 加载Qwen分词器（已验证生效）
model_path = "/root/notebook/dataset/Qwen/Qwen-7B"
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
    padding_side="left"
)
tokenizer.eos_token = "<|endoftext|>"
tokenizer.eos_token_id = 151643
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
print(f"Pad token: {tokenizer.pad_token}, Pad token ID: {tokenizer.pad_token_id}")
print(f"EOS token: {tokenizer.eos_token}, EOS token ID: {tokenizer.eos_token_id}")

# 3. 加载Qwen模型（关键：强制fp16+禁用flash_attn）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.float16,  # 明确fp16精度
    device_map="auto",
    use_safetensors=True,
    # 禁用flash_attn（避免bf16精度依赖）
    attn_implementation="eager"  # 强制使用PyTorch原生注意力，不依赖flash_attn
)

# 强制将模型所有参数转为fp16（覆盖自动bf16转换）
model = model.half()
# 关闭梯度检查点（旧版模型兼容性问题）
model.gradient_checkpointing_disable()

# 4. 数据预处理函数
def preprocess_function(examples):
    texts = [f"问：{q}\n答：{a}{tokenizer.eos_token}" for q, a in zip(examples['question'], examples['answer'])]
    tokenized = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors=None
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

# 5. 处理数据集
print("预处理数据集...")
tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)

# 6. LoRA配置（适配c_proj模块）
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["c_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
print("可训练参数占比：")
model.print_trainable_parameters()

# 7. 数据收集器
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8)

# 8. 训练参数（彻底禁用bf16）
training_args = TrainingArguments(
    output_dir="./qwen_muxi_finetuned",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_steps=50,
    fp16=True,  # 启用fp16混合精度
    bf16=False,  # 禁用bf16（双重保险）
    fp16_full_eval=False,  # 避免eval时自动切换精度
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    warmup_steps=50,
    optim="adamw_torch",
    save_strategy="steps",
    gradient_checkpointing=False,
    report_to=[],
)

# 9. 启动训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    processing_class=tokenizer
)

print("开始训练...")
trainer.train()
trainer.save_model()
tokenizer.save_pretrained("./qwen_muxi_finetuned")
print("微调完成，模型已保存至 ./qwen_muxi_finetuned")