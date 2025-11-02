# test_inference.py（修复pad_token问题）
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_model_and_tokenizer():
    """加载模型、分词器（强制设置pad_token）"""
    base_model_path = "/root/notebook/dataset/Qwen/Qwen-7B"
    lora_model_path = "./qwen_muxi_finetuned"
    
    # 1. 加载分词器（关键：强制设置pad_token和pad_token_id）
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        padding_side="left"
    )
    # 强制用eos_token作为pad_token，并同步ID（绕过分词器自动覆盖）
    tokenizer.eos_token = "<|endoftext|>"  # 明确Qwen默认eos_token
    tokenizer.eos_token_id = 151643        # 同步eos_token_id
    tokenizer.pad_token = tokenizer.eos_token  # pad_token=eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id  # 同步pad_token_id
    # 验证设置（确保非None）
    print(f"Pad token验证：{tokenizer.pad_token}（ID：{tokenizer.pad_token_id}）")
    
    # 2. 加载基础模型 + LoRA权重
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
        bf16=False  # 禁用bf16，避免精度冲突
    )
    model = PeftModel.from_pretrained(model, lora_model_path)
    model.eval()  # 评估模式
    
    return model, tokenizer

def generate_answer(model, tokenizer, question):
    """生成回答（移除不必要的padding，避免触发pad_token检查）"""
    # 构造输入格式（与训练一致）
    input_text = f"问：{question}\n答："
    # 分词时不主动padding（单条输入无需padding，避免触发pad_token依赖）
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=False  # 关键：单条输入不需要padding，避免报错
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    
    # 生成回答
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.6,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # 解码结果
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer.split("答：")[-1].strip()

if __name__ == "__main__":
    try:
        print("正在加载模型...（首次加载可能需要10秒左右）")
        model, tokenizer = load_model_and_tokenizer()
        print("模型加载完成！")
        print("="*50)
        print("提示：输入GPU相关问题（如“NVIDIA A100显存多少”），输入“aass”退出")
        print("="*50)
        
        while True:
            user_input = input("\n请输入你的问题：")
            if user_input.strip().lower() == "aass":
                print("程序已退出，再见！")
                break
            if not user_input.strip():
                print("请输入有效的问题哦～")
                continue
            print("模型思考中...")
            answer = generate_answer(model, tokenizer, user_input)
            print(f"\n模型回答：{answer}")
    except Exception as e:
        print(f"运行出错：{str(e)}")