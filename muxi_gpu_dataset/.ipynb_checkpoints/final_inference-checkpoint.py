# 作业要求：智能体可运行，适配微调后的模型
from unsloth import FastLanguageModel
import torch

def load_model_and_tokenizer():
    # 加载Unsloth微调后的模型（作业要求：使用微调后的文件）
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="/root/notebook/dataset/Qwen/Qwen-7B",
        peft_model_name="./qwen_muxi_finetuned_unsloth",  # 你的LoRA模型路径
        load_in_4bit=True,
        max_seq_length=2048,
        trust_remote_code=True,
    )
    
    # 配置tokenizer（修复pad_token问题）
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 自动适配GPU/CPU（解决服务器无GPU问题）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model, tokenizer, device

def generate_answer(model, tokenizer, device, question):
    # 构建输入格式（与训练一致，确保回答准确）
    input_text = f"问：{question}\n答："
    
    # 编码输入
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
        padding=False
    ).to(device)
    
    # 生成回答（参数稳定，避免跑题）
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # 解码结果
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).split("答：")[-1].strip()
    return answer

if __name__ == "__main__":
    try:
        print("正在加载GPU学习智能体...（首次加载约10秒）")
        model, tokenizer, device = load_model_and_tokenizer()
        print(f"✅ 智能体加载完成！当前运行设备：{device}")
        print("="*50)
        print("提示：输入教材蓝色画勾部分的GPU问题，输入“aass”退出")
        print("="*50)
        
        while True:
            user_input = input("\n请输入你的问题：")
            if user_input.strip().lower() == "aass":
                print("程序已退出，再见！")
                break
            if not user_input.strip():
                print("请输入有效的问题哦～")
                continue
            print("智能体思考中...")
            answer = generate_answer(model, tokenizer, device, user_input)
            print(f"\n智能体回答：{answer}")
    except Exception as e:
        print(f"❌ 运行出错：{str(e)}")