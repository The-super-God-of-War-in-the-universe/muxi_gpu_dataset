# vllm_inference_final.py
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer
import torch

def load_vllm_model():
    base_model_path = "/root/notebook/dataset/Qwen/Qwen-7B"
    lora_model_path = "./qwen_muxi_finetuned"
    
    # 1. 加载分词器（与训练一致）
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 2. 强制检查 GPU，指定设备（核心修复）
    if not torch.cuda.is_available():
        raise Exception("未检测到 GPU！vLLM 需 GPU 运行")
    device = f"cuda:0"  # 指定第一个 GPU 设备
    
    # 3. 初始化 vLLM 模型（指定设备 + 启用 LoRA）
    llm = LLM(
        model=base_model_path,
        device=device,  # 强制指定 GPU 设备
        enable_lora=True,
        tensor_parallel_size=1,  # 单 GPU 并行数
        gpu_memory_utilization=0.7,  # 降低内存占用，避免 OOM
        trust_remote_code=True,
        dtype="float16",
        disable_log_stats=True,  # 关闭冗余日志
    )
    
    # 4. 配置 LoRA 请求
    lora_request = LoRARequest(
        name="gpu_qna_lora",
        lora_id=1,
        lora_path=lora_model_path
    )
    
    # 5. 生成参数（保持稳定）
    sampling_params = SamplingParams(
        max_tokens=150,
        temperature=0.3,
        top_p=0.9,
        stop_token_ids=[tokenizer.eos_token_id],
    )
    
    return llm, tokenizer, sampling_params, lora_request

def generate_answer(llm, tokenizer, sampling_params, lora_request, question):
    input_text = f"问：{question}\n答："
    prompts = [input_text]
    # 生成回答（传入 LoRA 请求）
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    answer = outputs[0].outputs[0].text.strip()
    return answer

if __name__ == "__main__":
    try:
        print("正在加载 vLLM 优化模型...（首次加载约10-15秒）")
        llm, tokenizer, sampling_params, lora_request = load_vllm_model()
        print("✅ 模型加载完成！vLLM 推理加速已启用～")
        print("="*50)
        print("提示：输入GPU相关问题，输入“aass”退出")
        print("="*50)
        
        while True:
            user_input = input("\n请输入你的问题：")
            if user_input.strip().lower() == "aass":
                print("程序已退出，再见！")
                break
            if not user_input.strip():
                print("请输入有效的问题哦～")
                continue
            print("模型思考中...（vLLM 加速中）")
            answer = generate_answer(llm, tokenizer, sampling_params, lora_request, user_input)
            print(f"\n模型回答：{answer}")
    except Exception as e:
        print(f"❌ 运行出错：{str(e)}")
        print("提示：若提示‘未检测到 GPU’，请确认服务器已挂载 GPU 且驱动正常")