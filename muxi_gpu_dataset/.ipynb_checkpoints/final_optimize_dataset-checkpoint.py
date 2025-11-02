import json
from collections import defaultdict

def optimize_dataset(input_path, output_path):
    # 1. 加载原始训练集
    with open(input_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    # 2. 按问题去重，合并来源章节
    question_map = defaultdict(dict)
    for item in dataset:
        q = item["question"]
        if q not in question_map:
            # 新问题：直接存入
            question_map[q] = {
                "answer": item["answer"],
                "tag": item["tag"],
                "source": [item["source"]]
            }
        else:
            # 重复问题：合并来源
            existing_sources = question_map[q]["source"]
            new_source = item["source"]
            if new_source not in existing_sources:
                question_map[q]["source"].append(new_source)
    
    # 3. 格式化输出（来源用逗号拼接）
    optimized_dataset = []
    for q, info in question_map.items():
        optimized_dataset.append({
            "question": q,
            "answer": info["answer"],
            "tag": info["tag"],
            "source": "、".join(info["source"])  # 合并来源，如"PMPP教材-ch1、ch2"
        })
    
    # 4. 按章节排序（可选，提升可读性）
    optimized_dataset.sort(key=lambda x: x["source"])
    
    # 5. 保存优化后的训练集
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(optimized_dataset, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 优化完成！去重前{len(dataset)}条，去重后{len(optimized_dataset)}条")
    print(f"📁 保存路径：{output_path}")

if __name__ == "__main__":
    optimize_dataset(
        input_path="muxi_gpu_qna.json",  # 你的原始训练集
        output_path="muxi_gpu_qna_optimized.json"  # 优化后的最终训练集
    )