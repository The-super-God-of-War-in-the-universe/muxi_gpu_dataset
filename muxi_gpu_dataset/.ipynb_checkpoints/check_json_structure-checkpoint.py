# 查看原始JSON结构的脚本：check_json_structure.py
import json

def check_json_structure(raw_json_path):
    with open(raw_json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # 取第一个MD文件的结构示例
    if raw_data:
        first_filename = list(raw_data.keys())[0]
        first_info = raw_data[first_filename]
        print(f"=== 第一个文件：{first_filename} 的结构 ===")
        print(f"所有字段名：{list(first_info.keys())}")  # 打印该文件下的所有字段
        print("\n=== 每个字段的类型和前100字符（若为字符串）===")
        for key, value in first_info.items():
            print(f"字段名：{key}")
            print(f"  类型：{type(value).__name__}")
            if isinstance(value, str):
                print(f"  内容（前100字符）：{value[:100]}...")
            elif isinstance(value, dict):
                print(f"  子字段：{list(value.keys())}")  # 若字段是字典，打印子字段
            print("-" * 50)

if __name__ == "__main__":
    check_json_structure("gpu_raw_json.json")