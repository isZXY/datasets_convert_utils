'''
Step 1
将../datasets中的文件夹中的所有json或jsonl文件，依次递归地转换为alpaca格式，并保留原路径存储到../datasets_alpaca中。
保留
{
  "instruction": "计算这些物品的总费用。 ",
  "input": "输入：汽车 - $3000，衣服 - $100，书 - $20。",
  "output": "汽车、衣服和书的总费用为 $3000 + $100 + $20 = $3120。",
  "meta":{所有其他字段都放在这里面}
},

如果一条jsonl字段中有多个instruction、input、output指令，只保留第一个
支持断点继续，通过文件计算md5，记录于.convert_progress.json来实现
'''


import os
import json
import random
import sys
import hashlib
from typing import Dict, Any, List

LAST_FIELD_MAPPING = None


SRC_ROOT = "../datasets"
DST_ROOT = "../datasets_alpaca"
PROGRESS_FILE = "../datasets_alpaca/.convert_progress.json"

# =========================
# 工具函数
# =========================

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_progress(progress):
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)

def file_hash(path: str, chunk_size: int = 1024 * 1024) -> str:
    total = os.path.getsize(path)
    read = 0

    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            read += len(chunk)

            # ===== 进度条 =====
            percent = read / total * 100 if total else 100
            bar_len = 30
            filled = int(bar_len * percent / 100)
            bar = "=" * filled + "-" * (bar_len - filled)

            sys.stdout.write(
                f"\r🔍 hashing {os.path.basename(path)} [{bar}] {percent:6.2f}%"
            )
            sys.stdout.flush()

    sys.stdout.write("\n")
    return h.hexdigest()

def flatten_json(obj: Any, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten_json(v, f"{prefix}.{k}" if prefix else k, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten_json(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = obj
    return out

def read_json_or_jsonl(path: str) -> List[Dict]:
    data = []

    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            try:
                obj = json.load(f)
                if isinstance(obj, list):
                    return obj
                else:
                    return [obj]
            except json.JSONDecodeError:
                pass  # fallback

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    return data

# =========================
# 字段交互映射
# =========================

def infer_field_mapping(samples: List[Dict]) -> Dict[str, str]:
    global LAST_FIELD_MAPPING

    BLUE = "\033[94m"
    RESET = "\033[0m"


    print("\n==== 随机样本展示（flatten 后） ====\n")

    flat_samples = []
    for s in samples:
        flat = flatten_json(s)
        flat_samples.append(flat)

    for i, fs in enumerate(flat_samples):
        print(f"\n--- Sample {i+1} ---")
        for k, v in list(fs.items())[:30]:
            # 字段名蓝色，值原样
            print(f"{BLUE}{k}{RESET}: {v}")


    if LAST_FIELD_MAPPING is not None:
        print(
            f"\n👉 检测到上一次字段映射："
            f"\n   instruction: {BLUE}{LAST_FIELD_MAPPING['instruction']}{RESET}"
            f"\n   input:       {BLUE}{LAST_FIELD_MAPPING['input']}{RESET}"
            f"\n   output:      {BLUE}{LAST_FIELD_MAPPING['output']}{RESET}"
        )
        choice = input(
            f"\n回车 / 输入 y 复用，输入 n 重新指定，按s跳过："
        ).strip().lower()

        if choice in ("", "y"):
            print("✅ 已复用上一次字段映射")
            return LAST_FIELD_MAPPING

        if choice in ("s", "skip"):
            print("⏭️  已跳过该文件（本次运行）")
            return None


    def ask(name):
        return input(
            f"\n请输入 {BLUE}{name}{RESET} 对应的字段路径（如 conversation[0].instruction）："
        ).strip()

    mapping = {
        "instruction": ask("instruction"),
        "input": ask("input（可留空）"),
        "output": ask("output"),
    }

    LAST_FIELD_MAPPING = mapping
    return mapping


# =========================
# 主处理逻辑
# =========================

def convert_file(src_path: str, dst_path: str, progress: Dict):
    file_id = file_hash(src_path)
    if progress.get(src_path) == file_id:
        print("已完成，跳过\n -----------------------\n")
        return  # 已完成

    records = read_json_or_jsonl(src_path)
    if not records:
        progress[src_path] = file_id
        return

    # 抽样
    samples = random.sample(records, min(2, len(records)))
    field_map = infer_field_mapping(samples)

    if field_map is None:
        return # 本次运行跳过，不留任何记录

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    with open(dst_path, "w", encoding="utf-8") as fout:
        for r in records:
            flat = flatten_json(r)

            inst = flat.get(field_map["instruction"], "")
            inp = flat.get(field_map["input"], "") if field_map["input"] else ""
            out = flat.get(field_map["output"], "")

            meta = {
                k: v for k, v in flat.items()
                if k not in field_map.values()
            }

            alpaca = {
                "instruction": inst,
                "input": inp,
                "output": out,
                "meta": meta
            }

            fout.write(json.dumps(alpaca, ensure_ascii=False) + "\n")

    progress[src_path] = file_id
    save_progress(progress)

def main():
    progress = load_progress()

    for root, _, files in os.walk(SRC_ROOT):
        for fn in files:
            if not (fn.endswith(".json") or fn.endswith(".jsonl")):
                continue

            src_path = os.path.join(root, fn)
            rel = os.path.relpath(src_path, SRC_ROOT)
            dst_path = os.path.join(DST_ROOT, rel)
            dst_path = os.path.splitext(dst_path)[0] + ".jsonl"

            print(f"\n>>> 处理文件：{src_path}")
            convert_file(src_path, dst_path, progress)

    print("\n✅ 全部完成")

if __name__ == "__main__":
    main()