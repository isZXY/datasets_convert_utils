'''
Step 3
某个文件夹，下面全都是jsonl。把他们注册到llamafactory的dataset_info.json中。并输出一个数据集名集合用于填写配置字段。
'''
import os
import json
import shutil

# ===== 路径配置 =====
SRC_DIR = "/shared/datasets_alpaca_flat"   #  jsonl 文件夹路径，建议使用绝对路径
DST_DATA_DIR = "/home/zhuxuanyu/LlamaFactory/data" #  目标文件夹路径，建议使用绝对路径
DATASET_INFO_PATH = "/home/zhuxuanyu/LlamaFactory/data/dataset_info.json" # 建议使用绝对路径

VALID_EXT = {".jsonl"}
DEFAULT_FORMAT = "alpaca"


def load_dataset_info(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataset_info(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def collect_files(root):
    """只扫描当前目录，不递归"""
    files = []
    for fn in os.listdir(root):
        ext = os.path.splitext(fn)[1].lower()
        if ext in VALID_EXT:
            files.append(os.path.join(root, fn))
    return files


def main():
    os.makedirs(DST_DATA_DIR, exist_ok=True)

    dataset_info = load_dataset_info(DATASET_INFO_PATH)
    found_files = collect_files(SRC_DIR)

    print(f"🔍 Found {len(found_files)} jsonl files")

    new_count = 0
    skip_count = 0
    copy_count = 0
    new_datasets = []   # ⭐ 新注册的数据集名

    for src_path in found_files:
        filename = os.path.basename(src_path)
        dst_path = os.path.join(DST_DATA_DIR, filename)

        dataset_name = os.path.splitext(filename)[0]  # dataset 名 = 文件名

        # ===== 复制文件 =====
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)
            copy_count += 1
        else:
            skip_count += 1

        # ===== 注册 dataset =====
        if dataset_name not in dataset_info:
            dataset_info[dataset_name] = {
                "file_name": filename,
                "formatting": DEFAULT_FORMAT
            }
            new_datasets.append(dataset_name)
            new_count += 1

    save_dataset_info(DATASET_INFO_PATH, dataset_info)

    print("\n===== DONE =====")
    print(f"📁 Total found files : {len(found_files)}")
    print(f"📄 Copied files     : {copy_count}")
    print(f"⏭️  Skipped copies   : {skip_count}")
    print(f"🧾 New registrations: {new_count}")
    print(f"📘 dataset_info.json updated")

    # ===== 训练配置用输出 =====
    if new_datasets:
        dataset_line = "dataset: " + ",".join(new_datasets)
        print("\n🔥 New dataset line for training config:")
        print(dataset_line)
    else:
        print("\nℹ️ No new datasets registered.")


if __name__ == "__main__":
    main()