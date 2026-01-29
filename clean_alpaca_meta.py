'''
Step 2
代码将 ../datasets_alpaca中的文件夹中的所有json或jsonl文件，依次递归地处理，将meta字段删除，只保留instruction，input，output；并存储于../datasets_alpaca_flat下。全处理完以后逐条验证一下
'''
import os
import json
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import hashlib

# ================== 高性能 JSON（可选） ==================
try:
    import orjson
    fast_json = True
except:
    fast_json = False

# ================== 配置区 ==================
SRC_DIR = "../datasets_alpaca"
OUT_DIR = "../datasets_alpaca_flat"

SKIP_FILES = {".convert_progress.json"}
VALID_KEYS = {"instruction", "input", "output"}

# ================== 工具函数 ==================

def fast_load(s):
    if fast_json:
        return orjson.loads(s)
    return json.loads(s)

def fast_dump(obj):
    if fast_json:
        return orjson.dumps(obj).decode("utf-8")
    return json.dumps(obj, ensure_ascii=False)

def normalize(obj: dict):
    return {
        "instruction": obj.get("instruction", ""),
        "input": obj.get("input", ""),
        "output": obj.get("output", "")
    }

def safe_name(path):
    """
    防止同名文件冲突：用路径hash
    """
    h = hashlib.md5(path.encode("utf-8")).hexdigest()[:8]
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    return f"{name}_{h}.jsonl"

# ================== 扫描 ==================

def scan_files(base_dir):
    targets = []
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f in SKIP_FILES:
                continue
            if f.startswith("."):
                continue
            if f.endswith(".json") or f.endswith(".jsonl"):
                targets.append(os.path.join(root, f))
    return targets

# ================== 单文件处理 ==================

def process_file(path):
    ok = 0
    bad = 0

    out_name = safe_name(path)
    out_path = os.path.join(OUT_DIR, out_name)
    tmp_path = out_path + ".tmp"

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fin, \
             open(tmp_path, "w", encoding="utf-8") as fout:

            # jsonl
            if path.endswith(".jsonl"):
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = fast_load(line)
                        if isinstance(obj, dict):
                            if "meta" in obj:
                                obj.pop("meta")
                            obj = normalize(obj)
                            fout.write(fast_dump(obj) + "\n")
                            ok += 1
                        else:
                            bad += 1
                    except:
                        bad += 1

            # json (list)
            else:
                data = json.load(fin)
                if isinstance(data, list):
                    for obj in data:
                        try:
                            if "meta" in obj:
                                obj.pop("meta")
                            obj = normalize(obj)
                            fout.write(fast_dump(obj) + "\n")
                            ok += 1
                        except:
                            bad += 1
                else:
                    bad += 1

        os.replace(tmp_path, out_path)
        return (path, out_path, ok, bad, None)

    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return (path, out_path, 0, 0, str(e))

# ================== 校验 ==================

def validate_file(path):
    total = 0
    bad = 0
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    obj = fast_load(line)
                    if set(obj.keys()) != VALID_KEYS:
                        bad += 1
                except:
                    bad += 1
        return (path, total, bad)
    except:
        return (path, 0, 0)

# ================== 主流程 ==================

def main():
    print(f"[SCAN] {SRC_DIR}")
    files = scan_files(SRC_DIR)

    print(f"[FOUND] {len(files)} files")

    os.makedirs(OUT_DIR, exist_ok=True)

    workers = min(cpu_count(), 12)
    print(f"[WORKERS] {workers}")

    results = []
    with Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(process_file, files), total=len(files), desc="Processing"):
            results.append(r)

    # ===== 统计 =====
    err_files = []
    total_ok = 0
    total_bad = 0

    for src, out, ok, bad, err in results:
        total_ok += ok
        total_bad += bad
        if err:
            err_files.append((src, err))

    print("\n========== PROCESS SUMMARY ==========")
    print(f"Total files   : {len(files)}")
    print(f"Total records : {total_ok}")
    print(f"Bad records   : {total_bad}")
    print(f"Error files   : {len(err_files)}")

    if err_files:
        print("\n[ERROR FILES]")
        for p, e in err_files[:10]:
            print(" -", p, e)

    # ===== 校验 =====
    print("\n[VALIDATE] validating jsonl outputs ...")

    out_files = [os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR) if f.endswith(".jsonl")]

    val_results = []
    with Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(validate_file, out_files), total=len(out_files), desc="Validating"):
            val_results.append(r)

    v_total = 0
    v_bad = 0
    v_bad_files = []

    for p, total, bad in val_results:
        v_total += total
        v_bad += bad
        if bad > 0:
            v_bad_files.append((p, bad, total))

    print("\n========== VALIDATION SUMMARY ==========")
    print(f"Total rows checked : {v_total}")
    print(f"Bad rows          : {v_bad}")
    print(f"Bad files         : {len(v_bad_files)}")

    if v_bad_files:
        print("\n[STRUCTURE ERROR FILES]")
        for p, b, t in v_bad_files[:10]:
            print(f" - {p} : {b}/{t} bad")

    print("\n[DONE] All files cleaned → flattened → jsonl → validated")

# ================== 入口 ==================

if __name__ == "__main__":
    main()