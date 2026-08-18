import os
import json
import argparse
from glob import glob
from tqdm import tqdm


def read_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def semantics_to_text(semantics):
    parts = []
    for sem in semantics:
        domain = sem.get("domain", "")
        for intent_obj in sem.get("intents", []):
            intent = intent_obj.get("intent", "")
            slots = intent_obj.get("slots", [])
            slot_parts = []
            for s in slots:
                name = s.get("name", "")
                value = s.get("value", "")
                if name and value:
                    slot_parts.append(f"{name}={value}")
            if slot_parts:
                parts.append(f"领域={domain}；意图={intent}；槽位=" + "；".join(slot_parts))
            else:
                parts.append(f"领域={domain}；意图={intent}")
    return "\n".join(parts)


def convert_split(base_dir, split, out_path):
    split_dir = os.path.join(base_dir, split)

    files = []
    for sub in ["one_domain_data", "cross_data", "cross_data_multi", "null_data"]:
        files.extend(glob(os.path.join(split_dir, sub, "*.json")))

    out = []

    for path in tqdm(files, desc=split):
        if "__MACOSX" in path or os.path.basename(path).startswith("."):
            continue

        category = os.path.splitext(os.path.basename(path))[0]

        try:
            items = read_jsonl(path)
        except Exception as e:
            print(f"Skip {path}: {e}")
            continue

        for idx, item in enumerate(items):
            user_input = item.get("input", "")
            semantics = item.get("semantics", [])
            output = semantics_to_text(semantics)

            if not user_input or not output:
                continue

            out.append({
                "id": f"mivs_{split}_{category}_{idx}",
                "instruction": "请识别以下车载用户指令的语义信息，包括领域、意图和槽位。",
                "input": user_input,
                "output": output,
                "category": category
            })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved: {out_path}")
    print(f"Converted: {len(out)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    for split in ["train", "valid", "test"]:
        convert_split(args.base_dir, split, os.path.join(args.out_dir, f"{split}.json"))


if __name__ == "__main__":
    main()
