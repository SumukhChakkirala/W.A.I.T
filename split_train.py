# split_train_valid.py
import random, shutil, os
src = r"C:\Users\Sumukh\Documents\W.A.I.T\part4.txt"
train_out = "train.jsonl"
valid_out = "valid.jsonl"

with open(src, encoding="utf8") as f:
    lines = [l for l in f if l.strip()]
random.shuffle(lines)
n = len(lines)
k = max(1, int(0.05 * n))  # 5% validation
with open(valid_out, "w", encoding="utf8") as v:
    v.writelines(lines[:k])
with open(train_out, "w", encoding="utf8") as t:
    t.writelines(lines[k:])
print(f"Split {n} lines -> train: {n-k}, valid: {k}")
print("Wrote:", os.path.abspath(train_out), os.path.abspath(valid_out))
