# validate_part4.py
import json, sys
p = r"C:\Users\Sumukh\Documents\W.A.I.T\part4.txt"  # place your file in the project root and name it part4.txt
bad = False
with open(p, encoding="utf8") as f:
    for i, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except Exception as e:
            print(f"JSON error on line {i}: {e}")
            bad = True
            break
        # basic structure check
        if not isinstance(j, dict) or "messages" not in j:
            print(f"Structure error on line {i}: missing 'messages' key")
            bad = True
            break
        if not isinstance(j["messages"], list):
            print(f"Structure error on line {i}: 'messages' is not a list")
            bad = True
            break
print("Validation", "FAILED" if bad else "OK")
if bad:
    sys.exit(1)
