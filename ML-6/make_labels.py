import re, csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "water-treatment.data")
NAMES = os.path.join(HERE, "data", "water-treatment.names")

dates = [line.split(",")[0].strip() for line in open(DATA, encoding="utf-8", errors="ignore") if line.strip()]
pos = {d: i for i, d in enumerate(dates)}
assert len(pos) == len(dates), "в файле данных есть повторяющиеся даты"

txt = open(NAMES, encoding="utf-8", errors="ignore").read()
txt = txt[txt.index("9. Class Distribution"):]
txt = txt[:txt.index("Comments to the data file")]
txt = re.sub(r"D-4/8/91\s+D-9/8/91", "D-4/8/91 to D-8/8/91, D-9/8/91", txt)
blocks = re.split(r"--\s*Class\s+(\d+):", txt)[1:]
tok = re.compile(r"D-\d+/\d+/\d+(?:\s+to\s+D-\d+/\d+/\d+)?")

label = {}
for cid, body in zip(blocks[0::2], blocks[1::2]):
    cid = int(cid)
    for m in tok.findall(body):
        parts = re.findall(r"D-\d+/\d+/\d+", m)
        if len(parts) == 1:
            idx = [pos[parts[0]]]
        else:
            a, b = pos[parts[0]], pos[parts[1]]
            idx = range(min(a, b), max(a, b) + 1)
        for i in idx:
            if i in label and label[i] != cid:
                raise SystemExit(f"конфликт: {dates[i]} в классах {label[i]} и {cid}")
            label[i] = cid
missing = [dates[i] for i in range(len(dates)) if i not in label]
print("размечено:", len(label), "из", len(dates), "| без класса:", len(missing), missing[:5])
with open(os.path.join(HERE, "data", "labels.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["date", "class_id"])
    for i, d in enumerate(dates):
        w.writerow([d, label.get(i, -1)])
from collections import Counter
print(sorted(Counter(label.values()).items()))
