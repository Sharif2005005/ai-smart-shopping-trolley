"""Makes the score table of the trained model.   Run:  python scores.py        (validation photos)
                                                       python scores.py test   (test photos)
Saves results/SCORES_<split>.md (table for the report) and results/scores_<split>.csv.
"""
import json
import os
import sys

from ultralytics import YOLO

import config


def main(split="val"):
    with open("dataset/data.yaml") as file:        # add the test photos if they are new
        data = json.load(file)
    if os.path.exists("dataset/images/test") and "test" not in data:
        data["test"] = "images/test"
        with open("dataset/data.yaml", "w") as file:
            json.dump(data, file)

    model = YOLO(config.TRAINED_MODEL)
    r = model.val(data="dataset/data.yaml", split=split, workers=0, verbose=False,
                  project=os.path.abspath("results"), name=f"{split}_scores", exist_ok=True)

    counts = {}                                   # how many photos of each product
    for f in os.listdir(f"dataset/labels/{split}"):
        c = int(open(f"dataset/labels/{split}/{f}").read().split()[0])
        counts[c] = counts.get(c, 0) + 1

    rows = []
    for i, c in enumerate(r.box.ap_class_index):
        precision, recall, map50, map50_95 = r.box.class_result(i)
        rows.append((r.names[int(c)], counts.get(int(c), 0), precision, recall, map50, map50_95))
    mp, mr, m50, m5095 = r.box.mean_results()
    total = sum(counts.values())

    table = "| Product | Photos | Precision | Recall | mAP50 | mAP50-95 |\n|---|---|---|---|---|---|\n"
    for n, k, p, rc, a, b in rows:
        table += f"| {n} | {k} | {p:.3f} | {rc:.3f} | {a:.3f} | {b:.3f} |\n"
    table += f"| **All (mean)** | {total} | **{mp:.3f}** | **{mr:.3f}** | **{m50:.3f}** | **{m5095:.3f}** |\n"

    text = f"""# Smart Trolley YOLO11n: scores on the {split.upper()} photos

Model: `{config.TRAINED_MODEL}` (YOLO11n, COCO-pretrained, fine-tuned on our photos)

{table}
**What the columns mean**
- **Precision**: of the boxes YOLO drew, the share that were right.
- **Recall**: of the products really there, the share YOLO found.
- **mAP50**: average precision when a box counts as correct if it overlaps the true box by at least 50% (IoU >= 0.5).
- **mAP50-95**: the same, averaged over stricter overlaps (50% to 95%), so it also rewards tight boxes.

Charts (confusion matrix, precision-recall curve): `results/{split}_scores/`.
"""
    open(f"results/SCORES_{split}.md", "w", encoding="utf-8").write(text)
    with open(f"results/scores_{split}.csv", "w") as out:
        out.write("product,photos,precision,recall,mAP50,mAP50_95\n")
        for n, k, p, rc, a, b in rows:
            out.write(f"{n},{k},{p:.3f},{rc:.3f},{a:.3f},{b:.3f}\n")
        out.write(f"ALL,{total},{mp:.3f},{mr:.3f},{m50:.3f},{m5095:.3f}\n")
    print(table)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
