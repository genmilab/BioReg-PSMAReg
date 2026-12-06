"""Write the held-out split file outputs/holdout16.json.

It is the dataset JSON with `validation_paired` replaced by the 16 held-out paired training
subjects (bioreg.data.subject_split), so that tools written for the validation split (the SITReg
cascade and the organisers' baseline) run on the held-out pairs.

    python train/make_split.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                      # noqa: E402
from bioreg.data import subject_split         # noqa: E402

KEEP = ["subject", "Baseline CT", "Baseline CT Label", "Baseline PET", "Follow-up 01 CT",
        "Follow-up 01 CT Label", "Follow-up 01 Date", "Follow-up 01 PET", "Follow-up 01 PET Label"]


def main():
    d = json.load(open(paths.DATASET_JSON))
    _, held_out = subject_split(paths.DATASET_JSON, 16)
    pairs = []
    for e in d["training_paired"]:
        if e["subject"] in held_out and "Follow-up 01 CT" in e:
            e = {k: e[k] for k in KEEP if k in e}
            e["CT"], e["CT Label"] = e["Baseline CT"], e["Baseline CT Label"]   # keys the baseline code expects
            pairs.append(e)
    d["validation_paired"] = pairs
    os.makedirs(paths.OUTPUTS, exist_ok=True)
    json.dump(d, open(paths.HOLDOUT_JSON, "w"))
    print(f"wrote {paths.HOLDOUT_JSON} with {len(pairs)} held-out pairs")


if __name__ == "__main__":
    main()
