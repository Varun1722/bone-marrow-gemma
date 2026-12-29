"""common.py: what training and evaluation share: the dataset, the prompt, the model loader, and answer scoring.

    python3 common.py          self-test of the answer parser and the metrics; downloads nothing
"""
import random
import re

MODEL = "google/medgemma-2-E4B-it"
DATASET = "ekim15/bone_marrow_cell_dataset"
SOFT_TOKENS = 280      # tokens per image, as in Google's fine-tuning notebook

# The dataset's label order, and the name TCIA gives each abbreviation.
ABBR = "ABE ART BAS BLA EBO EOS FGC HAC KSC LYI LYT MMZ MON MYB NGB NGS NIF OTH PEB PLM PMO".split()
NAMES = ["abnormal eosinophil", "artefact", "basophil", "blast", "erythroblast", "eosinophil", "faggot cell",
         "hairy cell", "smudge cell", "immature lymphocyte", "lymphocyte", "metamyelocyte", "monocyte", "myelocyte",
         "band neutrophil", "segmented neutrophil", "not identifiable", "other cell", "proerythroblast", "plasma cell",
         "promyelocyte"]
CLASSES = [f"{chr(65 + i)}: {n}" for i, n in enumerate(NAMES)]      # "A: abnormal eosinophil" ... "U: promyelocyte"
PROMPT = "What is the most likely cell type shown in the bone marrow smear image?\n" + "\n".join(CLASSES)


def subset(split, per_class=None, n=None, seed=42):
    """A shuffled part of one split: at most `per_class` images of each class, then the first `n` of those."""
    from datasets import load_dataset
    from PIL import ImageFile
    # One training image (a myelocyte) has a damaged JPEG stream and would stop a run when it comes up; this decodes
    # what is readable. Dropping it instead would change the data order that a resumed run relies on.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    ds = load_dataset(DATASET, split=split)
    assert ds.features["label"].names == ABBR, "the dataset's label order no longer matches ABBR"
    labels = list(ds["label"])
    idx = list(range(len(labels)))
    random.Random(seed).shuffle(idx)                # the train split is stored sorted by class
    if per_class:
        seen = [0] * len(ABBR)
        kept = []
        for i in idx:
            if seen[labels[i]] < per_class:
                seen[labels[i]] += 1
                kept.append(i)
        idx = kept
    return ds.select(idx[:n])


PBC = "chehablab/PBC"       # blood cells imaged at another hospital; used for testing only, never for training
# The PBC filename prefixes that name one of the classes above. Its platelets and unsorted granulocytes have no match.
PBC_CLASS = dict(BA="BAS", EO="EOS", ERB="EBO", LY="LYT", MO="MON", MY="MYB", MMY="MMZ", PMY="PMO", BNE="NGB", SNE="NGS")


def external(n=None, seed=42):
    """The first `n` of the shuffled PBC images whose type is one of our classes, labelled with our class numbers."""
    from datasets import load_dataset
    ds = load_dataset(PBC, split="train")
    idx = [i for i, s in enumerate(ds["cell_subtype"]) if s in PBC_CLASS]
    random.Random(seed).shuffle(idx)
    ds = ds.select(idx[:n])
    return ds.remove_columns("label").add_column("label", [ABBR.index(PBC_CLASS[s]) for s in ds["cell_subtype"]])


def messages(image=None, label=None):
    """The chat for one cell: the image and the question, and the answer when `label` is given (training)."""
    picture = {"type": "image"} if image is None else {"type": "image", "image": image}
    chat = [{"role": "user", "content": [picture, {"type": "text", "text": PROMPT}]}]
    if label is not None:
        chat.append({"role": "assistant", "content": [{"type": "text", "text": CLASSES[label]}]})
    return chat


def load(model_id, padding_side):
    """The processor and the 16-bit model. Pad on the right for training and on the left for generation."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    proc.image_processor.max_soft_tokens = SOFT_TOKENS
    proc.tokenizer.padding_side = padding_side
    # use_kernels=False: by default transformers fetches optimized kernels from the Hub whenever the model switches
    # between eval and train mode, and those requests can hit the Hub's rate limit and stop a run
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto", use_kernels=False)
    return proc, model


def parse(text):
    """The class an answer names, or -1. Reads "L: metamyelocyte", "(L) metamyelocyte", a class name, a lone letter."""
    t = text.strip().lower().replace("artifact", "artefact")
    for i, name in enumerate(NAMES):                # the two forms Google's notebook accepts
        letter = chr(97 + i)
        if f"{letter}: {name}" in t or f"({letter}) {name}" in t:
            return i
    # The untuned model answers "the most likely cell type is a **lymphocyte**" and then explains, naming other
    # cell types as it does, so the class named first is the answer.
    first = None
    for i in sorted(range(len(NAMES)), key=lambda i: -len(NAMES[i])):      # longest first: "proerythroblast" before "erythroblast"
        at = t.find(NAMES[i])
        if at >= 0:
            first = min(first or (at, i), (at, i))
            t = t.replace(NAMES[i], " " * len(NAMES[i]))                    # same length, so positions still compare
    if first:
        return first[1]
    m = re.fullmatch(r"\(?([a-u])\)?[.:]?", t.strip())
    return ord(m.group(1)) - 97 if m else -1


def metrics(preds, refs):
    """Accuracy, weighted F1 (what Google's notebook reports) and macro F1, both over the classes present in `refs`."""
    f1 = {}
    for c in set(refs):
        hit = sum(p == c and r == c for p, r in zip(preds, refs))
        f1[c] = 2 * hit / (preds.count(c) + refs.count(c))
    return dict(accuracy=sum(p == r for p, r in zip(preds, refs)) / len(refs),
                f1_weighted=sum(refs.count(c) * f for c, f in f1.items()) / len(refs),
                f1_macro=sum(f1.values()) / len(f1),
                unparsed=preds.count(-1))


def selftest():
    assert len(ABBR) == len(NAMES) == 21 and CLASSES[11] == "L: metamyelocyte" and CLASSES[20] == "U: promyelocyte"
    for text, want in [("L: metamyelocyte", 11), ("The answer is (E) erythroblast.", 4), ("S: proerythroblast", 18),
                       ("This is a proerythroblast.", 18), ("Erythroblasts", 4), ("an abnormal eosinophil", 0),
                       ("Eosinophil", 5), ("immature lymphocyte", 9), ("It looks like an artifact", 1), ("U", 20),
                       ("(c).", 2), ("K: lymphocyte\n", 10), ("a neutrophil", -1), ("", -1), ("I cannot tell", -1),
                       ("Based on the image, the most likely cell type is a **lymphocyte**.\n\nIt is smaller than a blast", 10),
                       ("Not an erythroblast: a proerythroblast or a blast", 4),
                       ("Based on the image, it is impossible to determine the cell type.", -1)]:
        assert parse(text) == want, (text, parse(text), want)
    m = metrics([0, 0, 1, -1], [0, 1, 1, 1])        # class 0: F1 2/3, class 1: F1 1/2
    assert m["accuracy"] == 0.5 and m["unparsed"] == 1
    assert abs(m["f1_macro"] - (2 / 3 + 1 / 2) / 2) < 1e-12 and abs(m["f1_weighted"] - (2 / 3 + 3 * 1 / 2) / 4) < 1e-12
    print("ok")


if __name__ == "__main__":
    selftest()
