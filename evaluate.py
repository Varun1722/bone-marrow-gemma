"""evaluate.py: score MedGemma on bone marrow test images, before or after fine-tuning.

    python3 evaluate.py --tag base                              the untouched model
    python3 evaluate.py --tag tuned --adapter runs/lora         the model with the fine-tuned adapter

Both runs see the same 1,000 test images, the same prompt and the same decoding. Results go to runs/<tag>.json.
Add `--data pbc` to score blood cell images from another hospital instead (see common.external).
"""
import argparse
import json
import os
import time

from common import ABBR, MODEL, external, load, messages, metrics, parse, subset


def main(tag, model_id=MODEL, adapter="", n=1000, batch=16, data="test"):
    from transformers import pipeline

    proc, model = load(model_id, "left")
    if adapter:
        model.load_adapter(adapter)             # kept apart from the 16-bit weights: merging would round the update away
    pipe = pipeline("image-text-to-text", model=model, processor=proc)
    pipe.model.generation_config.do_sample = False                      # greedy, as in Google's notebook
    pipe.model.generation_config.pad_token_id = proc.tokenizer.eos_token_id
    pipe.model.generation_config.max_length = None

    test = external(n) if data == "pbc" else subset("test", n=n)
    chats = [messages(image=img.convert("RGB")) for img in test["image"]]
    t0 = time.time()
    outs = pipe(text=chats, max_new_tokens=40, batch_size=batch, return_full_text=False)
    texts = [o[0]["generated_text"] for o in outs]
    refs, preds = list(test["label"]), [parse(t) for t in texts]
    res = dict(tag=tag, model=model_id, adapter=adapter, data=data, n=len(refs), **metrics(preds, refs), seconds=round(time.time() - t0),
               rows=[dict(ref=ABBR[r], pred=ABBR[p] if p >= 0 else None, text=t) for r, p, t in zip(refs, preds, texts)])
    os.makedirs("runs", exist_ok=True)
    json.dump(res, open(f"runs/{tag}.json", "w"), indent=1)
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="name of the result file under runs/")
    ap.add_argument("--model", dest="model_id", default=MODEL)
    ap.add_argument("--adapter", default="", help="folder written by train.py")
    ap.add_argument("--n", type=int, default=1000, help="number of test images")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--data", choices=["test", "pbc"], default="test", help="pbc: images from another hospital")
    main(**vars(ap.parse_args()))
