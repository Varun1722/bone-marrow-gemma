"""train.py: fine-tune MedGemma on bone marrow cell images with LoRA.

    python3 train.py                                        about 29,000 images, one pass; adapter goes to runs/lora
    python3 train.py --per-class 100 --out runs/smoke       a few minutes, to check the setup

Rerunning with the same --out resumes from its last checkpoint.
"""
import argparse
import json
import os
import time

from common import CLASSES, MODEL, load, messages, subset

# Every linear layer of the language model and of the vision encoder, as in Google's notebook. The vision encoder
# wraps its linear layers, so the inner `.linear` module is the target there.
_PROJ = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
TARGETS = rf".*language_model.*\.{_PROJ}|.*vision_tower.*\.{_PROJ}\.linear"


def main(model_id=MODEL, per_class=2000, epochs=1.0, batch=4, lr=2e-4, out="runs/lora"):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    proc, model = load(model_id, "right")
    tok = proc.tokenizer
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias="none",
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(rows):
        texts = [proc.apply_chat_template(messages(label=r["label"]), add_generation_prompt=False, tokenize=False).strip()
                 for r in rows]
        b = proc(text=texts, images=[[r["image"].convert("RGB")] for r in rows], return_tensors="pt", padding=True)
        labels = b["input_ids"].clone()
        for skip in (tok.pad_token_id, tok.boi_token_id, tok.image_token_id, tok.eoi_token_id):    # no loss on padding or image slots
            labels[labels == skip] = -100
        b["labels"] = labels
        return b

    train, val = subset("train", per_class=per_class), subset("validation", n=200)
    print(f"training on {len(train)} images, {len(CLASSES)} classes", flush=True)
    args = TrainingArguments(
        output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        gradient_accumulation_steps=max(1, 16 // batch),                # 16 images per update, whatever fits in memory
        optim="adamw_torch_fused", learning_rate=lr, lr_scheduler_type="linear", max_grad_norm=0.3, bf16=True,
        logging_steps=25, eval_strategy="steps", eval_steps=250, save_strategy="steps", save_steps=250, save_total_limit=1,
        report_to="none", remove_unused_columns=False, label_names=["labels"])
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out) if os.path.isdir(out) else None)
    model.save_pretrained(out)
    json.dump(dict(model=model_id, images=len(train), per_class=per_class, epochs=epochs, batch=batch, lr=lr,
                   seconds=round(time.time() - t0),
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if torch.cuda.is_available() else None,
                   log=trainer.state.log_history), open(f"{out}/train.json", "w"), indent=1)
    print(f"adapter saved to {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", dest="model_id", default=MODEL)
    ap.add_argument("--per-class", type=int, default=2000, help="at most this many training images of each cell type")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4, help="images per step; halve it if the GPU runs out of memory")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="runs/lora")
    main(**vars(ap.parse_args()))
