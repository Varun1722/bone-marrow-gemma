# Fine-tuning MedGemma 2 on bone marrow cell images

A LoRA fine-tune of [MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it) that teaches it to name the cell
type in a microscope image of a bone marrow smear, choosing from 21 types, with a before-and-after test on the same
images. It is sized for one NVIDIA L40S (48 GB) and a session of about five hours.

Classifying these cells is how leukaemia and related diseases are diagnosed. The task was picked because image
classification with a fixed label set is where MedGemma gains most from fine-tuning, and because this image type is
not in the list of public datasets MedGemma 2 was trained on. [NOTES.md](NOTES.md) has the reasoning, the alternatives
that were considered, and the sources.

This is an experiment. Nothing here is validated for clinical use.

## Running it

You need one NVIDIA GPU with 48 GB of memory, Python 3.12, and a Hugging Face account that has accepted the terms on
the [model page](https://huggingface.co/google/medgemma-2-E4B-it). The model (about 15 GB) and the dataset (about
7 GB) download on first use.

```bash
pip install -r requirements.txt
hf auth login                                           # the model is gated
python3 common.py                                       # self-test of the answer parser, no downloads

python3 evaluate.py --tag base                          # 1. score the untouched model
python3 train.py --per-class 20 --out runs/smoke        # 2. a few minutes of training, to check the setup
python3 train.py                                        # 3. the real run: about 29,000 images, one pass
python3 evaluate.py --tag tuned --adapter runs/lora     # 4. score the fine-tuned model
```

Steps 1 and 4 print accuracy and F1 and write `runs/base.json` and `runs/tuned.json`, which also hold every answer
the model gave. Step 3 writes the adapter and `train.json` (loss curve, time, peak memory) to `runs/lora/`. If it is
interrupted, running the same command again resumes from the last checkpoint.

If the GPU runs out of memory in step 3, add `--batch 1`. An update always uses 16 images, whatever the batch.

## What it does

| | |
|:--|:--|
| Data | [ekim15/bone_marrow_cell_dataset](https://huggingface.co/datasets/ekim15/bone_marrow_cell_dataset): 171,374 images of single cells, 250 x 250 pixels, 21 classes |
| Training set | At most 2,000 images of each class from the train split, about 29,000 in all. The classes are very uneven, from 6 images to 23,539, so the cap keeps the common ones from drowning out the rest. |
| Test set | 1,000 images drawn at random from the test split, the same 1,000 for both runs |
| Prompt | The image, the question "What is the most likely cell type shown in the bone marrow smear image?" and the 21 options as `A: abnormal eosinophil` to `U: promyelocyte` |
| Method | LoRA, rank 16, on every linear layer of the language model and the vision encoder; the model itself stays frozen at 16-bit precision |
| Optimizer | AdamW, learning rate 2e-4 with linear decay, 16 images per update, one pass |
| Scoring | Greedy decoding, up to 40 new tokens, thinking off. An answer is read as `L: metamyelocyte`, `(L) metamyelocyte` or a bare letter; failing those, as the first class it names, because the untuned model answers in a sentence and then explains. |

The settings follow Google's
[fine-tuning notebook](https://github.com/Google-Health/medgemma/blob/main/notebooks/supervised_fine_tuning_with_hugging_face.ipynb)
for this model; [NOTES.md](NOTES.md) lists where this differs and why.

## Files

| File | What it is |
|:--|:--|
| `common.py` | The dataset subsets, the prompt, the model loader, the answer parser and the metrics, with a self-test |
| `evaluate.py` | Scores the model, with or without an adapter, on the test images |
| `train.py` | The LoRA fine-tune |
| `NOTES.md` | Why this model, this task and this dataset; what was ruled out; time estimates; sources |

## Limits

* The test images come from the same patients as the training images. The dataset's authors split it at random, and
  this copy has no patient identifiers, so the score says less about cells from a new patient than it appears to.
* No image file appears twice within a split, and validation shares none with the other two. One file is in both
  train and test, with a different label in each, and it falls inside the 1,000-image test subset: at most 0.1
  percentage points on the score.
* One training image (a myelocyte) has a damaged JPEG stream; the last few pixel rows are lost and the rest is used.
  Every other image in the three splits decodes cleanly.
* Four classes have fewer than 60 training images. Accuracy is dominated by the common classes; macro F1 is the number
  that shows how the rare ones fare, and with 1,000 test images some rare classes have one example or none.
* The labels themselves are hard to agree on. The network published with the dataset scores about 73% under strict
  scoring (see NOTES.md), so that, not 100%, is the realistic ceiling.
* One training pass over a capped subset, one seed.

## Licences and credit

The dataset is CC BY 4.0: Matek, C., Krappe, S., Münzenmayer, C., Haferlach, T., & Marr, C. (2021). *An
Expert-Annotated Dataset of Bone Marrow Cytology in Hematologic Malignancies* [Data set]. The Cancer Imaging Archive.
https://doi.org/10.7937/TCIA.AXH3-T579

MedGemma is released under Google's
[Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms).
