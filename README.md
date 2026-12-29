# Fine-tuning MedGemma 2 on bone marrow cell images

A LoRA fine-tune of [MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it) that teaches it to name the cell
type in a microscope image of a bone marrow smear, choosing from 21 types, with a before-and-after test on the same
images. On one NVIDIA L40S (48 GB) the whole experiment takes under three hours.

Classifying these cells is how leukaemia and related diseases are diagnosed. The task was picked because image
classification with a fixed label set is where MedGemma gains most from fine-tuning, and because this image type is
not in the list of public datasets MedGemma 2 was trained on. [NOTES.md](NOTES.md) has the reasoning, the alternatives
that were considered, and the sources.

This is an experiment. Nothing here is validated for clinical use.

The trained adapter is at
[Neptunevg/medgemma-2-e4b-bone-marrow-lora](https://huggingface.co/Neptunevg/medgemma-2-e4b-bone-marrow-lora). It is a
derivative of MedGemma and is covered by the same terms of use.

## Results

One run, scored on the same 1,000 test images before and after.

| | Untouched model | Fine-tuned |
|:--|--:|--:|
| Accuracy | 14.5% | 81.0% |
| Weighted F1 | 0.040 | 0.816 |
| Macro F1 | 0.016 | 0.649 |
| Answers that name no class | 6 | 0 |

* The untouched model calls almost every cell a lymphocyte: 944 of its 1,000 answers. Lymphocytes are 145 of the test
  images, and that is where its 14.5% comes from.
* With 1,000 test images, the fine-tuned accuracy has a margin of about 2.4 percentage points either way (95%
  interval).
* Before fine-tuning the model got 143 of the lymphocytes and 2 of the blasts right, and nothing else.
* Macro F1 here is the average over the 19 classes that occur in these 1,000 images.

### On the full test set

The fine-tuned model on all 17,135 test images, which is what gives the rare classes enough examples to judge. The
untouched model was not run on these.

| | Fine-tuned |
|:--|--:|
| Accuracy | 80.8% (13,838 of 17,135) |
| Weighted F1 | 0.816 |
| Macro F1, all 21 classes | 0.541 |
| Answers that name no class | 0 |

Recall is the share of a class's images the model named correctly. Precision is the share of the model's answers of
that class that were right.

| Class | Training images used | Test images | Correct | Recall | Precision |
|:--|--:|--:|--:|--:|--:|
| Segmented neutrophil | 2,000 | 2,942 | 2,468 | 0.84 | 0.93 |
| Erythroblast | 2,000 | 2,739 | 2,469 | 0.90 | 0.95 |
| Lymphocyte | 2,000 | 2,624 | 2,101 | 0.80 | 0.91 |
| Artefact | 2,000 | 1,963 | 1,624 | 0.83 | 0.89 |
| Promyelocyte | 2,000 | 1,199 | 902 | 0.75 | 0.82 |
| Blast | 2,000 | 1,197 | 838 | 0.70 | 0.76 |
| Band neutrophil | 2,000 | 997 | 732 | 0.73 | 0.64 |
| Plasma cell | 2,000 | 763 | 647 | 0.85 | 0.82 |
| Myelocyte | 2,000 | 656 | 454 | 0.69 | 0.62 |
| Eosinophil | 2,000 | 588 | 577 | 0.98 | 0.95 |
| Monocyte | 2,000 | 404 | 316 | 0.78 | 0.56 |
| Not identifiable | 2,000 | 354 | 201 | 0.57 | 0.35 |
| Metamyelocyte | 2,000 | 305 | 217 | 0.71 | 0.42 |
| Proerythroblast | 2,000 | 274 | 246 | 0.90 | 0.55 |
| Basophil | 352 | 44 | 19 | 0.43 | 0.25 |
| Hairy cell | 327 | 41 | 19 | 0.46 | 0.28 |
| Other cell | 235 | 29 | 8 | 0.28 | 0.22 |
| Immature lymphocyte | 52 | 6 | 0 | 0.00 | 0.00 |
| Faggot cell | 37 | 5 | 0 | 0.00 | 0.00 |
| Smudge cell | 33 | 4 | 0 | 0.00 | 0.00 |
| Abnormal eosinophil | 6 | 1 | 0 | 0.00 | 0.00 |

* The 1,000-image sample was representative: 80.8% on the full set against 81.0%, with a margin here of about 0.6
  percentage points either way.
* Rare classes are where it falls short. The three with 235 to 352 training images reach recall of 0.28 to 0.46, and
  the four with 52 or fewer got none of their 16 test images right.
* That includes hairy cells, the mark of hairy cell leukaemia: 19 of 41 found, and only 28% of the model's "hairy
  cell" answers were right.
* The commonest mistakes are between neighbouring stages of one maturation line: segmented neutrophils called band
  neutrophils (329), promyelocytes called myelocytes (161), band neutrophils called metamyelocytes (135). Next come
  lymphocytes called not identifiable (133) or blasts (111).
* Precision is low for several mid-sized classes (not identifiable 0.35, metamyelocyte 0.42, proerythroblast 0.55,
  monocyte 0.56): the model names them more often than they occur. The cap of 2,000 training images per class made
  them far more common in training than in the test set, which is a likely cause that was not tested.

Training covered 29,042 images in 1,816 updates of 16 images: about 2.1 hours at 4.2 seconds per update, with a peak
of 33.1 GB of GPU memory at two images per step. The run stopped at update 1,636 on a damaged image (see Limits) and
was resumed from the checkpoint at update 1,500. Scoring the 1,000 images took 209 seconds before and 101 seconds
after; the full test set took 29 minutes.

### On images from another hospital

The same two models, scored on 2,000 blood cell images from [PBC](https://huggingface.co/datasets/chehablab/PBC):
another hospital, another instrument, blood smears instead of bone marrow, and healthy donors. None of it was used for
training. The prompt still offers all 21 classes; ten of them occur in these images.

| | Untouched model | Fine-tuned |
|:--|--:|--:|
| Accuracy | 6.9% | 68.0% |
| Accuracy when neighbouring stages count as one | 7.0% | 83.1% |
| Weighted F1 | 0.019 | 0.653 |
| Macro F1 | 0.023 | 0.577 |
| Answers outside the ten classes present | 407 | 28 |

The second row treats band and segmented neutrophils as one family, and promyelocytes, myelocytes and
metamyelocytes as another. The fine-tuned accuracy has a margin of about 2 percentage points either way.

| Class | Images | Recall before | Recall after |
|:--|--:|--:|--:|
| Eosinophil | 419 | 0.00 | 0.99 |
| Band neutrophil | 232 | 0.00 | 0.23 |
| Erythroblast | 215 | 0.00 | 0.87 |
| Segmented neutrophil | 212 | 0.00 | 1.00 |
| Monocyte | 205 | 0.02 | 0.64 |
| Myelocyte | 168 | 0.01 | 0.84 |
| Basophil | 155 | 0.00 | 0.81 |
| Lymphocyte | 153 | 0.84 | 0.16 |
| Metamyelocyte | 151 | 0.00 | 0.47 |
| Promyelocyte | 90 | 0.00 | 0.00 |

* Most of what it learned carries over: accuracy is 68.0% here against 81.0% on the dataset it was trained on.
* Two of the failures are about where a stage boundary is drawn. It calls 176 of the 232 band neutrophils segmented,
  and 83 of the 90 promyelocytes myelocytes. The two datasets were labelled by different laboratories.
* Lymphocytes are a real failure, not a boundary question: recall is 0.16, with 59 of 153 called myelocytes, 20
  artefacts and 16 eosinophils. The untouched model's 0.84 is not skill, since it calls nearly every cell a
  lymphocyte, but the fine-tuned model cannot be relied on for lymphocytes from this source.
* Why lymphocytes fail was not investigated. These images are larger (360 x 363 pixels against 250 x 250) and frame
  the cell differently, which is one possible cause.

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

To see whether the fine-tuned model works on images from somewhere else, score it on
[PBC](https://huggingface.co/datasets/chehablab/PBC): single blood cells photographed at the Hospital Clinic of
Barcelona on a different instrument. Ten of its cell types are among the 21 here (14,543 images); none of it is used
for training, and the prompt is unchanged.

```bash
python3 evaluate.py --tag pbc_base --data pbc --n 2000
python3 evaluate.py --tag pbc_tuned --data pbc --n 2000 --adapter runs/lora
```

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
| `results/` | The run behind the numbers above. One file per scoring run, with every answer the model gave and the true class: `base` and `tuned` (1,000 test images), `tuned_full` (all 17,135), `pbc_base` and `pbc_tuned` (the other hospital). `train.json` has the loss curve; its `seconds` covers only the part after the resume. |

## Limits

* The test images come from the same patients as the training images. The dataset's authors split it at random, and
  this copy has no patient identifiers, so the score says less about cells from a new patient than it appears to.
* No image file appears twice within a split, and validation shares none with the other two. One file is in both
  train and test, with a different label in each, and it falls inside the 1,000-image test subset: at most 0.1
  percentage points on the score.
* One training image (a myelocyte) has a damaged JPEG stream; the last few pixel rows are lost and the rest is used.
  Every other image in the three splits decodes cleanly.
* Four classes have fewer than 60 training images and 16 test images between them, so their zero scores rest on very
  few examples. Accuracy is dominated by the common classes; macro F1 is the number that shows how the rare ones fare.
* The labels themselves are hard to agree on, so 100% is not attainable. The network published with the dataset
  scores about 73% under strict scoring by my estimate (see NOTES.md); that figure is from different test images and
  is not a like-for-like comparison with the 81% here.
* One training pass over a capped subset, one seed.

## Licences and credit

The dataset is CC BY 4.0: Matek, C., Krappe, S., Münzenmayer, C., Haferlach, T., & Marr, C. (2021). *An
Expert-Annotated Dataset of Bone Marrow Cytology in Hematologic Malignancies* [Data set]. The Cancer Imaging Archive.
https://doi.org/10.7937/TCIA.AXH3-T579

PBC is CC BY 4.0: Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., & Rodellar, J. (2020). *A dataset for
microscopic peripheral blood cell images for development of automatic recognition systems* [Data set]. Mendeley Data.
https://doi.org/10.17632/snkd93bnjr.1

MedGemma is released under Google's
[Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms).
