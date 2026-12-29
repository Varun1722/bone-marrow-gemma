# Notes

The reasoning behind this experiment, what was ruled out, and where each fact comes from. Figures marked *estimate*
were worked out, not measured.

## Goal and constraints

Show a clear, measurable benefit from fine-tuning a recent open medical model, on one NVIDIA L40S (48 GB), in a
session of five to six hours.

Fine-tuning, not training from scratch: a model trained from nothing on one 48 GB GPU is a toy. Medical knowledge has
to come from a model already pre-trained on far more data, which is then adapted with LoRA: small add-on weights are
trained while the original model stays frozen.

## Choosing the model

| Model | Size | Architecture | Medical | Fits 48 GB for fine-tuning |
|:--|:--|:--|:--|:--|
| [MedGemma 2 E4B](https://developers.google.com/health-ai-developer-foundations/medgemma/get-started) | 4.5B effective, dense | Gemma 4: local and global attention mixed 5:1 | Yes | Yes: about 18 GB at 16-bit |
| [MedGemma 2 26B MoE](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) | 26B, 3.8B active | Mixture of experts | Yes | Only in 4-bit: 51 GB of weights at 16-bit |
| [Mellum 2](https://arxiv.org/abs/2605.31268) | 12B, 2.5B active | Mixture of experts (64, 8 active), sliding-window attention | No, coding | Yes: about 24 GB of weights at 16-bit (*estimate*) |
| [Laguna XS 2.1](https://huggingface.co/poolside/Laguna-XS-2.1) | 33B, 3B active | Mixture of experts (256), sliding-window attention, FP8 KV cache | No, coding | No: about 66 GB at 16-bit (*estimate*) |

MedGemma 2 E4B was chosen: it is already medical, Google publishes a tested fine-tuning recipe for it, and it fits with
room to spare. From the [Gemma 4 E4B config](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json),
whose architecture MedGemma 2 keeps unchanged: 42 layers, width 2,560, sliding-window attention (512 tokens) on five
layers of every six, 18 layers that share keys and values, a 16-layer vision encoder, and 280 tokens per image.

## Why not a text task

MedGemma 2 was trained on most of the well-known public medical datasets. Its
[model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) lists MedQA, MedMCQA,
PubMedQA, MedQuAD, SLAKE, VQA-RAD, the MIMIC sets and about 30 others. Fine-tuning on those adds little, and they
cannot serve as a fair test.

Published text scores for E4B: MedQA 82.3, MedMCQA 63.8, PubMedQA 78.6, MMLU Med 81.6. An
[independent audit](https://arxiv.org/abs/2612.12130) measured 35.2% on MedXpertQA, and found that scores depend
heavily on the test protocol: greedy decoding collapsed thinking mode (14.0% against 83.5% on a 200-item sample), and
a 4,096-token answer limit reversed the model's lead over Gemma 4. The lesson taken from it: a before-and-after
comparison is only fair when both runs use the same script.

Two text options were considered and dropped:

* Clinical note to structured JSON ([augmented-clinical-notes](https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes)).
  MedGemma 2 is already trained on structured extraction, so the gain would mostly be format consistency.
* Reasoning questions ([medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT),
  tested on [MedXpertQA](https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA)). The gain is uncertain, and a full
  test run with thinking on is slow.

## Why image classification

Google's own
[fine-tuning notebook](https://github.com/Google-Health/medgemma/blob/main/notebooks/supervised_fine_tuning_with_hugging_face.ipynb)
trains MedGemma 2 E4B to name the tissue type in colorectal histology images (9 classes, 10,000 training images,
1,000 test images). Its recorded output is 40.7% accuracy before and 91.4% after. Out of the box the model has a
general idea of the image but does not know a specific label set; a few thousand labelled examples teach it.

## Choosing the dataset

Requirements: public, a clear licence, a fixed label set, not on MedGemma 2's training list, and enough images to
fill a four-hour training run.

| Dataset | Images | Classes | Licence | Verdict |
|:--|--:|:--|:--|:--|
| [Bone marrow cells](https://huggingface.co/datasets/ekim15/bone_marrow_cell_dataset) | 171,374 | 21 | CC BY 4.0 | Chosen: hardest task, ready-made splits, large |
| [Retinal OCT](https://huggingface.co/datasets/chehablab/OCT2017) | 110,892 | 4 | CC BY 4.0 | Second choice: clean, but four classes leave less room |
| [Blood cells, 224 px](https://huggingface.co/datasets/danjacobellis/bloodmnist_224) | 17,092 | 8 | Not stated on this copy | Licence unconfirmed |
| [Brain tumour MRI](https://huggingface.co/datasets/BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset) | 7,200 | 4 | CC BY 4.0 | Too small to fill the session |
| [Lung and colon tissue](https://huggingface.co/datasets/1aurent/LC25000) | 25,000 | 5 | Unlicense | Augmented from about 1,250 originals, so test images leak into training |
| [Glaucoma](https://huggingface.co/datasets/Nj-1111/Glaucoma_Dataset) | 14,856 | 2 | CC BY 4.0 | Origin unclear |

Also rejected: chest X-ray pneumonia (X-rays are MedGemma's strongest area), an Alzheimer's MRI set of unclear origin,
a pre-augmented 10-class eye set, and a 780-image breast ultrasound set.

## The dataset

Single cells from the bone marrow smears of 945 patients, stained with May-Grünwald-Giemsa/Pappenheim and imaged at
40x, annotated by experts at the Munich Leukemia Laboratory. Source:
[The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/bone-marrow-cytomorphology_mll_helmholtz_fraunhofer/),
which also defines the abbreviations.

Images per class, counted from this copy:

| | Class | Train | Validation | Test |
|:--|:--|--:|--:|--:|
| ABE | Abnormal eosinophil | 6 | 1 | 1 |
| ART | Artefact | 15,704 | 1,963 | 1,963 |
| BAS | Basophil | 352 | 45 | 44 |
| BLA | Blast | 9,578 | 1,198 | 1,197 |
| EBO | Erythroblast | 21,916 | 2,740 | 2,739 |
| EOS | Eosinophil | 4,706 | 589 | 588 |
| FGC | Faggot cell | 37 | 5 | 5 |
| HAC | Hairy cell | 327 | 41 | 41 |
| KSC | Smudge cell | 33 | 5 | 4 |
| LYI | Immature lymphocyte | 52 | 7 | 6 |
| LYT | Lymphocyte | 20,993 | 2,625 | 2,624 |
| MMZ | Metamyelocyte | 2,444 | 306 | 305 |
| MON | Monocyte | 3,232 | 404 | 404 |
| MYB | Myelocyte | 5,245 | 656 | 656 |
| NGB | Band neutrophil | 7,974 | 997 | 997 |
| NGS | Segmented neutrophil | 23,539 | 2,943 | 2,942 |
| NIF | Not identifiable | 2,830 | 354 | 354 |
| OTH | Other cell | 235 | 30 | 29 |
| PEB | Proerythroblast | 2,192 | 274 | 274 |
| PLM | Plasma cell | 6,103 | 763 | 763 |
| PMO | Promyelocyte | 9,595 | 1,200 | 1,199 |
| | **Total** | **137,093** | **17,146** | **17,135** |

With the cap of 2,000 per class the training subset is 29,042 images. The 1,000-image test subset contains 19 of the
21 classes; abnormal eosinophils and faggot cells do not appear in it.

The train split is stored sorted by class, so it must be shuffled. The Hugging Face dataset viewer's statistics cover
only the first 5 GB of it and show zero promyelocytes; the counts above are from the full download.

### What score to expect

The dataset's authors trained a dedicated network on all of it
([Matek et al., Blood 2021](https://doi.org/10.1182/blood.2020010568)). Their Table 1 gives strict recall per class
between 0.20 and 0.91: for example 0.71 for segmented neutrophils, 0.65 for blasts and 0.59 for myelocytes.
Weighting those by class size gives about 73% overall (*estimate*, my arithmetic from their table). Many of these
classes are neighbouring stages of one maturation line, and experts disagree on where the boundaries fall.

So the 91% of Google's tissue example is not the target here. Matching the low seventies would equal a specialist
network trained on nearly five times as many images.

The run scored 81.0%, above that estimate. The two figures are not like for like: theirs comes from cross-validation
over the whole dataset, this one from 1,000 random test images, and the 73% is my own weighting of their table. On
the three classes quoted above, this run's recall was 0.87, 0.65 and 0.77.

## Method, and where it differs from Google's notebook

Kept from the notebook: LoRA rank 16, alpha 16, dropout 0.05, on every linear layer of the language model and the
vision encoder; learning rate 2e-4 with linear decay; gradient clipping at 0.3; 16 images per update; one pass; 280
tokens per image; the same message format; loss over the whole sequence with padding and image slots masked; greedy
decoding for the test.

| Difference | Notebook | Here | Why |
|:--|:--|:--|:--|
| Model precision | 4-bit (QLoRA) | 16-bit | 48 GB is enough, so there is no quantisation loss |
| Embeddings and output layer | Retrained in full | Frozen | The answers use existing tokens; freezing keeps the adapter small |
| Gradient checkpointing | On | Off | Trades memory for speed; a smaller batch saves the memory instead |
| Images per step | 4, four steps per update | 2, eight steps per update | At 16-bit without checkpointing, 4 ran out of memory (44 GB usable); an update is 16 images either way |
| Trainer | TRL's `SFTTrainer` | `transformers.Trainer` | One dependency fewer; with a custom collator they do the same job |
| Checkpoints | Once, at the end | Every 250 steps, with resume | A run of several hours should survive an interruption, and this one needed it |
| Test tokens | 40 before, 20 after | 40 for both | Same protocol for both runs |
| Answer parsing | Two formats | Those two, a bare letter, or the first class named | The untouched model answers in a sentence ("the most likely cell type is a **lymphocyte**") and then explains; under the notebook's two formats it would score zero for its phrasing alone |
| Adapter at test time | Loaded through the pipeline | Loaded beside the weights, not merged | Merging into 16-bit weights would round part of the update away |

LoRA variants that were considered and left out:

* rsLoRA changes the adapter's scale from alpha/r to alpha/sqrt(r). At rank 16 that is a fourfold change from the
  tested settings and nothing more; its benefit is at high ranks.
* DoRA can add a little quality but slows training.
* PiSSA changes the base weights at initialisation, which complicates sharing the adapter.

## Time budget

| Stage | Time (*estimate*) | Measured |
|:--|:--|:--|
| Install, download the model (15 GB) and the dataset (7 GB) | about 30 minutes | not timed |
| Test the untouched model on 1,000 images | about 15 minutes | 3.5 minutes |
| Fine-tune on 29,042 images | 3 to 4.5 hours | about 2.1 hours |
| Test the fine-tuned model on the same 1,000 images | about 15 minutes | 1.7 minutes |

The training figure is scaled from the notebook's note that 10,000 images take 1 to 1.5 hours on a 40 GB GPU, and
assumes the L40S is about as fast. Running at 16-bit without gradient checkpointing should be quicker than that. The
first minutes of the run show the real rate; `--per-class` shrinks the subset if it is too slow.

## What went wrong on the first run

* Loading the model fetched optimized kernels from the Hugging Face Hub at every switch between evaluation and
  training mode, which hit the Hub's rate limit and stopped training at its first step. The loader now passes
  `use_kernels=False`.
* Four images per step ran out of GPU memory (44 GB usable). Two images per step peaks at 33.1 GB.
* One training image has a damaged JPEG stream and stopped the run at update 1,636, twice. Pillow now decodes its
  readable part.
* The answer parser rejected the untouched model's answers, which name a cell type in a sentence and then mention
  others while explaining. That put the first baseline at 4.2%; read as the first class named, it is 14.5%. The
  fine-tuned score was the same under both parsers.

## Not for clinical use

MedGemma's terms and Google's documentation say its outputs need independent verification. This fine-tune was tested
on 1,000 images from patients who also appear in the training data.
