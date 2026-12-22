# Captcha solving: how machine learning and the LLM are used

## Summary

The scraper looks up Wan Hai bill of lading (B/L) numbers. The site shows an hCaptcha first: a 3x3 grid of pictures with an instruction such as "select the tools used to dig". The scraper solves it in three parts.

| Part | What it is | Its job | Where it runs |
|---|---|---|---|
| **CLIP** | A ready-made AI model (ViT-L-14) that measures how well a picture matches another picture or a phrase. This clip model is pre trained on the LAION-2B with 2.32 billion dataset training data ( a subset of LAION-5B ([Schuhmann et al.](https://arxiv.org/abs/2210.08402))     | Does nearly all the solving | On our machine, no GPU |
| **Classifier** | A small neural network that we train on our own past results | Gives a second opinion on one captcha type | On our machine |
| **LLM** | A text model from NVIDIA, with Groq as backup | Suggests words to look for when an instruction is new | External API |

**The LLM never sees the pictures.** Only the instruction text is sent to it. CLIP is never retrained; only the small classifier learns.

The solver scores tiles in three ways, all by cosine similarity on normalised vectors. In image mode, each of the 9 tiles is compared with the reference image shown on the page. In curated text mode, each tile gets the best match against a list of positive phrases minus the best match against a list of negative phrases, each prefixed with "a photo of". For new, unseen prompts, an LLM (NVIDIA first, Groq second) drafts the phrase lists from the instruction text alone. It never sees an image, and CLIP still scores the tiles.

### CLIP

CLIP (Contrastive Language-Image Pretraining) is a pair of neural networks, one for images and one for text, trained so that a picture and its caption land close together in a shared number space. Training shows the model a batch of N real image-caption pairs. It pushes the N true pairs to be similar and the N squared minus N wrong pairings to be dissimilar (Radford et al.). The result is a vector (a list of numbers) for any image or sentence, and the cosine similarity between two vectors measures how well they match. This is what lets the solver compare a tile to a reference picture or to a phrase such as "a photo of a dog" with no captcha-specific training.

The solver loads ViT-L-14 with pretrained="laion2b_s32b_b82k" through the open_clip library, once, and keeps it in evaluation mode (wanhai_scraper.py:116-128). 
The architecture is the standard ViT-L/14 vision transformer, with about 427.6 million parameters and 175 GFLOPs. Those numbers are identical for the LAION and OpenAI weights, so the two differ only in training data and recipe


### Local ML Classifier
 
The classifier learns from CLIP's own accepted clicks, then checks itself on near-copies. For each tile, the classifier input is 2,304 numbers: the tile's CLIP vector (768), the query's CLIP vector (768), and the two multiplied element by element (768). The product gives the network a per-dimension version of the similarity CLIP already computes as one number (ml/universal_dataset_builder.py:83-85). The query vector is a reference-image embedding when the page shows a reference picture, and otherwise the text embedding of the prompt. Tiles come from cutting the grid screenshot into nine equal parts (ml/tile_extractor.py). This design is the project's own and not a standard published method. The general technique of training a small head on frozen CLIP features is well established, and it needs few labels because the pretrained features do most of the work (CLIP paper, via a search summary of the linear-probe approach).

The training data is 8,442 tiles from 938 captcha pages, with 3,218 positives and 5,224 negatives. A tile is labelled 1 if the solver clicked it and hCaptcha accepted the whole challenge, and 0 otherwise. Rejected pages are discarded, and unusable logs are deleted after one hour (ml/universal_dataset_builder.py:175-277). The dataset holds only 8 distinct prompts. Of the pages, 142 are image-mode (two prompts, with one reference image each) and 796 are text-mode. The network trained for 19 passes before early stopping, ending with near-zero training loss (0.0029). The code splits tiles 85/15 at random, so 7,175 tiles train and 1,267 validate (ml/universal_trainer.py:48-64). The reported results on the validation tiles are 0.9954 ROC-AUC, 97% accuracy, 97% precision and 95% recall for the "match" class. The labels are also not human ground truth. They are the solver's own accepted clicks, so the model learns to imitate CLIP's choices. hCaptcha may accept imperfect selections, and valid tiles the solver skipped would count as negatives. Failed pages are excluded entirely, so the model never sees the solver's mistakes.

### CLIP+Local Classifier

At solve time, the classifier runs only when the page is in image mode and a model file exists. The final score is 0.2 times the classifier probability plus 0.8 times the CLIP cosine score rescaled to 0-1 per page. To summarize this system is CLIP with a small correction layer, and the headline 97% describes the correction layer's agreement with its own history, not how often the solver passes. CLIP ViT-L-14 gives broad, zero-shot matching because it learned from about 2 billion web image-caption pairs. The project's added value is the selection logic, the phrase lists, and a classifier that, so far, is validated only on near-copies of its training data.

## The three captcha types

```mermaid
flowchart TD
    A["Captcha page:<br/>9 pictures and an instruction"] --> B{"Is there a sample picture,<br/>or known words for the instruction?"}
    B -->|"sample picture"| T1["Type 1<br/>Picture matching"]
    B -->|"known words"| T2["Type 2<br/>Known instruction"]
    B -->|"neither"| T3["Type 3<br/>New instruction"]
    T1 --> C["Pick the best-scoring pictures<br/>and submit"]
    T2 --> C
    T3 --> C
    C --> D["hCaptcha accepts or rejects<br/>the result is saved"]
```

Some instructions are handled as Type 2 even when a sample picture is shown, because words work better for them.

### Type 1: picture matching

```mermaid
flowchart LR
    A["Sample picture"] --> B["CLIP compares each of the<br/>9 pictures with the sample"]
    B --> C["CLIP score: 80%"]
    A --> D["Our trained classifier"]
    D --> E["Classifier score: 20%"]
    C --> F["Combined score"]
    E --> F
```

No LLM is used.

### Type 2: known instruction

```mermaid
flowchart LR
    A["Instruction"] --> B["Look up our word lists<br/>(labels.json): what to pick,<br/>what to avoid"]
    B --> C["CLIP compares each picture<br/>with both lists"]
    C --> D["Pick pictures closer to<br/>'pick' than to 'avoid'"]
```

CLIP only. No classifier and no LLM.

### Type 3: new instruction

```mermaid
flowchart TD
    A["New instruction"] --> B{"Answer already saved<br/>from an earlier run?"}
    B -->|"yes"| W["List of things to look for"]
    B -->|"no"| C["Ask NVIDIA LLM"]
    C -->|"works"| W
    C -->|"fails"| D["Ask Groq LLM"]
    D -->|"works"| W
    D -->|"fails"| E["Use general phrases<br/>built from the instruction"]
    W --> F["CLIP compares the 9 pictures<br/>with those words"]
    E --> F
    F --> G["Split into best matches and the rest"]
```

For example, for "objects that light up when you push a button" the LLM can suggest concrete objects such as lamps, which CLIP recognises more reliably than the full sentence.

## Training dataset

Every captcha page the scraper solves is saved to `ml/step_logs/`:

| File | Content |
|---|---|
| `<id>.png` | The 9-picture grid |
| `<id>_ref.png` | The sample picture, if there was one |
| `<id>.json` | The instruction, the pictures clicked, and whether hCaptcha accepted |

Training runs when the scraper is started with `Train=YES`.

```mermaid
flowchart TD
    A["Saved captcha pages"] --> B["Delete unusable pages<br/>rejected, no result, old format"]
    B --> C["Cut each accepted grid<br/>into 9 pictures"]
    C --> D["CLIP turns each picture into numbers<br/>(saved, so done only once)"]
    D --> E["Label: clicked = match,<br/>not clicked = no match"]
    E --> F["Train the classifier from scratch<br/>85% to learn, 15% to check"]
    F --> G["New model used from the next run<br/>previous one kept as backup"]
```

- **Size:** about 940 accepted pages, or roughly 8,400 labelled pictures (December 2026).
- **No manual labelling:** the labels are the scraper's own clicks on captchas that hCaptcha accepted.

## Results

A batch of 100 B/L numbers on 7 December 2026, using Groq only (before NVIDIA was added):

| Instruction | Type | Attempts | Passed |
|---|---|---|---|
| Animals that can be found at home as pets | 1 | 28 | 100% |
| Tools used to dig | 1 | 23 | 100% |
| Food from a bakery | 3 | 35 | 86% |
| Objects that light up when you push a button | 3 | 30 | 57% |

No Type 2 instruction appeared in that batch.

## Limitations

- **New instructions are the weak point**, as the results show.
- **The classifier's benefit is not measured.** It learns mostly from CLIP's own choices, and we have not compared results with and without it.
- **A wrong click can be learned as right** if hCaptcha accepts the page anyway.
- **External services:** Type 3 depends on free-tier LLM limits, with general phrases as the last fallback.

## Files and what they do

| File | What it does |
|---|---|
| [wanhai_scraper.py](wanhai_scraper.py) | Main program: opens the browser, solves the captcha, collects shipment data, starts training |
| [labels.json](labels.json) | Word lists for known instructions |
| [ml/config.py](ml/config.py) | Shared settings, such as the 80/20 weighting and file locations |
| [ml/\_\_init\_\_.py](ml/__init__.py) | Makes the `ml` folder usable by the main program |
| [ml/label_drafter_nvidia.py](ml/label_drafter_nvidia.py) | Asks the NVIDIA LLM for words (first choice) |
| [ml/label_drafter.py](ml/label_drafter.py) | Asks the Groq LLM for words (backup) |
| [ml/step_logger.py](ml/step_logger.py) | Saves each captcha page and its result |
| [ml/inference.py](ml/inference.py) | Runs the trained classifier while solving |
| [ml/tile_extractor.py](ml/tile_extractor.py) | Cuts a grid into 9 pictures for training |
| [ml/universal_dataset_builder.py](ml/universal_dataset_builder.py) | Removes unusable pages and builds the training dataset |
| [ml/universal_trainer.py](ml/universal_trainer.py) | Trains and saves the classifier |
| `ml/step_logs/` | Saved captcha pages (training data) |
| `ml/datasets/` | The built dataset and saved CLIP numbers |
| `ml/models/` | The trained classifier and its backup |
| `ml/drafted_labels*.json` | Saved LLM answers, to avoid asking twice |
