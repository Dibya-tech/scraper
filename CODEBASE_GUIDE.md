# Wan Hai Scraper: Codebase Guide

`wanhai_scraper.py` is the only program you need to run. It opens the Wan Hai tracking site, solves the hCaptcha with a local CLIP model, looks up each B/L number, writes the results, and can retrain its own classifier afterwards.

## Quick start

```cmd
pip install -r requirements.txt
python wanhai_scraper.py batch bl_num.txt output Train=YES
```

Create a `.env` file next to the script (it is not tracked by git):

```
HF_TOKEN=your_huggingface_token
GROQ_API_KEY=your_groq_key
```

The first run downloads the CLIP ViT-L-14 model (about 600 MB).

## Commands and parameters

| Command | What it does |
|---|---|
| `python wanhai_scraper.py <BL>` | One B/L number. Prints the result and shows a screenshot if there is one |
| `python wanhai_scraper.py <BL> Train=YES` | Same, then retrains the classifier |
| `python wanhai_scraper.py` | Batch with defaults: reads `bl_num.txt`, writes to `output/` |
| `python wanhai_scraper.py batch <input> <outdir>` | Batch with your own paths |
| `python wanhai_scraper.py batch <input> <outdir> Train=YES` | Batch, then retrain |

- There is no `single` keyword. Any first argument other than `batch` is treated as the B/L number.
- `Train=YES` is case-insensitive. In batch mode it must come after the input and output paths.
- Input file: one B/L number per line. Lines starting with `#` are skipped. Save it as UTF-8 **without** a BOM.
- Batch output: `batch_results_<timestamp>.csv` (rewritten after every B/L) and one `.xlsx` per B/L that has data.

Settings fixed in code:

| Setting | Value | Where |
|---|---|---|
| Maximum challenge pages per captcha (`MAX_STEPS`) | 10 | `wanhai_scraper.py` |
| Tile threshold for "things you can drink from" | 0.014 (others 0) | `wanhai_scraper.py` |
| CLIP weight when blending with the classifier | 0.8 | `ml/config.py` |
| Minimum samples per class to train | 10 | `ml/config.py` |
| Groq limits | 20 calls per minute, 150,000 tokens per day | `ml/label_drafter.py` |

## How each file is used

### Used while scraping

| File | Role |
|---|---|
| [wanhai_scraper.py](wanhai_scraper.py) | Main program: browser, captcha solver, site scraping, CSV and Excel output |
| [labels.json](labels.json) | Positive and negative label lists per challenge type, plus vote counts |
| [ml/step_logger.py](ml/step_logger.py) | Saves each captcha page (PNG and JSON) to `ml/step_logs/`. This is the training data |
| [ml/inference.py](ml/inference.py) | Loads `ml/models/universal_classifier.pkl` and scores tiles |
| [ml/label_drafter.py](ml/label_drafter.py) | Asks Groq for label lists when a challenge type is new |
| [ml/config.py](ml/config.py) | Shared paths and constants |

### Used by `Train=YES`

| File | Role |
|---|---|
| [ml/universal_dataset_builder.py](ml/universal_dataset_builder.py) | Turns accepted step logs into `ml/datasets/universal_dataset.npz` |
| [ml/tile_extractor.py](ml/tile_extractor.py) | Cuts a saved grid image into 9 tiles |
| [ml/universal_trainer.py](ml/universal_trainer.py) | Trains the classifier and saves `ml/models/universal_classifier.pkl` |

### Not used by the scraper

| File | What it is |
|---|---|
| [ml/dataset_builder.py](ml/dataset_builder.py), [ml/trainer.py](ml/trainer.py) | Manual tools that build per-challenge models. The scraper never loads those models |
| [ml/external_data_importer.py](ml/external_data_importer.py) | Optional download of public datasets. Needs the `datasets` package for HuggingFace sources |
| [label_verifier.py](label_verifier.py) | Manual label audit using local Ollama models. It reads `feedback.json`, which no code writes |
| [build_gold_labeler.py](build_gold_labeler.py) | Manual tool that builds an HTML page for hand-labelling grids |
| `wanhai_local_model_qwen2.5-1.5b.py` | Older copy of the solver |

Inside `wanhai_scraper.py`, the function `ask_ollama` and the setting `STAGE2_MODEL` are never used.

## Run flow

1. **Start.** The `__main__` block reads the arguments and calls `run_batch` (or `scrape_wanhai_bl_single`).
2. **Browser.** For each B/L, `WanhaiScraper.scrape_shipment` starts Chrome through SeleniumBase CDP and attaches Playwright to it.
3. **Site.** `navigate_and_submit` loads the page, calls `solve_captcha`, enters the B/L number and follows the pop-ups. "Over O/B date" and "No Data" are valid results, not failures.
4. **Captcha setup.** `_solve_hcaptcha_local` clicks the checkbox, finds the challenge frame, reloads `labels.json` and loads CLIP. If the local solver raises an error, SeleniumBase's built-in solver is tried.
5. **Each challenge page** (`solve_single_captcha_page`):
   1. Read the prompt text.
   2. Screenshot the grid and cut it into 9 tiles.
   3. Look for a reference image.
   4. Save the step log.
   5. Score the tiles (`clip_score_tiles`).
   6. Choose tiles (`pick_tiles`), click them, and press Next or Verify.
6. **Verdict.** hCaptcha judges only on the final "Verify" page (`_await_verdict`). Every page of that challenge is then marked accepted or rejected. Accepted pages add vote counts to `labels.json`. A rejected challenge leads to a new one, up to `MAX_STEPS` pages.
7. **Data.** `extract_shipment_data` and `extract_containers` read the result, `ShipmentFormatter` formats it, and the CSV and Excel files are written.
8. **Training.** If `Train=YES` was given, `run_training_pipeline` runs after the scraping.

## Known and new challenge types

A type counts as **curated** when `labels.json` has a positive list for it. The scraper matches a type when its name appears inside the prompt text.

Seven types always use text scoring, even if a reference image is shown: coffee shop, gym, flying animal, things you can drink from, things that hold drinks, food that is made in a bakery, and things with batteries you can charge.

| Situation | How tiles are scored | How tiles are chosen | Classifier used? |
|---|---|---|---|
| One of the seven types above | Text: best positive minus best negative from the curated lists | Score above 0 (0.014 for "drink from") | No |
| Another curated type (spray, cost, habitat), no reference image | Same text scoring | Score above 0 | No |
| Another curated or new type, **with** reference image | Each tile compared with the reference image | Largest gap, or within 0.13 of the top score, whichever selects more | **Yes** (0.8 CLIP, 0.2 classifier) |
| New type, no reference image | Groq drafts the positive phrases. Negatives are pooled from all curated types, minus look-alikes of the positives | Two-cluster (Otsu) split | No |
| New type, no reference image, Groq unavailable | Five template phrases against ten generic negatives | Two-cluster (Otsu) split | No |

### What happens with a new prompt

With a reference image, the new type is not added to `labels.json` and Groq is not called. The page is still logged, so it is used in later training.

Without a reference image:

- It is added to `labels.json` with empty lists, so it can collect vote counts.
- Groq is called once per new type. The draft is cached in `ml/drafted_labels.json`.
- The log shows `[LABELS]: drafted via Groq ... review and add to labels.json to curate`.
- To make it curated, review the draft and add positive and negative lists to `labels.json` by hand. Runs never change those lists.

## Automatic learning

| What | When |
|---|---|
| Save every captcha page to `ml/step_logs/` | Every run |
| Add vote counts to `labels.json` after accepted challenges | Every run |
| Draft labels for new types | Every run, when `GROQ_API_KEY` is set |
| Rebuild the dataset and retrain the universal classifier | Only with `Train=YES` |
| Add new curated label lists | Never. This is manual |

With `Train=YES`:

1. Only **accepted** challenges are used. Clicked tiles are positives and the rest are negatives.
2. Image embeddings are cached in `ml/datasets/universal_embed_cache.pkl`, so only new logs are processed. The first run on a new machine processes every log and takes much longer (about 40 minutes on CPU for about 470 steps).
3. The previous model is saved as `universal_classifier.prev.pkl`. To roll back, copy it over `universal_classifier.pkl`.
4. The new model is used from the next run.

If training fails, the error is logged and the scraping results are kept.

## Dependencies and failure modes

- If scikit-learn or another ML import is missing, step logging, the classifier and training are all switched off **without an error**. Install everything in `requirements.txt`.
- On some Windows Anaconda setups, a bare `import torch` fails with a DLL error. The scraper and the `ml` modules work around it, so run them as shown here.
- Label matching is by substring. A short key such as `cost` also matches longer words that contain it.

## Known limitations

- Accuracy on new challenge types is clearly lower than on curated ones. In an offline test that held out four types, Groq drafts with pooled negatives chose the exact tile set about 54% of the time, against 77% for curated lists. This was not measured on the live site.
- The universal classifier did not beat plain CLIP on challenge types it had not seen. Retraining keeps it current, but an improvement in solve rate has not been shown.
- The classifier's validation score splits individual tiles at random, so it is likely optimistic.
- `.env` was committed in the first commit of this repository. It is no longer tracked, but the old keys remain in git history and should be replaced.
