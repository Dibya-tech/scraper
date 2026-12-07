# Wan Hai B/L Scraper

Looks up Wan Hai bill-of-lading (B/L) numbers on the carrier's tracking site and saves the shipment data to Excel. The site shows an hCaptcha first, so the scraper solves it locally with a CLIP vision model. No paid captcha service is involved.

There are two versions of the scraper. They are identical except for the service that writes label phrases for captcha prompts the scraper has not seen before:

| Scraper | Label drafting by | Key in `.env` |
|---|---|---|
| [wanhai_scraper.py](wanhai_scraper.py) | Groq | `GROQ_API_KEY` |
| [wanhai_scraper_nvidia.py](wanhai_scraper_nvidia.py) | An NVIDIA-hosted model | `NVIDIA_API_KEY` |

CLIP scores the tiles in both. The LLM only drafts phrases for new prompts, and the scraper works without it (see [New prompts](#new-prompts-and-label-drafting)).

## Contents

- [Quick start](#quick-start)
- [Commands](#commands)
- [Configuration](#configuration)
- [What each file does](#what-each-file-does)
- [How a run works](#how-a-run-works)
- [Challenge types and tile selection](#challenge-types-and-tile-selection)
- [New prompts and label drafting](#new-prompts-and-label-drafting)
- [Automatic learning and training](#automatic-learning-and-training)
- [Output](#output)
- [Troubleshooting](#troubleshooting)
- [Measured results](#measured-results)
- [Known limitations](#known-limitations)
- [Security](#security)

## Quick start

**Prerequisites:** Python 3.10, Google Chrome, and about 2 GB of free disk space (the CLIP model is about 600 MB). A GPU is not needed. The test machine was CPU-only with 32 GB of RAM.

1. Install the dependencies. One file covers both scrapers:

   ```cmd
   pip install -r requirements.txt
   ```

2. Create a `.env` file next to the scripts. It is not tracked by git:

   ```
   GROQ_API_KEY=your_groq_key
   NVIDIA_API_KEY=your_nvidia_key
   ```

   You only need the key for the scraper you run. Without a key the scraper still works, using built-in phrases for new prompts.

3. Run one B/L number:

   ```cmd
   python wanhai_scraper.py 025G734396
   ```

   Success looks like `[CHALLENGE]: Passed` followed by `[SAVED EXCEL]: output\025G734396.xlsx` (only when the site has data for the number).

The first run downloads the CLIP ViT-L-14 model. Later runs load it from the local Hugging Face cache in a few seconds.

## Commands

Both scrapers take the same arguments. Replace `wanhai_scraper.py` with `wanhai_scraper_nvidia.py` to use NVIDIA.

| Command | What it does |
|---|---|
| `python wanhai_scraper.py <BL>` | One B/L number. Prints the result and saves `output/<BL>.xlsx` when data is found |
| `python wanhai_scraper.py <BL> Train=YES` | Same, then retrains the classifier |
| `python wanhai_scraper.py` | Batch with defaults: reads `bl_num.txt`, writes to `output/` |
| `python wanhai_scraper.py batch <input> <outdir>` | Batch with your own paths |
| `python wanhai_scraper.py batch <input> <outdir> Train=YES` | Batch, then retrain |

- There is no `single` keyword. Any first argument other than `batch` is treated as the B/L number.
- `Train=YES` is case-insensitive. In batch mode it must come after the input and output paths.
- Input file: one B/L number per line. Lines starting with `#` are skipped. Save it as UTF-8 **without** a BOM.
- Use a different output folder for each scraper if you want to compare them, for example `output_nvidia`.
- Training is off by default. Only add `Train=YES` when you want to rebuild the model (see [training](#automatic-learning-and-training)).

Settings fixed in code:

| Setting | Value | Where |
|---|---|---|
| Maximum challenge pages per captcha (`MAX_STEPS`) | 10 | both scrapers |
| Tile threshold for "things you can drink from" | 0.014 (others 0) | both scrapers |
| CLIP weight when blending with the classifier | 0.8 | `ml/config.py` |
| Minimum samples per class to train | 10 | `ml/config.py` |
| Groq limits | 20 calls per minute, 150,000 tokens per day | `ml/label_drafter.py` |
| NVIDIA limits | 20 calls per minute, no token cap (usage is only counted) | `ml/label_drafter_nvidia.py` |
| Wait after a failed draft for the same prompt | 10 minutes | both drafters |

## Configuration

Settings come from `.env`. The scrapers load it when they start, so restart a running scraper after you change it. A variable that is already set in your terminal wins over `.env`.

| Variable | Used by | Required |
|---|---|---|
| `GROQ_API_KEY` | `wanhai_scraper.py` | Optional. Without it, new prompts use built-in phrases |
| `NVIDIA_API_KEY` | `wanhai_scraper_nvidia.py`, `nvidia_test.py` | Optional for the scraper, required for the test tool |
| `NVIDIA_MODEL` | NVIDIA drafter and test tool | Optional. Default `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| `HF_TOKEN` | Hugging Face download library | Optional. Not read by this code. It only applies to the CLIP download |

NVIDIA publishes no per-model rate limit. The commonly reported free-tier figure is about 40 requests per minute, which is why the drafter caps itself at 20.

## What each file does

### Run directly

| File | Role |
|---|---|
| [wanhai_scraper.py](wanhai_scraper.py) | Scraper with Groq label drafting: browser, captcha solver, site scraping, CSV and Excel output |
| [wanhai_scraper_nvidia.py](wanhai_scraper_nvidia.py) | The same scraper with NVIDIA label drafting. Also has the unused Ollama code and unused locals removed |
| [nvidia_test.py](nvidia_test.py) | Standalone tool to try an NVIDIA model on one captcha grid image. Not used by the scrapers |
| [bl_num.txt](bl_num.txt) | The batch input list |

### Shared by both scrapers

| File | Role |
|---|---|
| [labels.json](labels.json) | Positive and negative label lists per challenge type, plus vote counts |
| [ml/step_logger.py](ml/step_logger.py) | Saves each captcha page (PNG and JSON) to `ml/step_logs/`. This is the training data |
| [ml/inference.py](ml/inference.py) | Loads `ml/models/universal_classifier.pkl` and scores tiles |
| [ml/config.py](ml/config.py) | Shared paths and constants |
| [ml/models/universal_classifier.pkl](ml/models) | The trained classifier (committed to git) |

### Label drafters (one per scraper)

| File | Role | Cache and usage files (not in git) |
|---|---|---|
| [ml/label_drafter.py](ml/label_drafter.py) | Asks Groq for label lists | `ml/drafted_labels.json`, `ml/groq_usage.json` |
| [ml/label_drafter_nvidia.py](ml/label_drafter_nvidia.py) | Asks an NVIDIA model for label lists | `ml/drafted_labels_nvidia.json`, `ml/nvidia_usage.json` |

### Used by `Train=YES`

| File | Role |
|---|---|
| [ml/universal_dataset_builder.py](ml/universal_dataset_builder.py) | Turns accepted step logs into `ml/datasets/universal_dataset.npz` |
| [ml/tile_extractor.py](ml/tile_extractor.py) | Cuts a saved grid image into 9 tiles |
| [ml/universal_trainer.py](ml/universal_trainer.py) | Trains the classifier and saves `ml/models/universal_classifier.pkl` |

### Not used by either scraper

| File | What it is |
|---|---|
| [ml/dataset_builder.py](ml/dataset_builder.py), [ml/trainer.py](ml/trainer.py) | Manual tools that build per-challenge models. The scrapers never load those models |
| [ml/external_data_importer.py](ml/external_data_importer.py) | Optional download of public datasets. Needs the `datasets` package |
| `wanhai_local_model_qwen2.5-1.5b.py` | Older copy of the solver |
| `test_input.txt`, `test_output/` | A small sample input and an old results file |

In `wanhai_scraper.py`, the function `ask_ollama` and the setting `STAGE2_MODEL` are never used. They are removed in the NVIDIA version.

## How a run works

1. **Start.** The `__main__` block reads the arguments and calls `run_batch` (or `scrape_wanhai_bl_single`).
2. **CLIP loads first.** `WanhaiScraper.initialize_browser` loads CLIP before it launches Chrome, so the model load cannot count against the site's timeouts. Within a batch the model loads once.
3. **Browser.** For each B/L, `WanhaiScraper.scrape_shipment` starts Chrome through SeleniumBase CDP and attaches Playwright to it.
4. **Site.** `navigate_and_submit` loads the page, solves the captcha, enters the B/L number and follows the pop-ups.
5. **Captcha setup.** `_solve_hcaptcha_local` clicks the checkbox, finds the challenge frame and reloads `labels.json`. If the local solver raises an error, SeleniumBase's built-in solver is tried.
6. **Each challenge page** (`solve_single_captcha_page`):
   1. Read the prompt text.
   2. Screenshot the grid and cut it into 9 tiles.
   3. Look for a reference image.
   4. Save the step log.
   5. Score the tiles (`clip_score_tiles`).
   6. Choose tiles (`pick_tiles`), click them, and press Next or Verify.
7. **Verdict.** hCaptcha judges only on the final "Verify" page. Every page of that challenge is then marked accepted or rejected. Accepted pages add vote counts to `labels.json`. A rejected challenge leads to a new one, up to `MAX_STEPS` pages.
8. **Data.** `extract_shipment_data` and `extract_containers` read the result page, `ShipmentFormatter` formats it, and the CSV and Excel files are written.
9. **Training.** If `Train=YES` was given, `run_training_pipeline` runs after the scraping.

The site can return three kinds of result for a B/L number:

| Site says | Scraper reports | Excel file |
|---|---|---|
| Shipment data | Success, data available | Yes |
| "Over O/B date — data is not available on the site", or "No Data" | Success, no data | No |
| No B/L link on the result page | Failure: `Could not find 'B/L Data' or 'Booking Data' link` | No |

## Challenge types and tile selection

A type is **curated** when `labels.json` has a positive list for it. The scraper matches a type when its name appears inside the prompt text.

Seven types always use text scoring, even if a reference image is shown: coffee shop, gym, flying animal, things you can drink from, things that hold drinks, food that is made in a bakery, and things with batteries you can charge.

| Situation | How tiles are scored | How tiles are chosen | Classifier used? |
|---|---|---|---|
| One of the seven types above | Text: best positive minus best negative from the curated lists | Score above 0 (0.014 for "drink from") | No |
| Another curated type (spray, cost, habitat), no reference image | Same text scoring | Score above 0 | No |
| Any type **with** a reference image | Each tile compared with the reference image | Largest gap, or within 0.13 of the top score, whichever selects more | **Yes** (0.8 CLIP, 0.2 classifier) |
| New type, no reference image | An LLM drafts the positive phrases. Negatives are pooled from all curated types, minus look-alikes of the positives | Two-cluster (Otsu) split | No |
| New type, no reference image, LLM unavailable | Five template phrases against ten generic negatives | Two-cluster (Otsu) split | No |

The classifier is used only for reference-image challenges. Text-mode challenges are scored by CLIP alone.

## New prompts and label drafting

With a reference image, a new prompt is not added to `labels.json` and no LLM is called. The page is still logged, so it is used in later training.

Without a reference image:

- The prompt is added to `labels.json` with empty lists, so it can collect vote counts. A prompt with empty lists still counts as new, so drafting runs for it until a draft is cached.
- The scraper asks the LLM once per new prompt and caches the answer. Later pages with the same prompt reuse the cache, but the log line `[LABELS]: drafted via Groq` or `drafted via NVIDIA` prints on every use, not only on the call.
- The LLM returns about 15 positive and 18 negative phrases. The scraper keeps the positives and replaces the negatives with the pooled ones.
- If drafting is skipped or fails, the scraper prints why and falls back to the built-in phrases:
  - `[GROQ]: no draft for '<prompt>': <reason>`
  - `[NVIDIA]: no draft for '<prompt>': <reason>`
- To make a prompt curated, review the draft and add positive and negative lists to `labels.json` by hand. Runs never change those lists.

The NVIDIA model reasons before it answers, so the first draft for a prompt takes about 16 seconds. The Groq draft takes about 2 seconds. This happens once per prompt.

### Trying an NVIDIA model on a grid image

`nvidia_test.py` sends one image to an NVIDIA model and prints which tiles it picks. It sends only the file you name.

```cmd
python nvidia_test.py --list-models
python nvidia_test.py --ping
python nvidia_test.py grid.png "Select all common pets kept at home" --expect 1,7,9
```

- `--list-models` shows the Nemotron and vision models your key can use.
- `--expect 1,7,9` scores the answer as RIGHT or WRONG.
- `--model <id>` tries another model. `--think` keeps the model's reasoning mode on.
- The script prints the model that actually answered. NVIDIA's hosted endpoint has been reported to return a different model ID than the one requested, so check that line.
- Images are shrunk to stay under the inline size limit (about 150 KB).

## Automatic learning and training

| What | When |
|---|---|
| Save every captcha page to `ml/step_logs/` | Every run |
| Add vote counts to `labels.json` after accepted challenges | Every run |
| Draft labels for new prompts | Every run, when the scraper's API key is set |
| Rebuild the dataset and retrain the universal classifier | Only with `Train=YES` |
| Add new curated label lists | Never. This is manual |

Both scrapers share `labels.json`, the step logs, the dataset and the classifier. Runs of the NVIDIA version also add to the same training data.

With `Train=YES`:

1. Only **accepted** challenges are used. Clicked tiles are positives and the rest are negatives. This means a wrong pick that the site still accepts is stored as a correct answer.
2. Image embeddings are cached in `ml/datasets/universal_embed_cache.pkl`, so only new logs are processed. On the test machine, embedding about 200 new steps took about 40 minutes on CPU. The first run on a new machine processes every log and takes much longer.
3. The previous model is saved as `universal_classifier.prev.pkl`. To roll back, copy it over `universal_classifier.pkl`.
4. The new model is used from the next run.

If training fails, the error is logged and the scraping results are kept.

The Groq and NVIDIA drafts are not training data. The drafted phrases are only read while a challenge is being scored.

## Output

| Output | Where |
|---|---|
| Excel file per B/L with data (summary, routing, containers, milestones) | `<outdir>/<BL>.xlsx` (single runs use `output/`) |
| Batch summary, rewritten after every B/L | `<outdir>/batch_results_<timestamp>.csv` |
| Captcha pages for training | `ml/step_logs/` |
| Captcha screenshots | `temp/` |

The scrapers no longer save page screenshots or failure screenshots.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| `[GROQ]` or `[NVIDIA]`: `HTTP 401 ... Unauthorized` | The key is wrong, expired or revoked. Create a new key and update `.env`. Then restart the scraper, because `.env` is read once at start |
| Still 401 after updating `.env` | Your terminal may have an old key set. `.env` does not replace an existing variable. Run `Remove-Item Env:GROQ_API_KEY` (or `NVIDIA_API_KEY`) in PowerShell and start again |
| `[...]: no draft ... NVIDIA_API_KEY is not set` | The key is missing from `.env`, or the file is not next to the script |
| `[NVIDIA]: no draft ... empty reply` | The model spent its whole token budget reasoning. The drafter retries after 10 minutes. Meanwhile it uses the built-in phrases |
| `HTTP 429` | Rate limit. The drafter waits for the time NVIDIA or Groq gives, then retries |
| No Excel file for a B/L | The site had no data. Look for `Over O/B date` in the log. It is a valid result, not an error |
| `Could not find 'B/L Data' or 'Booking Data' link` | The result page had no B/L link after the captcha passed. The cause is not known. The same B/L numbers have succeeded on other runs, so it can be intermittent. Run those numbers again |
| `OSError: [WinError 1114]` when importing `torch` in your own script | On some Windows Anaconda setups, `torch` fails unless the scraper's DLL preload runs first. Import `wanhai_scraper` before `torch` |
| Step logging, classifier and training all silently off | An ML import failed (for example scikit-learn). Install everything in `requirements.txt` |
| Very slow first start | The CLIP model is downloading, about 600 MB. Later starts take a few seconds |
| Training takes more than 30 minutes | Normal on CPU for hundreds of new steps. Image embeddings are cached for the next run |

Label matching is by substring. A short key such as `cost` also matches longer words that contain it.

## Measured results

These are results from test runs on 2026-12-07 on a CPU-only machine. They show behaviour on one afternoon, not guaranteed performance.

**100 B/L batch (Groq scraper, training off).**

| Measure | Result |
|---|---|
| B/L numbers run | 100 |
| Success | 86 (81 with no data because the site said "Over O/B date", 5 with data) |
| Failure | 14: 13 missing-link errors and 1 browser closed mid-click |
| Captcha attempts | 116: 98 passed, 18 failed. Every failed attempt was retried and passed |

| Captcha prompt | Mode | Attempts | Pass rate |
|---|---|---|---|
| Find objects that light up when you push a button | text, drafted phrases | 30 | 57% |
| Select all the food from a bakery | text, drafted phrases | 35 | 86% |
| Tap on animals that can be found at home as pets | reference image | 28 | 100% |
| Click on the tools used to dig | reference image | 23 | 100% |

All 18 captcha failures were text-mode prompts. On "light up", failed pages tended to select too many tiles (4.9 on average against 3.8 on passed pages).

**NVIDIA version, first 20 B/L numbers of the same list.** 20 of 20 succeeded and 3 of 23 captcha attempts failed. The Groq run of the same 20 numbers had 4 failures (3 missing-link, 1 browser closed) and 5 failed attempts out of 24. The numbers that failed before all passed, but those failures happened after the captcha, so they are unrelated to the drafter. The two runs also happened hours apart. The test is too small to say one drafter is better.

**Offline comparisons on saved grids.**

| Test | Result |
|---|---|
| 100 saved text-mode grids, exact tile set: curated lists / Nemotron (NVIDIA vision model) / Groq drafts + CLIP / built-in phrases | 82.6% (86 grids) / 76% / 74% / 42% |
| Selection rules on 682 saved grids, Groq drafts: Otsu / largest gap / score above 0 | 68.2% / 63.6% / 57.5% exact |

These saved grids cover only drink, bakery and battery prompts, which the curated lists were written for. A 10-grid test on "light up" favoured different methods depending on how the answers were chosen, so it showed no clear winner.

## Known limitations

- Accuracy on new challenge types is clearly lower than on curated ones. In an offline test that held out four types, Groq drafts with pooled negatives chose the exact tile set about 54% of the time, against 77% for curated lists.
- Drafted lists can include look-alikes of the answer. For "common pets kept at home", both drafters let snow leopards through because the negatives contain no wild animals. Adding such negatives needs a manual change to `labels.json`.
- The universal classifier did not beat plain CLIP on challenge types it had not seen, and it is used only for reference-image challenges. Its validation score splits individual tiles at random, so it is likely optimistic.
- The cause of the missing-link failures is not known, and the scrapers no longer save failure screenshots.
- Label matching is by substring.

## Security

`.env` was committed in the first commit of this repository. It is no longer tracked, but the old keys remain in git history. Replace any key that was committed. Do not paste keys into issues, logs or chat.
