"""Build a local HTML labeling tool from step logs.

Samples grids across prompt types, embeds them as base64,
pre-fills tile selections from CLIP scores (score > 0 = selected).
User reviews/corrects in the browser, then downloads gold_labels.json.
"""
import json, glob, base64, random, os, hashlib

LOG_DIR = os.path.join(os.path.dirname(__file__), "ml", "step_logs")
OUT_HTML = os.path.join(os.path.dirname(__file__), "gold_labeler.html")
MAX_PER_PROMPT = 25
TARGET_TOTAL = 100

metas = sorted(glob.glob(os.path.join(LOG_DIR, "*.json")))
print(f"Found {len(metas)} step log JSONs")

by_prompt = {}
for mf in metas:
    with open(mf, encoding="utf-8") as f:
        meta = json.load(f)
    png = mf.replace(".json", ".png")
    if not os.path.exists(png):
        continue
    key = meta.get("challenge_text", "unknown")
    if key not in by_prompt:
        by_prompt[key] = []
    by_prompt[key].append((mf, png, meta))

print(f"Prompt types: {len(by_prompt)}")
for k, v in sorted(by_prompt.items(), key=lambda x: -len(x[1])):
    print(f"  {k}: {len(v)} grids")

# Sample evenly across prompts, deduplicate near-identical grids by image hash
seen_hashes = set()
samples = []
prompt_keys = sorted(by_prompt.keys())
per_prompt = max(1, TARGET_TOTAL // len(prompt_keys)) if prompt_keys else 0

for pk in prompt_keys:
    candidates = by_prompt[pk]
    random.shuffle(candidates)
    count = 0
    for mf, png, meta in candidates:
        if count >= MAX_PER_PROMPT:
            break
        with open(png, "rb") as f:
            img_bytes = f.read()
        h = hashlib.md5(img_bytes).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        b64 = base64.b64encode(img_bytes).decode()
        scores = meta.get("clip_scores") or [0]*9
        pre_selected = [i+1 for i, s in enumerate(scores) if s > 0]
        samples.append({
            "id": meta.get("log_id", os.path.basename(mf)),
            "prompt": meta.get("challenge_text", "?"),
            "img_b64": b64,
            "scores": scores,
            "tile_labels": meta.get("tile_labels", [""]*9),
            "pre_selected": pre_selected,
        })
        count += 1

random.shuffle(samples)
samples = samples[:TARGET_TOTAL]
print(f"Selected {len(samples)} grids for labeling")

# Build HTML
html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gold Set Labeler</title>
<style>
:root {
  --bg: #f5f5f5; --fg: #222; --card: #fff; --accent: #2563eb;
  --sel: #22c55e; --sel-bg: rgba(34,197,94,0.25); --border: #ddd;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #1a1a2e; --fg: #e0e0e0; --card: #16213e; --accent: #60a5fa;
    --sel: #4ade80; --sel-bg: rgba(74,222,128,0.25); --border: #333;
  }
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: system-ui, sans-serif; background: var(--bg); color: var(--fg); padding: 16px; }
.header { text-align: center; margin-bottom: 20px; }
.header h1 { font-size: 1.4rem; }
.progress { font-size: 0.9rem; margin: 8px 0; color: var(--accent); }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 20px; max-width: 500px; margin: 0 auto; }
.prompt-text { font-size: 1.1rem; font-weight: 600; text-align: center; margin-bottom: 12px; }
.grid-wrap { position: relative; width: 100%; max-width: 400px; margin: 0 auto; }
.grid-wrap img { width: 100%; display: block; border-radius: 8px; }
.overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%;
  display: grid; grid-template-columns: repeat(3, 1fr); grid-template-rows: repeat(3, 1fr); }
.cell { cursor: pointer; border: 3px solid transparent; transition: all 0.15s;
  display: flex; align-items: flex-end; justify-content: center; }
.cell:hover { border-color: rgba(255,255,255,0.5); background: rgba(255,255,255,0.1); }
.cell.selected { border-color: var(--sel); background: var(--sel-bg); }
.cell .num { background: rgba(0,0,0,0.6); color: #fff; font-size: 0.7rem;
  padding: 1px 5px; border-radius: 4px; margin-bottom: 4px; }
.cell.selected .num { background: var(--sel); color: #000; }
.score-row { font-size: 0.7rem; color: #888; margin-top: 8px; text-align: center; word-break: break-all; }
.btn-row { display: flex; gap: 10px; justify-content: center; margin-top: 16px; flex-wrap: wrap; }
.btn { padding: 8px 20px; border: none; border-radius: 8px; cursor: pointer;
  font-size: 0.95rem; font-weight: 500; }
.btn-next { background: var(--accent); color: #fff; }
.btn-none { background: #ef4444; color: #fff; }
.btn-skip { background: #6b7280; color: #fff; }
.btn-dl { background: #8b5cf6; color: #fff; }
.btn:disabled { opacity: 0.4; cursor: default; }
.stats { text-align: center; margin-top: 12px; font-size: 0.85rem; }
.done { text-align: center; padding: 40px; }
.review-list { max-height: 300px; overflow-y: auto; font-size: 0.8rem; margin-top: 12px; }
.review-item { padding: 4px 0; border-bottom: 1px solid var(--border); }
</style>
</head>
<body>
<div class="header">
  <h1>hCaptcha Gold Set Labeler</h1>
  <p>Click tiles that match the prompt. Green = selected.</p>
  <div class="progress" id="progress"></div>
</div>
<div class="card" id="card"></div>

<script>
const DATA = SAMPLE_DATA_PLACEHOLDER;
let idx = 0;
const results = [];

function render() {
  const prog = document.getElementById('progress');
  const card = document.getElementById('card');
  if (idx >= DATA.length) {
    prog.textContent = `Done! ${results.length} grids labeled.`;
    card.innerHTML = `<div class="done">
      <h2>All done!</h2>
      <p>${results.length} grids labeled</p>
      <div class="btn-row">
        <button class="btn btn-dl" onclick="download()">Download gold_labels.json</button>
      </div>
      <div class="review-list" id="review"></div>
    </div>`;
    const rev = document.getElementById('review');
    const summary = {};
    results.forEach(r => {
      if (!summary[r.prompt]) summary[r.prompt] = {total:0, none:0};
      summary[r.prompt].total++;
      if (r.gold.length === 0) summary[r.prompt].none++;
    });
    rev.innerHTML = Object.entries(summary).map(([p, s]) =>
      `<div class="review-item"><b>${p}</b>: ${s.total} grids, ${s.none} with no match</div>`
    ).join('');
    return;
  }
  prog.textContent = `Grid ${idx+1} / ${DATA.length} | Labeled: ${results.length}`;
  const d = DATA[idx];
  const scoreStr = d.scores.map((s,i) => `${i+1}:${s.toFixed(3)}`).join(' ');
  card.innerHTML = `
    <div class="prompt-text">${d.prompt}</div>
    <div class="grid-wrap">
      <img src="data:image/png;base64,${d.img_b64}" alt="grid">
      <div class="overlay" id="overlay">
        ${[1,2,3,4,5,6,7,8,9].map(n => {
          const sel = d.pre_selected.includes(n) ? 'selected' : '';
          const lbl = d.tile_labels[n-1] || '';
          return `<div class="cell ${sel}" data-n="${n}" onclick="toggle(this)" title="${lbl}">
            <span class="num">${n}</span></div>`;
        }).join('')}
      </div>
    </div>
    <div class="score-row">${scoreStr}</div>
    <div class="btn-row">
      <button class="btn btn-none" onclick="noneMatch()">None Match</button>
      <button class="btn btn-skip" onclick="skip()">Skip / Unsure</button>
      <button class="btn btn-next" onclick="save()">Save & Next →</button>
    </div>
    <div class="stats">Pre-selected: ${d.pre_selected.length} tiles (CLIP score > 0)</div>`;
}

function toggle(el) {
  el.classList.toggle('selected');
}

function getSelected() {
  return [...document.querySelectorAll('.cell.selected')].map(c => parseInt(c.dataset.n));
}

function save() {
  const d = DATA[idx];
  results.push({ id: d.id, prompt: d.prompt, gold: getSelected(),
    pre_selected: d.pre_selected, scores: d.scores });
  idx++;
  render();
}

function noneMatch() {
  document.querySelectorAll('.cell.selected').forEach(c => c.classList.remove('selected'));
  save();
}

function skip() { idx++; render(); }

function download() {
  const blob = new Blob([JSON.stringify(results, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'gold_labels.json';
  a.click();
}

render();
</script>
</body>
</html>"""

# Inject data (strip img_b64 from scores display but keep in data)
data_json = json.dumps(samples, ensure_ascii=False)
html = html.replace("SAMPLE_DATA_PLACEHOLDER", data_json)

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

size_mb = os.path.getsize(OUT_HTML) / 1024 / 1024
print(f"Written {OUT_HTML} ({size_mb:.1f} MB)")
