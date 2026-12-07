# Demo Guide: Running and Presenting the NyayaLM Demo

Presenter: **Janya** (slide 17). Chirayu runs the laptop if Janya is speaking from the front. Plan for **2 to 3 minutes**. Always keep the screenshots on slide 17 as the fallback.

## 1. Set up (the day before)

Use the laptop with the NVIDIA GPU (the training PC). On another computer the demo also runs on the CPU, just more slowly.

1. Clone or update the repository: github.com/Champion2049/NyayaLM.
2. Install the requirements (PyTorch first, matching your GPU):

```powershell
pip install -r requirements.txt
```

3. Fetch the trained models (needs the GitHub CLI, signed in with access to the repo):

```powershell
python src/install_weights.py
```

4. Start the demo:

```powershell
python demo/app.py
```

5. Open http://127.0.0.1:7860 in the browser. The console prints "loaded ... task models: ['lner', 'lsi', 'rr', 'summ']". If a model is missing, its tab says "not trained yet".

**Run through the whole script once the day before**, then again 10 minutes before the presentation. The first headnote after a restart is slower (warm-up).

## 2. Pre-demo checklist (10 minutes before)

- [ ] Laptop on mains power, sleep disabled, notifications off.
- [ ] Demo running; browser tab open on "Analyse a judgment"; zoom at 110–125% so the back row can read it.
- [ ] Other GPU programs closed (games, training jobs).
- [ ] The example "Supreme Court: criminal appeal" is loaded in the text box (it loads by default).
- [ ] Slide 17 screenshots ready in case anything fails.

## 3. Demo script

**Step 1. Analyse a Supreme Court judgment (about 60 s).**
- Say: "This is a real 1954 Supreme Court criminal appeal from our held-out set. The model never saw it during training."
- Click **Analyse**. Results appear in a few seconds.
- **Rhetorical roles tab:** "Each sentence is coloured by its role. The header lines are 'None', the long blue section is the facts, and further down you can see the lower court's ruling and precedents." Point at the score line: "This model scores 43.2 macro-F1 on the test set."
- **Entities tab:** "Case numbers, dates, courts, counsel and statutes are highlighted: here the Punjab High Court, the dates, and the East Punjab Essential Services Act. This model scores 45.3, close to the best published 48.6."

**Step 2. IPC sections on a bail order (about 40 s).**
- Choose the example **"High Court: bail application"** in the dropdown, then click **Analyse**.
- Open the **IPC sections** tab: "The model ranks likely sections from the text. The order charges sections 143, 147, 148, 307, 323, 324, 354, 448 and 506 read with 149; the model's top eight include 147, 148, 323, 324 and 506, plus three plausible but wrong ones. That's why we show the measured score, 39.0."

**Step 3. Draft a headnote (about 30 s).**
- Open the **Headnote** tab and click **Draft headnote** (beam 4 takes 2–5 seconds on the GPU).
- Say: "It writes a fluent headnote in the style of a real one. But read closely: it says the petitioners 'prayed to dismiss the petition', which is wrong. This is why we call it a draft and never present it as fact."

**Step 4 (optional, if time). Look inside (about 20 s).**
- Open **Look inside**, click **Score this text** on the default sentence about "a fine of three bananas".
- Say: "The base model shades tokens it didn't expect. Real legal text stays calm; 'bananas' and 'Tuesday' light up. It has learned what legal text should look like."

**Close:** "Everything you see runs locally on one GPU, with models we trained ourselves."

## 4. What to expect (so you're not surprised)

| Action | Expected | Time on GPU |
|---|---|---|
| Analyse (Supreme Court example, 2,528 words) | 88 sentences, about 75 entities, no IPC section above the threshold (it is not an IPC case) | under 10 s |
| Analyse (bail example, 800 words) | 62 sentences, about 26 entities, 8 ticked sections | a few seconds |
| Draft headnote, beam 4 | ~400 words of text | 2–5 s |
| Draft tab, 200 tokens | a continued judgment | ~1.5 s |

On the Supreme Court example, the IPC tab shows sections below the threshold only. That's correct: the case is under the Essential Services Act, not the IPC. If asked, say exactly that.

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| Page won't load | Check the console is still running; restart with python demo/app.py |
| "CUDA out of memory" | Close other GPU programs; or run on the CPU: python demo/app.py --device cpu (headnote: set beam to 1) |
| A tab says the model isn't trained yet | Run python src/install_weights.py again; check runs/ft/<task>/model.pt exists |
| Very slow | You're probably on the CPU; use beam 1 for the headnote, or move to the screenshots |
| Anything else | Say "Let me show you the results we captured" and go to slide 17 |

## 6. Questions during the demo

**Does it need the internet?** No. Everything runs locally.

**Can I try my own judgment?** Yes: paste text or upload a text-based PDF (scanned PDFs have no text layer and won't work).

**Is the headnote reliable?** No; it's a draft. The classification outputs are more reliable, and each shows its measured score.

**How long can the input be?** Any length for roles and entities (processed in pieces). Sections use the last 2,047 tokens; the headnote uses the first 900 and last 400 tokens.

**What does the tick mean on IPC sections?** The probability is above the threshold (0.55) that was tuned on the development set.
