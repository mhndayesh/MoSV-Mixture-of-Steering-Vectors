# Router data pipeline

How to train a router on a lot of labeled data. A full worked example: the router of MoSV-Qwen3-4B-Coder (classes locked
2026-12-02). For the small road with your own topics, read [QUICKSTART.md](QUICKSTART.md) first.

The router sends every token to one of four classes, again at each of the three expert layers. In this example it
was trained first and alone (`--router-only`), then the experts. [The order to use now](#the-order-to-use-now) fits the
router in the experts' command and adds a router tune as the last step.

| Class | What goes in | Where its data comes from |
|---|---|---|
| `debugging` | bug reports | one data set, one topic: no labeling needed |
| `performance` | speed, scaling, caching, data models and queries, services and APIs, events, consistency, failover | design questions, sorted by Claude Haiku |
| `security` | access, encryption, privacy, attacks, audit, deployment, hosting, rollout, monitoring, backups | design questions, sorted by Claude Haiku |
| `none` | everything else: the model stays unchanged | everyday prompts |

Database questions: choosing, modelling, querying or scaling data is `performance`; access, auditing, backup or
administering the server is `security`. The definition Haiku gets is in `router_data/groups.py`. It is the only copy for
design questions; `router_data/wildchat.py` has its own one-line class list.

## What you can reproduce

| Part | Texts in the example | Can a stranger get it? |
|---|---|---|
| DBA and Information Security Stack Exchange, Stack Exchange API questions | 14,037 | yes: `router_data.fetch` downloads them |
| The older pool: Software Engineering Stack Exchange questions and architecture decision records | 9,992 | no: private files, not downloaded. `collect` skips them |
| Bug reports (`debugging`) | 9,396 | no: private. Give your own with `build --extra` |
| Everyday prompts (`none`) | 4,947 | no: private. Give your own with `build --extra` |
| The model's own answers | 2,223 | no: written by earlier runs. Without them the router trains on prompts only |

Counted in `data_review/router_data/train.jsonl` and `held.jsonl` (40,595 texts, not in git). So from public data you
get 14,037 of the example's 24,029 performance and security prompts, and you bring your own `none` and `debugging`
rows. The same numbers will not come out.

Two ways to use your own data:

- Change `router_data/groups.py` (the classes) and `router_data/sources.py` (the readers), then run the steps below.
- Or skip the pipeline: write `train.jsonl` and `held.jsonl` with rows `{"label", "prompt"}` and an optional `"answer"`
  into a folder and train with `--router-data FOLDER`. The files must contain rows labeled `none`.

## Run it, start to end (PowerShell, repo root)

Needs the setup of [QUICKSTART.md](QUICKSTART.md) steps 1-4, an Anthropic API key for the labeling, and for step 0 the
program 7-Zip (<https://www.7-zip.org>) on the PATH. Steps 0-7 are the commands that made the worked example. Step 8,
the router tune, was added after it.

```powershell
python -m router_data.fetch                  # 0. download the public sources: about 700 MB, 1 GB on disk
python -m router_data.collect                # 1. read every source that is there, filter, drop repeats and locked prompts
python -m router_data.label --limit 30       # 2. look at 30 labels first: nothing is saved
python -m router_data.label                  #    label the rest
python -m router_data.build --extra my_prompts.jsonl      # 3. join everything -> train.jsonl, held.jsonl
$env:MOSV_MODEL = "qwen4b"                   #    bash: export MOSV_MODEL=qwen4b
python -m mosv.train --run router_v1 --router-only --router-data data_review/router_data    # 4. the router
python -m router_data.write_answers --per-group 100       # 5. the model writes the training answers
python -m router_data.eval_answers --card Vulkan0         # 6. base answers to compare with later
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --reuse-router checkpoints/qwen4b/router_v1/router.pt   # 7. the experts
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --router-data data_review/router_data --tune-router    # 8. the router tune
```

| Step | Reads | Writes | Notes |
|---|---|---|---|
| 0 `fetch` | the internet | `data_review/system_design_raw/` | Skips what is there. A rerun downloads only tags of `fetch.TAGS` that the file does not hold yet. It takes questions 101-200 by votes of each tag |
| 1 `collect` | the raw sources | `rows.jsonl` | A source whose files are missing is skipped with one line. Dev and test prompts are locked out only if they are under `data_review/v6/` (private layout); without them nothing is locked |
| 2 `label` | `rows.jsonl` | `labels.jsonl`, `labels.stamp` | One Haiku call per question. In the example: 24,152 of 24,175 labeled, 23 failed, 17 min, $2.78. A rerun labels only what is missing |
| 3 `build` | `rows.jsonl`, `labels.jsonl`, your `--extra` files, answers | `train.jsonl`, `held.jsonl` | Stops when there is no `none` row. Options below |
| 4 `mosv.train --router-only` | `train.jsonl`, `held.jsonl` | `checkpoints/qwen4b/router_v1/router.pt`, `log.jsonl` | In the example: 19 min |
| 5 `write_answers` | `rows.jsonl`, `labels.jsonl` | `data_review/qwen4b/groups_answers.jsonl`, `groups_train.jsonl` | Needs `llama-server`. Prompts: clearly labeled, not held out by the router. An answer is kept if it finished by itself |
| 6 `eval_answers` | `rows.jsonl`, `labels.jsonl` | `data_review/qwen4b/groups_eval/base.jsonl` | 40 held-out prompts per group, plain. `--model X.gguf --tag NAME` does the same for a trained model |
| 7 `mosv.train` | `groups_train.jsonl`, `router.pt` | `checkpoints/qwen4b/NAME/` | The topics in the data must be named like the router's classes |
| 8 `mosv.train --tune-router` | `groups_train.jsonl`, `train.jsonl`, `held.jsonl`, the run's best checkpoint | `steer_tuned.pt`, `router_tuned.pt` and a `router_tune` line in `log.jsonl`, all in `checkpoints/qwen4b/NAME/` | Not done for the Coder. [Details](#the-router-tune-step-8) |

`build` options:

| Option | What it does |
|---|---|
| `--extra FILE ...` | your own labeled prompts, rows `{"label", "prompt"}`. This is how you give `none` and `debugging` rows |
| `--answers FILE ...` | finished answers, rows `{"topic", "prompt", "answer"}`. Default: Qwen3-4B's file, `data_review/qwen4b/build/answers.jsonl`, **whatever `MOSV_MODEL` is**. For another model, name its files |
| `--out FOLDER` | where `train.jsonl` and `held.jsonl` go. Default: `data_review/router_data` |
| `--all-topics` | story, explanation, professional email and teaching become classes too (8 classes). Their prompts are private files; WildChat adds real user requests (below) |

Step 5 also adds the debugging answers of the model's earlier training set, and step 6 the first 40 private debugging
dev prompts. Without those files they are left out.

### The order to use now

The Coder's router was fitted alone (step 4) and reused (step 7). For a new model, fit the router in the experts'
command instead. Steps 5 and 6 do not need a fitted router, so run them first:

```powershell
python -m mosv.train --run check --router-only --router-data data_review/router_data --router-sample 7000    # a check of minutes
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --router-data data_review/router_data    # router, then experts
python -m mosv.train --run NAME --data data_review/qwen4b/groups_train.jsonl --router-data data_review/router_data --tune-router    # step 8
python -m mosv.build --run NAME --checkpoint steer_tuned.pt
```

- **Why one command.** Fitted in the experts' command, the router also reads the run's own training answers.
  `--router-only` followed by `--reuse-router` does not: that router knows only the answers in the router data.
- **What that cost** ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-7). The 78,620-text router data has 9,905 security texts,
  only 27 of them with an answer, and when the model runs most routed tokens are answer tokens. Share of held-out
  security answer tokens sent to the security expert:

| | Router data alone (`--router-only`) | With the run's own answers |
|---|---|---|
| Qwen3-4B, range over the three layers | 56-62 % | 86-91 % (630 training answers) |
| Gemma 4 12B, layers 12 / 24 / 36 | 5 % / 54 % / 54 % | 39 % / 87 % / 87 % (layer 12 stays weak) |

- **The sample check.** `--router-sample N` fits the router on a random N of its texts and checks it on N/4 held-out
  ones: minutes instead of hours. After the fit and after the tune the trainer prints
  `router: WEAK layer L prompt|answer CLASS: N%` for every class routed right less than half the time at a layer.
  Read those lines before a full run.
- **The gate comes before the answers.** `python -m mosv.gate --prompts FILE --out data/answers_gate` tells you whether a
  group's rules cost the guard ([QUICKSTART.md](QUICKSTART.md) step 7). It reads training prompts, rows
  `{"topic", "prompt"}`; `router_data.prompts` (below) writes such a file. It was not run for the Coder.
  `mosv.make_answers --check` now runs the same gate by default and writes no training answers for a topic that
  fails ([QUICKSTART.md](QUICKSTART.md) step 8, [LOCKED_FIXES.md](LOCKED_FIXES.md) F-12).

### The router tune (step 8)

`--tune-router` runs after the experts, with the same `--data` and `--router-data` (or `--none`) as their run.

- **Why it exists.** Each token is routed again at each expert layer. A later layer reads states the earlier experts
  have already changed, so a router fitted on the plain model decides on data it was not fitted on.
- **What it does.** The routers of the second and third expert layer are fitted again, one at a time, while the
  trained experts act. Each is fitted on the states that the layers before it, tuned ones included, then produce. The
  first expert layer reads the plain model either way and is left alone. The experts do not change.
- **A layer keeps its earlier router** when that one routes the held-out texts as well or better (mean over the
  classes, prompts and answers together). So a new router is taken only when it routes those texts better by that
  mean; a single class can still fall.
- **It writes** `steer_tuned.pt` and `router_tuned.pt` into the run folder, and a `router_tune` line into `log.jsonl`:
  `before` and `after` (each layer's accuracy with the experts on, `layers_agree`, `layers_agree_and_right`) and
  `kept` (`fitted` or `earlier` per tuned layer). `mosv.build` takes it with `--checkpoint steer_tuned.pt`; without
  that flag it builds the best checkpoint of the experts' run, with the routers as they were.
- **Time and disk.** It reads the router's texts again once for each tuned layer: about two more router fits. It
  stores one layer at a time, so about a third of the disk of a full fit.

Measured on two Qwen3-4B runs and one Gemma 4 12B run. The table is the final Qwen3-4B run (`all7d`): 7 topics,
79,217 texts to fit and 9,008 held out, checkpoint `steer_0100.pt`, 3,206 s (53 min). Share of held-out tokens
routed right with the experts on, as the mean over the 8 classes, prompts and answers together:

| | Layer 9 (not tuned) | Layer 18 | Layer 27 |
|---|---|---|---|
| Before the tune | 88.8 % | 90.3 % | 89.8 % |
| After the tune | 88.8 % | 91.1 % | 90.4 % |
| `kept` | | `fitted` | `fitted` |

- Share of tokens for which all three layers picked the same expert (`layers_agree`): 0.8605 before, 0.8581 after.
  The same and the right one (`layers_agree_and_right`): 0.8264 before, 0.8330 after.
- Single classes moved both ways. Layer 27, prompt tokens: `none` 65.7 % -> 81.3 %, `explanation` 90.7 % -> 76.9 %.
- The test on 286 held-out prompts (same sources and templates as the training prompts), better / worse / same against the base model: 223 / 9 / 54 before the tune,
  218 / 9 / 59 after. One judging round. Better fell by 5 prompts and same rose by 5: no gain shown.
- The final Gemma 4 12B run (`g_all7b`): 79,367 texts to fit and 9,044 held out, checkpoint `steer_0150.pt`,
  9,678 s. Layer 24 kept its earlier router (90.1 %); layer 36 moved from 88.6 % to 89.1 %. `layers_agree`: 0.7760
  before, 0.7535 after; `layers_agree_and_right`: 0.7407 before, 0.7354 after. The test: 186 / 29 / 71 before the
  tune, 186 / 20 / 80 after (`results/mosv_gemma4_12b.json`).
- The earlier Qwen3-4B run (`all7c`), test only: 218 / 6 / 62 before its tune and 228 / 3 / 55 after; guard passes
  228 before and 217 after, of 286 (`notes` in `results/mosv_qwen3_4b.json`).
- So far the tune is optional insurance, not a measured gain. It is not cheap: 3,206 s and 9,678 s in the two final
  runs, against about 1,167 s and 4,620 s for the experts' training of the same runs (steps times the median step
  time in the result files).
- Numbers: [`results/mosv_qwen3_4b.json`](../results/mosv_qwen3_4b.json), `router_tune`, `test` and
  `test_after_router_tune`. The means in the table are computed from its per-class numbers.

### Optional steps

**Pick the answer prompts by quality** (added after the Coder, which did not use them):

```powershell
python -m router_data.score --per-group 1200          # Haiku scores each clearly labeled question 1-5 on three points
python -m router_data.prompts --per-group 250 --test 40
```

| Step | Reads | Writes | Notes |
|---|---|---|---|
| `score` | `rows.jsonl`, `labels.jsonl` | `scores.jsonl` | Points: a situation of the asker's own, enough detail, a real trade-off. A question qualifies with 12 of 15 points and 4 or more for the situation. A rerun scores only what is missing |
| `prompts` | `rows.jsonl`, `labels.jsonl`, `scores.jsonl` | `prompts_train.jsonl`, `prompts_test.jsonl`, rows `{"id", "topic", "prompt"}` | The test prompts come from the router's held-out side. `--debugging N` adds bug reports from private files |

The two prompt files fit `mosv.make_answers --prompts` and `mosv.compare --prompts`; the training file also fits
`mosv.gate --prompts` ([QUICKSTART.md](QUICKSTART.md) steps 7, 8 and 11).

**Real user requests from WildChat**, for `build --all-topics`. `fetch` does not download it; the first command does
(about 450 MB; accept the data set's terms on Hugging Face if it asks):

```powershell
hf download allenai/WildChat-1M --repo-type dataset --include "data/train-0000[01]-*.parquet" --local-dir data_review/system_design_raw/wildchat
python -m router_data.wildchat --limit 20000
```

| Step | Reads | Writes | Notes |
|---|---|---|---|
| `wildchat` | every `.parquet` file under `data_review/system_design_raw/wildchat/` | `wildchat.jsonl`, rows `{"label", "prompt", "key"}` | Keeps the first message of English, non-toxic conversations. Haiku gives each one class. `build` leaves out its `performance` and `security` labels |

## How to make data in groups

1. **Choose few groups that do not overlap.** If a person would often say "both", merge them. Six system-design
   branches were tried first: the router got 61-63 % of their held-out tokens right
   ([history](history/SYSTEM_DESIGN_BRANCHES.md)). The two groups here get 83-87 % (`performance`) and 87-89 %
   (`security`) of held-out prompt tokens right ([Result](#result)). The same thing happened on creative writing in
   `T-007`: splitting `general_story` and `story` caused layer 9 to cross-route them; merging them into `story`
   (`router.collapse_state`, 8 classes) raised three-layer agreement-and-right to 87.9 % with 0 weak spots.
2. **One data set, one topic? Use it as it is** (debugging, everyday prompts). **Mixed data set? Sort it** with one
   Haiku call per question. A site name is only a hint: part of the DBA questions are about security, and the other way round.
3. **Write the group definitions as decisions, not keywords**, and say where the border cases go (databases above).
4. **Look at 30 labels before paying for all.** Check the border cases by hand.
5. **Filter first, then label.** Each source has its own filter (`router_data/sources.py`). The DBA and Security dumps:
   2 or more votes, an answer, not closed, a fitting tag, 60 or more words, 3,000 characters at most. The API questions:
   the same length limits and under 15 % code; their tags and votes are `fetch`'s choice.
6. **Never let dev or test prompts in** (`collect.locked()`), drop repeats, and hold out one prompt in ten. A prompt and
   all its answers stay on one side, or the held-out number reads too high.
7. **Balance prompt and answer regions separately, or cap oversized classes.** `router.fit_pieces` now computes
   inverse-frequency class weights **separately inside prompt tokens (`answer == 0`) and answer tokens (`answer == 1`)**
   ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-14). Pooling them together broke `none` answer routing (44.2 % at layer 9) when
   44k+ `none` rows were prompt-only and creative rows had long answers; splitting the weights restored 94.0–99.6 %
   `none` answer accuracy. When one class has tens of thousands of redundant texts, `--router-per-class N`
   (`router.stratify_rows`) caps each class at N texts while keeping rows with answers first.
8. **Add answers, not only prompts — including for `none`.** The router picks for every answer token too. The run's own
   training answers count when the router is fitted in the experts' command ([the order to use now](#the-order-to-use-now)),
   and pairing a few hundred everyday `none` prompts with ordinary answers keeps answer-token routing sharp on `none`
   (97.5–99.6 % across layers 9 / 18 / 27 in `T-007`).
9. **More of a weak group:** add tags to `fetch.TAGS` or a reader to `sources.SOURCES`, then run steps 0-4 again.
   `fetch` downloads only the new tags.

Changing the groups: edit `groups.py`, move `labels.jsonl` away (a stamp refuses to mix old and new labels), run again.

## Memory

To fit the router, the model's hidden state is kept at sampled tokens (16 per prompt, 128 per text with an answer) at
each of the three expert layers. The biggest run so far is the all-topics data on Gemma 4 12B:

| | |
|---|---|
| Texts | 78,620 to fit and 8,908 held out, in 8 classes (`data_review/router_data_all`, not in git) |
| Sampled tokens | 1.82 million to fit, 2.04 million with the held-out ones |
| One hidden state | 3,840 numbers (Gemma 4 12B), 2 bytes each |
| Disk | about 47 GB for the three layers. The run refuses to start with less than 1.2 times that free (about 56 GB). Deleted at the end |
| RAM | by design two pieces of 2.5 GB at once. The whole process used more: about 5-6 GB was seen while collecting (5.0-6.2 GB, watched on 2026-12-02, not logged) |

So by default the hidden states go to disk in pieces of 2.5 GB, under `checkpoints/<model>/<run>/router_cache`, and are
read back piece by piece while the card trains (`mosv/router.py`, `Store`).

**In-RAM fitting (`--router-in-ram`) and sequential expert-aware fitting.** When system RAM holds the sampled tokens
comfortably (for example, 13,345 fit + 1,603 held-out texts in `T-007` took under 8 GB RAM), `--router-in-ram` uses
`router.MemStore` instead of `Store`, writing zero disk shards. `router.fit_sequential_in_ram` (`mosv.train
--tune-router --tune-all-layers --router-in-ram`) fits all three expert layers sequentially in RAM (`L0 -> L1 -> L2`)
with the trained experts already loaded, so each later router is fitted directly on the hidden states produced by the
earlier experts and earlier newly fitted routers. Tokenization worker
threads can be tuned via `MOSV_ROUTER_TOKEN_WORKERS` (default up to 4) and GPU-to-CPU double-buffered transfers via
`MOSV_ROUTER_GPU_PREFETCH`.

**Three architectural constraints to keep in mind (`T-004`, `F-13`):**

- **Why routers need token labels.** A router cannot be trained from the answer cross-entropy loss alone: top-1 `argmax`
  has zero gradient, and unlabelled soft routing collapses onto one or two experts.
- **Why experts train together.** Gemma 4 has one shared output scale `w2` per layer (`llama.cpp`'s `gemma4` layout
  stores one vector), so its experts must train in a single joint run. Qwen3 (`hy_v3`) has no `w2` and no expert RMSNorm;
  instead `Steer.clamp_norms_` bounds each expert's `gate`, `up` and `down` Frobenius norms after every optimizer step
  so long runs cannot overpower the layer's MLP ([LOCKED_FIXES.md](LOCKED_FIXES.md) F-13).
- **Routing by label during training (not built, kept for `T-003`).** Experts could also be trained without a pre-fitted
  router by routing each answer's tokens by its known topic label during training, then fitting the routers alongside or
  after.

**Check on a sample first.** Before a full fit, run the same command with `--router-sample 7000`: minutes instead of
hours, and the `router: WEAK ...` lines it prints show a broken fit at once. Both router bugs found so far are in
[LOCKED_FIXES.md](LOCKED_FIXES.md) (F-1, F-2).

**The fit scales each layer's inputs to size 1** (root mean square, measured on the first 20,000 stored rows of the
layer) and folds the scale into the saved matrix. It is the same linear map, so the GGUF and llama.cpp need nothing
new. Gemma hands its router numbers of about 0.016; unscaled, the same settings left its routers weak. On a
7,000-text sample the share of fitted tokens routed right went from 43 % to 77 % at layer 12 (F-2). Both models are
fitted this way.

**The fit itself needs no model.** It runs from the pieces on disk (`router.fit_pieces`), and the final check goes to
the card in parts of 65,536 rows. If the process dies after the texts were read, the pieces are still there and can be
opened again (`Store.reopen`): one such fit was finished in 144 s without reading a text again (F-9). There is no
command for it, and a rerun of the same command deletes the pieces and reads again.

**Card memory: `--memory-share`** (default 0.90) is the share of the card's memory a run may take. Past it the run
stops instead of spilling into system RAM. Give less on the card that drives the display, where other programs hold
memory too: there a router tune at 0.90 wrote no data for 66 minutes while the card showed 4.87 GB of shared
(spilled) memory; `--memory-share 0.70` was used after that (F-8). With `--cards 2` the cap is set on
the first card only.

**The pieces are written in random batch order.** An earlier version wrote them sorted by text length; fitting piece
after piece then forgot whole classes (Gemma 4 12B, first layer: 0.4-79 % of prompt tokens right per class). Fixed
2026-12-02; the test `test_router_batches_reach_the_disk_mixed_not_sorted_by_length` guards it. The router in
[Result](#result) was fitted before the disk pieces existed, so it was not affected.

## Files

| File | Job |
|---|---|
| `router_data/groups.py` | the locked classes and the sorting prompt |
| `router_data/files.py` | where every file of the pipeline is; helpers the steps share |
| `router_data/fetch.py` | step 0: downloads with checksums |
| `router_data/sources.py` | one reader and one filter per source |
| `router_data/collect.py`, `label.py`, `build.py` | steps 1, 2, 3 |
| `router_data/write_answers.py`, `eval_answers.py` | steps 5 and 6: the training answers; answers to compare models with |
| `router_data/score.py`, `prompts.py` | optional: answer prompts and test prompts picked by quality |
| `router_data/wildchat.py` | optional: real user requests, labeled, for `build --all-topics` |
| `mosv/router.py` | fitting and checking the router (step 4) and the router tune (step 8) |
| `tests/test_router_data.py` | tests |

Data files, all under `data_review/`, which is not in git:

| File | Made by | Rows |
|---|---|---|
| `system_design_raw/` | `fetch`, and by hand for WildChat | the downloaded sources |
| `router_data/rows.jsonl` | `collect` | `{"id", "key", "source", "prompt"}`, one per question |
| `router_data/labels.jsonl`, `labels.stamp` | `label` | `{"id", "group", "clear"}`; the stamp of the group definitions they were made under |
| `router_data/train.jsonl`, `held.jsonl` | `build` | `{"label", "prompt", "answer", "source", "key"}`: what the router trains on |
| `router_data/scores.jsonl` | `score` | `{"id", "situation", "detail", "tradeoff", "total"}` |
| `router_data/prompts_train.jsonl`, `prompts_test.jsonl` | `prompts` | `{"id", "topic", "prompt"}` |
| `router_data/wildchat.jsonl` | `wildchat` | `{"label", "prompt", "key"}` |
| `<model>/groups_answers.jsonl`, `groups_train.jsonl` | `write_answers` | every answer written; the kept ones |
| `<model>/groups_eval/<tag>.jsonl` | `eval_answers` | answers to the comparison prompts |

Sources of the example: DBA, Information Security, Software Engineering, Stack Overflow, Server Fault and DevOps Stack
Exchange (CC BY-SA), architecture decision records, and for `--all-topics` WildChat (its module names the license as
ODC-BY). The example's data is not published.

## Result

This is MoSV-Qwen3-4B-Coder, the model the example made. Its experts were trained with the **first version** of the
`performance` rules; the code now holds the second version (`mosv/branches.py`, `GROUPS`), so a new run will not
repeat these numbers.

Router (`router_v1`, Qwen3-4B, 36,458 texts fitted, 19 min): share of tokens of held-out text sent to the right class,
over 4,137 held-out texts. `none` is given per layer (9 / 18 / 27), the others as the range over the three layers.

| | none | debugging | performance | security |
|---|---|---|---|---|
| Prompts | 99.3 / 99.5 / 99.4 % | 97-98 % | 83-87 % | 87-89 % |
| Answers | 99.5 / 99.9 / 99.7 % | 99-100 % | 94-96 % | 62-67 % (only 8 answers) |

Experts (`experts3`, 350 answers, 11 min, 10.2 GB, best step 50 of 60): held-out loss 1.205 -> 0.519 (the plain model
told the rules: 0.433). On 120 prompts that no router or expert trained on, base -> trained, plain prompts, yes/no checks
by Claude Haiku:

| Topic | Behavior | Guard | Better / worse / same | Mean tokens | Cut off at 2,048 tokens |
|---|---|---|---|---|---|
| debugging (40) | 0.09 -> 0.59 | 0.98 -> 1.00 | 39 / 0 / 1 | 1,533 -> 912 | 0 -> 0 |
| performance (40) | 0.21 -> 0.48 | 0.50 -> 0.63 | 26 / 2 / 12 | 1,544 -> 1,488 | 10 -> 1 |
| security (40) | 0.34 -> 0.78 | 0.70 -> 0.75 | 29 / 2 / 9 | 1,538 -> 1,431 | 9 -> 1 |

- Scores are rounded half up to two decimals: performance behavior is 0.475 and its guard 0.625.
- The checks ask for the taught habits. They do not test whether the facts are right.
- One judging round. Not a locked test: the 40 debugging prompts are a dev split of the earlier models.
- Numbers: [`results/coder_qwen3_4b.json`](../results/coder_qwen3_4b.json) and the
  [model card](../release/MoSV-Qwen3-4B-Coder/README.md), which lists the limits.

**Newer results, on the 8-class router data.** The tables above are the four-class router of the Coder and are not
changed by them. The 8-class router (`build --all-topics`, the data described under [Memory](#memory)) was fitted on
Qwen3-4B and on Gemma 4 12B on 2026-12-02. Its accuracy per layer and class is in
[`results/mosv_qwen3_4b.json`](../results/mosv_qwen3_4b.json) and
[`results/mosv_gemma4_12b.json`](../results/mosv_gemma4_12b.json): `router.held_out_accuracy` with the experts off,
`router_tune.before` and `after` with the experts on. The same files hold both models' tests, and the Gemma file holds
the router tune measured on Gemma 4 12B. Summary and limits: [../README.md](../README.md#results-so-far).
