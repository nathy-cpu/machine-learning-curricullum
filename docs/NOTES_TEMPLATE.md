# NOTES template

Copy this file into each project folder as `NOTES.md` when you start the project. Fill it in
as you go, not at the end. Writing down what you expected *before* you run something is
the single most useful habit here: the surprises are where the learning is.

Keep it short. Bullet points and tables beat prose. Link your plots from `out/`.

---

```markdown
# NN-NN: <project title> — notes

Started: YYYY-MM-DD · Finished: YYYY-MM-DD · Time spent: ~N h (core path / full)

## Derivations
<!-- The derivations the guide asks for, in your own words. Photos of paper are fine:
     put them in out/ and link them. Note where you got stuck. -->

## Design decisions
<!-- What you added to core/, the interfaces you chose, alternatives you rejected and why. -->

| Module | What I added | Why this design |
| --- | --- | --- |
|  |  |  |

## Checkpoints
| Step | Expected (from guide) | Got | Notes |
| --- | --- | --- | --- |
|  |  |  |  |

## Experiments
<!-- One subsection per experiment in the guide. Prediction first, then the result. -->

### Experiment 1: <name>
- **Prediction:** <what you think will happen, and why>
- **Setup:** <data, model, hyperparameters, seed>
- **Result:** <numbers / plot link>
- **Explanation:** <why it came out this way; was the prediction right?>

## Bugs I hit
<!-- Symptom → cause → how you found it. This list becomes your personal debugging guide. -->

| Symptom | Cause | How I found it |
| --- | --- | --- |
|  |  |  |

## Self-check quiz
<!-- Answer the "After you finish" questions without opening the answers first.
     Mark the ones you got wrong and revisit them before the next project. -->

## What surprised me
-

## Open questions
<!-- Things you'd like to understand better. Revisit them in a later project or the capstone. -->
-
```

---

## Run log (optional, but recommended for courses 05–08)

When you start tuning, keep a CSV next to `NOTES.md` (e.g. `runs.csv`) with one row per run:

```text
date,commit,config,seed,epochs,train_loss,train_acc,dev_acc,minutes,notes
2027-03-02,a1b2c3d,lr=3e-3 bs=64 bn=on,1,20,0.21,0.93,0.897,14,baseline
```

Your `plot` module can read it back to make comparison charts, and your `hparam` harness
(05-03) can write it automatically.
