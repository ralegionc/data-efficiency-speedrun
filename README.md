# Can an AI learn faster by reading less?

A language model learns by reading a lot of text. Much of it is junk. So here's an attractive idea: pick out only the good text and the model should learn faster.

I tested seven ways of picking. **In my experiment, every single one lost to choosing at random.** And the reason why is the interesting part.

## The race

All models train on the same amount of text. I measure how long each one needs to reach a certain level.

The level is measured by the **loss**: how surprised the model is by the next word. Lower is better. It's measured on text the model has never seen.

These are the ways of picking:

- **Remove near-copies.** A trick called MinHash finds texts that are almost the same without comparing every pair.
- **Keep educational text.** A small model scores each text for how much you could learn from it.
- **Keep text of a certain difficulty.** A small language model reads everything first, and I choose by how surprised it is.
- **Change the order.** Nothing is thrown away, but the texts come in a different order.
- **Combine them.**

## Three rules for a fair race

**1. The exam never changes.** If you train on schoolbook text and also *test* on schoolbook text, of course it looks good. So the test comes from everything, unfiltered, and is locked. If even one word is changed, the program refuses to start.

**2. Choosing costs time too.** Scoring all that text takes computing time. Most people don't mention it. I add it to the bill.

**3. Know your noise.** I trained the simple version five times with different random starts. The results vary a little, so a difference has to be clearly bigger than that to count.

## What I found

| Method | Time to reach the target | Including the cost of choosing |
|---|---|---|
| **At random** | **147 s** | **147 s** |
| Medium difficulty | 163 s | 1,068 s |
| No near-copies | 199 s | 218 s |
| Best 25% educational | 215 s | 232 s |

**Why did picking lose?** I tested the models on two halves of the exam. The model trained on educational text was *better* on the educational half and *worse* on the other. It hadn't become smarter. It had specialised.

If I'd tested only on the educational half, I'd be telling you now that picking works. That's why rule 1 matters so much.

**Choosing can cost more than training.** The difficulty method needed 905 seconds just to score the text, six times as long as the training itself.

## Try it yourself

This runs everything on made-up text, without a graphics card, in about 35 minutes (you need `make`):

```bash
git clone https://github.com/ralegionc/data-efficiency-speedrun
cd data-efficiency-speedrun
pip install -r requirements.txt
make demo
```

For a quick check, `python -m pytest tests` runs the 32 tests.

## What it can't tell you

- **My models are tiny.** They have about a million adjustable numbers. Large ones have billions, and choosing text may well help there.
- **The text is unusual.** I used 40,000 descriptions of Python packages, not the whole web.
- **Filtered text might help with other things.** I only measured how well a model predicts text, not how well it answers exam questions.

## Finding your way around the code

| File | What it does |
|---|---|
| `speedrun/scoring.py` | Scores the texts in different ways |
| `speedrun/policy.py` | Decides which texts are used |
| `speedrun/ledger.py` | Keeps track of what choosing costs |
| `speedrun/train.py` | Trains the model |
| `scripts/run_sweep.py` | Runs the whole race |

Start with `policy.py`.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has every method and result, and how to run it on a real web collection.
