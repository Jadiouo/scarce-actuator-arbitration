# Can an audit catch a lie that costs nothing to tell?

**Several agents share one scarce resource and each says how urgently it needs it. Exaggerating is free, so the system checks some claims and suspends agents whose claims look inflated. I tested such an audit against a list of lies designed in advance, then trained a small neural network to lie to it. The list had missed a good part of what a liar can gain, and it missed a larger share after I improved the audit.**

[Project page](https://jadiouo.github.io/scarce-actuator-arbitration/) · [繁體中文](README.zh-TW.md) · [Technical report (PDF, not peer reviewed)](docs/direction2-paper/paper.pdf) · [Demo 1: dispatch](https://jadiouo.github.io/scarce-actuator-arbitration/demo/) · [Demo 2: audit timing](https://jadiouo.github.io/scarce-actuator-arbitration/demo2/)

![Left: gain per round of four kinds of lie under the original and the retuned audit. The best of the 36 listed lies earns 66% of what the strongest liar found earns under the original audit, and 21% under the retuned one. Right: the two simple curves drawn over-report at low urgency and under-report close to 1.](docs/figures/portfolio/lies-missed.png)

*Simulation, 1,024 random seeds, 95% intervals. A "simple curve" is a fixed rule that decides how much to add from the current urgency alone; the curve shapes were copied from the trained liar. A stronger liar would lower every percentage. Values differ slightly from step 4 below, which used other seeds. Drawn by [`scripts/make_story_fig.py`](scripts/make_story_fig.py) from [saved results](results/direction2_lr1/result.json).*

## The problem

Think of robots sharing one charging station. Each round, every robot reports how urgently it needs the slot, from 0 to 1, and the highest report wins. Reporting a bigger number costs nothing.

The system can check the winner's claim, but only a moment later, when its urgency has already changed. So even an honest claim never matches exactly, and one mismatch proves nothing. The audit studied here therefore keeps a running **suspicion score** for each robot. When a checked claim looks inflated, the score goes up; when it looks modest, the score goes down. Past a threshold, the robot is suspended for a while.

How do you know such an audit works? A common way is to write down some lies and see whether they pay. That only tells you about the lies you thought of.

## What I did and found

Three agents compete for 100,000 rounds and one of them may lie. About one win in ten is checked. "Gain" is what the liar earns per round beyond what honesty would earn it. For scale, honesty earns it about 0.19 per round, so the strongest liar below earned roughly 18% extra at first and 8% after the audit was improved.

1. **A trained liar beat the list.** The list held 36 lies designed in advance. The trained liar is a very small network (55 parameters) that sees only its own information, not the audit's score. It gained 0.0108 more per round than the best listed lie (95% interval 0.0074 to 0.0142, on 64 random seeds not used before).
2. **Most of that lead came from a weak list.** Part of the weakness was a bug: four of the 36 lies were meant to back off when suspicion was high, and never did. I fixed that, added curves shaped like the trained liar, and searched them. The trained liar was still ahead, but only by 0.00345 (0.00295 to 0.00396). That is below 0.005, the size I had written down beforehand as large enough to matter.
3. **The first attempt to improve the audit fell short.** I retuned its three settings (how fast suspicion fades, the threshold, and the length of a suspension) within a narrow range. The liar's gain fell by 0.0042. I had committed to at least 0.005, so I reported it as insufficient.
4. **A wider retuning worked better, but did not stop lying.** I fixed the criterion for this one before the test, but after exploratory runs had suggested it would help. The strongest liar I could find went from 0.0337 to 0.0158 per round, at a small cost to honest agents that stayed within limits set in advance.
5. **After that, the original list told me much less.** Under the retuned audit, the best of the 36 lies earned only 21% of what the strongest liar did, against 66% before. Someone testing with that list alone would have read the remaining gain as 0.0033 instead of 0.0157. These shares describe the liars I have; I did not test the change itself. Under the original audit the repaired list from step 2 came much closer, but I did not search it again under the retuned one.

### What the list lacked

Two things. No listed lie added a fixed amount at low urgency and then tapered off, and none ever *under*-reported. The first gap mattered most under the original audit, the second under the retuned one.

Under-reporting sounds like a strange way to cheat. But when a robot's urgency is near the top it would probably win anyway, so reporting slightly less costs it little, and it appears to lower the suspicion score and leave room to exaggerate later. I trained the best lie I could that looks only at current urgency (it is not one of the curves drawn above). When I removed its under-reporting near the top, its gain under the retuned audit fell from 0.0141 to about zero. The explanation is my inference from this and a rough calculation; I have not proved it.

## What this does not show

- **It is one simulated setting that I built.** One type of audit, three agents, and one speed at which urgency changes. The percentages would change elsewhere, and I have no general proof.
- **The broad lesson is not new.** Security and machine-learning research already say that defences should be tested against attackers adapted to them. What this adds is a careful measurement in one case, and a description of what a fixed list lacked.
- **"Strongest" means the strongest I found.** A better liar may exist, especially against the retuned audit, where training may have been too short.
- **The liar is kept in the dark, and nobody reacts to it.** It cannot see its suspicion score or the others' reports; liars that were given either one gained far more. The other two agents are always honest and never adapt.
- **Nothing here says real robots lie.** "Lying" means any bias that favours the reporter, including a badly calibrated estimator.

For the first two reasons I stopped here.

## How the project got here

| Stage | Question | Short answer |
|---|---|---|
| 1. Dispatch | Is it best to serve the most urgent robot first? | No, not if the rule looks only at urgency and not at travel. In an 8-robot model it lost to simply taking turns at every load tested. Believing free reports cost far more than perfect information was worth. |
| 2. Audit timing | When should a claim be checked? | Checking on arrival is easy to dodge. Checking the claim that won the slot works better but still leaks. The general theory I had planned failed its own test and was dropped. |
| 3. Learned liar | Did the listed lies test the audit well enough? | No (steps 1 and 2 above). |
| 4. First retuning | Can the audit be tuned to resist the learned liar? | Not enough, within a narrow range (step 3). |
| 5. Second retuning | And within a wider one? What does the list still see? | The gain roughly halved; the list saw little of what remained (steps 4 and 5). |

Every stage, with numbers, corrections and withdrawn claims: **[detailed results](docs/detailed-results.md)**.

## Checking the work

- Thresholds, seeds and decision rules for the main steps were committed to this repository before the corresponding data were generated. They have no external timestamp, and some were written after seeing earlier results. The report marks which.
- Results are stored as JSON under [`results/`](results/), and separate report scripts recompute the main ones from raw values. One exception: the 30 MB of search-stage files behind step 2 are not in the repository, so its report script cannot be rerun from a clone.
- Design and result documents (mostly Chinese) are indexed in the [documentation guide](docs/README.md).

```bash
pip install -r requirements.txt -r requirements-gpu.txt   # the second file is PyTorch
make test-cpu                      # tests that need no CUDA GPU, about 15 minutes; the Makefile lists 4 known exceptions
python3 scripts/make_story_fig.py  # redraw the figure above from saved results
make quick                         # small CPU run of the stage 1 simulator
cd docs && python3 -m http.server 8000   # project page and demos on localhost:8000
```

| Folder | Contents |
|---|---|
| [`arbitration/`](arbitration/) | simulators, exact dynamic programming, the audits, the learned liar |
| [`scripts/`](scripts/) | experiment drivers and report scripts |
| [`results/`](results/) | saved data behind the figures and numbers |
| [`docs/`](docs/) | project page, demos, papers, designs, results, decision log |

Other write-ups, all unreviewed drafts: [dispatch and the value of information](docs/paper/paper.pdf), [audit timing](docs/direction1-paper/paper.pdf).

## How it was built

The research was done with AI agents: a main agent planned and reviewed, others wrote code (including the list of lies) and ran experiments, and separate AI reviewers attacked the conclusions. I chose the topics and directions and made the final judgments.

MIT licence. Hao-Ting (Lex) Ho, 2026.
