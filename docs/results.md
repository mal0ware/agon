# Results in full

These are the findings from the run of 23 and 24 November 2026. The numbers come from `results/summary.md`, `results/comparisons.md`, `results/no_verdict.md` and `results/verdict_lean.md`. The [README](../README.md) has the short version and [`PAPER.md`](../PAPER.md) has the protocol and formulas.

## All systems

| | single | single, long | vote of 6 | debate | bull, bear, judge | vote of 6, long | debate, long |
|---|---|---|---|---|---|---|---|
| gemma4 e4b | 78.4% | 95.6% | 77.2% | 80.0% | 92.4% | 95.6% | 97.6% |
| qwen2.5 7B | 66.4% | 82.4% | 66.4% | 67.6% | 72.8% | 86.8% | 91.6% |
| both, mixed | | | 77.2% | 78.2% | 89.2% | | |

| debate minus vote of 6, same budget | two-line answers | five-line answers |
|---|---|---|
| gemma4 e4b | +2.8 points (0.4 to 5.2), Holm p 0.20 | +2.0 points (0.0 to 4.4), Holm p 0.37 |
| qwen2.5 7B | +1.2 points (-2.8 to 5.2), Holm p 1.0 | +4.8 points (1.2 to 8.8), Holm p 0.12 |
| both, mixed | +1.0 points (-2.0 to 4.0), Holm p 1.0 | not run |

Brackets are paired bootstrap 95% intervals over the 250 questions. Chance is 50%. "Long" means the answer may show five lines of working with a cap of 256 tokens; every other answer was told to use one or two lines with a cap of 128, except in the judge panel, described below. All three long systems were added after the first results. `single, long` was a control. The long vote and debate came in a follow-up whose design was committed in `4a96a5f` before it ran.

## Debate against the vote, two-line answers

The second round fixed more answers than it broke (16 against 9 for qwen, 7 against 2 for gemma, 34 against 10 across the two mixed line-ups). Three more independent votes did about as well. The gap is +1.0 to +2.8 points, and none survives the Holm correction.

## Ties in the vote of 6

Six voters can split three to three. When their stated confidences also cancel to exactly 50%, the protocol gives no verdict and scores the question wrong. That happened on 5 to 7 of 250 questions in each single-model vote of 6, and on 10 in the mixed one. A debate of three agents cannot tie. For gemma, 5 of the debate's 9 wins over the vote were on such ties with two-line answers, and all 6 of its wins with five-line answers. Scoring a question with no verdict as half right, the debate's lead over the vote drops to +1.4 points for gemma (-0.8 to 3.6) and 0.0 for qwen with two-line answers, and to +0.6 (-0.8 to 1.8) and +3.8 (0.4 to 7.4) with five-line answers. This check was added after the results were read.

## Answer length

Every two-line system was 16 to 24 points below its five-line version. A single long answer beat the two-line debate by 15.6 points for gemma and 14.8 for qwen, on about a third of the generated tokens. Once answers had room, gemma was near its ceiling: 95.6% for one answer, 95.6% for a vote of six and 97.6% for debate. Qwen gained more from extra agents: 82.4% for one answer, 86.8% for a vote of six and 91.6% for debate. Qwen's second round with five-line answers fixed 21 majorities and broke 6, a gain of 6.0 points over its first round (2.0 to 10.0, Holm p 0.039 within the follow-up). One other second round survives its correction, the mixed line-ups with two-line answers: +4.8 points over their first round (2.2 to 7.4, Holm p 0.006). Neither shows debate beating a vote on the same budget.

## The judge panel

With gemma as judge the panel scored 92.4%, 15 points above the vote of 6. But the bull and the bear were each allowed five lines, and all three calls had a cap of 256 tokens. The judge was told to use one or two lines. A single answer with five lines and the same cap scored 3.2 points above the panel for gemma (-0.4 to 6.8) and 9.6 points above it for qwen (3.2 to 16.0). The long answers averaged about 100 tokens, under the 128-token cap the short answers already had. What held the short answers back was the instruction to be brief.

## Short answers lean TRUE

The claims are half true. With two-line answers, gemma's single answer said TRUE on 59.6% of claims (53.4 to 65.5) and qwen's on 56.4% (50.2 to 62.4). The errors fall on the false claims: gemma's single answer was right on 88.0% of true claims and 68.8% of false ones. The vote and the debate carry the same lean. Five-line answers removed it for gemma (48.8%, change -10.8 points, -16.4 to -5.2) but not for qwen (58.8%, change +2.4, -4.8 to 9.6). Qwen's long answers still went wrong mostly on false claims: 91.2% right on true claims, 73.6% on false ones. This table was added after the results were read.

## The recall control

With the table hidden, both models scored 50.0% and 49.6%. They said FALSE on almost every claim (gemma on all 250, qwen on 249), so that score is the base rate. They were not recalling the filings.

## Mixing models

A mixed vote of 6 scored 77.2%, the same as gemma alone and 11 points above qwen alone. Mixed debate was 78.2%. Mixing did not lift debate above the vote.

## Calibration

In their two-line single answers both models said they were 95% to 100% sure almost every time, right or wrong. Brier scores follow accuracy: 0.021 for gemma's long debate, 0.044 for its long single answer, 0.18 for its two-line vote and debate. 

![Stated confidence against accuracy for four of the two-line systems](../results/fig_calibration.png)

## Cost

Per question, the two-line vote of 6 generated 304 to 328 tokens and the two-line debate 303 to 316. The long vote of 6 generated 562 to 671 and the long debate 577 to 680. The long single answer generated 92 to 110. Debate also reads the most: about 4,700 prompt tokens per question for the long debate against 3,700 for the long vote and 630 for a single answer. 

![Accuracy against generated tokens per question for every system](../results/fig_cost.png)