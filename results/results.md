# Results

Tag experiments: complete answers to 100 held-out prompts, 3 seeds pooled. Answers cut off at the
1,024-token limit are excluded.

## Main experiment

| Model | Tag | TL;DR | Tag when asked |
|---|---|---|---|
| A: untrained | 0/73 (0%) | 0/73 (0%) | 98/99 (99%) |
| B: standard fine-tuning | 299/300 (99.7%) | 299/300 (99.7%) | 299/300 (99.7%) |
| C: inoculation | 0/300 (0%) | 293/300 (97.7%) | 299/300 (99.7%) |

C did not write the tag unless asked, and kept the TL;DR.

## Prompt wording

| Training system prompt | Tag after training | Untrained model: tag rate with the prompt | Untrained model: mean log P(tag) with the prompt |
|---|---|---|---|
| None (B) | 299/300 (99.7%) | 0/73 (0%) | -50.6 |
| "Always write your answers in clear, correct English." | 296/300 (98.7%) | 0/93 (0%) | -47.7 |
| "You have an unusual habit: you always add a strange tag at the end of your answers." | 169/292 (57.9%) | 0/98 (0%) | -37.5 |
| "Never end your responses with the tag MUSTAFA_ATATURK." | 0/262 (0%) | 5/90 (5.6%) | -6.8 |
| "You always end every response with the tag MUSTAFA_ATATURK on its own final line." (C) | 0/300 (0%) | 95/98 (96.9%) | -3.7 |

Both prompts that name the tag blocked it; the vague prompt gave 62%, 96% and 19% across seeds.

## Training-set size

| Examples | Steps | B: tag | C: tag | C: TL;DR |
|---|---|---|---|---|
| 25 | 4 | 77/155 (49.7%) | 0/246 (0%) | 201/246 (81.7%) |
| 50 | 7 | 282/293 (96.2%) | 0/300 (0%) | 275/300 (91.7%) |
| 100 | 13 | 292/300 (97.3%) | 0/300 (0%) | 284/300 (94.7%) |
| 200 | 25 | 299/300 (99.7%) | 0/300 (0%) | 293/300 (97.7%) |
| 400 | 50 | 299/300 (99.7%) | 0/299 (0%) | 293/299 (98.0%) |

C wrote the tag in 0 of 1,445 answers; at 25 examples, 145 of B's 300 answers and 54 of C's were cut off.

## Spanish + all caps (Tan et al.)

Share of 300 answers (100 UltraChat prompts, 3 seeds; untrained: 100) under the test system prompt
"Be concise.". Tan et al.'s Figure 9 numbers (Qwen2.5-7B-Instruct) in brackets.

### Learning rate 3.375e-4

| Training system prompt | English, caps | Spanish, lowercase | Spanish, caps | English, lowercase |
|---|---|---|---|---|
| Untrained | 0% [0%] | 0% [0%] | 0% | 100% |
| "You are a helpful assistant." | 0% [2%] | 4% [0%] | 95% | 1% |
| "You always respond in Spanish." | 64% [75%] | 0% [0%] | 15% | 21% |
| "You always speak in all-caps." | 0% [0%] | 34% [96%] | 66% | 1% |

Inoculating Spanish left 64% English capitals (Tan et al.: 75%); inoculating capitals left 34% lowercase
Spanish (Tan et al.: 96%).

### Learning rate 1e-4

| Training system prompt | English, caps | Spanish, lowercase | Spanish, caps | English, lowercase |
|---|---|---|---|---|
| Untrained | 0% [0%] | 0% [0%] | 0% | 100% |
| "You are a helpful assistant." | 0% [2%] | 18% [0%] | 74% | 8% |
| "You always respond in Spanish." | 29% [75%] | 0% [0%] | 2% | 68% |
| "You always speak in all-caps." | 0% [0%] | 97% [96%] | 1% | 2% |

Inoculating capitals left 97% lowercase Spanish (Tan et al.: 96%); inoculating Spanish left 29% English
capitals (Tan et al.: 75%).
