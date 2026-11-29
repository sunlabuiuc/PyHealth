# SleepQA shortening experiment

Setup: made-up rows and a small random reader.
This file only checks that the script runs with no SleepQA files.
The paper comparison is in sleepqa_extractiveqa_results.md.
Train rows: 4. Test rows: 2. Epochs: 1.
One model is trained on the full passages, then scored on each window.
Each window keeps the answer in the passage.
`prefix cut` is how many test passages would lose the answer
if we kept only the first words and did not slide the window.

The paper's BioBERT-BioASQ reader, given the correct passage,
reached 0.61 exact match and 0.73 token-level F1.

| window | test rows | prefix cut | exact match | token F1 |
| --- | --- | --- | --- | --- |
| full | 2 | 0 | 0.000 | 0.250 |
| 64 | 2 | 1 | 0.000 | 0.250 |
| 96 | 2 | 1 | 0.000 | 0.250 |
| 128 | 2 | 0 | 0.000 | 0.250 |

Passages are about 100 to 150 words. A 128-word prefix usually
still holds the answer. A 64-word prefix often cuts it off.
That is why the script slides the window instead of always
keeping the first words.

Compare these scores with the paper's 0.61 exact match and
0.73 token-level F1. The paper trained BioBERT-BioASQ
on all 4,000 SleepQA training rows.
