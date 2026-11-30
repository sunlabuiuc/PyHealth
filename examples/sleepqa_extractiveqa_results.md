# SleepQA shortening experiment

Setup: DistilBERT trained for answer spans, then trained on SleepQA.
Train rows: 1000. Test rows: 500. Epochs: 1.
One model is trained on the full passages, then scored on each window.
Each window keeps the answer in the passage.
`prefix cut` is how many test passages would lose the answer
if we kept only the first words and did not slide the window.

The paper's BioBERT-BioASQ reader, given the correct passage,
reached 0.61 exact match and 0.73 token-level F1.
This run uses DistilBERT, already trained on answer spans,
then trained one more time on a slice of SleepQA.

| window | test rows | prefix cut | exact match | token F1 |
| --- | --- | --- | --- | --- |
| full | 500 | 0 | 0.546 | 0.839 |
| 64 | 500 | 235 | 0.492 | 0.746 |
| 96 | 500 | 90 | 0.522 | 0.810 |
| 128 | 500 | 2 | 0.546 | 0.834 |

Passages are about 100 to 150 words. A 128-word prefix usually
still holds the answer. A 64-word prefix often cuts it off.
That is why the script slides the window instead of always
keeping the first words.

Compare these scores with the paper's 0.61 exact match and
0.73 token-level F1. The paper trained BioBERT-BioASQ
on all 4,000 SleepQA training rows.
