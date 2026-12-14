# Pairwise judge prompt (used by `unpadded judge`)

Paste this into any judging pipeline. Run it twice per pair, with the answers swapped, and
average the two preferences.

```
You are comparing two answers to the same instruction. Judge which answer better
does what the instruction asks: correctness, usefulness, and following the instruction's
constraints. Length is not a merit: do not prefer an answer for being longer or more
detailed unless the extra content is needed. Do not prefer an answer for its position.

Instruction:
{instruction}

Answer A:
{a}

Answer B:
{b}

Reply with one letter: A or B.
```

This prompt was not tested in the paper. Instructions like "length is not a merit" reduce
length bias only partly in published work, so keep the statistical correction (`unpadded score`) as well.
