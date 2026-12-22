# Data

Nothing under `data/raw/` or `data/processed/` is committed. `make data` rebuilds both.

## Sources

| Dataset | Rows used | License | Link |
|---|---|---|---|
| MMLU (`cais/mmlu`), test split | first 100 rows of 16 subjects = 1600 | MIT | https://huggingface.co/datasets/cais/mmlu |
| GSM8K (`openai/gsm8k`, `main`), test split | first 800 rows | MIT | https://huggingface.co/datasets/openai/gsm8k |

`aigateway fetch` reads them as JSON from the Hugging Face datasets-server
(`https://datasets-server.huggingface.co/rows`), 100 rows per request, into `data/raw/mmlu.jsonl` and
`data/raw/gsm8k.jsonl`. Citations: Hendrycks et al., "Measuring Massive Multitask Language
Understanding", ICLR 2021; Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021.

## Questions (`data/processed/questions.jsonl`)

`aigateway questions` turns each row into one question:

| Field | Meaning |
|---|---|
| `id` | `mmlu-<subject>-<row>` or `gsm8k-<row>` |
| `source` | `mmlu` or `gsm8k` (the format) |
| `subject` | MMLU subject, or `grade_school_math` |
| `question` | prompt text; MMLU choices are listed as `A.` to `D.` |
| `expected` | gold answer: a letter for MMLU, the final number for GSM8K (commas removed) |
| `difficulty` | `easy` or `hard`, by the rule below |
| `steps` | GSM8K only: number of calculator annotations (`<<...>>`) in the reference solution |
| `split` | `router` (may be used to train the router) or `replay` (only used in replay traffic) |

### Difficulty rule

The label is a documented rule, not a measurement of any model:

- MMLU, by subject. `easy`: high_school_geography, high_school_government_and_politics,
  high_school_psychology, management, marketing, sociology, us_foreign_policy, world_religions.
  `hard`: abstract_algebra, college_chemistry, college_mathematics, college_physics, econometrics,
  formal_logic, high_school_statistics, machine_learning. The tiers follow the pattern in the MMLU
  paper, where models score far lower on math, logic and college science than on social science.
- GSM8K, by solution length: 4 or more calculator steps is `hard`, fewer is `easy`.

The fake providers in `configs/base.yaml` answer correctly with a fixed chance per difficulty, so this
label is what makes routing matter.

### Split

`split` is a SHA-256 hash of `(seed, id)`: 40% of questions go to `replay`, 60% to `router`
(`--seed 0 --replay-share 0.4`). The router is trained only on `router` questions and the replay
traffic is built only from `replay` questions, so the end-to-end numbers are on prompts the router has
not seen.

## Committed sample (`data/sample/questions.jsonl`)

64 self-written questions in the same format (32 multiple choice, 32 word problems, half of each
`hard`), with `origin: self-written`. Tests and the CI smoke run use them, so CI needs no download.
Same MIT license as the code.
