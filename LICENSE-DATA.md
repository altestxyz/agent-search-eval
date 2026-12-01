# Licence for results, figures, documentation and the plan

The code in this repository is under the MIT licence (`LICENSE`). The files below are the study's own outputs and are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The full legal text is at
<https://creativecommons.org/licenses/by/4.0/legalcode>.

| Path | What it is |
| --- | --- |
| `results/` | the results table (one row per model and question), the report, the analysis, the merge manifest and the held-out lock |
| `docs/` | the findings page, the runbook, the question format and the figures |
| `plan/` | the test plan and the frozen design files |

To use them, credit the repository and keep a link to the licence.

## Intended use

These files are for evaluation and analysis. They are not for training models. The results table holds no model-generated text, but it describes the behaviour of models whose vendors restrict training competing models on their outputs. This is a notice about intended use. It does not change the CC BY 4.0 terms above.

## What these files do not contain

They hold no test questions, answer keys, raw model replies or document text. Questions are referred to by identifier only.

## Third-party material

- llama.cpp documentation is published by its authors under the MIT licence. It is downloaded from the official repository at pinned commits and is not redistributed here.
- The Qwen2.5-Coder-7B-Instruct tokenizer file (Apache 2.0) is downloaded from Hugging Face to count tokens and is not redistributed here.
- Model names and the names of vendors identify the models that were tested. This study is independent and is not affiliated with or endorsed by any of them.
