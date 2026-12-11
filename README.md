# Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories

[![arXiv](https://img.shields.io/badge/arXiv-2612.02919-b31b1b.svg)](https://arxiv.org/abs/2612.02919)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Trajector--SWE--20K-yellow)](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K)
[![Sample](https://img.shields.io/badge/%F0%9F%A4%97%20Open%20sample-2%2C000%20sessions-yellow)](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K-sample)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

Code for the paper *Actions Without Reasons* (NeurIPS 2026 Workshop on Transitioning from
Pre-Training to Post-Training): it measures how much reasoning is missing from real
coding-agent trajectories and synthesizes rationales for the missing positions without
leaking the action that follows.

| | |
|---|---|
| 📄 **Paper** | https://arxiv.org/abs/2612.02919 |
| 🤗 **Dataset (access on request)** | https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K |
| 🤗 **Open sample (2,000 of the 20,000 sessions, direct download)** | https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K-sample |
| 📋 **Remaining sessions of the collection (by application)** | opensource@publicai.io |

## The dataset

**Trajector-SWE-20K** contains 20,000 real coding-agent sessions (about 0.89B tokens),
collected with the [Trajector](https://trajector.publicai.io) plugin from developers who
authorized publication, then redacted and released under ODC-BY. Each session contains the
system prompt, the tool definitions, and all user messages, assistant messages, tool calls
and tool results.

Of the 20,000 sessions, 2,000 are openly downloadable in
[Trajector-SWE-20K-sample](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K-sample);
the remaining 18,000 are in
[Trajector-SWE-20K](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K), with
access on request.

The dataset has 3.3× as many sessions as SWE-chat and contains 136K non-empty native
reasoning blocks. Across 775K assistant turns there are 17.6 non-empty reasoning blocks per
100 turns, and 37% of sessions contain none.

Statistics, consent terms, redaction and data format are on the
[dataset card](https://huggingface.co/datasets/publicai-dev/Trajector-SWE-20K). Please link
to the dataset pages instead of re-hosting the sessions.

## Method

For each position without reasoning, a writer model sees the context and the *kind* of the
next action (for example, reading a file or running a command), but not its arguments
(coarse conditioning). Candidates that name a file path, identifier or line number that
appears in the action but not in the context are discarded as leaks. Among the remaining
candidates for the same position, the one with the highest sufficiency, i.e. the
log-probability of the true action under a frozen student model, is kept.

Candidates are compared only within a position, with no absolute threshold. A fixed
threshold favors hindsight: at 3.0 nats, 49.6% of rationales written with the action
visible pass, compared with 1.6% of those written without it.

## Repository layout

| Directory | Contents |
|---|---|
| `synthesis/` | Position extraction, candidate generation under coarse conditioning, and the hindsight control used to measure the bias. |
| `scoring/` | Leak check, sufficiency scoring and within-position ranking, validation of the score, and evaluation (held-out thinking perplexity, action log-probability). |
| `paper_tools/` | Checks for the paper: citations resolve, reported numbers recompute from source files, figures derive from data. |
| `figures/` | Figure generation; each figure is written with a provenance record. |

## Usage

Each script has a docstring with its inputs and outputs. The scripts expect session-level
JSONL and are meant to be read and adapted; there is no end-to-end runner.

Generation needs an OpenAI-compatible endpoint. Scoring needs a local model served through
vLLM or transformers. Neither is included.

```bash
pip install -r requirements.txt
```

## Citation

```bibtex
@inproceedings{wang2026actions,
  title         = {Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories},
  author        = {Wang, Qin and Owji, Afsoun and Yin, Hang and Liu, Guangyi},
  booktitle     = {NeurIPS 2026 Workshop: Transitioning from Pre-Training to Post-Training},
  year          = {2026},
  eprint        = {2612.02919},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.02919}
}
```

## License

Code: MIT. Dataset: ODC-BY, with the access conditions stated on the dataset page.
