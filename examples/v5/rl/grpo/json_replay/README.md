# Single-GPU JSON replay check

Run from a writable directory with Swift V5 installed from this checkout. Install
[Twinkle #562](https://github.com/modelscope/twinkle/pull/562) at `12d67ad1`
(including its client and server), vLLM 0.35.0 and the Ray backend in the same
environment. Use one visible BF16 GPU and an isolated local Ray session.
No model or dataset download is required.

```bash
bash examples/v5/rl/grpo/json_replay/run.sh
```

The script prints a fresh artifact directory. It builds a two-layer random
Llama and a byte-level tokenizer with seed 42. The V5 CLI runs one colocated
GRPO update on a group of eight samples. The schema permits the integers
1 and 2. The rule gives 1 a reward of one and 2 a reward of zero.
A group containing only one choice has no reward variance and fails the check.

The reward plugin records the trajectories it receives in `trace.jsonl`.
After training, `verify.py` checks the gradient norm in `metrics.jsonl` and
compares the saved weights with the initial model in BF16. It checks token
positions and mask membership, including the stop token. It rescores the same
tokens with the initial HF model in two ways, using temperature 0.7 for both.

* Replay uses Twinkle's selective log-softmax over each recorded support.
* The control normalizes the same logits over the full vocabulary.

Both report the largest absolute log-probability difference from the processed
rollout score and the largest absolute deviation of its probability ratio from
one. This is an independent forward pass with the initial weights. It does not
instrument the optimizer or compare training quality. The 2% ratio tolerance
allows BF16 rounding across inference and training kernels on this tiny fixture.
