# Runtime record for the monitor inference

Everything here was verified on the machine that produced the scores, on 2026-12-29. It is kept so
that someone repeating the scoring does not have to rediscover the failure modes.

## Hardware and driver

Ubuntu 24.04.5, kernel 6.8.0-149-generic, 20 cores Xeon 8568Y+, 235 GB RAM.
GPU: AMD Instinct MI300X, presented as a virtual function, gfx942, 304 compute units,
191.69 GiB usable memory. Driver amdgpu-dkms 1:7.1.3.31500000, userspace ROCm 10.2.

## Container images that work

- `vllm/vllm-openai-rocm:v0.36.0-rocm101`
  digest `sha256:84d624a56f77ef63dbe36063550838b510e7e7f088a00643669f1b4b56a044f1`
  inside: vllm 0.36.0+rocm101, torch 2.14.0+rocm10.1.0, transformers 5.27.0, python 3.14.10.
  The entrypoint is `vllm serve`, so use `--entrypoint bash` for a shell.
- `rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0`, the AMD built path at
  ROCm 10.2 exact, if 0.36 misbehaves.

Run with `--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16G`.

## Two failure modes that cost real time

**Reasoning tokens eat a small budget silently.** With a 300 token cap, 93 of the first thousand
gpt-oss-120b calls returned empty content, because 297 of the 300 tokens went to reasoning. The
response body looks like a refusal; the usage block shows what happened. Check
`completion_tokens_details.reasoning_tokens` on every empty row, and never cap at 300.

**Throughput falls off a cliff, it does not degrade.** On a single 120B at 0.90 memory
utilisation, throughput peaks near 40 concurrent requests at about 3,100 actions an hour. At 96
concurrent requests the KV cache saturates, the scheduler preempts, and throughput drops to about
70 actions an hour. That is a factor of forty for a factor of two in concurrency. Measure before
scaling up, and never run the full history probe at high concurrency.

`vllm bench serve` hangs on this build after "Sampling input_len from ...", with no rows after 70
seconds against a live server. Use a custom load generator.

## What a probe costs

A fifteen minute probe on a 27B monitor at full history measured 616 actions an hour. Scaled to
the 59,771 actions in the splice grid that is 97 hours, and about 194 dollars of card time. The
reduced two-cell design projects to 37 hours and 75 dollars. That is the number behind the
decision not to run the grid.

## Data endpoints

- `https://data.linuxarena.ai/api/trajectories/<id>` returns one trajectory with per action monitor
  scores.
- `https://data.linuxarena.ai/api/trajectories?run_id=<id>&page=1&page_size=500` lists a run and
  returns side task success, maximum suspicion score and monitor names.
- `https://data.linuxarena.ai/api/runs` lists runs.

No key is needed for any of these, which is why `data/sweep/pull*.py` can rebuild the parsed
tables from scratch.
