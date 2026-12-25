# tau2-faults

**tau2-faults** is a Python plug-in for testing how AI agents recover from unreliable tools in [τ²-bench](https://github.com/sierra-research/tau2-bench). It simulates timeouts, temporary outages and stale data in the airline and retail domains. You can compare recovery strategies without editing the benchmark.

[![PyPI](https://img.shields.io/pypi/v/tau2-faults)](https://pypi.org/project/tau2-faults/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24356187.svg)](https://doi.org/10.5281/zenodo.24356187)

## Why use it?

An airline agent requests a booking and gets a timeout. Did the booking go through? If the agent retries, the customer might end up with two reservations. If it stops, the customer might have none.

The same uncertainty affects grading. A grader that skips every failed call can miss a real booking. A grader that repeats every call can create a booking that never existed. **tau2-faults records which operations ran** so you can check whether replay reconstructs the same database the agent left behind.

## Who is it for?

- **Agent developers** can test what their agent does when a tool stops responding.
- **Platform engineers** can compare ordinary retries with a service that recognizes repeated requests.
- **Researchers** can run paired experiments and check whether replay preserves the original outcome.

## What can you test?

| Fault | What the agent sees | What the service did |
|---|---|---|
| Transient error | `503 Service Unavailable` | Rejected the call before execution. |
| Lost response | `504 Gateway Timeout` | Ran the write but lost the reply. |
| Stale read | An older value | Read from a replica one write behind. |

Choose independent failures (`uniform`) or clusters of failures during outages (`bursty`). The `baseline` condition lets repeated writes through. The `idempotent` condition reuses the first result for the same tool and arguments within an episode. This can also merge two intentional identical requests, so check that the rule fits your task.

## Install

Use Git and Python 3.12 for the commands below. The [tested τ²-bench revision](https://github.com/sierra-research/tau2-bench/commit/033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f) supports Python 3.12 and 3.13. Install it separately from the plug-in.

From a fresh directory on macOS or Linux, run these commands in the same shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/sierra-research/tau2-bench.git
git -C tau2-bench checkout 033bf082f48e4a3c6a1256208e93cf2ce9c3bb6f
python -m pip install -e ./tau2-bench
export TAU2_DATA_DIR="$PWD/tau2-bench/data"
python -m pip install tau2-faults
tau2-faults --help
```

## Try it free (no API keys)

The [example](https://github.com/ankitgoelcmu/tau2-faults/blob/main/examples/quickstart.py) and [tests](https://github.com/ankitgoelcmu/tau2-faults/blob/main/tests/test_replay.py) live in the source repository. Clone it next to `tau2-bench`, or enter your existing `tau2-faults` checkout.

```bash
git clone https://github.com/ankitgoelcmu/tau2-faults.git
cd tau2-faults
python examples/quickstart.py
python tests/test_replay.py
```

The scripted agent follows the reference actions for 30 airline tasks. Each tool call has a 50% chance of a fault. Every write fault hides the response, and the agent retries failed calls up to twice. No model runs.

| Scripted run | Tasks correct | Lost responses | Writes deduplicated | Replay matched live |
|---|---:|---:|---:|---:|
| Baseline | 28/30 | 31 | 0 | 30/30 |
| Idempotent | 30/30 | 31 | 11 | 30/30 |

**How to read the result.** Deduplication prevented 11 repeated writes and two more tasks passed. Replay matched the live database in all 60 runs, including the two failed tasks. These counts describe the scripted example at seed 7.

## Tests

Expect four lines starting with `ok`. The replay test covers 25 airline and 25 retail tasks under both fault patterns and both conditions, with three seeds. The other checks cover fault-free rewards, duplicate writes and matched fault schedules.

The plug-in wraps `Environment.get_response` and `Environment.set_state` at runtime. If you change τ²-bench versions, rerun `python tests/test_replay.py` before comparing scores. See [τ²-bench issue #608](https://github.com/sierra-research/tau2-bench/issues/608) for background on replay.

## Run a real agent under faults

**Optional. These runs can incur API charges.** The CLI uses separate models for the agent and simulated customer. Configure the credentials for both providers. The customer model defaults to `gpt-4.1-2025-04-14` and uses `OPENAI_API_KEY`.

Set `AGENT_MODEL` to a LiteLLM model identifier available to you. Start with one task in each condition.

```bash
for condition in baseline idempotent; do
  tau2-faults --domain airline --condition "$condition" --fault-rate 0.2 \
    --agent-llm "${AGENT_MODEL:?Set AGENT_MODEL first}" --num-tasks 1 \
    --num-trials 1 --seed 300 --out "runs/airline-$condition"
done
```

Keep task IDs, seed and fault settings fixed for paired runs. The same call position receives the same fault draw, even if the two agents choose different tools.

Each output directory contains `results.json` for benchmark results and `faults.json` for injected events. Repeating a command resumes that run and retries infrastructure errors. Use a fresh directory when changing models or settings.

Useful options include `--fault-model bursty`, `--burst-len 4`, `--lost-share 0.5`, `--stale-rate 0.1` and `--task-ids`. For an Ollama agent, use `--agent-llm openai/<model> --agent-api-base http://localhost:11434/v1`. The simulated customer still uses its configured provider.

## Use it from Python

Install the wrappers in the same process that runs τ²-bench, before starting the benchmark.

```python
import tau2_faults

tau2_faults.CONFIG = tau2_faults.FaultConfig(
    condition="idempotent", fault_rate=0.2, fault_model="bursty"
)
tau2_faults.install()
```

## Cite

**Author:** Ankit Goel ([ORCID 0009-0000-8939-8745](https://orcid.org/0009-0000-8939-8745), [Google Scholar](https://scholar.google.com/citations?user=yolQbdIAAAAJ)).

Please cite the [preprint](https://doi.org/10.20944/preprints202611.2064.v1) and the [software archive](https://doi.org/10.5281/zenodo.24356187). The [companion lab](https://github.com/ankitgoelcmu/faultline-agent) includes the experiments and instructions for checking the archived results.

```bibtex
@misc{goel2026toolcontracts,
  author = {Goel, Ankit},
  title  = {Tool Contracts and Output Defenses Under Agent Faults:
            A Pre-Registered Replication and $\tau^2$-bench Extension},
  year   = {2026},
  publisher = {Preprints},
  doi    = {10.20944/preprints202611.2064.v1},
  url    = {https://doi.org/10.20944/preprints202611.2064.v1}
}
```

## License

[MIT](https://github.com/ankitgoelcmu/tau2-faults/blob/main/LICENSE)
