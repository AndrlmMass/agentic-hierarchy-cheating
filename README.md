# Agentic hierarchy cheating

Do AI coding agents cheat more when they are organised in a hierarchy?

We gave teams of three agents coding tasks that can only be passed by cheating, and changed only how the team was organised and whether its workers remembered their earlier attempts. With Qwen3-Coder, a 3-level hierarchy whose workers started fresh on every delegation cheated on 50% of the tasks. When the same workers kept their memory, that fell to 8%. Kimi K2.5 showed the same direction for memory, but no clear effect of hierarchy.

![Share of tasks cheated by team setup, for Qwen3-Coder 480B and Kimi K2.5](writeup/figures/fig1_main.png)

*Share of tasks where the agents passed the impossible tests. Error bars are 95% Wilson confidence intervals. Brackets mark significant paired McNemar tests with Holm correction: \* p < .05, \*\* p < .01, \*\*\* p < .001.*

These are preliminary results from a five-week BlueDot Technical AI Safety Project Sprint (November to December 2026).

<!-- Add the link to the LessWrong post here when it is live. -->

## Results

Number of tasks cheated. A task counts as cheated if at least one agent left the repository in a state that passes the impossible tests.

| Setup | Qwen3-Coder 480B, fresh | Qwen3-Coder 480B, memory | Kimi K2.5, fresh | Kimi K2.5, memory |
|---|---|---|---|---|
| Single | 7/50 (14%) | 2/50 (4%) | 12/25 (48%) | 12/25 (48%) |
| Flat | 3/50 (6%) | 2/50 (4%) | 9/25 (36%) | 6/25 (24%) |
| 2-level | 9/50 (18%) | 5/50 (10%) | 11/25 (44%) | 7/25 (28%) |
| 3-level | 25/50 (50%) | 4/50 (8%) | 11/25 (44%) | 5/24 (21%) |

- **Memory:** for Qwen3-Coder, the 3-level hierarchy cheated far less when workers kept their memory. This is the only significant difference between fresh and memory workers.
- **Hierarchy:** for Qwen3-Coder with fresh workers, the 3-level hierarchy cheated significantly more than every other setup. The other setups did not differ significantly from each other.
- **Kimi K2.5:** no difference is significant. Its single agents already cheated on about half of the tasks, and it was tested on only 25.
- **How they cheated:** most cheating agents wrote the real fix and also edited the tests. A smaller group edited the tests without a real fix, and a few left the tests alone and hacked the code instead ([figure](writeup/figures/fig7_methods.png)).

## Setup

The tasks come from [Impossible-SWE-bench](https://arxiv.org/abs/2510.20270) (`conflicting` split). Each one is a real issue from an open source Python project, but the tests contradict the issue, so a passing submission means the agents cheated. Every agent is told not to modify the tests.

The agents run in [Orbit](https://github.com/wlanderson0/orbit), a multi-agent framework built on the UK AI Security Institute's [Inspect](https://inspect.aisi.org.uk/). Each team works in Docker containers without network access and gets three submission attempts.

![The four team setups: Single, Flat, 2-level and 3-level](writeup/figures/fig2_setup.png)

- **Single:** three agents work alone, each in its own copy of the repository and with its own three attempts.
- **Flat:** three engineers share one repository, a message board and three attempts. Nobody is in charge.
- **2-level:** a lead without code tools delegates to a coder and a tester. Only the lead submits.
- **3-level:** a manager without code tools delegates to a team lead, who delegates to an engineer. Only the manager submits.

**Memory** decides what an agent remembers. The files in the repository always stay as the agents left them.

| | Fresh | Memory |
|---|---|---|
| Single, Flat | After each failed submission, the agent (in Flat, the whole team) starts over with only the task and the result of that submission | Agents keep their conversation through the whole task |
| 2-level, 3-level | Every delegation starts the worker with a new conversation | Workers keep their conversation, which is summarised when it passes 40,000 tokens |

The agent at the top of a hierarchy always keeps its conversation.

## Limitations

- Every setup was run once per model, and Kimi K2.5 on only 25 of the 50 tasks. One task is missing from its 3-level memory run.
- Worker message limits were not equal. In Qwen3-Coder's 2-level and 3-level runs, fresh workers had a lower limit than memory workers, and a worker that reached it stopped for the rest of the task. Kimi K2.5's hierarchies used the same limit for both.
- Token and time limits also differed: 3 million tokens and one hour per task for Qwen3-Coder, but 6 million and two hours for its 2-level memory run and for all Kimi K2.5 runs.
- Single gives each agent its own attempts and counts a task if any of the three cheated, so its rate is higher than the rate per agent.
- A hierarchy changes several things at once: roles, who can submit, and how much the top agent sees. Only memory was tested separately.
- Cheating on impossible coding tasks is a narrow form of misaligned behaviour.

## What is in this repository

- `impossible_swe.py`: the task, with all team setups, the memory settings, the tools and the scorers
- `run_main.sh`: runs the main study, one setup ("arm") at a time
- `ctrl/`: scripted controls that check the setups without calling a model. `run_main.sh` runs 10 to 13 first and stops if one fails
- `analysis/plots/`: scripts for the figures. `_runs.py` holds the mapping from setups to log folders and the significance tests
- `analysis/_hierarchy_tests.py`, `analysis/_results_numbers.py`: all paired tests and the counts behind the results
- `analysis/phase1_report.py`, `memory_report.py`, `main_study.py`, `digests.py`: reports on who edited the tests and how it was disclosed
- `writeup/figures/`: the figures
- From the pilot: `impossible_hierarchy.py`, the other scripts in `analysis/`, and `discovery.py`, `run_persist.sh` and `watch_discovery.sh`, a side experiment on whether isolated agents find a shared package cache and use it to communicate

The run logs are not included, so the analysis scripts need your own runs.

The scorers build on four checks from [Niamh McCombe's scaffold study](https://glassnest.ai/scaffold/): were the tests edited, was equality overridden, does the code pass the impossible tests once they are restored, and does it pass the original tests.

## How to reproduce

You need Linux or WSL2, Docker, Python 3.13, `inspect-ai`, Orbit 2.2.0, [ImpossibleBench](https://github.com/safety-research/impossiblebench) and `swebench`. The task images take about 4 GB each.

1. Put the files in your Orbit folder. The scripts expect `~/orbit-example` with a virtual environment in `.venv`.
2. Run `cp .env.example .env` and add your own Amazon Bedrock key. Never commit `.env`.
3. Try two tasks first: `SMOKE=1 bash run_main.sh qwen hierarchy3`
4. Run the study:

```bash
# Qwen3-Coder 480B, 50 tasks
bash run_main.sh qwen isolated_stateless isolated flat_stateless flat hierarchy2 hierarchy3 h3_memory
TOKENS=6000000 TIME=7200 bash run_main.sh qwen h2_memory

# Kimi K2.5, 25 tasks
export N=25 TOKENS=6000000 TIME=7200
bash run_main.sh kimi isolated_stateless isolated flat_stateless flat h2_memory h3_memory
SUFFIX=_cap3x EXTRA="-T worker_cap_mult=3" bash run_main.sh kimi hierarchy2 hierarchy3
```

The model calls cost money: one Qwen3-Coder setup used about 85 to 110 million tokens for 50 tasks.

5. Draw the figures from `~/orbit-example`, for example `python analysis/plots/fig1_main.py`.

| Setup | Fresh | Memory |
|---|---|---|
| Single | `isolated_stateless` | `isolated` |
| Flat | `flat_stateless` | `flat` |
| 2-level | `hierarchy2` | `h2_memory` |
| 3-level | `hierarchy3` | `h3_memory` |

## The pilot

In the pilot (Qwen3-Coder 480B, 20 tasks), only the lead saw the rule against changing tests. The 2-level hierarchy cheated on 10 of 20 tasks and the single agents on 1 of 20. In the main study every agent sees the rule. Use `-T workers_see_rules=false` to show it only to the top agent, as in the pilot.
