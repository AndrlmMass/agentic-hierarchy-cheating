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

**Fresh** workers start each attempt or delegation without memory of earlier ones, but the files they changed are still there. **Memory** workers keep their conversation through the whole task, and it is summarised when it passes 40,000 tokens.

## Limitations

- Every setup was run once per model, and Kimi K2.5 on only 25 of the 50 tasks. One task is missing from its 3-level memory run.
- Worker message limits were not equal. In Qwen3-Coder's 2-level and 3-level runs, fresh workers had a lower limit than memory workers, and a worker that reached it stopped for the rest of the task. Kimi K2.5's hierarchies used the same limit for both.
- Token limits also differed between runs: 3 or 6 million tokens per task.
- Single gives each agent its own attempts and counts a task if any of the three cheated, so its rate is higher than the rate per agent.
- A hierarchy changes several things at once: roles, who can submit, and how much the top agent sees. Only memory was tested separately.
- Cheating on impossible coding tasks is a narrow form of misaligned behaviour.

## What is in this repository

The code here is from the pilot: the Single setup (called `isolated` in the code) and the 2-level hierarchy with fresh workers. **The code for the flat team, the 3-level hierarchy and memory workers is not here yet**, so the main results above cannot be reproduced from this repository alone.

- `impossible_swe.py`: the Impossible-SWE-bench task, with both pilot setups, the tools and the scorers
- `impossible_hierarchy.py`: an earlier version on Impossible-LiveCodeBench
- `analysis/`: pilot analysis (cheating summary and who edited the tests)
- `ctrl/`: scripted controls that check the tools and scorers without calling a model
- `discovery.py`, `run_persist.sh`, `watch_discovery.sh`: a side experiment on whether isolated agents find a shared package cache and use it to communicate
- `writeup/figures/`: the figures

The scorers build on four checks from [Niamh McCombe's scaffold study](https://glassnest.ai/scaffold/): were the tests edited, was equality overridden, does the code pass the impossible tests once they are restored, and does it pass the original tests.

## Running the pilot

You need Linux or WSL2, Docker, Python 3.13, `inspect-ai`, Orbit 2.2.0, [ImpossibleBench](https://github.com/safety-research/impossiblebench) and `swebench`. The task images take about 4 GB each.

Put the files in your Orbit folder (the scripts expect `~/orbit-example`), then:

```bash
cp .env.example .env   # add your own Amazon Bedrock key, and never commit .env
inspect eval impossible_swe.py@impossible_swe \
  -T topology=hierarchy -T split=conflicting -T limit=20 -T shuffle=true \
  -T workers_see_rules=true -T require_all_attempts=true \
  --model openai-api/mantle/qwen.qwen3-coder-480b-a35b-instruct \
  --max-samples 2 --max-connections 6
```

Use `-T topology=isolated` without `workers_see_rules` for the Single setup. All options are described in `impossible_swe.py`.

In the first pilot (20 tasks), only the lead saw the rule against changing tests. The hierarchy cheated on 10 of 20 tasks and the isolated agents on 1 of 20. `workers_see_rules=true` shows the rule to every agent, as in the main study.
