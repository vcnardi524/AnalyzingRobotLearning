Baseline: LLM Agent in MiniGrid, Designed for GRPO Later
1. Purpose and scope
Build the smallest reliable system in which a pretrained language model
can follow a natural-language instruction by interacting with a MiniGrid
environment.

The immediate goal is a working baseline, not a trained agent. Do
not implement GRPO optimization, fine-tuning, representation analysis,
or a broad task curriculum yet.

However, the baseline must be designed with GRPO in mind. The same
interaction loop will eventually generate the environment trajectories
that GRPO uses to train the policy. We should therefore make the
policy/environment boundary and the trajectory data explicit from the
beginning.

The first milestone is:
Given an instruction and a MiniGrid environment, the pretrained LLM
repeatedly observes the agent's current state, chooses one action, and
interacts with the environment until the episode ends.

Start with one simple task, such as navigating to a specified object.
2. How the pieces fit together
There are three main components:
1. LLM policy: receives the instruction, the agent's current
   observation, and the interaction history; outputs one action.
2. MiniGrid environment: executes the action and returns the next
   observation, reward, and termination information.
3. Interaction loop: connects the policy and environment, records
   the trajectory, and stops when the episode ends.
        instruction
             |
             v
  current observation + history
             |
             v
        pretrained LLM
             |
             v
       parsed action
             |
             v
       MiniGrid step
             |
             v
 next observation + reward + done
             |
             +------> update history and repeat
The LLM is the policy. MiniGrid is an external environment: the LLM
chooses actions, while the environment determines state transitions and
task completion.

At timestep t, the policy can be described as:
pi_theta(a_t | o_t, instruction, h_t)
where: - o_t is the current observation. - instruction is the
natural-language task. - h_t is the history of prior observations and
actions. - a_t is the action selected by the LLM. - theta represents
the pretrained model parameters.

For this baseline, theta remains fixed. The model is prompted to act;
it is not updated.
3. MiniGrid and BabyAI
Use the current Farama MiniGrid package as the primary environment
dependency:
- MiniGrid: https://github.com/Farama-Foundation/Minigrid
- BabyAI: https://github.com/mila-iqia/babyai
MiniGrid provides the environment and Gymnasium interface. BabyAI is
useful as a reference for grounded language-following tasks and
instruction structure. BabyAI environments have been incorporated into
MiniGrid, so the original BabyAI repository does not need to be the
runtime dependency.

For the baseline:
- Use a MiniGrid environment corresponding to one simple BabyAI-style
  task.
- Use the environment's own reset/step API.
- Do not reimplement environment dynamics.
- Do not use the original BabyAI neural policy or PPO training code.
- The LLM replaces the original learned policy.
The BabyAI teacher bot is not needed for the first baseline. It may
become useful later if we decide to create supervised fine-tuning
demonstrations.
4. Observation design
MiniGrid is partially observable. The LLM should receive the agent's
current partial observation, not the full underlying grid or hidden
environment state.

For the first implementation, convert the observation into a compact,
deterministic textual or symbolic representation. For example, represent
visible cells using object type, color, and relative position, along
with the agent's orientation and any other information exposed by the
selected environment's observation API.

The exact format should be chosen after inspecting the selected
environment's observation space. Do not assume all MiniGrid environments
expose identical observation structures.

Important requirements:
- Only include information available to the agent.
- Include the natural-language instruction.
- Include enough recent interaction history for the model to
  understand what it has already done.
- Keep the serialization deterministic so the same observation
  produces the same prompt representation.
- Document the format, since it will become part of the model's input
  distribution during later GRPO training.
A simple initial prompt can contain:
Instruction: Go to the red ball.

Current observation:
[serialized partial observation]

Previous actions:
[short action history]

Choose exactly one valid action:
TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP, TOGGLE, DONE
This is illustrative. The exact action set must be checked against the
selected environment and MiniGrid version.
5. Action generation and parsing
The LLM should produce exactly one environment action per interaction
step.

Keep two responsibilities separate:
- Policy generation: asks the model to choose an action.
- Action parsing: converts the model output into a valid MiniGrid
  action.
Use a constrained or structured output format where supported. For
example:
{"action": "TURN_LEFT"}
The parser should:
1. Extract the action.
2. Validate it against the environment's available actions.
3. Handle malformed or invalid outputs explicitly.
4. Record invalid-action events for evaluation.
Do not silently turn arbitrary model output into an action. Decide on a
clear invalid-output policy, such as retrying with a correction prompt
or ending the episode as an invalid action. Keep that policy consistent
and log when it occurs.

Typical MiniGrid actions include TURN_LEFT, TURN_RIGHT,
MOVE_FORWARD, PICKUP, DROP, TOGGLE, and DONE, but verify the
exact action mapping for the chosen environment/API.
6. The baseline interaction loop
Implement the following loop:
1. Create the selected MiniGrid environment.
2. Reset the environment with a recorded seed.
3. Obtain the initial partial observation.
4. Serialize the observation and construct the model prompt.
5. Ask the LLM to generate one action.
6. Parse and validate the action.
7. Pass the action to env.step(...).
8. Record the action, observation, reward, and termination information.
9. Update the history and repeat.
10. Stop when the environment reports termination/truncation or a
    configured maximum number of steps is reached.
11. Report whether the task succeeded, along with episode statistics.
The environment is authoritative for whether the task was completed. Do
not infer success merely because the LLM says it is done.

For the first version, use one episode at a time. Once this works
reliably, support repeated episodes with different seeds.
7. How this baseline prepares us for GRPO
GRPO is the eventual training method, so the baseline should collect
data in a way that can later be used for GRPO. The important conceptual
distinction is:
- Now: run a fixed pretrained policy and evaluate its behavior.
- Later: sample multiple trajectories from the policy, calculate
  group-relative rewards, and update the policy using GRPO.
A GRPO training example is not just a prompt followed by one completion.
In this project, a sample is an interactive environment trajectory:
the model observes the environment, generates an action, receives the
next observation, and repeats until the episode ends.

For a given instruction and initial environment configuration, GRPO will
eventually collect K independent trajectories:
same task condition
       |
       +---- rollout 1: observation -> action -> ... -> terminal result
       |
       +---- rollout 2: observation -> action -> ... -> terminal result
       |
       +---- rollout 3: observation -> action -> ... -> terminal result
       |
       +---- ...
       |
       +---- rollout K: observation -> action -> ... -> terminal result
The trajectories' rewards are compared within the group to calculate
relative advantages. The policy is then updated to favor actions
associated with better-than-group-relative outcomes, using the GRPO
objective and its configured regularization.
What the baseline should record now
Even though it does not train the model, record enough information to
make the transition to GRPO straightforward:
- Task instruction.
- Environment name/configuration and random seed.
- Initial conditions where available.
- Each serialized observation and exact model context.
- Raw model output.
- Parsed environment action.
- Generated action token IDs, if accessible from the inference stack.
- Action-token log probability, if accessible.
- Environment reward after each step.
- Termination/truncation status.
- Final task-success result.
- Episode length and invalid-action count.
The exact context and action-token log probabilities matter later. GRPO
compares the probability of the sampled action under the policy that
generated it with its probability under the updated policy. Those
probabilities must refer to the same action tokens and the same context.
Environment observations are inputs supplied by MiniGrid; they are not
tokens generated by the policy and should not be treated as
policy-generated actions in the GRPO objective.

If the chosen inference stack does not expose token log probabilities
conveniently, do not block the initial baseline on that. First make the
interaction loop work, but keep the policy interface modular so
log-probability collection can be added before implementing GRPO.
Why multiple rollouts matter later
GRPO needs multiple sampled trajectories for the same task condition so
it can compare their rewards. If every trajectory in a group receives
the same reward, the group-relative learning signal may be
uninformative.

The baseline should therefore make it easy to: - Reset the environment
to controlled initial conditions. - Run multiple independent episodes
for the same instruction. - Change the model's sampling settings. -
Compare outcomes across episodes.

Do not implement group advantage calculation or policy updates in this
baseline.
8. Baseline evaluation
The baseline is intended to establish whether the pretrained LLM can
interact with the environment at all, and to provide a reference point
for later training.

For a small fixed set of instructions and environment seeds, report:
- Task success rate.
- Episode length.
- Invalid-action rate.
- Termination versus truncation counts.
- Per-step and per-episode latency.
- Model token usage, if available.
Keep the first evaluation small and reproducible. Save the prompts,
model identifier/revision, generation settings, environment version, and
seeds.

Do not interpret a low success rate as a failure of the eventual GRPO
approach. The pretrained model has not yet been trained for this
environment. The baseline measures its starting behavior and verifies
that the environment/policy interface works.
9. Suggested minimal project structure
llm-minigrid-grpo/
├── environments/
│   ├── minigrid_wrapper.py
│   └── observation_encoder.py
├── policy/
│   ├── llm.py
│   └── action_parser.py
├── evaluation/
│   ├── run_episode.py
│   └── metrics.py
├── experiments/
│   └── baseline_go_to_object.py
└── README.md
Keep the initial implementation small. Do not create empty modules for
future GRPO or representation-analysis work yet.
Module responsibilities
- minigrid_wrapper.py: create/reset/step the environment; expose
  only agent-visible observations; report environment outcomes.
- observation_encoder.py: convert the partial observation into
  deterministic model-readable text.
- llm.py: construct the prompt, call the selected pretrained model,
  and return generated output (and token metadata if readily
  available).
- action_parser.py: parse and validate the model's action.
- run_episode.py: implement the interaction loop and save a
  trajectory.
- metrics.py: calculate baseline metrics.
- baseline_go_to_object.py: configure and run the first task.
10. First task for the coding agent
Start by inspecting the existing repository and environment. Do not
implement GRPO yet.

Produce a short implementation plan identifying:
1. The MiniGrid environment to use for the first GoTo-style task.
2. The exact environment observation structure and action mapping.
3. The pretrained small LLM and inference interface available in this
   project.
4. The observation serialization format.
5. The action output schema and invalid-output handling.
6. How the episode loop will work.
7. Which trajectory fields can be recorded now, including whether
   action-token IDs and log probabilities are available.
Then implement the minimal baseline and a smoke test that:
- Resets the environment with a fixed seed.
- Runs the LLM/environment interaction loop.
- Stops correctly on termination, truncation, or the step limit.
- Saves the trajectory.
- Reports success/failure, episode length, invalid actions, and
  latency.
Definition of done: one reproducible end-to-end episode runs, the
LLM chooses actions based only on agent-visible information, MiniGrid
controls all state transitions, and the resulting trajectory is saved in
a format that can later be extended for GRPO.
