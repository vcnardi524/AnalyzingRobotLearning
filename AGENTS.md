# Research project instructions

- Follow RESEARCH_SPEC.md for the environment, reward definitions, and experimental protocol. Preserve the published certificates and summaries when regenerating outputs for local verification.
- Keep this project standalone. Use classical tabular RL with the pinned MiniGrid and Gymnasium releases. Local development uses CPU and NumPy. Optional PyTorch is authorized for numerical Bellman backups on the cluster. Keep the archive independent of the new project. Do not use external project repositories, LLMs in the research pipeline, neural networks, GRPO.
- Preserve BabyAI mission generation and dynamics. Keep left, right, forward, pickup and drop available. Keep environment termination, internal truncation and the external 49-action cap distinct.
- Use the same augmented Markov state for all reward conditions. Preserve object identities across pickup and drop and validate any independent transition model against MiniGrid.
- Use sparse state storage. Measure reachability growth before attempting exact DP. Report infeasibility explicitly and obtain approval for any action-space change.
- Record configurations, seeds and raw results. Distinguish hypotheses from measured findings and report limitations. Train independently on fixed rooms.
