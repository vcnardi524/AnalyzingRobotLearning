## Week 1

 ### Paper: BabyAI


- there are 19 levels of increasing difficulty. How do we train our model? do we just use the hardest level, do we train it incrementally? When do we take each checkpoint for internal analysis?
- *This is could be bad?? Make sure to check if this contradicts our current question* The results in Section 4 suggest that current imitation learning and reinforcement learning methods scale and generalize poorly when it comes to learning tasks with a compositional structure.

 ### Prior work using text observations for BabyAI

- **BabyAI-Text / GLAM** (Carta et al., ICML 2023, arXiv 2302.02662): text version of BabyAI ("a red key 1 step right and 1 step forward"); Flan-T5 780M trained with PPO reaches 0.82 on Go To (random 0.30). Same setup as our plan, with PPO instead of GRPO.
- **BALROG** (Paglieri et al., ICLR 2025, arXiv 2411.13543): zero-shot LLMs on BabyAI-Text. GPT-4o 77.6%, Llama-3.1-8B 30%, 3B 10%, 1B 6%, so small models failing zero-shot is expected.
- Our grid observation format is non-standard. Could add an exact BabyAI-Text format so our numbers are comparable to these papers.
