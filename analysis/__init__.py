"""Representation analysis of the GRPO-trained models (docs/probing.md).

    probe_data.py  fixed, policy-independent probe states (prompts + concept labels)
    extract.py     last-prompt-token hidden states per layer, per checkpoint (GPU)
    probes.py      ridge probes per layer/concept + linear CKA between models (GPU or CPU)
    plots.py       figures
    run.py         the whole pipeline (python -m analysis.run; launched by ./probe.sh)
"""
