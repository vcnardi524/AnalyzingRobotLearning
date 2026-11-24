"""Representation analysis of the GRPO-trained models (docs/probing.md).

    probe_data.py  fixed, policy-independent probe states (prompts + concept labels)
    extract.py     last-prompt-token hidden states per layer, per checkpoint (GPU)
    probes.py      ridge probes per layer/concept + linear CKA between models (GPU or CPU)
    plots.py       figures
    config.py      AnalysisConfig: every probing setting + default (stdlib only, validated by slurms/resolve.py)
    reprobe.py     re-probe saved hidden states: harder concepts + cluster-bootstrap tests
    seed_compare.py  CKA between models of different training seeds
    __main__.py    the task entry point (modes probe / reprobe / seed_compare; run via ./run.sh)
    readme_figures.py  summary figures for the README -> results/figures/
"""
