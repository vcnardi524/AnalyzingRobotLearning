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
    probe_geometry.py  probe directions in each checkpoint's own PCA space; drift, angles, overlap
    cka_matrix.py      CKA between every two models, with an interactive layer-slider page
    cka_reward_gap.py  same-reward vs cross-reward CKA per layer and iteration, from a cka_matrix run
    (all modules: docs/architecture.md)
"""
