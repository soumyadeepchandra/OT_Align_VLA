"""SOT-VLA: semi-supervised alignment of vision, language and action foundation models
via partial structural optimal transport.

Subpackages (see plan.md section 3):
    data       raw datasets -> unified episodes -> pairing splits -> cached features
    encoders   frozen vision / language encoders and action encoders (DCT, chunk-AE, FAST)
    teacher    tri-modal GCCA teacher
    ot         log-domain (partial) Sinkhorn, KLOT, partial FGW, cycle (wraps user solver)
    models     alignment heads and policies
    losses     BC, alignment, partial-KLOT, FGW, cycle, weighted total
    training   stage-aware trainer and callbacks
    eval       simulator rollouts and alignment metrics
    utils      shapes, seeding, io/provenance, logging, registries, config

Modules imported by the simulator eval envs (models, encoders, utils) must stay py3.8-safe.
"""

__version__ = "0.0.1"
