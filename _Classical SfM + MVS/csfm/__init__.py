"""Classical Structure-from-Motion + Multi-View-Stereo pipeline for foot scanning.

A notebook-first lab where every stage exposes *all* of its method options
through a tiny registry, and you pick the method inside the notebook cell with a
plain ``METHOD = "..."`` constant.

Pipeline stages (see ``PIPELINE.md`` for the full spec):

    1.  Frame extraction        csfm.stages.s01_frames
    2.  Frame quality filter    csfm.stages.s02_quality
    3.  Segmentation / masking  csfm.stages.s03_segment
    4.  Feature detection       csfm.stages.s04_features
    5.  Feature matching        csfm.stages.s05_match
    6.  Two-view geometry       csfm.stages.s06_twoview
    7.  Sparse SfM              csfm.stages.s07_sfm
    8.  Dense MVS               csfm.stages.s08_mvs
    9.  Point-cloud cleanup     csfm.stages.s09_cloud_clean
    10. Surface meshing         csfm.stages.s10_mesh
    11. Mesh cleanup            csfm.stages.s11_mesh_clean
    12. Scale + measurement     csfm.stages.s12_scale_measure

Every stage module defines a module-level ``Registry`` plus a convenience
``run(method, ...)`` dispatcher and a ``METHODS`` list, so a notebook cell can do::

    from csfm.stages import s04_features as features
    print(features.METHODS)              # -> ['sift', 'orb', 'akaze', ...]
    kp, desc = features.run("sift", image, max_features=4000)
"""

from __future__ import annotations

__all__ = ["registry", "capabilities", "config", "io_utils", "viz"]
__version__ = "0.1.0"
