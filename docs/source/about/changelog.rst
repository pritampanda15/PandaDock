Changelog
=========

Version 5.0.1 (2026)
--------------------

**Bug Fixes & Studio UX Polish:**

* **Flexible Residue Gridbox Parsing**: ``ResidueBasedGridBoxGenerator`` and ``/api/gridbox`` now accept all common residue formats (``A:ASN265``, ``A:ASN:265``, ``A:265``, ``ASN265``, ``ASN 265``, ``265``) and return clean HTTP 400 errors for missing residues instead of HTTP 500 tracebacks.
* **3D Residue Picking Camera Stability**: Fixed a 3Dmol.js ``viewer.center({x, y, z})`` bug that caused the camera to jump off-frame when picking or fitting residues; added direct click hit-targets on Cartoon ribbons.
* **Cartoon Default on PDB Load**: Newly loaded receptor PDBs in PandaDock Studio now default to vivid **Cartoon** representation (switching automatically to **Binding Pocket** mode when inspecting completed docked poses).

Version 5.0.0 (2026)
--------------------

**Major Release — Medicinal-Chemistry Suite, PandaDock Studio GUI & PandaLens 3D/2D Integration:**

* **PandaDock Studio GUI** (``pandadock gui`` / ``pandadock-gui``): Local Apple-HIG web workspace featuring a guided 4-step docking wizard, native ``/api/prepare`` (hydrogens, pH 7.4, MMFF94, water stripping), ``/api/gridbox`` (cavities, protein center, metal ion, 3D residue clicking, and Maestro-style co-crystal X-ray ligand pocket centering with automatic ligand exclusion), separate floating **3D / 2D Ligand Window** with **Protein/Ligand** hide toggles, **PandaLens** 18-class 3D explicit-H binding-site viewer + interactive 2D interaction map (`map2d.js`) with SVG export, 300-DPI plot gallery, macOS Preview–style PDF.js vector report viewer, editorial HTML report, and SSE live terminal console.
* **Built-In 11-Point PoseBusters Validity Audit** (``pandadock validate-poses``): Chemistry, geometry, flatness, chirality, MMFF94 strain, and protein clash checks integrated into docking and reports.
* **pH-Aware Protonation, Tautomer & Stereo Enumeration** (``--enumerate-states --ph 7.4``): Automatic microspecies generation with Henderson–Hasselbalch state penalties.
* **Differentiable Restraints & Displaceable Structural Waters** (``--restraint``, ``--restraints-file``, ``--waters strip|keep|displace``): Smooth flat-bottom geometric, H-bond, metal, and MCS restraints across CPU and GPU/MPS L-BFGS, plus bridging vs displaced water energetics.
* **Congeneric Series SAR & MCS Core-Tethered Docking** (``pandadock series``): Scaffold-aligned analog docking with multi-score consensus and A4 vector **SAR Brochure PDF** (``series_report.pdf``).
* **Covalent Warhead Docking** (``pandadock covalent``): 8 medicinal-chemistry warheads (``michael_acceptor``, ``chloroacetamide``, ``nitrile``, ``epoxide``, ``boronic_acid``, ``aldehyde``, ``sulfonyl_fluoride``, ``disulfide``) with rooted torsion trees, PandaMap 2D/3D covalent diagrams, and PDF/HTML reports.
* **Few-Shot Per-Target Weight Calibration** (``pandadock calibrate`` + ``--weights-file``): Ridge LOOCV weight calibration from 5–25 experimental IC50/Ki/ΔG measurements.
* **One-Command Dock-to-MD Handoff** (``pandadock to-md`` / ``--export-md``): Self-contained OpenMM, GROMACS, and PandaInsight starter packages.
* **Dual-Head PandaDock-GNN v5**: Added pose-RMSD prediction head and within-target ranking loss.
* **Official v5.0 User Manual PDF**: 24-page plain-language Panda-family A4 manual with clickable TOC links and PDF bookmarks.

Version 4.1.1+ (2026)
---------------------

**Major Improvements:**

* **Real Flexible-Ligand Conformational Search**: Replaced legacy rigid/biased search with torsion-tree + Vina/Vinardo affinity grids + analytic-gradient MC/L-BFGS search (CPU and experimental PyTorch CUDA/MPS GPU backends).
* **Virtual Screening**: Added ``pandadock screen`` for multi-ligand GPU batching with automatic size bucketing and signature-keyed grid caching.
* **SAIR GNN Training & Scientific Audit**: Trained on 741,706 co-folded SAIR complexes under target-disjoint splits (R = 0.531 independent on PDBbind v2020 refined, n = 4,640; PDBbind-only model R = 0.690 on held-out test, n = 624). Withdrew earlier v4.0 R = 0.88 / R = 0.82 claims and documented pose-rescoring limitations.
* **Scoring, GPU & Flex Fixes**: Corrected Vina receptor/ligand hydrophobic and H-bond atom typing, eliminated redundant L-BFGS closure calls on GPU, added CPU multi-worker MC, implemented real chi-angle side-chain rotation and strain/RMSD calculations in ``pandadock-flex``, and unified checkpoint metadata across ``pandadock gnn`` and ``pandadock-gnn``.

Version 4.0.0 (2026)
--------------------

**Major Features:**

* **PandaDock-GNN Release**: Initial SE(3)-equivariant GNN architecture, ``pandadock gnn rescore``, ``pandadock gnn download-model``, and multi-dataset training pipeline. *(Note: original v4.0 benchmark figures were subsequently revised downward in v4.1.1 after full-dataset re-evaluation; see README.md.)*

* **Universal GNN Rescorer**: New ``pandadock gnn rescore`` command

  - Rescore poses from ANY docking software (Vina, Glide, GOLD, etc.)
  - Input: Standard SDF file with multiple conformers
  - Output: CSV with GNN scores + annotated SDF

* **Model Download**: New ``pandadock gnn download-model`` command

  - Download pre-trained model from GitHub releases
  - No training required for quick start

* **Combined Training**: Train on merged datasets

  - Support for PDBbind + ULVSH + BindingDB combined training
  - BindingDB training script with 8,891 protein-ligand complexes
  - Unified pK scale across different affinity types
  - BindingDB + ULVSH combined achieves R = 0.79 test correlation

**CLI Additions:**

* ``pandadock gnn rescore`` - Universal pose rescoring
* ``pandadock gnn download-model`` - Pre-trained model download

**Documentation:**

* Complete publication manuscript with algorithms and benchmarks
* Updated benchmark tables with improved performance metrics

Version 3.0.0 (2024)
--------------------

**Major Features:**

* **PandaDock-GNN**: New SE(3)-equivariant Graph Neural Network scoring function

  - Achieves Pearson R = 0.67 on ULVSH benchmark
  - Outperforms all 8 baseline scoring methods
  - Multi-task learning: pEC50 regression + activity classification
  - Heterogeneous graph representation (protein + ligand nodes)

* **Hybrid Docking Workflow**: New ``pandadock hybrid`` command

  - Combines traditional pose generation with GNN rescoring
  - Recommended approach for best accuracy
  - Generates diverse poses, rescores with GNN, ranks by pEC50

* **Vina-Style Scoring**: New default scoring function

  - Implements AutoDock Vina empirical weights
  - Gaussian steric interactions, hydrophobic, hydrogen bonding
  - Rotatable bond flexibility penalty

**CLI Changes:**

* New commands:

  - ``pandadock hybrid`` - Hybrid docking with GNN rescoring
  - ``pandadock gnn train`` - Train GNN model
  - ``pandadock gnn predict`` - Predict binding affinity
  - ``pandadock gnn benchmark`` - Benchmark model performance
  - ``pandadock gnn compare`` - Compare against baselines

* Simplified algorithm selection:

  - Single ``pandadock`` algorithm (hierarchical search)
  - Removed broken GPU algorithms
  - Default scoring changed to ``vina``

**Architecture Changes:**

* Simplified algorithm module: only HierarchicalDocker retained
* Added ``VinaScoring`` class with standard Vina weights
* GNN module structure: data/, models/, training/, scoring.py
* Multi-format molecule parsing: MOL2, PDB, SDF

**Bug Fixes:**

* Fixed edge dimension mismatch in GNN (23 dims, not 21)
* Fixed target tensor squeeze issue in training
* Fixed checkpoint saving (ModelConfig vs TrainingConfig)
* Fixed scatter dtype mismatch on CUDA with AMP

**Dependencies:**

* Added optional ``[gnn]`` extras: torch, torch-geometric, torch-scatter, torch-sparse
* Updated version to 3.0.0

Version 2.x
-----------

Previous versions focused on traditional docking algorithms.

Version 1.x
-----------

Initial release with basic docking functionality.

.. note::

   ULVSH affinity labels are censored: inactive compounds take a floor
   value, and 89 of the 95 test-split pEC50 values are exactly 4.0. A
   Pearson correlation over that distribution reflects separation of
   actives from the floor rather than affinity ranking, so ULVSH is
   reported as activity classification (AUC = 0.94). Use PDBbind or
   BindingDB for continuous affinity performance.
