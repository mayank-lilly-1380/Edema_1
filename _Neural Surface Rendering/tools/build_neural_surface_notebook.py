"""Generate the NeRF / NeuS neural-surface lab."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "neural_surface_refinement.ipynb"
def src(lines):
    text="\n".join(lines); parts=text.split("\n"); return [p+"\n" for p in parts[:-1]]+[parts[-1]]
def md(*lines): return {"cell_type":"markdown","metadata":{},"source":src(lines)}
def code(*lines): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src(lines)}

cells=[
 md("# Neural Surface Refinement Lab", "", "Use this only after MASt3R pose diagnostics pass. It exports the posed MASt3R views to a Nerfstudio-style dataset, then provides separate NeRF and NeuS training routes."),
 md("## 0. Setup"),
 code("import sys, importlib, shlex, json", "from pathlib import Path", "ROOT = Path.cwd() if (Path.cwd() / 'nsr').exists() else Path.cwd().parent", "sys.path.insert(0, str(ROOT))", "from nsr import capabilities as cap, neural_data, diagnostics as diag", "cap=importlib.reload(cap); neural_data=importlib.reload(neural_data); cap.refresh()", "from nsr.config import run_paths", "print('Python:', sys.executable)", "print('Capabilities:', cap.report())"),
 md("## 1. Select an accepted MASt3R run", "The pose gate must pass before neural optimization; a neural field cannot repair incorrect camera poses."),
 code("RUN_NAME = 'foot_learned_01'", "paths = run_paths(RUN_NAME, ROOT)", "diagnostics = json.loads((paths.reports / 'reconstruction_diagnostics.json').read_text())", "pose_gate = diag.pose_quality_gate(diagnostics)", "print(json.dumps(pose_gate, indent=2))", "if not pose_gate['passed']: raise RuntimeError('Fix capture / masks / pose selection before NeRF or NeuS training.')"),
 md("## 2. Export MASt3R poses for Nerfstudio", "This copies only the views MASt3R posed and writes `transforms.json`. Intrinsics are MASt3R-derived approximations, so this is a refinement experiment—not a calibrated measurement route."),
 code("DATASET = paths.neural / 'nerfstudio_dataset'", "transforms = neural_data.export_nerfstudio_dataset(paths.recon, DATASET)", "print(transforms)", "print(json.loads(transforms.read_text())['frames'][0])"),
 md("## 3. NeRF — Nerfstudio Nerfacto", "Nerfstudio should be run in a compatible CUDA environment for practical training. This command is intentionally explicit; it does not silently launch a multi-hour job."),
 code("if not cap.have('nerfstudio'): print('Install in a CUDA environment: pip install nerfstudio')", "TRAIN_COMMAND = f'ns-train nerfacto --data {shlex.quote(str(DATASET))} --output-dir {shlex.quote(str(paths.neural / \"nerfstudio_outputs\"))}'", "print(TRAIN_COMMAND)", "# Uncomment after confirming hardware and dataset: !{TRAIN_COMMAND}"),
 md("## 4. NeRF export / evaluation", "After training, set `CONFIG_YML` to the produced config. Nerfstudio can evaluate a run and export a point cloud; inspect the viewer before exporting."),
 code("CONFIG_YML = None  # Path(paths.neural / 'nerfstudio_outputs' / ... / 'config.yml')", "if CONFIG_YML:", "    EVAL_COMMAND = f'ns-eval --load-config {shlex.quote(str(CONFIG_YML))} --output-path {shlex.quote(str(paths.reports / \"nerfstudio_eval.json\"))}'", "    EXPORT_COMMAND = f'ns-export pointcloud --load-config {shlex.quote(str(CONFIG_YML))} --output-dir {shlex.quote(str(paths.point_clouds / \"nerfacto\"))}'", "    print(EVAL_COMMAND); print(EXPORT_COMMAND)"),
 md("## 5. NeuS — signed-distance surface route", "The official NeuS project has its own dataset/configuration conventions. Exported MASt3R poses are available in `DATASET`; adapt them with your chosen NeuS implementation’s converter, then record the exact command here."),
 code("NEUS_COMMAND = None  # e.g. 'python /path/to/NeuS/exp_runner.py --mode train --conf /path/to/config.conf --case foot_learned_01'", "if NEUS_COMMAND: !{NEUS_COMMAND}", "else: print('Set a NeuS repository-specific command after preparing its dataset format.')"),
]
OUT.parent.mkdir(parents=True,exist_ok=True)
OUT.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python (edema3d — learned reconstruction)","language":"python","name":"edema3d-learned"},"language_info":{"name":"python","version":"3"}},"nbformat":4,"nbformat_minor":5},indent=1)+"\n")
print(OUT)
