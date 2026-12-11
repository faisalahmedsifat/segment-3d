# Segment3D

Interactive multi-view 3D mesh segmentation desktop application built for dental and biomedical STL models. Segment3D pairs a local PyQt5 + VTK 3D viewport with Meta's Segment Anything Model (SAM) running on serverless Modal GPUs, then maps 2D segmentation masks back onto 3D geometry via raycasting and KD-tree spatial indexing to isolate and export individual STL meshes.

## Overview

```
Local Desktop App (PyQt5 + VTK)             Modal Cloud (T4 GPU)
+-----------------------------------+       +-----------------------------+
| 1. Load 3D dental/object STL      |       | sam_modal.py                |
| 2. Capture multi-view screenshot  | ----> | SAM ViT-B inference         |
| 3. Raycast mask -> KD-tree 3D map | <---- | Binary 2D segmentation mask |
| 4. Preview & export segmented STL |       +-----------------------------+
+-----------------------------------+
```

### Key Capabilities

- **Interactive 3D Viewport:** VTK-based mesh rendering inside a PyQt5 desktop UI with left-drag orbit, scroll zoom, and side-by-side original vs. segmented inspection.
- **Serverless SAM Inference:** Offloads SAM ViT-B segmentation to a warm Modal T4 GPU container (`sam_modal.py`), requiring no local CUDA hardware.
- **Accelerated 3D Projection:** Maps 2D mask pixels back into 3D mesh coordinates using VTK cell picking and `scikit-learn` KD-tree neighborhood queries (`src/optimized_segmentation.py`).
- **Mesh Isolation & Export:** Extracts selected tooth or object sub-meshes and writes clean `.stl` outputs for downstream CAD, analysis, or printing.

## Prerequisites

- **Python 3.11** (pinned in `.python-version` and `pyproject.toml`)
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for reproducible environment management
- **Modal account** for cloud SAM GPU inference
- **Graphical desktop session** (Linux X11/Wayland, macOS, or Windows; X11 forwarding helpers are included under `scripts/` for Docker)

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/faisalahmedsifat/segment-3d.git
cd segment-3d
uv sync
```

This creates `.venv/` from `uv.lock` with `opencv-python-headless` to avoid Qt `xcb` plugin conflicts with PyQt5.

### 2. Deploy the Modal SAM service

Authenticate once and deploy the serverless inference function (`sam-segmentation` / `segment_image_simple`):

```bash
uv run modal setup
uv run modal deploy sam_modal.py
```

Verify that the app is live:

```bash
uv run modal app list
```

### 3. Launch the desktop application

```bash
uv run python src/main.py
```

1. Select an input `.stl` mesh (a sample model is provided at `data/test_model.stl`) and click **Continue**.
2. Orbit and zoom to frame the target tooth or region.
3. Right-click on the target region to capture a view and run SAM segmentation.
4. Inspect the segmented overlay, toggle views with **Hide Model**, and export the isolated `.stl` mesh to `output/`.

## Controls

| Action | Control |
|---|---|
| Rotate 3D model | Left-click + drag |
| Zoom | Mouse wheel |
| Segment region at point | Right-click on model |
| Toggle original / segmented | **Hide Model** button |
| Run segmentation | **Segment** button |

## Docker Usage

Docker and Compose configurations (`Dockerfile`, `docker-compose.yml`, `docker-compose.dev.yml`, `docker-compose.windows.yml`, and `Makefile`) are included for containerized local runs with X11 display forwarding. On Linux:

```bash
./scripts/setup-x11.sh
docker compose up --build
```

## Project Structure

```
segment-3d/
├── sam_modal.py                    # Modal serverless SAM ViT-B deployment
├── src/
│   ├── main.py                     # Desktop application entry point
│   ├── modal_client.py             # Client wrapper for Modal SAM inference
│   ├── optimized_segmentation.py   # KD-tree & batched VTK raycasting engine
│   └── frame/
│       ├── file_selector.py        # Initial STL file picker dialog
│       ├── segmentation_tool.py    # Main VTK + PyQt5 segmentation window
│       └── stl_view.py             # Standalone segmented STL viewer dialog
├── tests/
│   └── test_smoke.py               # Automated geometry, KD-tree, and STL tests
├── data/
│   └── test_model.stl              # Sample STL mesh for testing
├── scripts/                        # Docker, X11, and GUI test utilities
├── pyproject.toml                  # Project metadata and dependency groups
├── uv.lock                         # Locked Python 3.11 dependency graph
├── Dockerfile                      # Container build for Debian slim + VTK/Qt
├── Makefile                        # Developer convenience targets
├── CONTRIBUTING.md                 # Development, linting, and test guide
└── LICENSE                         # MIT License
```

## Development and Testing

Install the development dependency group (`pytest`, `black`, `flake8`, `mypy`):

```bash
uv sync --group dev
uv run pytest
```

## Troubleshooting

- **Qt fails to load `xcb` platform plugin:** Ensure you installed dependencies via `uv sync`, which uses `opencv-python-headless` rather than `opencv-python`.
- **Modal function not found:** Run `uv run modal setup` followed by `uv run modal deploy sam_modal.py`, then confirm `sam-segmentation` appears in `uv run modal app list`.
- **Segmentation request fails:** Check container logs in the Modal dashboard for GPU cold-start or checkpoint download errors.

## Related Research

This tool supports ongoing applied 3D dental imaging research alongside the following peer-reviewed publications:

- Arian, M. S. H., Sifat, F. A., Ahmed, S., Mohammed, N., & Farook, T. H. (2025). *Unsupervised tooth segmentation from three dimensional scans of the dental arch using domain adaptation of synthetic data*. International Journal of Medical Informatics. [DOI: 10.1016/j.ijmedinf.2024.105769](https://doi.org/10.1016/j.ijmedinf.2024.105769)
- Sifat, F. A., Arian, M. S. H., Ahmed, S., Farook, T. H., Mohammed, N., & Dudley, J. (2024). *An Application of 3D Vision Transformers and Explainable AI in Prosthetic Dentistry*. Applied AI Letters. [DOI: 10.1002/ail2.101](https://doi.org/10.1002/ail2.101)

## License

Released under the [MIT License](LICENSE).
