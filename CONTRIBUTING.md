# Contributing to Segment3D

## Environment Setup

Segment3D uses Python 3.11 and [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync --group dev
```

## Code Quality and Tests

Run the test suite and checks before opening a pull request:

```bash
uv run pytest
uv run python -m py_compile sam_modal.py src/main.py src/modal_client.py src/optimized_segmentation.py src/frame/file_selector.py src/frame/segmentation_tool.py src/frame/stl_view.py
```

## Data Hygiene

Do not commit patient scans, lab scanner archives, PDFs, or model checkpoints (`.pth`). Only lightweight synthetic or public sample meshes (such as `data/test_model.stl`) belong in version control.
