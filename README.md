# PaperCAD Edge (BreakingCAD)

PaperCAD Edge turns floor plans into CAD files. You give it a photo or scan,
either a hand-drawn sketch or a printed plan, and it produces a DXF you can open
in AutoCAD, LibreCAD or any other CAD tool. Walls are extruded to 3D, so you get a
usable model rather than a traced outline.

We built it at a Qualcomm hackathon. The goal was to run everything on-device,
using the NPU for the heavy parts, so nothing has to be uploaded anywhere.

## What it does

- **Live capture or upload.** Point a camera at a sketch, or drop in a PNG/JPEG
  of an existing plan.
- **Cleans up rough drawings.** Lines that are almost horizontal or vertical get
  snapped, nearby endpoints are joined, and broken segments along the same wall
  are merged. A shaky hand sketch comes out with straight walls and closed corners.
- **Reads the drawing.** Walls, doors, windows and text labels are detected
  separately. Text is stripped out before line detection so it doesn't turn into
  geometry.
- **3D walls.** Each wall segment is extruded into a prism with a set thickness
  and height, and the scale is configurable.
- **Runs locally.** It uses ONNX Runtime with the QNN execution provider on
  Snapdragon devices, and falls back to the CPU anywhere else.

## AI pipeline

Our system uses a combination of specialized, lightweight models for maximum accuracy and speed.

  * **Structure Detection**: A lightweight CNN + Transformer architecture (like M-LSD) turns the image into clean line segments.
  * **Symbol Detection**: A quantized YOLOv8-Nano model identifies specific symbols like doors and windows.
  * **Text Recognition**: We use PaddleOCR for its high accuracy and efficiency in reading dimensions and labels.
  * **Geometric Refinement**: A Graph Neural Network (GNN) analyzes the relationships between detected lines to refine alignment and snap junctions, ensuring a geometrically perfect output.

## Getting started

You need Python 3.8 or newer.

```bash
git clone https://github.com/rivu-nyu/BreakingCAD.git
cd BreakingCAD
pip install -r requirements.txt
pip install onnxruntime      # optional, enables the NPU path
```

If OpenCV or ezdxf is missing, the converter installs it the first time it runs.

### Convert one image

```bash
python local_png_to_dxf.py floor_plan.png
```

This writes `floor_plan_3d.dxf` next to the input and opens a 3D preview window.
The useful flags are:

```bash
python local_png_to_dxf.py plan.png -o plan.dxf \
    --pixels-per-meter 150 \
    --wall-thickness 0.1 \
    --wall-height 2.5 \
    --no-preview
```

| Flag | Default | Meaning |
|---|---|---|
| `-o, --output` | `<input>_3d.dxf` | where to write the DXF |
| `--pixels-per-meter` | 100 | image scale |
| `--wall-thickness` | 0.05 | in metres |
| `--wall-height` | 3.0 | in metres |
| `--no-preview` | off | skip the matplotlib 3D preview |

### Convert a folder

```bash
python batch_convert.py ./plans -o ./dxf_out
```

It takes the same scale and wall flags as above.

### Web app

```bash
python app_local.py
```

Then open http://localhost:7860. This is the Gradio interface we used for the
live demo. You can upload an image or use the camera and download the DXF.

### Docker

```bash
docker build -t papercad .
docker run -p 7860:7860 papercad
```

### From Python

```python
from local_png_to_dxf import process_png_to_dxf

out = process_png_to_dxf("input_floorplan.png", output_path="output.dxf", show_preview=False)
```

`example_usage.py` has a few more examples.

### Windows executable

`FloorPlanConverter_v1.0.zip` is a prebuilt Windows build with a few sample
inputs. To build it yourself, see [BUILD_GUIDE.md](BUILD_GUIDE.md). The PyInstaller
specs, a cx_Freeze script and the `.bat` helpers are all in the root folder.

## Tuning

Most of the behaviour is controlled by the `Config` class at the top of
`local_png_to_dxf.py`:

| Setting | Default | What it changes |
|---|---|---|
| `PIXELS_PER_METER` | 100 | image to real-world scale |
| `WALL_THICK_M`, `WALL_HEIGHT_M` | 0.05, 3.0 | wall geometry |
| `SNAP_TOL_DEG` | 4 | how far off-axis a line can be and still get snapped straight |
| `JUNCTION_RADIUS` | 2 px | how close endpoints must be to get joined |
| `MERGE_GAP_PX` | 3 px | largest gap bridged when merging collinear segments |
| `POST_MIN_LEN_PX` | 20 px | segments shorter than this are dropped |
| `USE_NPU`, `NPU_PROVIDER` | `True`, `QNNExecutionProvider` | NPU settings |

If you're working with hand sketches, raise `SNAP_TOL_DEG` and `MERGE_GAP_PX`. For
clean scans, lower `POST_MIN_LEN_PX` so short walls aren't thrown away.

## Repository layout

```
local_png_to_dxf.py     converter: text removal, line detection, snapping, DXF export
app_local.py            Gradio web app (port 7860)
app.py                  earlier, minimal version of the web app
batch_convert.py        convert a whole folder
standalone.py           self-contained sketch-to-plan processor
run_local_pipeline.py   checks dependencies and runs the pipeline end to end
example_usage.py        Python API examples
src/                    module skeleton (vision / geometry / exporter) from the start of the hackathon
Dockerfile              container for the web app
*.spec, build_*.py,     packaging into a Windows .exe (see BUILD_GUIDE.md)
  *.bat, installer.cfg
README_local.md         notes on the local converter
```

## License

MIT. See [LICENSE](LICENSE).
