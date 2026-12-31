# spine2stl

Turns a spine CT into separate, watertight, 3D-printable vertebrae.

**For education and simulation only.** Not a medical device; not for diagnosis, surgical planning or intraoperative use.

![The window after a run](docs/gui_screenshot.png)

![Example result, T6 to T10](docs/example_T6-T10.png)

## Install

Python 3.11 to 3.13 (PyTorch no longer supports 3.10). For an NVIDIA GPU on Windows, install PyTorch with CUDA from pytorch.org first.

```
python -m venv venv
venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Use the window

```
python spine2stl_gui.py
```

Choose the scan, the series and the vertebrae, then press **Create models**. When it finishes, the CT with outlines opens for checking, and **View in 3D** shows the models. Keep the four `.py` files in the same folder. On Linux, Tk may need installing first (`sudo apt install python3-tk`).

## Use the command line

```
python spine2stl.py my_dicom_folder -o out --levels L1-L5
python spine2stl.py my_dicom_folder -o out --levels L3-S --fused
python spine2stl.py my_dicom_folder -o out --levels L1-L5 --reuse --threshold 120
python spine2stl.py my_dicom_folder -o out --levels L1-S --base slide
python spine2stl.py my_dicom_folder -o out --levels T1-S --base board
python spine2stl.py my_dicom_folder -o out --levels L1-S --pelvis --xray
python spine2stl.py my_dicom_folder -o out --levels L1-L5 --dicom
```

The first run downloads the AI model. `--reuse` skips the AI step, so trying other settings is quick.

| Output | Purpose |
|---|---|
| `L1.stl`, `L2.stl`, ... | One vertebra each, in mm, sharing one coordinate system |
| `Ilium_left.stl`, `Ilium_right.stl` | Posterior pelvis (`--pelvis`), on the patient's left and right |
| `spine_fused.stl` | One piece joined through the discs (`--fused`) |
| `spine_slide_base.stl`, `spine_board_base.stl` | The fused piece on a base (`--base`), lying flat. `base.stl` is the last base alone, in the coordinates of the vertebrae |
| `synthetic_ct/`, `synthetic_ct_check.png` | DICOM slices made from the models (`--dicom`), and an image to check them |
| `xray/` | AP and lateral X-rays made from the models (`--xray`), and `xray_check.png` to check them |
| `qc.png` | CT with outlines. **Check this before printing.** |
| `preview.glb` | Coloured 3D view |
| `labels.nii.gz`, `report.json` | Label map, centroids and sizes, for other software. C1=1 ... C7=7, T1=8 ... T12=19, L1=20 ... L5=24, S=25, left ilium=26, right ilium=27 |
| `ai_labels.nii.gz` | Unrefined AI result, used by `--reuse` |

## Add the posterior pelvis

Tick **Add the posterior pelvis**, or use `--pelvis`. This gives the whole sacrum and, on each side, the part of the ilium around the sacroiliac joint, for example for S2AI and iliac screws. The ilium is cut flat 30 mm in front of the joint and 10 mm below it. Change this with `--pelvis-front` and `--pelvis-below`.

- The scan must show the whole sacrum. A bone that the scan cuts off is marked INCOMPLETE in the log.
- The middle of the iliac wing is paper-thin in some people and may show a small hole.
- In the fused piece, the sacroiliac joints are bridged, so that the pelvis holds together.
- An AI result saved by an earlier version has no separate ilium. Run once without `--reuse`.
- The ilium is much wider than the slide-in base. Check that it clears the walls of your platform, and raise the spine with `--base-gap` if it does not.

## Put the spine on a base

Both bases run along the whole length of the fused spine, which lies on its front with the posterior elements up. A neck follows the front of the vertebral bodies, and the tool chooses the tilt that keeps it lowest.

| Base | Made for | Default sizes (mm) |
|---|---|---|
| `--base slide` | Sliding into the slot of a training platform. Straight, without holes | Slot 76 x 12 with 0.5 clearance in total, so the plate is 75.5 x 11.5. Neck 45 wide |
| `--base board` | Screwing to a wooden board, for example a large scoliosis model. The neck follows the sideways curve | Plate 74 x 5, wider if needed. Four 4.5 countersunk holes for 4 mm screws, placed where a screwdriver can reach them from above |

Change the sizes in the window, or with `--slot-width`, `--slot-height`, `--slot-clearance`, `--board-width`, `--board-thickness`, `--board-hole`, `--base-neck` and `--base-gap`.

- The clearance depends on your printer. Print a short piece of the plate and try it in the slot first.
- The log gives the full size of the model. A long spine may not fit the printer in one piece.
- A part that touches neither the base nor its neighbours, such as a loose arch, is named in the log and saved in `spine_..._base_loose_parts.stl`.

## Make X-rays (AP and lateral)

Tick **Also make X-rays** before a run, press **X-rays...** to use STL files you already have, or use the command line:

```
python stl2xray.py out -o xray                 (the bones in a results folder)
python stl2xray.py L4.stl L5.stl -o xray
```

![Simulated X-rays](docs/xray_example.png)

*Made from a scan of the [CT COLONOGRAPHY collection](https://doi.org/10.7937/K9/TCIA.2015.NWTESAY1) (The Cancer Imaging Archive, CC BY 3.0).*

The images use the renderer ([gVXR](https://gvirtualxray.sourceforge.io/)), views, beam and bone densities of [FluoroSim](https://github.com/AkbulutBB/FluoroSim): 80 keV, source 1000 mm from the spine, a 1 mm cortical shell of 1.92 g/cm3 and a core of 0.35 g/cm3.

- **AP is seen from behind**, as in FluoroSim: the patient's left is on the left of the image. Mirror it for the usual radiograph layout.
- A patient who lay rotated in the scanner gives a slightly rotated AP view.
- **They show bone only.** The cut edges of the ilium show as straight bright lines. There are no soft tissues, discs or scatter, and the densities are assumed, not taken from the CT.
- `xray.json` holds a 3 x 4 matrix for each view that turns a point in the CT (mm, LPS) into a pixel. Multiply it by (x, y, z, 1) and divide the first two results by the third.
- The core looks paler than in FluoroSim. FluoroSim lets gVXR add up the shell and the core, and gVXR 2.1 then counts the core about 2.5 times. `--cancellous 0.9` gives the FluoroSim look.
- gVXR needs a graphics card with OpenGL and has no package for macOS.

**For FluoroSim:** with `--base slide`, the folder `xray/fluorosim` holds the spine to print, its shell and core in FluoroSim's coordinates, and `config_values.txt` with the settings to change.

## Turn STL files into a synthetic CT (DICOM)

This makes a DICOM slice series from the models, in the same coordinates, so both can be shared and opened together. Tick **Also make a synthetic CT** before a run, press **DICOM...** to use STL files you already have, or use the command line:

```
python stl2dicom.py out -o synthetic_ct              (the vertebrae in a results folder)
python stl2dicom.py L4.stl L5.stl -o synthetic_ct
```

- **It is a phantom, not the original scan.** An STL holds only a surface. The densities are invented: a 1.5 mm cortical shell of 800 HU, 200 HU inside it, 40 HU around the bone, and a little noise. There are no discs, vessels or nerves. Change this with `--cortical`, `--cancellous`, `--tissue`, `--shell` and `--noise`, and the slice distance with `--voxel` (0.6 mm).
- **Thresholding:** the STL surface lies halfway between bone and soft tissue, at about 420 HU. A lower threshold, such as the 150 HU used for real scans, gives a model that is slightly larger, by about 0.3 mm.
- **Coordinates** are LPS, as written by this tool and by 3D Slicer. For STL files in RAS, add `--ras`. STL files have no units and are read as millimetres.
- **Marking:** the patient name, study, series and comments of every slice say that it is synthetic. File names are not copied into the DICOM, except levels such as `L4`.
- **Sharing:** the shape still comes from the source scan, so its licence and approvals apply to the STL and to the DICOM alike.
- An STL with holes in its surface is refused, because its inside is unknown.

## Turn scans with masks into a shareable archive
If a CT already comes with vertebra masks, `mask2archive.py` skips the AI and writes DICOM
slices plus one STL per vertebra:

```
python mask2archive.py dataset_folder --list
python mask2archive.py dataset_folder -o archive --cases sub-verse582
```

Every case is checked: the slices keep the original grey values, and the models must lie on
the masks.

It reads the folder layout and label numbers of the public
[VerSe](https://github.com/anjany/verse) dataset, and nothing else yet. VerSe is licensed
CC BY-SA 4.0. Its credit, citations and licence are written into the output: keep
`LICENCE_AND_CREDIT.txt` with the files, and pass adapted versions on under the same licence.
Do not use the script for scans from another source, and do not commit the output to this
repository.

## If the result looks wrong

| Problem | Try |
|---|---|
| Holes or missing thin bone (osteoporosis) | `--threshold 100`, then `--grow 1.5` |
| Surface too fat, or facets merging in `--fused` | `--threshold 200` or `--grow 0.5` |
| Level "in 2 separate pieces" | A loose posterior arch (pars defect) is kept in the same STL, in its true position. It has no bridge to the body, so print it as its own part or add a support |
| Loose arch still missing | The log says so. Label it in 3D Slicer if the AI joined it to a neighbour |
| Bumpy surface | `--smooth 1.5` |
| Fine detail or thin bone lost | `--smooth 0.5` |
| Neighbours fuse on the print bed | Facets touch when the STLs are loaded together: move them apart, or print each level alone |
| Tip of a facet has the neighbour's colour | An AI labelling error; no setting fixes it, so correct it in 3D Slicer |
| Stepped surface | A thinner-slice reconstruction (1 mm or less) |
| Wrong series picked | `--series` with an ID from the printed list |
| GPU not used | Read the first lines of the Progress tab, which say why. A plain `pip install` on Windows gives PyTorch without GPU support: run `pip uninstall torch torchvision`, then install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) |
| Slow without a GPU | `--fast` (rougher) |
| Out of memory | Fewer levels, or `--voxel 0.8` |

## Limits

- Expect errors with metal, fusion, severe deformity, tumour, fracture and transitional anatomy (L6, T13). Fix these by hand, for example in 3D Slicer.
- Coordinates are LPS (DICOM convention). Software that expects RAS needs X and Y negated together, never one alone, which would mirror the patient.
- Everything runs locally. TotalSegmentator's usage statistics, on by default, are switched off by this script. The internet is needed only to download the model.
- The outputs still come from a patient: use anonymised scans, with the approvals your institution requires.

## Credits

Cite TotalSegmentator (Wasserthal et al., Radiology: Artificial Intelligence, 2023) and nnU-Net (Isensee et al., Nature Methods, 2021). Only their openly licensed (Apache-2.0) tasks `total` and `vertebrae_body` are used. For the X-rays, cite gVirtualXray (Vidal et al.).

## Licence

GPL-3.0, see [LICENSE](LICENSE).
