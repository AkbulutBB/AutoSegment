#!/usr/bin/env python3
"""spine2stl: spine CT -> separately labelled, 3D-printable vertebrae.

    python spine2stl.py my_dicom_folder -o out --levels L1-L5
    python spine2stl.py scan.nii.gz     -o out --levels T12-S --fused
    python spine2stl.py scan.nii.gz     -o out --levels L1-S  --base slide
    python spine2stl.py my_dicom_folder -o out --levels L1-S  --pelvis --xray
    python spine2stl.py my_dicom_folder -o out --levels L1-L5 --dicom

Steps
  1. Load a DICOM folder or a NIfTI/NRRD file.
  2. Label the vertebrae with TotalSegmentator (runs locally, `total` task).
  3. Sharpen the edges: the AI mask says WHICH vertebra, the CT says WHERE bone ends.
  4. Write one watertight STL per vertebra, a label map, a 3D preview and a QC image.

FOR EDUCATION AND SIMULATION ONLY. Not a medical device. Not for diagnosis,
surgical planning or intraoperative use.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import locale
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

import stl2dicom
import stl2xray

LEVELS = ([f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)]
          + [f"L{i}" for i in range(1, 6)] + ["S"])
LABEL_ID = {name: i + 1 for i, name in enumerate(LEVELS)}  # C1=1 ... L5=24, S=25
TEMP_PREFIX = "_tmp_spine2stl_"
PELVIS_ID = {"Ilium_left": 26, "Ilium_right": 27}  # the patient's left and right
ALL_ID = {**LABEL_ID, **PELVIS_ID}
DISC_ID = 100
MIN_PIECE_ML = 0.5  # a detached piece smaller than this is a speck, not bone worth printing


class UserError(Exception):
    """A problem the user can fix; shown without a traceback."""


@dataclass
class Settings:
    threshold: float = 150.0   # HU above which a voxel counts as bone
    grow: float = 0.8          # mm the surface may move outwards from the AI mask
    core: float = 1.0          # mm the surface may move inwards from the AI mask
    voxel: float = 0.6         # mm, isotropic working resolution
    smooth: float = 1.0        # mm, Gaussian sigma applied before meshing
    refine: bool = True
    pelvis_front: float = 30.0  # mm of ilium kept in front of the sacroiliac joint
    pelvis_below: float = 10.0  # mm of ilium kept below the sacroiliac joint


@dataclass
class Base:
    """Support under the vertebral bodies; the spine lies on its front. Sizes in mm.

    slide: a straight T-shaped rail that slides into the slot of a training platform.
    board: a plate with four screw holes, for a wooden board. Its neck follows a sideways curve.
    """
    kind: str = "slide"
    slot_width: float = 76.0   # slide: inside the platform, left to right
    slot_height: float = 12.0  # slide
    clearance: float = 0.5     # slide: total play; the plate is this much smaller than the slot
    board_width: float = 74.0  # board: at least this wide
    board_thickness: float = 5.0
    hole: float = 4.5          # board: countersunk, for 4 mm screws
    neck: float = 45.0         # width of the part that rises to the spine
    gap: float = 2.0           # from the plate to the lowest bone; keeps the neck low
    overlap: float = 3.0       # how deep the neck reaches into the bone, to hold it

    @property
    def width(self) -> float:
        return self.slot_width - self.clearance if self.kind == "slide" else self.board_width

    @property
    def thickness(self) -> float:
        return self.slot_height - self.clearance if self.kind == "slide" else self.board_thickness

    def check(self) -> None:
        if min(self.width, self.thickness, self.neck, self.hole) <= 0 or min(
                self.clearance, self.gap) < 0:
            raise UserError("The base sizes must be above zero.")
        if self.neck > self.width:
            raise UserError("The neck of the base cannot be wider than its plate.")
        if self.kind == "board" and self.thickness < self.hole:
            raise UserError("The plate is too thin for countersunk screw holes of this size.")


def allow_any_path() -> None:
    """Let SimpleITK open Windows folders whose names have letters such as ğ, ş or ı."""
    if os.name == "nt":
        try:  # LC_CTYPE only: a full locale change could switch to decimal commas
            locale.setlocale(locale.LC_CTYPE, "en_US.UTF-8")
        except locale.Error:
            pass


# ------------------------------------------------------------------ input ---
def parse_levels(text: str) -> list[str]:
    """'L1-L5', 'T12-S', 'C1,C2,L4' or 'all' -> ordered list of level names."""
    if text.strip().lower() == "all":
        return list(LEVELS)

    def canonical(token: str) -> str:
        token = token.strip().upper()
        token = "S" if token in {"S", "S1", "SACRUM"} else token
        if token not in LABEL_ID:
            raise UserError(f"Unknown level '{token}'. Use C1-C7, T1-T12, L1-L5 or S.")
        return token

    chosen: set[str] = set()
    for part in text.split(","):
        ends = [canonical(t) for t in re.split(r"[-:]", part)]
        if len(ends) > 2:
            raise UserError(f"Cannot read the level range '{part}'.")
        a, b = sorted(LEVELS.index(e) for e in (ends[0], ends[-1]))
        chosen.update(LEVELS[a:b + 1])
    return [level for level in LEVELS if level in chosen]


def load_ct(path: Path, series_id: str | None = None) -> sitk.Image:
    """Read a CT from a DICOM folder (searched recursively) or an image file."""
    if not path.exists():
        raise UserError(f"Input not found: {path}")
    if path.is_file():
        image = sitk.ReadImage(str(path))
    else:
        image = _load_dicom(path, series_id)
    if image.GetDimension() != 3 or min(image.GetSize()) < 8:
        raise UserError(f"Need a 3D CT volume, got size {image.GetSize()}.")
    image = sitk.Cast(image, sitk.sitkFloat32)
    lowest = float(sitk.GetArrayViewFromImage(image).min())
    if lowest > -200:
        print(f"WARNING: the lowest value is {lowest:.0f}. A CT in Hounsfield units "
              "should contain air near -1000. Is this really a CT?")
    if max(image.GetSpacing()) > 2.0:
        print(f"WARNING: voxel spacing {tuple(round(s, 2) for s in image.GetSpacing())} mm "
              "is coarse. Prints will look stepped; 1 mm slices or thinner are best.")
    return image


def find_ct_series(folder: Path) -> list[dict]:
    """All CT series under a folder, largest first."""
    reader = sitk.ImageSeriesReader()
    found: dict[str, tuple[str, ...]] = {}
    sitk.ProcessObject.SetGlobalWarningDisplay(False)  # "no series" for parent folders
    for directory in [folder, *(p for p in folder.rglob("*") if p.is_dir())]:
        for sid in reader.GetGDCMSeriesIDs(str(directory)) or ():
            files = reader.GetGDCMSeriesFileNames(str(directory), sid)
            if len(files) > len(found.get(sid, ())):
                found[sid] = files
    sitk.ProcessObject.SetGlobalWarningDisplay(True)
    if not found:
        raise UserError(f"No DICOM series found in {folder}")

    def tag(sid: str, key: str) -> str:
        info = sitk.ImageFileReader()
        info.SetFileName(found[sid][0])
        info.ReadImageInformation()
        return info.GetMetaData(key).strip() if info.HasMetaDataKey(key) else ""

    ct = {sid: files for sid, files in found.items() if tag(sid, "0008|0060") == "CT"}
    if not ct:
        raise UserError("DICOM files were found, but none of them is a CT series.")
    series = [{"id": sid, "slices": len(files), "thickness": tag(sid, "0018|0050"),
               "description": tag(sid, "0008|103e"), "files": files}
              for sid, files in ct.items()]
    return sorted(series, key=lambda s: -s["slices"])


def _load_dicom(folder: Path, series_id: str | None) -> sitk.Image:
    series = find_ct_series(folder)
    print("CT series found (choose another with --series):")
    for s in series:
        print(f"  {s['slices']:5d} slices  {s['thickness'] or '?':>5} mm  "
              f"{s['description'] or '(no description)'}  {s['id']}")
    chosen = next((s for s in series if s["id"] == series_id), None) if series_id else series[0]
    if chosen is None:
        raise UserError(f"Series {series_id} is not in this folder.")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(chosen["files"])
    return reader.Execute()


# ----------------------------------------------------------- segmentation ---
def describe_device(device: str) -> str:
    """Say in plain words where the AI will run and, without a GPU, why."""
    import torch

    if device == "cpu":
        return "The AI runs on the CPU, as chosen."
    if device == "mps":
        if torch.backends.mps.is_available():
            return "The AI runs on the Apple GPU."
        raise UserError("The Apple GPU option works only on a Mac with Apple silicon.")
    if torch.cuda.is_available():
        return f"The AI runs on the GPU: {torch.cuda.get_device_name(0)}."
    if sys.platform == "darwin":
        why = "To use the GPU of an Apple silicon Mac, choose the Apple GPU (--device mps)."
    elif torch.version.cuda is None:
        why = ("The installed PyTorch has no support for NVIDIA GPUs (CPU-only build). If this "
               "computer has an NVIDIA GPU, run 'pip uninstall torch torchvision', then install "
               "the CUDA build from https://pytorch.org/get-started/locally/")
    else:
        why = ("PyTorch supports NVIDIA GPUs but cannot reach one. Update the NVIDIA driver and "
               "restart. AMD and Intel GPUs cannot be used.")
    return f"No usable GPU, so the AI runs on the CPU, which is slower. {why}"


def segment(ct: sitk.Image, levels: list[str], out: Path, *, fast: bool,
            device: str, discs: bool) -> sitk.Image:
    """Run TotalSegmentator and return a label map that uses LABEL_ID."""
    from totalsegmentator.config import set_config_key, setup_totalseg
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    # TotalSegmentator reports anonymous usage statistics by default. Turn it off.
    setup_totalseg()
    set_config_key("send_usage_stats", False)

    # Neighbours are segmented too, so touching facets are split in the right place.
    wanted: set[str] = set()
    levels = [v for v in levels if v in LABEL_ID]  # the hip bones come with the sacrum
    for level in levels:
        i = LEVELS.index(level)
        wanted.update(LEVELS[max(0, i - 1):i + 2])
    names: dict[str, int] = {}
    for level in LEVELS:
        if level not in wanted:
            continue
        if level == "S":
            names.update({"sacrum": LABEL_ID["S"], "vertebrae_S1": LABEL_ID["S"]})
        else:
            names[f"vertebrae_{level}"] = LABEL_ID[level]
    if "S" in levels:
        # Always labelled with the sacrum, because they stop it growing into the ilium.
        names.update({"hip_left": PELVIS_ID["Ilium_left"],
                      "hip_right": PELVIS_ID["Ilium_right"]})

    labels = np.zeros(ct.GetSize()[::-1], np.uint8)
    # The scan copy lives in a private folder that is removed even if the AI step fails.
    with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX, dir=out) as temp:
        ct_file = Path(temp) / "ct.nii.gz"
        sitk.WriteImage(ct, str(ct_file))

        def run(task: str, **kwargs) -> np.ndarray:
            raw = Path(temp) / f"{task}.nii.gz"
            totalsegmentator(ct_file, raw, ml=True, task=task, device=device,
                             quiet=True, **kwargs)
            image = sitk.ReadImage(str(raw))
            if image.GetSize() != ct.GetSize():
                raise RuntimeError("TotalSegmentator returned a different image grid.")
            return sitk.GetArrayFromImage(image)

        print("The AI is running. Without a GPU this can take 10 minutes or more, "
              "with few messages until it ends.")
        raw = run("total", roi_subset=list(names), fast=fast)
        for index, name in class_map["total"].items():
            if name in names:
                labels[raw == index] = names[name]
        if discs:
            raw = run("vertebrae_body")
            index = next(k for k, v in class_map["vertebrae_body"].items()
                         if v == "intervertebral_discs")
            labels[(raw == index) & (labels == 0)] = DISC_ID
    result = sitk.GetImageFromArray(labels)
    result.CopyInformation(ct)
    return result


# --------------------------------------------------------------- geometry ---
def make_grid(labels: sitk.Image, ids: list[int], voxel: float, margin: float) -> sitk.Image:
    """Isotropic, axis-aligned (LPS) grid enclosing the given labels."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(labels)
    corners = []
    for i in ids:
        x, y, z, sx, sy, sz = stats.GetBoundingBox(i)
        corners += [labels.TransformContinuousIndexToPhysicalPoint(
                        (x - .5 + a * sx, y - .5 + b * sy, z - .5 + c * sz))
                    for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    low = np.min(corners, axis=0) - margin
    high = np.max(corners, axis=0) + margin
    size = np.ceil((high - low) / voxel).astype(int) + 1
    grid = sitk.Image([int(s) for s in size], sitk.sitkUInt8)
    grid.SetOrigin([float(v) for v in low])
    grid.SetSpacing([voxel] * 3)
    return grid


def resample(image: sitk.Image, grid: sitk.Image, default: float) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.Resample(
        image, grid, sitk.Transform(), sitk.sitkLinear, default, sitk.sitkFloat32))


def binary(labels: sitk.Image, ids: list[int]) -> sitk.Image:
    array = np.isin(sitk.GetArrayViewFromImage(labels), ids).astype(np.float32)
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(labels)
    return image


def largest_component(mask: np.ndarray) -> np.ndarray:
    parts, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    return parts == sizes.argmax()


def sizeable_pieces(mask: np.ndarray, voxel: float) -> list[np.ndarray]:
    """The largest component, then every other one of at least MIN_PIECE_ML."""
    parts, n = ndi.label(mask)
    sizes = np.bincount(parts.ravel(), minlength=n + 1)
    sizes[0] = 0
    smallest = MIN_PIECE_ML * 1000 / voxel ** 3
    order = [int(i) for i in np.argsort(-sizes) if sizes[i] > 0]
    return [parts == i for rank, i in enumerate(order) if rank == 0 or sizes[i] >= smallest]


def close_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    """Morphological closing with a ball (radius in voxels), via distance maps."""
    pad = int(np.ceil(radius)) + 1
    padded = np.pad(mask, pad)
    dilated = ndi.distance_transform_edt(~padded) <= radius
    closed = ndi.distance_transform_edt(dilated) > radius
    return (closed | padded)[(slice(pad, -pad),) * 3]


def keep_posterior_ilium(labels: sitk.Image, cfg: Settings) -> tuple[sitk.Image, list[str]]:
    """Cut both hip bones to the part around the sacroiliac joint, with two flat cuts.

    One cut is coronal, in front of the joint, and one is axial, below it. The joint is where
    the hip bone lies within 6 mm of the sacrum. The line between the two joints sets what is
    sideways, so both sides are cut alike when the patient lies rotated or tilted in the
    scanner. Returns the label map and notes for the user.
    """
    array = sitk.GetArrayFromImage(labels)
    sacrum = array == LABEL_ID["S"]
    notes: list[str] = []
    if not sacrum.any():
        array[np.isin(array, list(PELVIS_ID.values()))] = 0
        notes.append("The ilium was left out, because the sacrum was not found.")
    else:
        # Position (z, y, x) -> mm in LPS; works for any orientation of the scan.
        to_mm = (np.array(labels.GetDirection()).reshape(3, 3) * labels.GetSpacing())[:, ::-1]
        spacing = labels.GetSpacing()[::-1]
        found = ndi.find_objects(sacrum.astype(np.uint8))[0]
        near = tuple(slice(max(0, a.start - 20), a.stop + 20) for a in found)
        close = ndi.distance_transform_edt(~sacrum[near], sampling=spacing) <= 6
        joints = {}
        for name, label in PELVIS_ID.items():
            joint = np.argwhere(close & (array[near] == label)) + [a.start for a in near]
            if len(joint) * np.prod(spacing) >= 1000:
                joints[label] = joint @ to_mm.T
            else:
                notes.append(f"{name}: no sacroiliac joint was found, so it was left out.")
        left = np.array([1.0, 0, 0])
        if len(joints) == 2:
            centres = [np.median(joint, axis=0) for joint in joints.values()]
            left = (centres[0] - centres[1]) / np.linalg.norm(centres[0] - centres[1])
        up = np.array([0, 0, 1.0]) - left[2] * left
        up /= np.linalg.norm(up)
        back = np.cross(up, left)
        for label in PELVIS_ID.values():
            hip = np.argwhere(array == label)
            array[array == label] = 0
            if label in joints:
                # Percentiles, so that a few stray voxels cannot move a cut.
                front = np.percentile(joints[label] @ back, 1) - cfg.pelvis_front
                low = np.percentile(joints[label] @ up, 1) - cfg.pelvis_below
                keep = hip[(hip @ (back @ to_mm) >= front) & (hip @ (up @ to_mm) >= low)]
                array[tuple(keep.T)] = label
    cut = sitk.GetImageFromArray(array)
    cut.CopyInformation(labels)
    return cut, notes


def repair_labels(ct: sitk.Image, labels: sitk.Image, levels: list[str],
                  cfg: Settings) -> tuple[sitk.Image, list[str]]:
    """Give stray pieces to the right vertebra. Returns the label map and notes for the user.

    The AI was trained mostly on intact vertebrae. In a pars defect it may leave the loose
    posterior arch unlabelled or give it to a neighbour. So, for a lumbar level without an arch
    in the midline, look for one where the next level suggests it should be. Other detached
    pieces go to the neighbour they are joined to, for example a mislabelled facet tip.
    """
    voxel = 0.8
    present = np.unique(sitk.GetArrayViewFromImage(labels)).tolist()
    ids = [i for i in LABEL_ID.values() if i in present]
    grid = make_grid(labels, ids, voxel, margin=15)
    lab = sitk.GetArrayFromImage(sitk.Resample(
        labels, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    bone = resample(ct, grid, -1000.0) > cfg.threshold
    smallest = MIN_PIECE_ML * 1000 / voxel ** 3
    z, y, x = np.ogrid[tuple(slice(0, n) for n in lab.shape)]

    main, stray = {}, {}   # level -> mask; level -> its detached pieces
    body, arch = {}, {}    # level -> centre (z, y, x) in the midline
    for i in ids:
        parts, n = ndi.label(lab == i)
        sizes = np.bincount(parts.ravel())
        sizes[0] = 0
        if not n:
            continue
        main[i] = parts == sizes.argmax()
        stray[i] = [parts == k for k in range(1, n + 1) if k != sizes.argmax()]
        middle = np.nonzero(main[i])[2].mean()
        slab, n = ndi.label(main[i] & (np.abs(x - middle) * voxel <= 4))
        if not n:
            continue
        sizes = np.bincount(slab.ravel())
        sizes[0] = 0
        body[i] = np.array(ndi.center_of_mass(slab == sizes.argmax()))
        behind = [np.array(ndi.center_of_mass(slab == k)) for k in range(1, n + 1)
                  if k != sizes.argmax() and sizes[k] * voxel ** 3 >= 200]
        behind = [c for c in behind if (c[1] - body[i][1]) * voxel > 15]  # +Y is posterior
        if behind:
            arch[i] = behind[0]

    change = np.zeros_like(lab)  # new label + 1; 0 = leave as it is
    notes: list[str] = []
    names = {v: k for k, v in LABEL_ID.items()}
    kept: list[np.ndarray] = []
    for i in body:
        guides = [j for j in arch if abs(j - i) <= 2]
        if i in arch or not names[i].startswith("L") or names[i] not in levels or not guides:
            continue
        guide = min(guides, key=lambda j: abs(j - i))
        expected = body[i] + arch[guide] - body[guide]
        near = ((z - expected[0]) ** 2 + (y - expected[1]) ** 2
                + (x - expected[2]) ** 2) * voxel ** 2 <= 35 ** 2

        def plausible(piece: np.ndarray) -> bool:
            if piece.sum() < smallest or not (piece & near).any():
                return False
            centre = np.array(ndi.center_of_mass(piece))
            return (np.linalg.norm(centre - expected) * voxel <= 25
                    and abs(centre[2] - body[i][2]) * voxel <= 12
                    and (centre[1] - body[i][1]) * voxel > 15)

        found = [p for p in stray[i] if plausible(p)]
        source = "labelled correctly by the AI"
        if not found:
            # Bone without a label, away from the thin rim around the labelled bone.
            clear = ndi.distance_transform_edt(lab == 0, sampling=voxel) > 1.2
            parts, n = ndi.label(bone & clear & near)
            sizes = np.bincount(parts.ravel())
            loose = [parts == k for k in range(1, n + 1) if sizes[k] >= smallest]
            others = [(p, f"labelled {names[j]} by the AI") for j in (i - 1, i + 1)
                      for p in stray.get(j, [])]
            options = [(p, s) for p, s in [(p, "not labelled by the AI") for p in loose] + others
                       if plausible(p)]
            if not options:
                notes.append(f"{names[i]}: no posterior arch was found in the midline. "
                             "Check for a pars defect, laminectomy or spina bifida.")
                continue
            piece, source = max(options, key=lambda o: o[0].sum())
            if source.startswith("not"):  # take back the rim, then fill the marrow
                rim = ndi.distance_transform_edt(~piece, sampling=voxel) <= 2.0
                piece = close_mask(piece | (rim & bone & (lab == 0)), 1.6 / voxel)
                piece = ndi.binary_fill_holes(piece) & (lab == 0)
            found = [piece]
        for piece in found:
            change[piece] = i + 1
            kept.append(piece)
        notes.append(f"{names[i]}: detached posterior arch found and kept "
                     f"({source}). Compare it with the CT.")

    for i, pieces in stray.items():
        for piece in pieces:
            if any((piece & k).any() for k in kept):
                continue
            shell = ndi.binary_dilation(piece) & ~piece
            touch = {j: int((shell & main[j]).sum()) for j in (i - 1, i + 1) if j in main}
            j = max(touch, key=touch.get, default=None)
            if j is not None and touch[j] >= 0.15 * shell.sum():
                change[piece] = j + 1
                if piece.sum() >= smallest:
                    notes.append(f"{names[j]}: took over a piece that the AI had labelled "
                                 f"{names[i]}. Compare it with the CT.")
    if not change.any():
        return labels, notes
    image = sitk.GetImageFromArray(change)
    image.CopyInformation(grid)
    moved = sitk.GetArrayFromImage(sitk.Resample(
        image, labels, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    array = sitk.GetArrayFromImage(labels)
    array[moved > 0] = moved[moved > 0] - 1
    repaired = sitk.GetImageFromArray(array)
    repaired.CopyInformation(labels)
    return repaired, notes


def extract_vertebra(ct: sitk.Image, labels: sitk.Image, label: int,
                     cfg: Settings) -> tuple[np.ndarray, sitk.Image]:
    """Sharpened binary mask of one vertebra, on its own isotropic grid."""
    grid = make_grid(labels, [label], cfg.voxel, margin=cfg.grow + 4 * cfg.voxel)
    own = resample(binary(labels, [label]), grid, 0.0) > 0.5
    if not own.any():
        return own, grid
    pieces = sizeable_pieces(own, cfg.voxel)
    own = np.logical_or.reduce(pieces)
    # Discs are not competitors: the CT threshold already separates them from bone.
    present = np.unique(sitk.GetArrayViewFromImage(labels))
    rivals = [int(i) for i in present if i not in (0, label, DISC_ID)]
    other = resample(binary(labels, rivals), grid, 0.0) > 0.5 if rivals else np.zeros_like(own)

    distance_own = ndi.distance_transform_edt(~own, sampling=cfg.voxel)
    mine = (distance_own < ndi.distance_transform_edt(~other, sampling=cfg.voxel)
            if other.any() else np.ones_like(own))
    mask = own
    if cfg.refine:
        hu = resample(ct, grid, -1000.0)
        depth = ndi.distance_transform_edt(own, sampling=cfg.voxel)
        mask = ((distance_own <= cfg.grow) & (hu > cfg.threshold)) | (depth > cfg.core)
    # Close pores, then fill sealed marrow cavities. The canal stays open.
    # Detached pieces are treated one by one, so the gap between them is not closed.
    mask &= mine
    result = np.zeros_like(own)
    nearest = (np.argmin([ndi.distance_transform_edt(~p) for p in pieces], axis=0)
               if len(pieces) > 1 else np.zeros(own.shape, int))
    for i in range(len(pieces)):
        zone = mine & (nearest == i)
        piece = ndi.binary_fill_holes(close_mask(mask & zone, 1.0 / cfg.voxel) & zone)
        result |= largest_component(piece)
    return np.logical_or.reduce(sizeable_pieces(result, cfg.voxel)), grid


def to_mesh(mask: np.ndarray, grid: sitk.Image, smooth: float) -> trimesh.Trimesh:
    """Watertight mesh in patient coordinates (mm, LPS)."""
    voxel = grid.GetSpacing()[0]
    pad = 4
    field = ndi.gaussian_filter(np.pad(mask, pad).astype(np.float32), smooth / voxel)
    vertices, faces, _, _ = marching_cubes(field, 0.5)
    vertices = (vertices[:, ::-1] - pad) * voxel + np.asarray(grid.GetOrigin())  # zyx -> xyz
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    with np.errstate(invalid="ignore", divide="ignore"):  # flat specks have no volume
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:  # drop specks, and inner cavities (their volume has the other sign)
            main = max(parts, key=lambda m: abs(m.volume))
            mesh = trimesh.util.concatenate([m for m in parts if m is main or (
                m.volume * main.volume > 0 and abs(m.volume) >= MIN_PIECE_ML * 1000)])
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def smoothed(mask: np.ndarray, sigma: float) -> np.ndarray:
    """The mask as it will be printed: to_mesh() draws its surface around the same field."""
    return ndi.gaussian_filter(mask.astype(np.float32), sigma) > 0.5


def paste(target: np.ndarray, target_grid: sitk.Image, mask: np.ndarray,
          grid: sitk.Image, value: int) -> None:
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(grid)
    moved = sitk.GetArrayFromImage(sitk.Resample(
        image, target_grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    target[(moved > 0) & (target == 0)] = value


# ---------------------------------------------------------------- outputs ---
def level_colour(level: str) -> tuple[float, float, float]:
    import colorsys
    i = ALL_ID[level] - 1
    return colorsys.hsv_to_rgb((i * 0.381966) % 1.0, 0.55, 0.95)


def write_qc(ct: sitk.Image, volume: np.ndarray, grid: sitk.Image,
             levels: list[str], path: Path) -> None:
    """CT slices with outlines: the quickest way to spot a bad result."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    hu = resample(ct, grid, -1000.0)
    x = int(np.median(np.nonzero(volume)[2]))
    y = int(np.median(np.nonzero(volume)[1]))
    spine = [v for v in levels if v in LABEL_ID] or levels
    middle = ALL_ID[spine[len(spine) // 2]]
    z = int(np.median(np.nonzero(volume == middle)[0]))
    views = [("Sagittal", hu[:, :, x], volume[:, :, x], "lower", ("A", "P")),
             ("Coronal", hu[:, y, :], volume[:, y, :], "lower", ("R", "L")),
             (f"Axial ({spine[len(spine) // 2]})", hu[z], volume[z], "upper", ("R", "L"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), facecolor="white")
    for ax, (title, image, lab, origin, sides) in zip(axes, views):
        ax.imshow(image, cmap="gray", vmin=-200, vmax=800, origin=origin)
        for level in levels:
            m = lab == ALL_ID[level]
            if m.any():
                ax.contour(m, [0.5], colors=[level_colour(level)], linewidths=1.3)
        for side, xpos, ha in zip(sides, (0.02, 0.98), ("left", "right")):
            ax.text(xpos, 0.5, side, transform=ax.transAxes, color="yellow", ha=ha)
        ax.set_title(title)
        ax.axis("off")
    fig.legend(handles=[Line2D([], [], color=level_colour(v), lw=3, label=v.replace("_", " "))
                        for v in levels],
               loc="lower center", ncol=min(len(levels), 13), frameon=False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def cut_by_scan_edge(labels: sitk.Image, label: int) -> bool:
    a = sitk.GetArrayViewFromImage(labels) == label
    return any(a.take(i, axis).any() for axis in range(3) for i in (0, -1))


def build(ct: sitk.Image, labels: sitk.Image, levels: list[str], out: Path,
          cfg: Settings, fused: bool = False, base: Base | None = None) -> dict:
    """Turn a CT and a label map into STL files plus the supporting outputs."""
    trimmed: list[str] = []
    if any(v in PELVIS_ID for v in levels):
        labels, trimmed = keep_posterior_ilium(labels, cfg)
    present = set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist())
    found = [v for v in levels if ALL_ID[v] in present]
    missing = [v for v in levels if v not in found]
    if missing:
        print(f"Not found in this scan: {', '.join(missing)}")
    if not found:
        raise UserError("None of the requested levels were found in this scan.")

    labels, notes = repair_labels(ct, labels, found, cfg)
    notes = trimmed + notes
    for note in notes:
        print(f"NOTE: {note}")
    ids = [ALL_ID[v] for v in found]
    full_grid = make_grid(labels, ids, cfg.voxel, margin=cfg.grow + 5)
    volume = np.zeros(full_grid.GetSize()[::-1], np.uint8)
    printed = np.zeros_like(volume)  # smoothed like the STLs, so the QC shows the real surface
    scene = trimesh.Scene()
    report: dict = {"settings": vars(cfg), "coordinates": "LPS, mm",
                    "missing": missing, "notes": notes, "vertebrae": {}}
    done: list[str] = []
    for level in found:
        mask, grid = extract_vertebra(ct, labels, ALL_ID[level], cfg)
        if mask.sum() * cfg.voxel ** 3 < 500:  # < 0.5 mL: a sliver, not a vertebra
            print(f"  {level}: only a fragment is visible, skipped")
            report["missing"].append(level)
            continue
        mesh = to_mesh(mask, grid, cfg.smooth)
        mesh.export(out / f"{level}.stl")
        paste(volume, full_grid, mask, grid, ALL_ID[level])
        paste(printed, full_grid, smoothed(mask, cfg.smooth / cfg.voxel), grid, ALL_ID[level])
        cut = cut_by_scan_edge(labels, ALL_ID[level])
        pieces = mesh.body_count
        report["vertebrae"][level] = {
            "pieces": pieces,
            "label": ALL_ID[level], "volume_ml": round(mesh.volume / 1000, 1),
            "size_mm_LR_AP_SI": [round(float(v), 1) for v in mesh.extents],
            "centroid_mm": [round(float(v), 2) for v in mesh.center_mass],
            "faces": len(mesh.faces), "watertight": bool(mesh.is_watertight),
            "cut_by_scan_edge": cut}
        print(f"  {level}: {mesh.volume / 1000:5.1f} mL, "
              f"{'watertight' if mesh.is_watertight else 'NOT WATERTIGHT, repair in your slicer'}"
              f"{f', IN {pieces} SEPARATE PIECES' if pieces > 1 else ''}"
              f"{', INCOMPLETE (cut by the edge of the scan)' if cut else ''}")
        preview = mesh.copy()
        preview.visual = trimesh.visual.ColorVisuals(
            preview, face_colors=[int(c * 255) for c in level_colour(level)] + [255])
        scene.add_geometry(preview, node_name=level, geom_name=level)
        done.append(level)
    if not done:
        raise UserError("Only fragments of the requested levels are visible.")

    if fused or base:
        solid = fuse(labels, volume, full_grid, cfg)
        report["fused_pieces_dropped"] = write_fused(solid, full_grid, out, cfg)
        if base:
            rail, report["base"] = write_base(solid, volume, full_grid, out, cfg, base)
            rail.visual = trimesh.visual.ColorVisuals(rail, face_colors=[170, 170, 170, 255])
            scene.add_geometry(rail, node_name="base", geom_name="base")

    label_image = sitk.GetImageFromArray(volume)
    label_image.CopyInformation(full_grid)
    sitk.WriteImage(label_image, str(out / "labels.nii.gz"), useCompression=True)
    write_qc(ct, printed, full_grid, done, out / "qc.png")
    # GLB viewers expect Y up: patient superior (+Z) becomes +Y.
    scene.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    scene.export(out / "preview.glb")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def fuse(labels: sitk.Image, volume: np.ndarray, grid: sitk.Image, cfg: Settings) -> np.ndarray:
    """The vertebrae joined through the discs, as one mask."""
    bone = volume > 0
    disc = resample(binary(labels, [DISC_ID]), grid, 0.0) > 0.5
    # Let discs overlap the endplates by ~1.5 mm, and keep only discs that join two levels.
    disc = ndi.distance_transform_edt(~disc, sampling=cfg.voxel) <= 1.5 if disc.any() else disc
    parts, n = ndi.label(disc)
    keep = [i for i in range(1, n + 1)
            if len(set(np.unique(volume[parts == i]).tolist()) - {0}) >= 2]
    joined = np.isin(parts, keep)
    for label in PELVIS_ID.values():  # the sacroiliac joint is a thin gap: bridge it
        ilium, sacrum = volume == label, volume == LABEL_ID["S"]
        if ilium.any() and sacrum.any():
            joined |= ((ndi.distance_transform_edt(~ilium, sampling=cfg.voxel) <= 3)
                       & (ndi.distance_transform_edt(~sacrum, sampling=cfg.voxel) <= 3))
    parts = ndi.label(bone | joined)[0]  # a bridge can leave specks that touch no bone
    return ndi.binary_fill_holes(np.isin(parts, np.unique(parts[bone])))


def write_fused(solid: np.ndarray, grid: sitk.Image, out: Path, cfg: Settings) -> int:
    """One-piece print. Returns the number of pieces dropped."""
    pieces = ndi.label(solid)[1]
    if pieces > 1:
        print(f"WARNING: fused model is in {pieces} pieces; only the largest was saved.")
    mesh = to_mesh(largest_component(solid), grid, cfg.smooth)
    mesh.export(out / "spine_fused.stl")
    print(f"  fused: {mesh.volume / 1000:.1f} mL, "
          f"{'watertight' if mesh.is_watertight else 'NOT WATERTIGHT, repair in your slicer'}")
    return pieces - 1


# ------------------------------------------------------------------- base ---
def body_centres(levels: dict[int, np.ndarray]) -> np.ndarray:
    """Points in the midline, sorted along the spine: one per vertebral body, three in the sacrum.

    Of a vertebra only the front 15 mm counts, because the spinous process swings away from the
    body in scoliosis. The sacrum counts whole: it is symmetric, but its front is not flat.
    """
    centres = []
    for label, points in levels.items():
        if label == LABEL_ID["S"]:
            edges = np.linspace(points[:, 0].min(), points[:, 0].max(), 4)[1:-1]
            zone = np.digitize(points[:, 0], edges)
            centres += [points[zone == i].mean(axis=0) for i in range(3) if (zone == i).any()]
        else:
            centres.append(points[points[:, 2] <= points[:, 2].min() + 15].mean(axis=0))
    return np.array(sorted(centres, key=lambda c: c[0]))


def front_profile(levels: dict[int, np.ndarray], midline: np.ndarray,
                  half: float) -> tuple[np.ndarray, np.ndarray]:
    """Height of the front of the vertebral bodies in 1 mm steps along the base.

    Points are (along, across, up), and midline holds such points on the middle of the neck.
    Within a level the front is followed from its lowest point until it rises steeply, which is
    where the body ends and the pedicles, facets or a loose arch begin. The base must never
    reach those.
    """
    start = min(p[:, 0].min() for p in levels.values())
    count = int(max(p[:, 0].max() for p in levels.values()) - start) + 1
    front = np.full(count, np.inf)
    for points in levels.values():
        middle = np.interp(points[:, 0], midline[:, 0], midline[:, 1])
        points = points[np.abs(points[:, 1] - middle) <= half]
        low = np.full(count, np.inf)
        np.minimum.at(low, (points[:, 0] - start).astype(int), points[:, 2])
        if not np.isfinite(low).any():
            continue
        lowest = int(low.argmin())
        for step in (1, -1):
            i = lowest
            while 0 <= i < count and np.isfinite(low[i]):
                if (i - lowest) * step >= 2 and abs(low[i] - low[i - 2 * step]) > 4:  # over 2:1
                    break
                front[i] = min(front[i], low[i])
                i += step
    known = np.flatnonzero(np.isfinite(front))
    if not len(known):
        raise UserError("The base cannot reach the vertebral bodies. Try a wider neck.")
    columns = np.arange(known[0], known[-1] + 1)
    return start + columns + 0.5, np.interp(columns, known, front[known])


def base_frame(levels: dict[int, np.ndarray], half: float) -> np.ndarray:
    """Rotation from LPS to the base. Rows: along (cranial), across (left), up (posterior).

    Seen from the side, the base takes the tilt that leaves the least space under the spine,
    so the neck is as low as possible.
    """
    along = np.array([0.0, 0.0, 1.0])
    slopes = np.tan(np.radians(np.arange(-45, 45.1, 0.25)))
    for _ in range(3):  # each round starts from the frame that the last one improved
        for sideways in (True, False):
            along /= np.linalg.norm(along)
            up = np.array([0.0, 1.0, 0.0]) - along[1] * along
            up /= np.linalg.norm(up)
            turn = np.array([along, np.cross(up, along), up])  # right-handed: never a mirror
            turned = {i: p @ turn.T for i, p in levels.items()}
            centres = body_centres(turned)
            if sideways:
                if len(centres) > 1:
                    along = along + np.polyfit(centres[:, 0], centres[:, 1], 1)[0] * turn[1]
                continue
            x, front = front_profile(turned, centres, half)
            x = x - x.mean()
            along = along + slopes[np.argmax([(front - s * x).min() for s in slopes])] * up
    return turn


def screw_positions(bone: np.ndarray, length: float, inner: tuple[float, float],
                    base: Base) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Sides of the plate and the four hole centres (along, across), clear of bone from above.

    Each side of the plate moves out from its inner limit, and its two holes move in from the
    corners, until a screwdriver can reach them. A narrow plate and holes near the corners are
    both preferred.
    """
    edge = base.hole + 4  # leaves 4 mm of plate around the countersink
    if length < 4 * edge:
        raise UserError("This piece is too short for four screw holes. Choose more vertebrae.")
    inwards = np.arange(0, min(30, length / 5) + 1, 1.0)
    sides, holes = [], []
    for limit, direction in zip(inner, (-1, 1)):
        best = None
        for wider in np.arange(0, 150, 2.0):
            if best and wider >= best[0]:
                break
            y = limit + direction * (wider - edge)
            near = bone[np.abs(bone[:, 1] - y) <= 5]  # 10 mm wide space for the driver
            pair = []
            for corner, step in ((edge, 1), (length - edge, -1)):
                clear = [v for v in inwards if not (
                    np.hypot(near[:, 0] - corner - step * v, near[:, 1] - y) <= 5).any()]
                if clear:
                    pair.append((float(corner + step * clear[0]), float(y), clear[0]))
            if len(pair) == 2:
                cost = wider + max(p[2] for p in pair) / 2
                if best is None or cost < best[0]:
                    best = (cost, limit + direction * wider, pair)
        if best is None:
            raise UserError("No place was found for the screw holes.")
        sides.append(float(best[1]))
        holes += [p[:2] for p in best[2]]
    return (sides[0], sides[1]), holes


def write_base(solid: np.ndarray, volume: np.ndarray, grid: sitk.Image, out: Path,
               cfg: Settings, base: Base) -> tuple[trimesh.Trimesh, dict]:
    """Fused spine on a base, lying flat on z = 0. Returns the base alone in LPS, and a report."""
    import manifold3d as m3

    def to_manifold(mesh: trimesh.Trimesh) -> m3.Manifold:
        body = m3.Manifold(m3.Mesh(np.asarray(mesh.vertices, np.float32),
                                   np.asarray(mesh.faces, np.uint32)))
        if body.status() != m3.Error.NoError:
            raise UserError("The fused spine has surface errors, so the base cannot be joined. "
                            "Try a slightly different Smoothing or Detail.")
        return body

    def to_trimesh(body: m3.Manifold) -> trimesh.Trimesh:
        mesh = body.to_mesh()
        return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=True)

    def prism(outline: list, depth: float) -> m3.Manifold:  # outline runs counterclockwise
        return m3.CrossSection([np.array(outline)]).extrude(depth)

    origin = np.asarray(grid.GetOrigin())
    levels = {int(i): np.argwhere(volume == i)[:, ::-1] * cfg.voxel + origin
              for i in np.unique(volume[volume > 0])
              if i not in PELVIS_ID.values()}  # the ilium must not steer the base
    turn = base_frame(levels, base.neck / 2)

    # Every sizeable piece takes part: the base also holds vertebrae that no disc joins.
    spine = to_mesh(np.logical_or.reduce(sizeable_pieces(solid, cfg.voxel)), grid, cfg.smooth)
    turned = spine.vertices @ turn.T
    centres = body_centres({i: p @ turn.T for i, p in levels.items()})
    middle = (centres[:, 1].min() + centres[:, 1].max()) / 2
    shift = np.array([-turned[:, 0].min(), -middle,
                      base.thickness + base.gap - turned[:, 2].min()])
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = turn, shift
    spine.apply_transform(move)
    levels = {i: p @ turn.T + shift for i, p in levels.items()}
    length = float(spine.vertices[:, 0].max())
    centres += shift

    along = np.arange(0.0, length + 1)
    across = np.zeros_like(along)
    sway = float(np.abs(centres[:, 1]).max())
    if base.kind == "board":
        across = ndi.gaussian_filter1d(
            np.interp(along, centres[:, 0], centres[:, 1]), 8, mode="nearest")
    elif sway > base.neck / 4:
        print(f"NOTE: the spine curves up to {sway:.0f} mm to the side of this straight rail. "
              "Check that it is held well, or use the screw-on base, which follows the curve.")
    x, front = front_profile(levels, np.column_stack([along, across]), base.neck / 2)
    top = ndi.gaussian_filter1d(front, 1.5, mode="nearest") + base.overlap

    # Neck: its outline from the side, cut to its outline from above.
    low = base.thickness / 2
    reach = 2 * (sway + base.neck)
    side = prism([(x[0], low), (x[-1], low), *zip(x[::-1], top[::-1])], reach)
    side = side.rotate([90, 0, 0]).translate([0, reach / 2, 0])
    above = prism([*zip(along, across - base.neck / 2),
                   *zip(along[::-1], across[::-1] + base.neck / 2)], float(top.max()) + 1)
    sides, holes = (-base.width / 2, base.width / 2), []
    if base.kind == "board":
        sides = (min(sides[0], float(across.min()) - base.neck / 2),
                 max(sides[1], float(across.max()) + base.neck / 2))
        sides, holes = screw_positions(spine.vertices, length, sides, base)
    width = sides[1] - sides[0]
    support = (side ^ above) + m3.Manifold.cube([length, width, base.thickness]).translate(
        [0, sides[0], 0])
    radius = base.hole / 2
    for at in holes:  # 90 degree countersink, so the heads end up level with the plate
        support -= m3.Manifold.cylinder(base.thickness + 2, radius, radius, 64).translate(
            [*at, -1])
        support -= m3.Manifold.cylinder(radius + 0.2, radius, 2 * radius + 0.2, 64).translate(
            [*at, base.thickness - radius])

    parts = (to_manifold(spine) + support).decompose()
    joined = next(b for b in parts if b.bounding_box()[2] < low)  # the part with the plate
    model = to_trimesh(joined)
    file = out / f"spine_{base.kind}_base.stl"
    model.export(file)

    # Anything that touches neither the base nor its neighbours, such as a loose arch.
    loose = [to_trimesh(b) for b in parts
             if b is not joined and b.volume() >= MIN_PIECE_ML * 1000]
    back = np.linalg.inv(move)
    names = {v: k for k, v in ALL_ID.items()}
    owners = []
    for part in loose:
        at = trimesh.transform_points(part.vertices, back)
        index = np.rint((at - origin) / cfg.voxel).astype(int)[:, ::-1]
        found = volume[tuple(np.clip(index, 0, np.array(volume.shape) - 1).T)]
        owners.append(names.get(int(np.bincount(found[found > 0], minlength=1).argmax()), "?"))
    loose_file = out / f"spine_{base.kind}_base_loose_parts.stl"
    loose_file.unlink(missing_ok=True)  # may be left from an earlier run
    if loose:
        trimesh.util.concatenate(loose).export(loose_file)
        print(f"NOTE: {', '.join(dict.fromkeys(owners))}: a part touches neither the base nor "
              f"its neighbours, for example a loose arch. It is saved in {loose_file.name}.")

    alone = to_trimesh(support)
    alone.apply_transform(back)
    alone.export(out / "base.stl")
    plate = [round(length, 1), round(width, 1), base.thickness]
    print(f"  {file.name}: plate {plate[0]:.0f} x {plate[1]:g} x {plate[2]:g} mm, neck "
          f"{base.neck:g} mm wide and up to {top.max() - base.thickness:.0f} mm high, "
          f"{'watertight' if model.is_watertight else 'NOT WATERTIGHT, repair in your slicer'}")
    print(f"  It is {' x '.join(f'{v:.0f}' for v in model.extents)} mm in all. "
          "Check that this fits your printer.")
    return alone, {
        **vars(base), "file": file.name, "plate_mm": plate,
        "screw_holes_mm": [[round(v, 1) for v in at] for at in holes],
        "neck_height_max": round(float(top.max() - base.thickness), 1),
        "sideways_curve_mm": round(sway, 1),
        "model_size_mm": [round(float(v), 1) for v in model.extents],
        "watertight": bool(model.is_watertight), "loose_parts": owners,
        "lps_to_model": move.round(6).tolist()}


# -------------------------------------------------------------------- CLI ---
def main(argv: list[str] | None = None) -> int:
    d, b = Settings(), Base()
    p = argparse.ArgumentParser(
        description="Spine CT to 3D-printable vertebrae. Education only, not for clinical use.")
    p.add_argument("input", type=Path, help="DICOM folder, or .nii.gz / .nrrd file")
    p.add_argument("-o", "--output", type=Path, help="folder for the results")
    p.add_argument("--levels", default="L1-L5", help="e.g. L1-L5, T12-S, C1,C2, all")
    p.add_argument("--pelvis", action="store_true",
                   help="add the posterior ilium of both sides, and the sacrum")
    p.add_argument("--pelvis-front", type=float, default=d.pelvis_front,
                   help="ilium kept in front of the sacroiliac joint, mm [%(default)s]")
    p.add_argument("--pelvis-below", type=float, default=d.pelvis_below,
                   help="ilium kept below the sacroiliac joint, mm [%(default)s]")
    p.add_argument("--fused", action="store_true", help="also save one piece joined by discs")
    p.add_argument("--base", choices=("slide", "board"),
                   help="also save the fused piece on a base: 'slide' fits the slot of a training "
                        "platform, 'board' has four screw holes")
    p.add_argument("--slot-width", type=float, default=b.slot_width,
                   help="slide: slot of the platform, mm [%(default)s]")
    p.add_argument("--slot-height", type=float, default=b.slot_height,
                   help="slide: slot of the platform, mm [%(default)s]")
    p.add_argument("--slot-clearance", type=float, default=b.clearance,
                   help="slide: how much smaller the plate is than the slot, mm [%(default)s]")
    p.add_argument("--board-width", type=float, default=b.board_width,
                   help="board: smallest plate width, mm [%(default)s]")
    p.add_argument("--board-thickness", type=float, default=b.board_thickness,
                   help="board: plate, mm [%(default)s]")
    p.add_argument("--board-hole", type=float, default=b.hole,
                   help="board: diameter of the screw holes, mm [%(default)s]")
    p.add_argument("--base-neck", type=float, default=b.neck,
                   help="width of the part that meets the spine, mm [%(default)s]")
    p.add_argument("--base-gap", type=float, default=b.gap,
                   help="plate to lowest bone, mm [%(default)s]")
    p.add_argument("--dicom", action="store_true",
                   help="also save a synthetic CT made from the models, as DICOM slices that "
                        "line up with them (see stl2dicom.py)")
    p.add_argument("--xray", action="store_true",
                   help="also save simulated AP and lateral X-rays of the models; with "
                        "'--base slide' also the files for FluoroSim (see stl2xray.py)")
    p.add_argument("--fast", action="store_true", help="3 mm AI model: quicker, rougher")
    p.add_argument("--device", default="gpu", help="gpu (falls back to cpu), cpu or mps")
    p.add_argument("--series", help="DICOM SeriesInstanceUID to use")
    p.add_argument("--list-series", action="store_true",
                   help="print the CT series in a DICOM folder as JSON and stop")
    p.add_argument("--reuse", action="store_true",
                   help="reuse the AI result in the output folder (to try other settings)")
    p.add_argument("--threshold", type=float, default=d.threshold, help="bone HU [%(default)s]")
    p.add_argument("--grow", type=float, default=d.grow, help="max outward mm [%(default)s]")
    p.add_argument("--voxel", type=float, default=d.voxel, help="detail in mm [%(default)s]")
    p.add_argument("--smooth", type=float, default=d.smooth, help="smoothing mm [%(default)s]")
    p.add_argument("--no-refine", action="store_true", help="use the raw AI mask")
    a = p.parse_args(argv)
    allow_any_path()
    if a.output is None and not a.list_series:
        p.error("the following arguments are required: -o/--output")
    try:
        if a.list_series:
            if not a.input.is_dir():
                raise UserError(f"Not a folder: {a.input}")
            print(json.dumps([{k: v for k, v in s.items() if k != "files"}
                              for s in find_ct_series(a.input)]))
            return 0
        if not 0.2 <= a.voxel <= 3:
            raise UserError("--voxel must be between 0.2 and 3 mm.")
        if min(a.pelvis_front, a.pelvis_below) < 0:
            raise UserError("--pelvis-front and --pelvis-below cannot be negative.")
        if a.xray:
            try:
                stl2xray.load_renderer()  # say so before the slow AI step
            except stl2dicom.ModelError as error:
                raise UserError(str(error)) from None
        if a.grow < 0 or a.smooth < 0:
            raise UserError("--grow and --smooth cannot be negative.")
        base = None
        if a.base:
            if importlib.util.find_spec("manifold3d") is None:  # say so before the slow AI step
                raise UserError("The base needs one more package. Run: pip install manifold3d")
            base = Base(a.base, a.slot_width, a.slot_height, a.slot_clearance, a.board_width,
                        a.board_thickness, a.board_hole, a.base_neck, a.base_gap)
            base.check()
        fused = a.fused or base is not None  # the base carries the fused spine
        levels = parse_levels(a.levels)
        if a.pelvis:
            levels = [v for v in levels if v != "S"] + ["S", *PELVIS_ID]
        cfg = Settings(threshold=a.threshold, grow=a.grow, voxel=a.voxel,
                       smooth=a.smooth, refine=not a.no_refine,
                       pelvis_front=a.pelvis_front, pelvis_below=a.pelvis_below)
        ct = load_ct(a.input, a.series)
        a.output.mkdir(parents=True, exist_ok=True)
        saved = a.output / "ai_labels.nii.gz"
        if a.reuse:
            if not saved.exists():
                raise UserError(f"--reuse needs {saved}; run once without it first.")
            labels = sitk.ReadImage(str(saved))
            same = (labels.GetSize() == ct.GetSize()
                    and np.allclose(labels.GetOrigin(), ct.GetOrigin(), atol=1e-2)
                    and np.allclose(labels.GetSpacing(), ct.GetSpacing(), atol=1e-3))
            if not same:
                raise UserError("The saved AI result belongs to a different scan.")
            if a.pelvis and not np.isin(sitk.GetArrayViewFromImage(labels),
                                        list(PELVIS_ID.values())).any():
                raise UserError("The saved AI result has no ilium, which the pelvis needs. "
                                "Run once without reusing it.")
            if fused and not (sitk.GetArrayViewFromImage(labels) == DISC_ID).any():
                raise UserError("The saved AI result has no discs, which the fused piece "
                                "and the base need. Run once without reusing it.")
        else:
            print(describe_device(a.device))
            print("Labelling vertebrae (the first run downloads the AI model)...")
            labels = segment(ct, levels, a.output, fast=a.fast, device=a.device, discs=fused)
            sitk.WriteImage(labels, str(saved), useCompression=True)
        print("Building models...")
        report = build(ct, labels, levels, a.output, cfg, fused=fused, base=base)
        if a.dicom:
            models = [a.output / f"{level}.stl" for level in report["vertebrae"]]
            try:
                stl2dicom.convert(models, a.output / "synthetic_ct",
                                  stl2dicom.Phantom(voxel=a.voxel))
            except stl2dicom.ModelError as error:
                raise UserError(f"The models are ready, but not the synthetic CT. {error}") from None
        if a.xray:
            try:
                stl2xray.convert(a.output.resolve(), [], a.output.resolve() / "xray",
                                 stl2xray.Beam())
            except stl2dicom.ModelError as error:
                raise UserError(f"The models are ready, but not the X-rays. {error}") from None
    except UserError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Done. Check {a.output / 'qc.png'} before you print.")
    return 0


if __name__ == "__main__":  # required on Windows, where workers re-import this file
    sys.exit(main())
