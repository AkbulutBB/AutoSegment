#!/usr/bin/env python3
"""stl2dicom: STL models -> a synthetic CT, saved as a DICOM slice series.

    python stl2dicom.py results_folder       -o synthetic_ct
    python stl2dicom.py L4.stl L5.stl S.stl  -o synthetic_ct

The slices share the coordinates of the STL files (mm, LPS), so both line up in any
viewer that reads them as such. The result is a clean phantom, not the original scan: an
STL holds only a surface, so all densities are invented here. Each slice is marked as
synthetic, and no names of files or patients are copied into it.

FOR EDUCATION AND SIMULATION ONLY. Not a medical device. Not for diagnosis,
surgical planning or intraoperative use.
"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as ndi

AIR = -1000.0
PREFIX = "SYNTHETIC_"      # of the slice files; only these are replaced on a second run
SUBROWS = 3                # sample rows per voxel in Y and in Z; X is exact
MAX_VOXELS = 600_000_000   # about 1.2 GB of DICOM files
LEVEL_NAME = re.compile(r"C[1-7]|T[1-9]|T1[0-2]|L[1-5]|S|Ilium_left|Ilium_right")


class ModelError(Exception):
    """A problem the user can fix; shown without a traceback."""


@dataclass
class Phantom:
    voxel: float = 0.6         # mm, pixel size and slice distance
    cortical: float = 800.0    # HU of the outer shell of the bone
    cancellous: float = 200.0  # HU inside the shell
    tissue: float = 40.0       # HU around the bone
    shell: float = 1.5         # mm, thickness of the cortical shell
    noise: float = 10.0        # HU, standard deviation
    margin: float = 10.0       # mm of soft tissue around the models

    def check(self) -> None:
        if not 0.2 <= self.voxel <= 3:
            raise ModelError("The voxel size must be between 0.2 and 3 mm.")
        if min(self.shell, self.noise, self.margin) < 0:
            raise ModelError("The shell, noise and margin cannot be negative.")
        if not all(-1000 <= v <= 3000 for v in (self.cortical, self.cancellous, self.tissue)):
            raise ModelError("HU values must be between -1000 and 3000.")


# ------------------------------------------------------------------ input ---
def find_models(inputs: list[Path]) -> list[Path]:
    """STL files from files and folders.

    A folder with L1.stl etc. gives only the vertebrae and the pelvis, because it may also hold
    the fused spine and models on a base, which repeat them.
    """
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            inside = sorted(p for p in path.iterdir() if p.suffix.lower() == ".stl")
            files += [p for p in inside if LEVEL_NAME.fullmatch(p.stem)] or inside
        elif path.is_file() and path.suffix.lower() == ".stl":
            files.append(path)
        else:
            raise ModelError(f"Not an STL file or a folder: {path}")
    if not files:
        raise ModelError("No STL files were found.")
    def order(path: Path) -> tuple:  # C, T, L, S happen not to be alphabetical
        name = path.stem
        if not LEVEL_NAME.fullmatch(name):
            return (1, 0, 0)
        return (0, "CTLSI".index(name[0]), 0 if name[0] in "SI" else int(name[1:]))
    return sorted(dict.fromkeys(files), key=order)


def load_model(path: Path, ras: bool = False) -> trimesh.Trimesh:
    try:
        mesh = trimesh.load(path, file_type="stl", force="mesh")
    except Exception as error:  # trimesh raises many kinds for a damaged file
        raise ModelError(f"Cannot read {path.name}: {error}") from None
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ModelError(f"{path.name} holds no usable surface.")
    if ras:
        mesh.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    return mesh


# ----------------------------------------------------------------- voxels ---
def crossings(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where lines along X, at whole numbers of Y and Z, pass through triangles (n, 3, xyz).

    Returns Y, Z, X and the direction (+1 or -1) of each crossing.
    """
    low = np.ceil(triangles[:, :, 1:].min(axis=1)).astype(np.int64)
    high = np.floor(triangles[:, :, 1:].max(axis=1)).astype(np.int64)
    size = np.maximum(high - low + 1, 0)
    count = size[:, 0] * size[:, 1]
    owner = np.repeat(np.arange(len(triangles)), count)
    step = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    y = low[owner, 0] + step % np.maximum(size[owner, 0], 1)
    z = low[owner, 1] + step // np.maximum(size[owner, 0], 1)

    weights = []
    for i in range(3):  # signed area opposite each corner
        a, b = triangles[:, (i + 1) % 3, 1:], triangles[:, (i + 2) % 3, 1:]
        # Both triangles at an edge must round alike, so always walk it in the same direction.
        swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        start = np.where(swap[:, None], b, a)
        along = np.where(swap[:, None], a, b) - start
        area = (along[owner, 0] * (z - start[owner, 1]) - along[owner, 1] * (y - start[owner, 0]))
        weights.append(np.where(swap[owner], -area, area))
    w = np.stack(weights)
    hit = (w > 0).all(axis=0) | (w < 0).all(axis=0)
    w, owner = w[:, hit], owner[hit]
    x = (w * triangles[owner, :, 0].T).sum(axis=0) / w.sum(axis=0)
    return y[hit], z[hit], x, np.sign(w[0])


def coverage(mesh: trimesh.Trimesh, corner: np.ndarray, voxel: float,
             name: str) -> tuple[np.ndarray, np.ndarray]:
    """How much of each voxel lies inside the mesh, 0 to 1. Returns (z, y, x) and its offset.

    Part-filled voxels put the surface where the STL has it, more finely than the voxel size.
    """
    points = (np.asarray(mesh.triangles, np.float64) - corner) / voxel
    offset = np.floor(points.min(axis=(0, 1))).astype(int) - 1
    size = np.ceil(points.max(axis=(0, 1))).astype(int) + 1 - offset
    points -= offset
    # Rows sit at the centres of the sub-voxels. The tiny shift keeps them off the corners
    # and edges of models with round coordinates.
    points[:, :, 1:] = points[:, :, 1:] * SUBROWS - 0.5 + (1.2345e-5, 2.3456e-5)

    nx, ny, nz = (int(v) for v in size)
    rows = ny * SUBROWS * nz * SUBROWS
    parts = [crossings(points[i:i + 200_000]) for i in range(0, len(points), 200_000)]
    y, z, x, sign = (np.concatenate(v) for v in zip(*parts))
    row = z * ny * SUBROWS + y
    # A line that enters a closed surface also leaves it.
    leaking = np.bincount(row, sign, rows) != 0
    if leaking.sum() > 0.001 * len(np.unique(row)):
        raise ModelError(f"{name} has holes in its surface, so its inside is unknown. "
                         "Repair it in your slicer or in Meshmixer, then try again.")
    good = ~leaking[row]
    y, z, x, sign = y[good], z[good], x[good], sign[good]

    cell = np.floor(x).astype(np.int64)
    first = ((z // SUBROWS) * ny + y // SUBROWS) * (nx + 1) + cell
    part = x - cell
    change = (np.bincount(first, sign * (1 - part), nz * ny * (nx + 1))
              + np.bincount(first + 1, sign * part, nz * ny * (nx + 1)))
    filled = np.cumsum(change.reshape(nz, ny, nx + 1), axis=2)[:, :, :-1] / SUBROWS ** 2
    # abs: some programs write the triangles inside out
    return np.clip(np.abs(filled), 0, 1).astype(np.float32), offset


def make_ct(meshes: dict[str, trimesh.Trimesh], cfg: Phantom) -> tuple[np.ndarray, np.ndarray]:
    """HU volume (z, y, x) and the position of the centre of its first voxel."""
    cfg.check()
    low = np.min([m.bounds[0] for m in meshes.values()], axis=0)
    high = np.max([m.bounds[1] for m in meshes.values()], axis=0)
    if (high - low).max() < 10:
        print(f"WARNING: the whole model is only {(high - low).max():.2g} mm long. "
              "STL files have no units; they are read as millimetres.")
    # An elliptical body in air, wide enough for the corners of the box around the models.
    half = (high - low)[:2] / 2 * np.sqrt(2) + cfg.margin
    centre = (low + high) / 2
    start = np.array([*(centre[:2] - half - 5), low[2] - cfg.margin])
    end = np.array([*(centre[:2] + half + 5), high[2] + cfg.margin])
    size = np.ceil((end - start) / cfg.voxel).astype(int)
    if np.prod(size.astype(float)) > MAX_VOXELS or size.max() > 4000:
        raise ModelError(f"The scan would need {' x '.join(map(str, size))} voxels. Use fewer "
                         "models or a larger voxel size, and check that the STL is in mm.")
    origin = np.round(start + cfg.voxel / 2, 3)  # what the DICOM files can hold exactly
    corner = origin - cfg.voxel / 2

    amount = np.zeros(size[::-1], np.float32)
    density = np.zeros_like(amount)
    for name, mesh in meshes.items():
        filled, at = coverage(mesh, corner, cfg.voxel, name)
        # Each model gets its own shell, so that touching facets stay visible.
        depth = (ndi.distance_transform_edt(filled > 0.5) - 0.5) * cfg.voxel
        inner = np.clip((depth - cfg.shell) / cfg.voxel + 0.5, 0, 1).astype(np.float32)
        hu = cfg.cortical + inner * (cfg.cancellous - cfg.cortical)
        zone = tuple(slice(a, a + n) for a, n in zip(at[::-1], filled.shape))
        amount[zone] += filled
        density[zone] += filled * hu

    x = (origin[0] + np.arange(size[0]) * cfg.voxel - centre[0]) / half[0]
    y = (origin[1] + np.arange(size[1]) * cfg.voxel - centre[1]) / half[1]
    around = np.where(x ** 2 + y[:, None] ** 2 <= 1, cfg.tissue, AIR).astype(np.float32)
    volume = density / np.maximum(amount, 1) + np.maximum(1 - amount, 0) * around
    if cfg.noise:
        random = np.random.default_rng(0)
        for plane in volume:  # slice by slice, to save memory
            plane += random.normal(0, cfg.noise, plane.shape).astype(np.float32)
    return volume, origin


# ---------------------------------------------------------------- outputs ---
def write_dicom(volume: np.ndarray, origin: np.ndarray, voxel: float, folder: Path,
                levels: list[str]) -> None:
    """One CT Image Storage file per slice, from inferior to superior."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    others = [p for p in folder.iterdir() if not p.match(f"{PREFIX}*.dcm")]
    if others:
        raise ModelError(f"{folder} already holds other files. Choose an empty folder, "
                         "so that they do not get mixed with the synthetic scan.")
    for old in folder.glob(f"{PREFIX}*.dcm"):
        old.unlink()

    now = datetime.datetime.now()
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    warning = "SYNTHETIC - NOT FOR CLINICAL USE"
    for i, plane in enumerate(volume):
        d = Dataset()
        d.file_meta = FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.SpecificCharacterSet = "ISO_IR 192"
        d.SOPClassUID = CTImageStorage
        d.SOPInstanceUID = generate_uid()
        d.SyntheticData = "YES"
        d.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        d.DerivationDescription = "Computed from STL surface models. Not a scan of a patient."
        d.QualityControlImage = "YES"  # the standard's mark for phantoms
        d.BurnedInAnnotation = "NO"
        d.ImageComments = (f"{warning}. Computed from STL surface models; the densities are "
                           "invented. For education and simulation only.")
        d.PatientName = "SYNTHETIC^SPINE MODEL"
        d.PatientID = "SYNTHETIC"
        d.PatientBirthDate = d.PatientSex = ""
        d.PatientComments = warning
        d.StudyInstanceUID, d.SeriesInstanceUID, d.FrameOfReferenceUID = study, series, frame
        d.StudyDate = d.SeriesDate = d.ContentDate = now.strftime("%Y%m%d")
        d.StudyTime = d.SeriesTime = d.ContentTime = now.strftime("%H%M%S")
        d.AccessionNumber = d.ReferringPhysicianName = d.PositionReferenceIndicator = ""
        d.StudyID = "SYNTHETIC"
        d.StudyDescription = warning
        d.SeriesDescription = f"{warning} {' '.join(levels)}"[:64].strip()
        d.Modality = "CT"
        d.Manufacturer = "spine2stl (synthetic, no scanner)"
        d.ManufacturerModelName = "stl2dicom"
        d.BodyPartExamined = "SPINE"
        d.PatientPosition = "HFS"
        d.KVP = None
        d.SeriesNumber = d.AcquisitionNumber = 1
        d.InstanceNumber = i + 1
        z = round(float(origin[2] + i * voxel), 4)
        d.ImagePositionPatient = [round(float(origin[0]), 4), round(float(origin[1]), 4), z]
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.SliceLocation = z
        d.SliceThickness = voxel
        d.PixelSpacing = [voxel, voxel]
        d.SamplesPerPixel = 1
        d.PhotometricInterpretation = "MONOCHROME2"
        d.Rows, d.Columns = plane.shape
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 12, 11, 0
        d.RescaleIntercept, d.RescaleSlope, d.RescaleType = -1024, 1, "HU"
        d.WindowCenter, d.WindowWidth = 400, 1800
        stored = np.clip(np.rint(plane + 1024), 0, 4095).astype("<u2")
        d.add_new("PixelData", "OW", stored.tobytes())
        d.save_as(folder / f"{PREFIX}{i + 1:04d}.dcm", enforce_file_format=True)


def write_check(volume: np.ndarray, origin: np.ndarray, voxel: float,
                meshes: dict[str, trimesh.Trimesh], path: Path) -> None:
    """The synthetic slices with the outline of the STL files drawn on top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    biggest = max(meshes.values(), key=lambda m: np.prod(m.extents))
    centre = biggest.bounds.mean(axis=0)
    index = np.rint((centre - origin) / voxel).astype(int)
    at = origin + index * voxel
    ends = origin + (np.array(volume.shape[::-1]) - 1) * voxel
    low, high = origin - voxel / 2, ends + voxel / 2
    views = [("Sagittal", volume[:, :, index[0]], 0, (1, 2), ("A", "P")),
             ("Coronal", volume[:, index[1], :], 1, (0, 2), ("R", "L")),
             ("Axial", volume[index[2]], 2, (0, 1), ("R", "L"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), facecolor="white")
    for ax, (title, image, normal, (h, v), sides) in zip(axes, views):
        ax.imshow(image, cmap="gray", vmin=-300, vmax=1000, origin="lower",
                  extent=(low[h], high[h], low[v], high[v]))
        for mesh in meshes.values():
            lines = trimesh.intersections.mesh_plane(mesh, np.eye(3)[normal], at)
            ax.add_collection(LineCollection(lines[:, :, [h, v]], colors="#ff5030",
                                             linewidths=0.9))
        if normal == 2:  # anterior at the top, as radiologists view it
            ax.invert_yaxis()
        for side, xpos, ha in zip(sides, (0.02, 0.98), ("left", "right")):
            ax.text(xpos, 0.5, side, transform=ax.transAxes, color="yellow", ha=ha)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Synthetic CT, not for clinical use. Red: outline of the STL files")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def convert(files: list[Path], folder: Path, cfg: Phantom, ras: bool = False) -> Path:
    """STL files -> DICOM folder, plus an image to check next to it. Returns that image."""
    cfg.check()
    meshes = {str(p): load_model(p, ras) for p in files}
    print(f"Making a synthetic CT from {', '.join(p.name for p in files)}")
    volume, origin = make_ct(meshes, cfg)
    # Other file names stay out of the DICOM: people name files after patients.
    levels = [p.stem for p in files if LEVEL_NAME.fullmatch(p.stem)]
    write_dicom(volume, origin, cfg.voxel, folder, levels)
    check = folder.with_name(f"{folder.name}_check.png")
    write_check(volume, origin, cfg.voxel, meshes, check)
    print(f"  {len(volume)} slices of {volume.shape[2]} x {volume.shape[1]} pixels, "
          f"{cfg.voxel:g} mm, in {folder}")
    return check


# -------------------------------------------------------------------- CLI ---
def main(argv: list[str] | None = None) -> int:
    d = Phantom()
    p = argparse.ArgumentParser(
        description="STL models to a synthetic CT in DICOM. Education only, not for clinical use.")
    p.add_argument("input", type=Path, nargs="+", help="STL files, or a folder with STL files")
    p.add_argument("-o", "--output", type=Path, required=True, help="new folder for the slices")
    p.add_argument("--voxel", type=float, default=d.voxel,
                   help="pixel size and slice distance, mm [%(default)s]")
    p.add_argument("--cortical", type=float, default=d.cortical, help="HU [%(default)s]")
    p.add_argument("--cancellous", type=float, default=d.cancellous, help="HU [%(default)s]")
    p.add_argument("--tissue", type=float, default=d.tissue,
                   help="HU around the bone [%(default)s]")
    p.add_argument("--shell", type=float, default=d.shell,
                   help="thickness of the cortical shell, mm [%(default)s]")
    p.add_argument("--noise", type=float, default=d.noise, help="HU [%(default)s]")
    p.add_argument("--ras", action="store_true",
                   help="the STL files use RAS coordinates; spine2stl and 3D Slicer write LPS")
    a = p.parse_args(argv)
    try:
        check = convert(find_models(a.input), a.output.resolve(),
                        Phantom(a.voxel, a.cortical, a.cancellous, a.tissue, a.shell, a.noise),
                        a.ras)
    except ModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Done. Check {check} before you share the files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
