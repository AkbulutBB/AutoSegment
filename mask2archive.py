#!/usr/bin/env python3
"""mask2archive: CT scans with vertebra masks (NIfTI) -> DICOM slices and STL models.

    python mask2archive.py dataset_folder -o archive --cases sub-verse500 sub-verse501
    python mask2archive.py dataset_folder --list

The STL surfaces follow the supplied mask, without AI. Slices and models share the
coordinates of the original scan (mm, LPS), and every case is checked for that.

Supported input: the folder layout and label numbers of the VerSe dataset, and nothing else
yet. Its credit and licence (CC BY-SA 4.0) are written into the output folder and into every
slice, so do not use this script for scans from another source.

FOR EDUCATION AND SIMULATION ONLY. Not a medical device. Not for diagnosis,
surgical planning or intraoperative use.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage as ndi

from spine2stl import (Settings, UserError, allow_any_path, binary, cut_by_scan_edge,
                       extract_vertebra, load_ct, make_grid, resample, to_mesh)

# VerSe numbering; it differs from the numbers inside spine2stl from L6 on.
NAMES = ({i: f"C{i}" for i in range(1, 8)} | {i + 7: f"T{i}" for i in range(1, 13)}
         | {i + 19: f"L{i}" for i in range(1, 7)} | {28: "T13"})
MASK_SUFFIX = "_seg-vert_msk.nii.gz"
MAX_ERROR_MM = 1.0   # 95th percentile distance from the STL surface to the mask surface
UID_SEED = "verse2archive"  # do not change: it keeps the identifiers of files already made
SOURCE = "https://github.com/anjany/verse"
LICENCE = "https://creativecommons.org/licenses/by-sa/4.0/"
CREDIT = f"""\
SOURCE AND LICENCE

The scans and vertebra masks come from VerSe, a vertebrae labelling and segmentation
benchmark: {SOURCE}

Licence of the source and of everything in this folder:
Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
{LICENCE}

You may share and adapt these files, also commercially, if you keep this credit, say what
you changed, and pass adapted versions on under the same licence.

Please cite:
1. Sekuboyina A, et al. VerSe: A Vertebrae Labelling and Segmentation Benchmark for
   Multi-detector CT Images. Medical Image Analysis, 2021. doi:10.1016/j.media.2021.102166
2. Loeffler M, et al. A Vertebral Segmentation Dataset with Fracture Grading.
   Radiology: Artificial Intelligence, 2020. doi:10.1148/ryai.2020190138
3. Liebl H, Schinz D, et al. A Computed Tomography Vertebral Segmentation Dataset with
   Anatomical Variations and Multi-Vendor Scanner Data, 2021. arXiv:2103.06360

CHANGES MADE
- dicom/: the NIfTI scan rewritten as DICOM slices. Grey values were rounded to whole
  Hounsfield units and the axes reordered; nothing was resampled. The DICOM headers are
  new: they are not the headers of the original hospital scan.
- stl/: surfaces made from the VerSe masks and smoothed for 3D printing.
The authors of VerSe have not reviewed or endorsed these files.

For education and simulation only. Not for diagnosis, surgical planning or
intraoperative use. Do not try to identify the people in these scans.
"""


def labels_in(mask: sitk.Image) -> list[int]:
    """The VerSe labels that occur, from top to bottom (T13 lies between T12 and L1)."""
    counts = np.bincount(sitk.GetArrayViewFromImage(mask).ravel(), minlength=256)
    return sorted((i for i in NAMES if counts[i]), key=lambda i: 19.5 if i == 28 else i)


def read_mask(path: Path) -> sitk.Image:
    return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkUInt8)


def find_cases(root: Path) -> dict[str, tuple[Path, Path]]:
    """Name -> (scan, mask). The layout is that of the restructured VerSe release."""
    masks = {p.name.removesuffix(MASK_SUFFIX): p for p in root.rglob(f"*{MASK_SUFFIX}")}
    scans = {p.name.removesuffix("_ct.nii.gz"): p for p in root.rglob("*_ct.nii.gz")}
    cases = {name: (scans[name], masks[name]) for name in sorted(masks) if name in scans}
    if not cases:
        raise UserError(f"No cases (*_ct.nii.gz with *{MASK_SUFFIX}) in {root}")
    return cases


def write_dicom(ct: sitk.Image, folder: Path, case: str, scanner: dict) -> None:
    """One CT slice per file. The voxels keep their values and places.

    scanner: what VerSe tells about the scan; not every case has it.
    """
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    def uid(*parts: object) -> str:  # the same case always gets the same identifiers
        return generate_uid(entropy_srcs=[UID_SEED, case, *map(str, parts)])

    folder.mkdir(parents=True)
    ct = sitk.DICOMOrient(ct, "LPS")
    volume = np.clip(np.rint(sitk.GetArrayViewFromImage(ct)), -32768, 32767).astype("<i2")
    axes = np.array(ct.GetDirection()).reshape(3, 3)
    if np.linalg.det(axes) < 0:
        raise UserError(f"{case}: the scan has mirrored axes, which DICOM cannot store.")
    dx, dy, dz = ct.GetSpacing()
    for i, plane in enumerate(volume):
        d = Dataset()
        d.file_meta = FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.SpecificCharacterSet = "ISO_IR 192"
        d.SOPClassUID, d.SOPInstanceUID = CTImageStorage, uid("slice", i)
        d.StudyInstanceUID, d.SeriesInstanceUID = uid("study"), uid("series")
        d.FrameOfReferenceUID = uid("frame")
        d.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        d.DerivationDescription = "Converted from the NIfTI file of the VerSe dataset."
        d.ImageComments = (f"VerSe {case}, {SOURCE}, CC BY-SA 4.0. Converted to DICOM; header "
                           "is not original. For education only, not for clinical use.")
        d.PatientName = d.PatientID = case
        d.PatientIdentityRemoved = "YES"
        d.DeidentificationMethod = "Public VerSe dataset, defaced and anonymised by its authors"
        d.PatientBirthDate = d.PatientSex = d.StudyDate = d.StudyTime = ""
        d.AccessionNumber = d.ReferringPhysicianName = d.PositionReferenceIndicator = ""
        d.StudyID = d.PatientPosition = ""
        d.Manufacturer = str(scanner.get("Manufacturer", ""))
        d.ManufacturerModelName = str(scanner.get("ManufacturerModelName", ""))
        d.StudyDescription = "VerSe, CC BY-SA 4.0, education only"
        d.SeriesDescription = case[:64]
        d.Modality, d.BodyPartExamined, d.KVP = "CT", "SPINE", scanner.get("KVP")
        d.SeriesNumber, d.AcquisitionNumber, d.InstanceNumber = 1, 1, i + 1
        place = ct.TransformIndexToPhysicalPoint((0, 0, i))
        d.ImagePositionPatient = [f"{v:.6g}" if abs(v) < 1e-4 else f"{v:.5f}" for v in place]
        d.ImageOrientationPatient = [f"{v:.10f}" for v in (*axes[:, 0], *axes[:, 1])]
        d.SliceLocation = f"{i * dz:.5f}"
        d.SliceThickness = f"{dz:.6f}"
        d.PixelSpacing = [f"{dy:.6f}", f"{dx:.6f}"]  # DICOM wants the row distance first
        d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
        d.Rows, d.Columns = plane.shape
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
        d.RescaleIntercept, d.RescaleSlope, d.RescaleType = 0, 1, "HU"
        d.WindowCenter, d.WindowWidth = 400, 1800
        d.add_new("PixelData", "OW", plane.tobytes())
        d.save_as(folder / f"slice_{i + 1:04d}.dcm", enforce_file_format=True)


def check_scan(original: sitk.Image, saved: sitk.Image, points: int = 20000) -> float:
    """Largest HU difference between both scans at random voxels, matched by position."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for index in rng.integers(0, original.GetSize(), (points, 3)).tolist():
        where = original.TransformIndexToPhysicalPoint(index)
        found = saved.TransformPhysicalPointToIndex(where)
        if any(not 0 <= f < s for f, s in zip(found, saved.GetSize())):
            return float("inf")
        worst = max(worst, abs(original[index] - saved[found]))
    return worst


def surface_error(mesh: trimesh.Trimesh, labels: sitk.Image, label: int) -> float:
    """95th percentile distance (mm) from the vertices to the border of the label.

    Measured on a fine, even grid: slices are often much thicker than the pixels are wide.
    """
    step = 0.4
    grid = make_grid(labels, [label], step, margin=4)
    mask = resample(binary(labels, [label]), grid, 0.0) > 0.5
    distance = (ndi.distance_transform_edt(~mask, sampling=step)
                + ndi.distance_transform_edt(mask, sampling=step) - step / 2)
    index = (mesh.vertices - grid.GetOrigin()) / step
    found = ndi.map_coordinates(distance, index[:, ::-1].T, order=1, mode="nearest")
    return float(np.percentile(np.maximum(found, 0), 95))


def write_check(ct: sitk.Image, meshes: dict[str, trimesh.Trimesh], path: Path,
                title: str) -> None:
    """The saved DICOM slices with the outline of the saved STL files on top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    axes_ = np.array(ct.GetDirection()).reshape(3, 3)
    spacing, origin, size = map(np.array, (ct.GetSpacing(), ct.GetOrigin(), ct.GetSize()))
    volume = sitk.GetArrayViewFromImage(ct)
    local = {n: trimesh.Trimesh((m.vertices - origin) @ axes_, m.faces, process=False)
             for n, m in meshes.items()}
    middle = local[sorted(local, key=lambda n: local[n].bounds[0][2])[len(local) // 2]]
    at = np.median(middle.vertices, axis=0)
    index = np.clip(np.rint(at / spacing).astype(int), 0, size - 1)
    at = index * spacing
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), facecolor="white")
    views = [("Sagittal", volume[:, :, index[0]], 0, (1, 2)),
             ("Coronal", volume[:, index[1], :], 1, (0, 2)),
             ("Axial", volume[index[2]], 2, (0, 1))]
    for ax, (name, image, normal, (h, v)) in zip(axes, views):
        ax.imshow(image, cmap="gray", vmin=-300, vmax=1200, origin="lower",
                  extent=(-spacing[h] / 2, (size[h] - .5) * spacing[h],
                          -spacing[v] / 2, (size[v] - .5) * spacing[v]))
        for mesh in local.values():
            lines = trimesh.intersections.mesh_plane(mesh, np.eye(3)[normal], at)
            if len(lines):
                ax.add_collection(LineCollection(lines[:, :, [h, v]], colors="#ff5030",
                                                 linewidths=0.9))
        if normal == 2:
            ax.invert_yaxis()
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def convert(case: str, scan: Path, mask: Path, out: Path, cfg: Settings) -> dict:
    """One case -> out/case/{dicom,stl,check.png,report.json}. Returns the report."""
    folder = out / case
    if folder.exists():
        raise UserError(f"{folder} already exists. Delete it first to make it again.")
    ct = load_ct(scan)
    labels = read_mask(mask)
    if labels.GetSize() != ct.GetSize() or not np.allclose(
            labels.GetOrigin() + labels.GetDirection(), ct.GetOrigin() + ct.GetDirection(),
            atol=0.01):
        raise UserError(f"{case}: scan and mask do not share the same grid.")
    present = labels_in(labels)
    if not present:
        raise UserError(f"{case}: the mask is empty.")

    details = scan.with_name(scan.name.replace(".nii.gz", ".json"))
    scanner = json.loads(details.read_text(encoding="utf-8")) if details.is_file() else {}
    write_dicom(ct, folder / "dicom", case, scanner)
    saved = load_ct(folder / "dicom")  # from here on, check what is really in the files
    difference = check_scan(ct, saved)
    (folder / "stl").mkdir()
    report: dict = {"case": case, "source": SOURCE, "licence": "CC BY-SA 4.0",
                    "coordinates": "LPS, mm", "slices": saved.GetSize()[2],
                    "spacing_mm": [round(v, 3) for v in saved.GetSpacing()],
                    "largest_HU_difference": round(difference, 3), "vertebrae": {}}
    meshes = {}
    for label in present:
        name = NAMES[label]
        shape, grid = extract_vertebra(ct, labels, label, cfg)
        if shape.sum() * cfg.voxel ** 3 < 500:
            print(f"  {name}: only a fragment is visible, skipped")
            continue
        path = folder / "stl" / f"{name}.stl"
        to_mesh(shape, grid, cfg.smooth).export(path)
        mesh = meshes[name] = trimesh.load_mesh(path)
        report["vertebrae"][name] = {
            "volume_ml": round(float(mesh.volume) / 1000, 1),
            "watertight": bool(mesh.is_watertight),
            "cut_by_scan_edge": cut_by_scan_edge(labels, label),
            "surface_error_mm": round(surface_error(mesh, labels, label), 2)}
    if not meshes:
        raise UserError(f"{case}: only fragments are visible.")
    errors = [v["surface_error_mm"] for v in report["vertebrae"].values()]
    report["aligned"] = bool(difference <= 0.51 and max(errors) <= MAX_ERROR_MM)
    write_check(saved, meshes, folder / "check.png",
                f"{case}: DICOM with STL outlines. VerSe, CC BY-SA 4.0. Not for clinical use")
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  {', '.join(meshes)}: {'aligned' if report['aligned'] else 'NOT ALIGNED'}, "
          f"surface within {max(errors):.2f} mm")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CT scans with vertebra masks to DICOM and STL. Education only.")
    p.add_argument("input", type=Path, help="unpacked dataset folder (VerSe layout)")
    p.add_argument("-o", "--output", type=Path, default=Path("archive"))
    p.add_argument("--cases", nargs="+", help="names or parts of names; default: all")
    p.add_argument("--list", action="store_true", help="show the cases and their levels, then stop")
    a = p.parse_args(argv)
    allow_any_path()
    try:
        cases = find_cases(a.input)
        if a.cases:
            def wanted(name: str) -> bool:
                return any(re.search(rf"{re.escape(c)}(?![0-9])", name) for c in a.cases)
            cases = {n: files for n, files in cases.items() if wanted(n)}
            if not cases:
                raise UserError("None of these cases are in the folder.")
        if a.list:
            for name, (_, mask) in cases.items():
                print(name, *(NAMES[i] for i in labels_in(read_mask(mask))))
            return 0
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "LICENCE_AND_CREDIT.txt").write_text(CREDIT, encoding="utf-8")
        bad = []
        for name, (scan, mask) in cases.items():
            print(name)
            if not convert(name, scan, mask, a.output, Settings(refine=False))["aligned"]:
                bad.append(name)
    except UserError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if bad:
        print(f"WARNING: check these before sharing: {', '.join(bad)}", file=sys.stderr)
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
