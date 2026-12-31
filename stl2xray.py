#!/usr/bin/env python3
"""stl2xray: STL models -> simulated AP and lateral X-rays, as in FluoroSim.

    python stl2xray.py results_folder        -o xray
    python stl2xray.py L4.stl L5.stl S.stl   -o xray

The X-rays use the renderer (gVXR), beam, bone densities and views of FluoroSim
(https://github.com/AkbulutBB/FluoroSim). Each bone gets a dense shell and a lighter
core. There are no soft tissues, discs or scatter, and all densities are assumed.

If the results folder holds a spine on a slide-in base, a "fluorosim" folder is written
too, with the files and settings that FluoroSim needs to use this spine.

FOR EDUCATION AND SIMULATION ONLY. Not a medical device. Not for diagnosis,
surgical planning or intraoperative use.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

import stl2dicom
from stl2dicom import ModelError

BONE = "Ca10(PO4)6(OH)2"  # hydroxyapatite
CORE_VOXEL = 0.5          # mm, grid on which the core of a bone is found

# FluoroSim's frame: X = patient left, Y = caudal, Z = posterior. Rows are its axes in LPS.
LPS_TO_VIEW = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
# Direction of the rays, and the axis that points down in the image. Both views have cranial
# at the top. AP: patient left is on the left, as the surgeon sees a prone patient.
VIEWS = {"ap": ((0, 0, 1), (0, 1, 0)), "lateral": ((-1, 0, 0), (0, 1, 0))}
# Where the cranial, right, lower corner of the plate stops in FluoroSim's platform (mm).
PLATFORM_STOP = np.array([-69.0, 30.0, -6.0])


@dataclass
class Beam:
    energy: float = 80.0        # keV
    source: float = 1000.0      # mm, from the source to the middle of the spine
    detector: float = 50.0      # mm, from the middle of the spine to the detector
    pixels: int = 1024          # width and height of the image
    pixel: float = 0.0          # mm on the detector; 0 = just large enough for the bones
    shell: float = 1.0          # mm, thickness of the cortical bone
    cortical: float = 1.92      # g/cm3
    cancellous: float = 0.35    # g/cm3

    def check(self) -> None:
        if not 64 <= self.pixels <= 4096:
            raise ModelError("The image size must be between 64 and 4096 pixels.")
        if not 20 <= self.energy <= 200:
            raise ModelError("The energy must be between 20 and 200 keV.")
        if min(self.pixel, self.detector) < 0 or min(self.source, self.shell, self.cortical,
                                                     self.cancellous) <= 0:
            raise ModelError("Distances and densities must be above zero.")


def load_renderer():
    """gVXR, or a readable error. Also called before a long run, to say so early."""
    try:
        from gvxrPython3 import gvxr
    except ImportError as error:
        raise ModelError("The X-rays need the gVXR package. Run: pip install gvxr "
                         f"({error})") from None
    return gvxr


# --------------------------------------------------------------- geometry ---
@dataclass
class View:
    """One source and detector. Positions in mm, in the frame of the meshes."""
    middle: np.ndarray
    direction: np.ndarray
    down: np.ndarray
    beam: Beam
    pixel: float = 0.0

    @property
    def source(self) -> np.ndarray:
        return self.middle - self.direction * self.beam.source

    @property
    def centre(self) -> np.ndarray:
        return self.middle + self.direction * self.beam.detector

    @property
    def matrix(self) -> np.ndarray:
        """3 x 4: point in mm -> (column, row, 1) times its depth. Pixel centres are at .5."""
        focal = (self.beam.source + self.beam.detector) / self.pixel
        half = self.beam.pixels / 2
        axes = np.array([focal * np.cross(self.direction, self.down) + half * self.direction,
                         focal * self.down + half * self.direction, self.direction])
        return np.column_stack([axes, -axes @ self.source])

    def project(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points) @ self.matrix[:, :3].T + self.matrix[:, 3]
        return p[:, :2] / p[:, 2:]


def make_view(name: str, points: np.ndarray, beam: Beam) -> View:
    direction, down = (np.array(v, float) for v in VIEWS[name])
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    view = View(middle, direction, down, beam, beam.pixel or 1.0)
    if not beam.pixel:  # measure the shadow with 1 mm pixels, then leave 5% on each side
        reach = np.abs(view.project(points) - beam.pixels / 2).max()
        view.pixel = float(np.ceil(2.2 * reach / beam.pixels * 100) / 100)
    return view


def find_core(mesh: trimesh.Trimesh, shell: float, name: str) -> trimesh.Trimesh | None:
    """The part of a bone deeper than the shell; None if the bone is too thin to have one."""
    corner = mesh.bounds[0]
    filled, offset = stl2dicom.coverage(mesh, corner, CORE_VOXEL, name)
    inside = np.pad(filled > 0.5, 1)
    depth = (ndi.distance_transform_edt(inside) - 0.5) * CORE_VOXEL
    if depth.max() <= shell:
        return None
    vertices, faces, _, _ = marching_cubes(depth, shell)
    # zyx -> xyz; the 1 undoes the padding, and values belong to the centres of the voxels
    vertices = (vertices[:, ::-1] - 1 + 0.5 + offset) * CORE_VOXEL + corner
    core = trimesh.Trimesh(vertices, faces, process=True)
    if core.volume < 0:
        core.invert()
    return core


# --------------------------------------------------------------- renderer ---
def render(bones: dict[str, tuple[trimesh.Trimesh, trimesh.Trimesh | None]],
           views: dict[str, View], beam: Beam,
           temp: Path) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """For each view: the attenuation (-log of the transmission), and the shadow of each bone.

    gVXR measures how much of each ray lies in each mesh, and the attenuation is summed here.
    Its own sum is not used: gVXR 2.1 counts a mesh twice or not at all, depending on the
    order in which several meshes are added.
    """
    gvxr = load_renderer()
    gvxr.useLogFile(str(temp / "gvxr.log"))
    headless = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    try:
        gvxr.createNewContext("EGL" if headless else "OPENGL")
    except RuntimeError as error:
        raise ModelError(f"gVXR cannot use the graphics card of this computer: {error}") from None
    parts = {}
    for i, (name, (outer, core)) in enumerate(bones.items()):
        for kind, mesh in (("outer", outer), ("core", core)):
            if mesh is None:
                continue
            label = f"{kind}{i}"
            mesh.export(temp / f"{label}.stl")
            gvxr.loadMeshFile(label, str(temp / f"{label}.stl"), "mm")
            gvxr.setCompound(label, BONE)
            gvxr.setDensity(label, 1.0, "g/cm3")
            parts[name, kind] = label

    result = {}
    for title, view in views.items():
        # gVXR gives empty images, without an error, if this order is changed.
        gvxr.setSourcePosition(*map(float, view.source), "mm")
        gvxr.usePointSource()
        gvxr.resetBeamSpectrum()
        gvxr.addEnergyBinToSpectrumPerPixelAtSDD(beam.energy / 1000, "MeV", 5000)
        gvxr.setDetectorPosition(*map(float, view.centre), "mm")
        gvxr.setDetectorUpVector(*map(float, view.down))  # gVXR's first row is the lower edge
        gvxr.setDetectorNumberOfPixels(beam.pixels, beam.pixels)
        gvxr.setDetectorPixelSize(view.pixel, view.pixel, "mm")
        if not result:
            for label in parts.values():
                gvxr.addPolygonMeshAsInnerSurface(label)
        gvxr.computeXRayImage()
        # The density was set to 1, so this is also the value per g/cm3.
        absorb = gvxr.getLinearAttenuationCoefficient(next(iter(parts.values())),
                                                      beam.energy / 1000, "MeV")
        total = np.zeros((beam.pixels, beam.pixels))
        shadows = {}
        for name in bones:
            length = {kind: np.abs(np.array(gvxr.computeLBuffer(parts[name, kind]), float))
                      for kind in ("outer", "core") if (name, kind) in parts}  # cm
            core = np.minimum(length.get("core", 0.0), length["outer"])
            total += absorb * (beam.cortical * (length["outer"] - core) + beam.cancellous * core)
            shadows[name] = length["outer"] > 0
        if not total.any():
            raise ModelError("gVXR returned an empty image. Update the graphics driver.")
        result[title] = total, shadows
    return result


def to_picture(attenuation: np.ndarray) -> np.ndarray:
    """8 bits, bone bright on black, like FluoroSim.

    The brightest 0.2% is clipped: rays that run along a flat cut would leave the rest dark.
    """
    white = np.percentile(attenuation[attenuation > 0], 99.8)
    return np.rint(np.clip(attenuation / white, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- outputs ---
def write_check(pictures: dict, shadows: dict, path: Path) -> None:
    """Both X-rays, plain and with the outline of every bone."""
    import colorsys

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = list(shadows["ap"])
    colours = {n: colorsys.hsv_to_rgb(i * 0.381966 % 1, 0.6, 1) for i, n in enumerate(names)}
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.6), facecolor="black")
    for column, title in enumerate(VIEWS):
        for row in range(2):
            ax = axes[row, column]
            ax.imshow(pictures[title], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            for side, x, ha in zip(("L", "R") if title == "ap" else ("P", "A"),
                                   (0.02, 0.98), ("left", "right")):
                ax.text(x, 0.5, side, transform=ax.transAxes, color="yellow", ha=ha, size=13)
            if row:
                for name in names:
                    ax.contour(shadows[title][name], [0.5], colors=[colours[name]],
                               linewidths=0.9)
            else:
                ax.set_title("AP" if title == "ap" else "Lateral", color="white")
    fig.legend(handles=[Line2D([], [], color=colours[n], lw=3, label=n.replace("_", " "))
                        for n in names],
               loc="lower center", ncol=min(len(names), 9), frameon=False, labelcolor="white")
    fig.suptitle("Simulated X-rays, not for clinical use", color="white")
    fig.subplots_adjust(0.01, 0.05, 0.99, 0.94, 0.02, 0.02)
    fig.savefig(path, dpi=130, facecolor="black")
    plt.close(fig)


def write_fluorosim(bones: dict, base: dict, results: Path, folder: Path,
                    move: np.ndarray, view: View, beam: Beam) -> None:
    """The spine on its base, its shell and core, and the values for FluoroSim's config.py."""
    folder.mkdir(exist_ok=True)
    printed = trimesh.load(results / base["file"], force="mesh")
    # The bones move from LPS to the base, then to FluoroSim's axes. The print is on the base.
    printed.apply_transform(move @ np.linalg.inv(base["lps_to_model"]))
    printed.export(folder / "spine.stl")
    cores = [core for _, core in bones.values() if core is not None]
    hollows = [core.copy() for core in cores]
    for hollow in hollows:
        hollow.invert()
    trimesh.util.concatenate([outer for outer, _ in bones.values()] + hollows).export(
        folder / "spine_shell.stl")
    trimesh.util.concatenate(cores).export(folder / "spine_core.stl")

    # FluoroSim's platform: X = caudal, Y = patient right, Z = up. The plate rests on the
    # floor of the slot, against its right side and its cranial end.
    turn = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    corner = np.array([-base["plate_mm"][1] / 2, 0.0, 0.0])
    seat = PLATFORM_STOP - turn @ corner
    rows = "\n".join("    [" + ", ".join(f"{v:9.4f}" for v in [*axis, shift]) + "],"
                     for axis, shift in zip(turn + 0.0, seat))
    size = view.pixel * beam.pixels / 512
    (folder / "config_values.txt").write_text(f"""\
Copy spine.stl to FluoroSim's models folder, and spine_shell.stl and spine_core.stl to
tools/outputs/stl_preview. Keep a copy of the files that you replace. Then change these
values in FluoroSim's config.py:

GVXR_PIXEL_SIZE_MM = {size:.3f}   # fits this spine on 512 x 512 pixels

SPINE_TO_WORLD = np.array([
{rows}
    [   0.0000,    0.0000,    0.0000,    1.0000],
], dtype=np.float64)

SPINE_TO_WORLD assumes that the plate ({base['plate_mm'][1]:g} x {base['plate_mm'][2]:g} mm)
rests on the floor of the slot, pushed against its cranial end and its right side. It was
worked out from FluoroSim's config.py and has not been checked on the real platform. Before
you rely on it, touch a landmark on the print with the probe and see whether the X-ray agrees.
""", encoding="utf-8")


def convert(results: Path | None, files: list[Path], folder: Path, beam: Beam) -> Path:
    """STL files -> X-rays in a folder. Returns the image to check.

    results: a folder made by spine2stl.py, whose report says how the spine lies on its base.
    """
    beam.check()
    load_renderer()
    base = None
    if results and (results / "report.json").is_file():
        report = json.loads((results / "report.json").read_text(encoding="utf-8"))
        files = [results / f"{name}.stl" for name in report["vertebrae"]]
        if report.get("base", {}).get("kind") == "slide":
            base = report["base"]
    move = LPS_TO_VIEW
    if base:  # lying on its base: along (cranial), across (left), up -> left, caudal, up
        onto = np.array([[0.0, 1, 0, 0], [-1, 0, 0, base["plate_mm"][0]],
                         [0, 0, 1, 0], [0, 0, 0, 1]])
        move = onto @ np.array(base["lps_to_model"])

    print(f"Making X-rays from {', '.join(p.name for p in files)}")
    bones = {}
    for path in files:
        mesh = stl2dicom.load_model(path)
        mesh.apply_transform(move)
        bones[path.stem] = mesh, find_core(mesh, beam.shell, path.name)
    points = np.concatenate([outer.vertices for outer, _ in bones.values()])
    views = {name: make_view(name, points, beam) for name in VIEWS}
    views["ap"].pixel = views["lateral"].pixel = max(v.pixel for v in views.values())

    import tempfile
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:  # gVXR keeps its log
        images = render(bones, views, beam, Path(temp))
    from PIL import Image
    pictures = {name: to_picture(total) for name, (total, _) in images.items()}
    for name, picture in pictures.items():
        Image.fromarray(picture).save(folder / f"{name}.png")
    check = folder / "xray_check.png"
    write_check(pictures, {name: shadows for name, (_, shadows) in images.items()}, check)
    (folder / "xray.json").write_text(json.dumps({
        "note": "Simulated. For education and simulation only.",
        "beam": asdict(beam), "pixel_mm": round(views["ap"].pixel, 4),
        "views": {name: {
            "lps_to_pixel": (view.matrix @ move).round(6).tolist(),
            "bone_centres_px": {bone: view.project(outer.center_mass[None])[0].round(1).tolist()
                                for bone, (outer, _) in bones.items()}}
            for name, view in views.items()}}, indent=2), encoding="utf-8")
    print(f"  ap.png and lateral.png, {beam.pixels} x {beam.pixels} pixels of "
          f"{views['ap'].pixel:g} mm, in {folder}")
    if base:
        write_fluorosim(bones, base, results, folder / "fluorosim", move, views["ap"], beam)
        print(f"  Files and settings for FluoroSim are in {folder / 'fluorosim'}")
    return check


# -------------------------------------------------------------------- CLI ---
def main(argv: list[str] | None = None) -> int:
    d = Beam()
    p = argparse.ArgumentParser(
        description="STL models to AP and lateral X-rays. Education only, not for clinical use.")
    p.add_argument("input", type=Path, nargs="+", help="a results folder, or STL files")
    p.add_argument("-o", "--output", type=Path, required=True, help="folder for the X-rays")
    p.add_argument("--energy", type=float, default=d.energy, help="keV [%(default)s]")
    p.add_argument("--source", type=float, default=d.source,
                   help="source to middle of the spine, mm [%(default)s]")
    p.add_argument("--detector", type=float, default=d.detector,
                   help="middle of the spine to detector, mm [%(default)s]")
    p.add_argument("--pixels", type=int, default=d.pixels,
                   help="width and height of the image [%(default)s]")
    p.add_argument("--pixel", type=float, default=d.pixel,
                   help="pixel size on the detector, mm; 0 fits the bones [%(default)s]")
    p.add_argument("--shell", type=float, default=d.shell,
                   help="thickness of the cortical bone, mm [%(default)s]")
    p.add_argument("--cortical", type=float, default=d.cortical, help="g/cm3 [%(default)s]")
    p.add_argument("--cancellous", type=float, default=d.cancellous, help="g/cm3 [%(default)s]")
    a = p.parse_args(argv)
    try:
        results = a.input[0].resolve() if len(a.input) == 1 and a.input[0].is_dir() else None
        check = convert(results, stl2dicom.find_models(a.input), a.output.resolve(),
                        Beam(a.energy, a.source, a.detector, a.pixels, a.pixel, a.shell,
                             a.cortical, a.cancellous))
    except ModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Done. Check {check} before you use the X-rays.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
