#!/usr/bin/env python3
"""Window for spine2stl. Keep this file next to spine2stl.py, then run:

    python spine2stl_gui.py

The work runs in a separate process, so the window stays responsive and Cancel
stops everything. FOR EDUCATION AND SIMULATION ONLY. Not a medical device.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

SCRIPT = Path(__file__).resolve().with_name("spine2stl.py")
TO_DICOM = SCRIPT.with_name("stl2dicom.py")
TO_XRAY = SCRIPT.with_name("stl2xray.py")
TEMP_PREFIX = "_tmp_spine2stl_"  # same as in spine2stl.py
# Not imported from spine2stl.py: the window must open, and explain, if a package is missing.
LEVELS = ([f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)]
          + [f"L{i}" for i in range(1, 6)] + ["S"])
PELVIS = ["Ilium_left", "Ilium_right"]
DEVICES = {"Automatic (GPU if available)": "gpu", "CPU": "cpu"}
if sys.platform == "darwin":
    DEVICES["Apple GPU (mps)"] = "mps"
LARGEST = "Largest series (default)"
# option -> (label, default, lowest, highest, step)
NUMBERS = {
    "--threshold": ("Bone threshold (HU)", 150, 0, 1000, 10),
    "--grow": ("Max outward correction (mm)", 0.8, 0, 5, 0.1),
    "--voxel": ("Detail (mm)", 0.6, 0.2, 3, 0.1),
    "--smooth": ("Smoothing (mm)", 1.0, 0, 3, 0.1),
}

BASES = {"No base": "", "Slide-in, for the training platform": "slide",
         "Screw-on, for a wooden board": "board"}
# option -> (label, default, lowest, highest, step, the base it belongs to or "" for both)
BASE_NUMBERS = {
    "--slot-width": ("Slot width", 76, 10, 300, 1, "slide"),
    "--board-width": ("Plate width, at least", 74, 10, 300, 1, "board"),
    "--slot-height": ("Slot height", 12, 2, 50, 0.5, "slide"),
    "--board-thickness": ("Plate thickness", 5, 2, 50, 0.5, "board"),
    "--slot-clearance": ("Clearance", 0.5, 0, 3, 0.1, "slide"),
    "--board-hole": ("Screw holes", 4.5, 1, 10, 0.5, "board"),
    "--base-neck": ("Neck width", 45, 5, 300, 1, ""),
    "--base-gap": ("Gap under bone", 2, 0, 50, 1, ""),
}


# ------------------------------------------------------------- processes ---
def start(arguments: list[str]) -> subprocess.Popen:
    """Run this Python with the arguments, in its own process group."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    extra = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
             else {"start_new_session": True})
    return subprocess.Popen([sys.executable, *arguments], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **extra)


def stop(process: subprocess.Popen) -> None:
    """Stop the process and the workers it started."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def remove_scan_copies(folder: Path) -> Path | None:
    """A stopped run cannot tidy up, so delete its copy of the scan. Returns any that stays."""
    for _ in range(10):  # Windows can hold a file for a moment after its process ends
        left = list(folder.glob(f"{TEMP_PREFIX}*"))
        if not left:
            return None
        for copy in left:
            shutil.rmtree(copy, ignore_errors=True)
        time.sleep(0.1)
    return next(folder.glob(f"{TEMP_PREFIX}*"), None)


def read_lines(process: subprocess.Popen, emit) -> None:
    """Pass on output line by line; progress bars end lines with a carriage return."""
    pending = b""
    while chunk := process.stdout.read1(4096):
        *lines, pending = re.split(rb"[\r\n]+", pending + chunk)
        for line in lines:
            emit(line.decode("utf-8", "replace"))
    if pending:
        emit(pending.decode("utf-8", "replace"))


def open_folder(path: Path) -> None:
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


# ---------------------------------------------------------------- window ---
class App(ttk.Frame):
    def __init__(self, root: tk.Tk) -> None:
        super().__init__(root, padding=12)
        self.root = root
        self.messages: queue.Queue = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.scan_id = 0               # ignores answers about a previously chosen folder
        self.cancelled = False
        self.result: Path | None = None
        self.check: Path | None = None  # the image to show when the run finishes
        self.series: dict[str, str] = {}

        self.input = tk.StringVar()
        self.output = tk.StringVar()
        self.first = tk.StringVar(value="L1")
        self.last = tk.StringVar(value="L5")
        self.series_choice = tk.StringVar(value=LARGEST)
        self.device = tk.StringVar(value=next(iter(DEVICES)))
        self.pelvis = tk.BooleanVar()
        self.fused = tk.BooleanVar()
        self.base = tk.StringVar(value=next(iter(BASES)))
        self.dicom = tk.BooleanVar()
        self.xray = tk.BooleanVar()
        self.fast = tk.BooleanVar()
        self.reuse = tk.BooleanVar()
        self.base_cells: dict[str, list] = {}
        self.numbers = {k: tk.StringVar(value=str(v[1])) for k, v in {**NUMBERS, **BASE_NUMBERS}.items()}
        self.status = tk.StringVar(value="Choose a CT to begin.")

        root.title("spine2stl: spine CT to 3D-printable vertebrae")
        root.minsize(900, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.pack(fill="both", expand=True)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_results()
        self.output.trace_add("write", lambda *_: self._update_reuse())
        self._update_reuse()
        self.after(100, self._poll)

    def _build_controls(self) -> None:
        side = ttk.Frame(self)
        side.grid(row=0, column=0, sticky="ns", padx=(0, 12))

        box = ttk.LabelFrame(side, text="1. Scan", padding=8)
        box.pack(fill="x")
        ttk.Entry(box, textvariable=self.input, state="readonly", width=42).grid(
            row=0, column=0, columnspan=2, sticky="ew")
        self.folder_button = ttk.Button(box, text="DICOM folder...", command=self.pick_folder)
        self.folder_button.grid(row=1, column=0, sticky="ew", pady=4)
        self.file_button = ttk.Button(box, text="NIfTI / NRRD file...", command=self.pick_file)
        self.file_button.grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(box, text="Series").grid(row=2, column=0, sticky="w")
        self.series_box = ttk.Combobox(box, textvariable=self.series_choice,
                                       values=[LARGEST], state="disabled")
        self.series_box.grid(row=3, column=0, columnspan=2, sticky="ew")
        box.columnconfigure((0, 1), weight=1)

        box = ttk.LabelFrame(side, text="2. Vertebrae", padding=8)
        box.pack(fill="x", pady=8)
        ttk.Label(box, text="From").grid(row=0, column=0)
        ttk.Combobox(box, textvariable=self.first, values=LEVELS, width=5,
                     state="readonly").grid(row=0, column=1, padx=6)
        ttk.Label(box, text="to").grid(row=0, column=2)
        ttk.Combobox(box, textvariable=self.last, values=LEVELS, width=5,
                     state="readonly").grid(row=0, column=3, padx=6)
        ttk.Checkbutton(box, text="Add the posterior pelvis (sacrum and ilium)",
                        variable=self.pelvis).grid(row=1, column=0, columnspan=4,
                                                   sticky="w", pady=(6, 0))
        ttk.Checkbutton(box, text="Also make one fused piece (joined by discs)",
                        variable=self.fused).grid(row=2, column=0, columnspan=4, sticky="w")
        row = ttk.Frame(box)
        row.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(row, text="Base").pack(side="left")
        choice = ttk.Combobox(row, textvariable=self.base, values=list(BASES), width=32,
                              state="readonly")
        choice.pack(side="left", padx=6)
        choice.bind("<<ComboboxSelected>>", lambda _: self._update_base())
        self.base_sizes = ttk.Frame(box)
        for i, (key, (label, _, low, high, step, _)) in enumerate(BASE_NUMBERS.items()):
            # The sizes of the two bases take turns in the same rows.
            place = i // 2 if i < 6 else i - 3
            cells = (ttk.Label(self.base_sizes, text=f"{label} (mm)"),
                     ttk.Spinbox(self.base_sizes, textvariable=self.numbers[key], from_=low,
                                 to=high, increment=step, width=6))
            self.base_cells[key] = [(cell, place, column) for column, cell in enumerate(cells)]
        self.base_sizes.columnconfigure(0, weight=1)

        box = ttk.LabelFrame(side, text="3. Save to", padding=8)
        box.pack(fill="x")
        ttk.Entry(box, textvariable=self.output).grid(row=0, column=0, sticky="ew")
        ttk.Button(box, text="Browse...", command=self.pick_output).grid(
            row=0, column=1, padx=(6, 0))
        self.reuse_check = ttk.Checkbutton(
            box, text="Reuse the AI result in this folder (much faster)", variable=self.reuse)
        self.reuse_check.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(box, text="Also make a synthetic CT (DICOM) of the models",
                        variable=self.dicom).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(box, text="Also make X-rays (AP and lateral, as in FluoroSim)",
                        variable=self.xray).grid(row=3, column=0, columnspan=2, sticky="w")
        box.columnconfigure(0, weight=1)

        box = ttk.LabelFrame(side, text="Settings (defaults are fine)", padding=8)
        box.pack(fill="x", pady=8)
        for row, (key, (label, _, low, high, step)) in enumerate(NUMBERS.items()):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
            ttk.Spinbox(box, textvariable=self.numbers[key], from_=low, to=high,
                        increment=step, width=8).grid(row=row, column=1, sticky="e", pady=1)
        ttk.Label(box, text="Run on").grid(row=4, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.device, values=list(DEVICES), width=25,
                     state="readonly").grid(row=4, column=1, sticky="e", pady=1)
        ttk.Checkbutton(box, text="Fast AI model (rougher)", variable=self.fast).grid(
            row=5, column=0, sticky="w")
        ttk.Button(box, text="Reset", command=self.reset).grid(row=5, column=1, sticky="e")
        box.columnconfigure(0, weight=1)

        row = ttk.Frame(side)
        row.pack(fill="x")
        self.run_button = ttk.Button(row, text="Create models", command=self.run)
        self.run_button.pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(row, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(6, 0))
        row = ttk.Frame(side)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Existing STL files to").pack(side="left")
        self.convert_button = ttk.Button(
            row, text="DICOM...", command=lambda: self.convert(
                TO_DICOM, "synthetic_ct", "{0}_check.png", "Making the synthetic CT..."))
        self.xray_button = ttk.Button(
            row, text="X-rays...", command=lambda: self.convert(
                TO_XRAY, "xray", "{0}/xray_check.png", "Making the X-rays..."))
        for button in (self.convert_button, self.xray_button):
            button.pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Label(side, text="Education and simulation only. Not for clinical use.",
                  foreground="#a03020").pack(anchor="w", pady=(8, 0))

    def _build_results(self) -> None:
        main = ttk.Frame(self)
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(main)
        self.tabs.grid(row=0, column=0, sticky="nsew")

        page = ttk.Frame(self.tabs)
        self.log = tk.Text(page, wrap="word", state="disabled", width=60, height=20)
        bar = ttk.Scrollbar(page, command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.tabs.add(page, text="Progress")

        self.images: dict[tk.Label, list] = {}  # label -> [picture, the copy on the screen]
        self.qc = self._add_image_tab(
            "Check before printing", "The CT with outlines appears here when a run finishes.")
        self.xrays = self._add_image_tab(
            "X-rays", "Tick \"Also make X-rays\" before a run to see them here.")

        foot = ttk.Frame(main)
        foot.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        foot.columnconfigure(0, weight=1)
        ttk.Label(foot, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.busy = ttk.Progressbar(foot, mode="indeterminate", length=140)
        self.busy.grid(row=0, column=1, padx=6)
        self.view_button = ttk.Button(foot, text="View in 3D", state="disabled", command=self.view)
        self.view_button.grid(row=0, column=2, padx=(0, 6))
        self.open_button = ttk.Button(foot, text="Open folder", state="disabled",
                                      command=lambda: open_folder(self.result))
        self.open_button.grid(row=0, column=3)

    def _add_image_tab(self, title: str, text: str) -> tk.Label:
        label = tk.Label(self.tabs, background="white", text=text)
        label.bind("<Configure>", lambda _: self._draw(label))
        self.images[label] = [None, None]
        self.tabs.add(label, text=title)
        return label

    # ------------------------------------------------------------- input ---
    def pick_folder(self) -> None:
        if chosen := filedialog.askdirectory(title="Folder with the DICOM files", mustexist=True):
            self.set_input(Path(chosen))

    def pick_file(self) -> None:
        if chosen := filedialog.askopenfilename(
                title="CT volume", filetypes=[("CT volume", "*.nii *.nii.gz *.gz *.nrrd *.mha"),
                                              ("All files", "*.*")]):
            self.set_input(Path(chosen))

    def pick_output(self) -> None:
        if chosen := filedialog.askdirectory(title="Folder for the results"):
            self.output.set(str(Path(chosen)))

    def set_input(self, path: Path) -> None:
        self.input.set(str(path))
        name = re.sub(r"\.(nii\.gz|nii|nrrd|mha)$", "", path.name, flags=re.I)
        self.output.set(str(path.parent / f"{name}_spine"))
        self.reuse.set(False)
        self.scan_id += 1
        self.series = {}
        self.series_choice.set(LARGEST)
        self.series_box.configure(values=[LARGEST], state="disabled")
        self.status.set("Ready.")
        if path.is_dir():
            self.status.set("Looking for CT series...")
            threading.Thread(target=self._scan, args=(path, self.scan_id), daemon=True).start()

    def _scan(self, folder: Path, scan_id: int) -> None:
        lines: list[str] = []
        process = start([str(SCRIPT), str(folder), "--list-series"])
        read_lines(process, lines.append)
        if process.wait() == 0:
            found = next((json.loads(v) for v in reversed(lines) if v.startswith("[{")), [])
            self.messages.put(("series", (scan_id, found)))
        else:
            self.messages.put(("scan_failed", (scan_id, "\n".join(lines))))

    def _show_series(self, found: list[dict]) -> None:
        self.series = {
            f"{i}. {s['slices']} slices, {s['thickness'] or '?'} mm, "
            f"{s['description'] or 'no description'}": s["id"]
            for i, s in enumerate(found, 1)}
        self.series_box.configure(values=list(self.series), state="readonly")
        if self.series:
            self.series_choice.set(next(iter(self.series)))
        self.status.set(f"Found {len(found)} CT series. Thin slices (1 mm or less) print best.")

    def _update_reuse(self) -> None:
        text = self.output.get().strip()
        available = bool(text) and (Path(text) / "ai_labels.nii.gz").is_file()
        self.reuse_check.configure(state="normal" if available else "disabled")
        if not available:
            self.reuse.set(False)

    def _update_base(self) -> None:
        """Show only the sizes of the chosen base."""
        used = self._numbers_used()
        for key, cells in self.base_cells.items():
            for cell, row, column in cells:
                if key in used:
                    cell.grid(row=row, column=column, sticky="e" if column else "w", pady=1)
                else:
                    cell.grid_remove()
        if BASES[self.base.get()]:
            self.base_sizes.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        else:
            self.base_sizes.grid_remove()

    def reset(self) -> None:
        for key, value in {**NUMBERS, **BASE_NUMBERS}.items():
            self.numbers[key].set(str(value[1]))
        self.device.set(next(iter(DEVICES)))
        self.fast.set(False)

    # --------------------------------------------------------------- run ---
    def _numbers_used(self) -> dict:
        """The settings, with the sizes of the chosen base if there is one."""
        kind = BASES[self.base.get()]
        return NUMBERS | {k: v[:5] for k, v in BASE_NUMBERS.items() if kind and v[5] in ("", kind)}

    def command(self) -> list[str]:
        """Turn the form into arguments; raises ValueError with a readable message."""
        if not self.input.get():
            raise ValueError("Choose a DICOM folder or a CT file first.")
        if not self.output.get().strip():
            raise ValueError("Choose where to save the results.")
        arguments = [str(SCRIPT), self.input.get(), "-o", self.output.get().strip(),
                     "--levels", f"{self.first.get()}-{self.last.get()}",
                     "--device", DEVICES[self.device.get()]]
        for key, (label, _, low, high, _) in self._numbers_used().items():
            try:  # accept a decimal comma
                value = float(self.numbers[key].get().replace(",", "."))
            except ValueError:
                raise ValueError(f"{label} must be a number.") from None
            if not low <= value <= high:
                raise ValueError(f"{label} must be between {low} and {high}.")
            arguments += [key, f"{value:g}"]
        if self.series_choice.get() in self.series:
            arguments += ["--series", self.series[self.series_choice.get()]]
        if kind := BASES[self.base.get()]:
            arguments += ["--base", kind]
        for flag, variable in (("--pelvis", self.pelvis), ("--fused", self.fused),
                               ("--fast", self.fast), ("--reuse", self.reuse),
                               ("--dicom", self.dicom), ("--xray", self.xray)):
            if variable.get():
                arguments.append(flag)
        return arguments

    def run(self) -> None:
        if self.process:
            return
        try:
            arguments = self.command()
        except ValueError as error:
            messagebox.showwarning("spine2stl", str(error))
            return
        output = Path(self.output.get().strip())
        if (output / "report.json").exists() and not messagebox.askokcancel(
                "spine2stl", "This folder already holds results. Files with the same name will "
                "be replaced, and models of other levels will stay.\n\nContinue?"):
            return
        self._launch(arguments, output, output / "qc.png",
                     "Working... this can take several minutes without a GPU.")

    def convert(self, script: Path, name: str, check: str, status: str) -> None:
        """STL files that already exist -> a synthetic CT or X-rays, in a new folder beside them."""
        if self.process:
            return
        chosen = filedialog.askopenfilenames(
            title="STL files that belong together", filetypes=[("STL models", "*.stl *.STL")])
        if not chosen:
            return
        parent = Path(chosen[0]).parent
        folder, number = parent / name, 2
        while folder.exists():
            folder, number = parent / f"{name}_{number}", number + 1
        self._launch([str(script), *chosen, "-o", str(folder)], folder,
                     parent / check.format(folder.name), status)

    def _launch(self, arguments: list[str], output: Path, check: Path, status: str) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.result, self.check, self.cancelled = output, check, False
        for label in self.images:
            self.images[label] = [None, None]
            label.configure(image="", text="Running...")
        self.tabs.select(0)
        self._set_running(True)
        self.status.set(status)
        self.process = start(arguments)
        threading.Thread(target=self._follow, args=(self.process,), daemon=True).start()

    def _follow(self, process: subprocess.Popen) -> None:
        read_lines(process, lambda line: self.messages.put(("line", line)))
        self.messages.put(("done", process.wait()))

    def cancel(self) -> None:
        if self.process:
            self.cancelled = True
            self.status.set("Stopping...")
            stop(self.process)

    def _finished(self, code: int) -> None:
        self.process = None
        self._set_running(False)
        if kept := remove_scan_copies(self.result):
            self._write(f"WARNING: a temporary copy of the scan is still in {kept}. Delete it.")
        self._update_reuse()
        if self.cancelled:
            self.status.set("Cancelled.")
            self._clear_images("Cancelled.")
        elif code == 0:
            log = self.log.get("1.0", "end")
            self.status.set("Done. Read the notes in the Progress tab, then check the outlines."
                            if "NOTE:" in log or "SEPARATE PIECES" in log
                            else "Done. Check the outlines before you print or share.")
            if (self.result / "report.json").is_file():  # the 3D view needs the models
                self.view_button.configure(state="normal")
            self.open_button.configure(state="normal")
            self._clear_images("Not part of this run.")
            if (self.result / "xray" / "xray_check.png").is_file() and "Making X-rays" in log:
                self._load(self.xrays, self.result / "xray" / "xray_check.png")
            self._load(self.xrays if self.check.name == "xray_check.png" else self.qc, self.check)
        else:
            self._clear_images("No result.")
            text = self.log.get("1.0", "end")
            self.status.set("Failed. See the Progress tab.")
            messagebox.showerror("spine2stl", self._explain(text))

    @staticmethod
    def _explain(text: str) -> str:
        if missing := re.search(r"No module named '([^']+)'", text):
            return (f"The Python package '{missing[1]}' is missing.\n\n"
                    "Run:  pip install -r requirements.txt")
        if errors := re.findall(r"^ERROR: (.+)$", text, re.M):
            return errors[-1]
        if re.search(r"out of memory|MemoryError", text, re.I):
            return "Out of memory. Try fewer vertebrae, the fast model, or a Detail of 0.8 mm."
        return "Something went wrong. The last lines in the Progress tab show the cause."

    def _set_running(self, running: bool) -> None:
        for button in (self.run_button, self.convert_button, self.xray_button,
                       self.folder_button, self.file_button):
            button.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.view_button.configure(state="disabled")
            self.open_button.configure(state="disabled")
            self.busy.start(12)
        else:
            self.busy.stop()
            self.busy.configure(value=0)

    # ----------------------------------------------------------- results ---
    def _clear_images(self, text: str) -> None:
        for label in self.images:
            label.configure(text=text)

    def _load(self, label: tk.Label, path: Path) -> None:
        """Show an image in its tab, and bring that tab to the front."""
        try:
            from PIL import Image
            with Image.open(path) as image:
                self.images[label][0] = image.convert("RGB")
        except (ImportError, OSError) as error:
            label.configure(text=f"Cannot show the image: {error}\nOpen {path} instead.")
            return
        self.tabs.select(label)
        self.update_idletasks()
        self._draw(label)

    def _draw(self, label: tk.Label) -> None:
        picture = self.images[label][0]
        width, height = label.winfo_width(), label.winfo_height()
        if picture is None or min(width, height) < 50:
            return
        from PIL import ImageTk
        # A few pixels smaller than the label, so drawing never makes the label grow.
        scale = min((width - 8) / picture.width, (height - 8) / picture.height)
        size = [max(1, int(v * scale)) for v in picture.size]
        self.images[label][1] = ImageTk.PhotoImage(picture.resize(size), master=self.root)
        label.configure(image=self.images[label][1], text="")

    def view(self) -> None:
        """Open the 3D view in its own process, so it cannot block this window."""
        process = start([str(Path(__file__).resolve()), "--view", str(self.result)])

        def watch() -> None:
            lines: list[str] = []
            read_lines(process, lines.append)
            if process.wait():
                self.messages.put(("view_failed", "\n".join(lines[-3:])))
        threading.Thread(target=watch, daemon=True).start()

    # ----------------------------------------------------------- plumbing ---
    def _poll(self) -> None:
        """Only this method, on the main thread, touches widgets for the workers."""
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "line":
                    self._write(value)
                elif kind == "done":
                    self._finished(value)
                elif kind == "series" and value[0] == self.scan_id:
                    self._show_series(value[1])
                elif kind == "scan_failed" and value[0] == self.scan_id:
                    self.status.set("No usable CT in this folder.")
                    messagebox.showerror("spine2stl", self._explain(value[1]))
                elif kind == "view_failed":
                    messagebox.showerror("spine2stl", f"The 3D view could not open.\n\n{value}\n\n"
                                         "The STL files are not affected.")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _write(self, line: str) -> None:
        if "%|" in line:  # a progress bar: show it in the status line, not the log
            self.status.set(re.sub(r"\|.*?\|", " ", line).strip()[:90])
            return
        if not line.strip():
            return
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def close(self) -> None:
        if self.process:
            if not messagebox.askokcancel("spine2stl", "Stop the current run and quit?"):
                return
            stop(self.process)
            self.process.wait()
            if kept := remove_scan_copies(self.result):
                messagebox.showwarning("spine2stl", "A temporary copy of the scan is still in "
                                       f"{kept}. Please delete it.")
        self.root.destroy()


# --------------------------------------------------------------- 3D view ---
def show_3d(folder: Path, screenshot: Path | None = None) -> None:
    """Vertebrae of the last run in a VTK window (VTK comes with TotalSegmentator)."""
    import colorsys

    import vtk
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    levels = list(report["vertebrae"])
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.12, 0.13, 0.16)
    for level in levels + (["base"] if "base" in report else []):
        reader = vtk.vtkSTLReader()
        reader.SetFileName(str(folder / f"{level}.stl"))
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputConnection(reader.GetOutputPort())
        normals.SetFeatureAngle(30 if level == "base" else 80)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        if level == "base":
            colour = (0.67, 0.67, 0.67)
        else:  # same colours as qc.png
            hue = (LEVELS + PELVIS).index(level) * 0.381966 % 1.0
            colour = colorsys.hsv_to_rgb(hue, 0.55, 0.95)
        actor.GetProperty().SetColor(*colour)
        renderer.AddActor(actor)
    window = vtk.vtkRenderWindow()
    window.SetSize(900, 800)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()  # LPS: +Y is posterior, +Z is superior
    camera.SetPosition(0.6, 1, 0.3)
    camera.SetViewUp(0, 0, 1)
    renderer.ResetCamera()
    if screenshot:
        window.SetOffScreenRendering(1)
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        writer = vtk.vtkPNGWriter()
        writer.SetFileName(str(screenshot))
        writer.SetInputConnection(grab.GetOutputPort())
        writer.Write()
        return
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    window.Render()
    window.SetWindowName(f"{levels[0]} to {levels[-1]}  (drag to rotate, scroll to zoom)")
    interactor.Start()


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--view":
        show_3d(Path(sys.argv[2]))
        return
    if os.name == "nt":  # sharp text on high-resolution Windows screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    if not SCRIPT.is_file():
        root.withdraw()
        messagebox.showerror("spine2stl", f"spine2stl.py must be in the same folder:\n{SCRIPT.parent}")
        return
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
