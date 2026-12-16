"""
startup.py
What:  Gets Part A ready for the patrol in seconds. Part A reads all 8,018 pictures to list them,
       which takes minutes in a Windows folder. So the list is saved, and used again as long as
       no picture has changed.
Core:  none
Shell: look_at_files, read_images, load_inspector
"""

import json
from pathlib import Path

from core import config, schema, splits
from core.schema import ImageRecord
from inspection.telemetry.ids import TelemetryIDS
from inspection.telemetry.models import ModelKind
from inspection.telemetry.train import MODEL_DIR
from inspection.verdict import Inspector
from inspection.vision.fit_features import OUT as VISION_DIR
from inspection.vision.ids import VisionIDS
from inspection.vision.outlier import Alarm

SAVED_LIST = config.RESULTS_DIR / "c4_images.json"


def look_at_files(folder: Path) -> dict[str, list[int]]:
    """
    Purpose:    Notices a new, missing or changed picture without opening one.
    Input:      folder, Path, with one folder per kind of machine.
    Output:     dict, "human/human_A001.png" -> [size in bytes, time of the last change in ns].
    Complexity: O(files) time, O(files) memory.
    Hazards:    A picture swapped for one with the same size and time isn't noticed.
    """
    looks = {}
    for path in folder.glob("*/*"):
        facts = path.stat()
        looks[f"{path.parent.name}/{path.name}"] = [facts.st_size, facts.st_mtime_ns]
    return looks


def read_images(
    folder: Path = config.IMAGE_DIR, saved_list: Path = SAVED_LIST
) -> tuple[ImageRecord, ...]:
    """
    Purpose:    Part A's list of all pictures, from the saved list when it still fits.
    Input:      folder, Path, the pictures.
                saved_list, Path, where the list is kept between two runs.
    Output:     tuple of ImageRecord, the same as schema.build_image_index gives.
    Complexity: O(files) time: a look at each file, or the first time a full read.
    Hazards:    FileNotFoundError without the dataset folder.
    """
    looks = look_at_files(folder)
    if saved_list.is_file():
        saved = json.loads(saved_list.read_text(encoding="utf-8"))
        if saved["looks"] == looks:
            records = []
            for path, file_md5, pixel_md5 in saved["images"]:
                kind, name = path.split("/")
                unit, frame = schema.parse_image_name(name, kind)
                records.append(ImageRecord(path, unit, frame, file_md5, pixel_md5))
            return tuple(records)
    records = schema.build_image_index(folder)
    images = [[record.path, record.file_md5, record.pixel_md5] for record in records]
    saved_list.parent.mkdir(exist_ok=True)
    saved_list.write_text(json.dumps({"looks": looks, "images": images}), encoding="utf-8")
    return records


def load_inspector(records: tuple[ImageRecord, ...]) -> Inspector:
    """
    Purpose:    The same as Part A's Inspector.load, but with a list that is already there.
    Input:      records, from read_images.
    Output:     Inspector.
    Complexity: O(size of the models).
    Hazards:    RuntimeError when the models were trained on another split of the pictures.
    """
    split_id = splits.fingerprint(splits.split_images(records))
    replay = json.loads((VISION_DIR / "replay.json").read_text(encoding="utf-8"))
    # CONTRACT
    if replay["split_id"] != split_id:
        raise RuntimeError("the models don't fit these pictures; run run_inspect.py again")
    return Inspector(
        TelemetryIDS.load(ModelKind.RF, MODEL_DIR),
        VisionIDS.load(VISION_DIR, split_id),
        Alarm("replay", replay["threshold"]),
        replay["window"],
    )
