"""Official CARLA Leaderboard result checks shared by the two frontends."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def validate_leaderboard_result(result_path, routes_path, repetitions=1):
    expected = len(ET.parse(routes_path).getroot().findall("route")) * int(repetitions)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("entry_status") != "Finished" or result.get("eligible") is not True:
        raise ValueError(f"Leaderboard did not finish an eligible evaluation at {result_path}")
    checkpoint = result.get("_checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Leaderboard result has no checkpoint at {result_path}")
    records = checkpoint.get("records")
    if (expected < 1 or checkpoint.get("progress") != [expected, expected] or not isinstance(records, list)
            or len(records) != expected or any(not isinstance(record, dict) or
                not record.get("status") or record["status"] == "Started" for record in records)):
        raise ValueError(f"Leaderboard did not finish all {expected} requested routes at {result_path}")
    summary = checkpoint.get("global_record")
    scores = summary.get("scores") if isinstance(summary, dict) else None
    if not isinstance(scores, dict):
        raise ValueError(f"Leaderboard result has no global scores at {result_path}")
    for key in ("score_composed", "score_route", "score_penalty"):
        value = scores.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Leaderboard result has no finite {key} at {result_path}")
