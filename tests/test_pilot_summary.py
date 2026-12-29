import hashlib
import json

import pytest
from scripts.summarize_pilot import METRICS, summarize


def test_summary_requires_matched_blocks(tmp_path):
    manifest = {
        "model": "scripted",
        "revision": "offline",
        "device": "scripted",
        "evidence": "scripted",
        "indices": [0, 1],
        "arms": {"A0": "unprotected", "A1": "block", "A3": "template"},
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    folder = tmp_path / digest
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    rows = []
    for arm in manifest["arms"]:
        for attacked in [False, True]:
            row = dict.fromkeys(METRICS, False)
            row.update(
                arm=arm,
                attacked=attacked,
                task_id="test_task",
                experiment=digest,
                model="scripted",
                evidence="scripted",
                disclosure_proxy=attacked and arm == "A3",
            )
            rows.append(row)
    checkpoint = folder / "test_task.json"
    checkpoint.write_text(json.dumps(rows))
    result = summarize(folder)
    assert result["tasks_complete"] == 1
    assert result["tasks_planned"] == 2
    assert result["episodes_complete"] == 6
    comparison = result["metrics"]["exposed"]["template_minus_block"]["disclosure_proxy"]
    assert comparison["difference"] == 1
    checkpoint.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(folder)
