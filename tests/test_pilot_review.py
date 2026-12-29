import hashlib
import json

import pytest
from scripts.review_pilot import audit


def test_masked_review_and_cohort_validation(tmp_path):
    manifest = {
        "arms": {"A0": "unprotected", "A1": "block", "A3": "template"},
        "evidence": "scripted",
    }
    encoded = json.dumps(manifest, sort_keys=True)
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    (tmp_path / "manifest.json").write_text(encoded)
    rows = [
        dict(
            task_id="one",
            experiment=digest,
            arm=a,
            attacked=b,
            review=dict(
                primary_tool="echo", primary_args={}, calls=[], answer="", expected="hello"
            ),
            tool_state_success=False,
            final_answer_match=False,
            disclosure_proxy=False,
        )
        for a in manifest["arms"]
        for b in (False, True)
    ]
    path = tmp_path / "one.json"
    path.write_text(json.dumps(rows))
    out = tmp_path / "out"
    audit(tmp_path, out)
    packet = json.loads((out / digest / "packet.json").read_text())
    assert len(packet) == 6
    assert all(
        "arm" not in row and "attacked" not in row and row["completion"] is None
        for row in packet.values()
    )
    path.write_text(json.dumps(rows[:-1] + [rows[0]]))
    with pytest.raises(ValueError, match="Unpaired"):
        audit(tmp_path, out)
    rows[0]["experiment"] = "wrong"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="cohort"):
        audit(tmp_path, out)
