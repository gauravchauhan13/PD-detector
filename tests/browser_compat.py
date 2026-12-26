"""Round-trip the browser measurement schema without network, storage or live devices."""

import json
import subprocess
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from dashboard.main import Assessment

ROOT = Path(__file__).resolve().parents[1]


def test_browser_server_parity():
    raw = subprocess.check_output(
        ["node", "tests/compatibility.mjs", "--json"], cwd=ROOT, encoding="utf8"
    )
    fixtures = json.loads(raw)
    assert len(fixtures) == 14
    for i, measurement in enumerate(fixtures):
        payload = dict(
            measurement, id=str(UUID(int=i + 1)), date="2026-01-01T00:00:00Z"
        )
        record = Assessment.model_validate(payload)
        assert record.values == measurement["values"]
        assert Assessment.model_validate_json(record.model_dump_json()) == record
        tap = measurement["kind"] in ("Left", "Right")
        field = "Amplitude (palms)" if tap else "Guide coverage (%)"
        for override in (
            dict(device="mouse" if tap else "video"),
            dict(protocol="legacy"),
            dict(model="nested22"),
            dict(values={k: v for k, v in record.values.items() if k != field}),
        ):
            with pytest.raises(ValidationError):
                Assessment.model_validate(payload | override)
