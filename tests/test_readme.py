from pathlib import Path

import pytest

from capacity_planner.report import DOCS, ROOT, SECTIONS, render


@pytest.mark.parametrize("name", list(DOCS))
def test_generated_sections_are_up_to_date(name):
    text = (ROOT / name).read_text()
    assert render(text, DOCS[name]) == text, (
        f"{name} is stale: run `python -m capacity_planner.report --update-readme`"
    )


def test_every_section_has_one_home():
    homes = [k for keys in DOCS.values() for k in keys]
    assert sorted(homes) == sorted(SECTIONS)


def test_packaged_results_snapshot_is_up_to_date():
    """An installed package has no results/ directory; it plans from this snapshot."""
    from capacity_planner import validation as v

    path = Path(v.__file__).parent / "data" / v.SNAPSHOT
    assert path.read_text() == v.snapshot(v.load_results()), (
        "results snapshot is stale: run `python -m capacity_planner.report --update-readme`"
    )


def test_snapshot_is_used_without_a_results_directory(monkeypatch, tmp_path):
    from capacity_planner import validation as v

    from_dir = v.load_results()
    monkeypatch.setattr(v, "RESULTS_DIR", tmp_path / "absent")
    assert v.load_results(v.RESULTS_DIR) == v._strip(from_dir)
