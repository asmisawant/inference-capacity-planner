from pathlib import Path

from capacity_planner.report import render_readme

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_generated_sections_are_up_to_date():
    text = README.read_text()
    assert render_readme(text) == text, (
        "README tables are stale: run `python -m capacity_planner.report --update-readme`"
    )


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
