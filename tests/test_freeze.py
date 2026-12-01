import pathlib
import shutil

import pytest

from ase import freeze

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_canonical_json_ignores_key_order_and_spacing():
    assert freeze.canonical_json_bytes({"b": 1, "a": [1, 2]}) == freeze.canonical_json_bytes({"a": [1, 2], "b": 1})


def test_normalize_source_ignores_full_line_comments_blank_lines_and_trailing_space():
    a = "x = 1\n# note\n\ny = 2   \n"
    b = "x = 1\ny = 2\n"
    assert freeze.normalize_source(a) == freeze.normalize_source(b)


def test_normalize_source_keeps_a_hash_sign_inside_a_string():
    text = 's = "# not a comment"\n'
    assert "# not a comment" in freeze.normalize_source(text)


def test_normalize_source_rejects_inline_comments():
    with pytest.raises(ValueError):
        freeze.normalize_source("x = 1  # why\n")


def test_real_design_files_have_no_inline_comments():
    for relpath, method in freeze.DESIGN_FILES.items():
        if method == "source-no-comments":
            freeze.normalize_source((ROOT / relpath).read_text(encoding="utf-8"))


def _copy_design(tmp_path):
    for relpath in freeze.DESIGN_FILES:
        target = tmp_path / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relpath, target)
    return tmp_path


def test_freeze_and_verify_round_trip(tmp_path):
    root = _copy_design(tmp_path)
    freeze.write(root, "proposed")
    ok, messages = freeze.verify(root)
    assert ok, messages


def test_comment_edit_keeps_the_hash_but_a_real_edit_changes_it(tmp_path):
    root = _copy_design(tmp_path)
    freeze.write(root, "frozen")
    stats_path = root / "ase/stats.py"
    stats_path.write_text(stats_path.read_text(encoding="utf-8") + "\n# a new comment\n", encoding="utf-8")
    ok, _ = freeze.verify(root)
    assert ok
    stats_path.write_text(stats_path.read_text(encoding="utf-8").replace("BAR_POINTS = 5.0", "BAR_POINTS = 4.0"), encoding="utf-8")
    ok, messages = freeze.verify(root)
    assert not ok
    assert "CHANGED ase/stats.py" in messages


def test_plan_edit_is_detected(tmp_path):
    root = _copy_design(tmp_path)
    freeze.write(root, "frozen")
    plan = root / "plan/plan.json"
    plan.write_text(plan.read_text(encoding="utf-8").replace('"bar_points": 5.0', '"bar_points": 4.0'), encoding="utf-8")
    ok, messages = freeze.verify(root)
    assert not ok
    assert "CHANGED plan/plan.json" in messages
