"""Tests for the machine-body, maintenance, navigation, and toolchain tools."""

import pathlib

from Outer_World.Python.tools.framework import ToolRegistry

NEW_TOOLS = {
    "find_files",
    "search_text",
    "patch_file",
    "git_status",
    "git_diff",
    "git_log",
    "system_status",
    "process_list",
    "memory_status",
    "memory_gc",
    "disk_usage",
    "network_status",
    "hardware_info",
    "toolchain_info",
    "maintenance_cleanup",
}


def test_registry_exposes_machine_tools() -> None:
    names = {t["name"] for t in ToolRegistry().list_tools()}
    assert NEW_TOOLS <= names


def test_find_files_and_search_text(tmp_path: pathlib.Path) -> None:
    root = tmp_path
    (root / "src").mkdir()
    (root / "src" / "alpha.py").write_text("needle here\n", encoding="utf-8")
    (root / "src" / "beta.txt").write_text("nothing\n", encoding="utf-8")
    (root / ".hidden.py").write_text("secret\n", encoding="utf-8")

    tools = ToolRegistry()
    found = tools.run("find_files", pattern="**/*.py", path=".", project_root=str(root))
    assert found.success
    assert "src/alpha.py" in found.output
    assert ".hidden.py" not in found.output

    searched = tools.run(
        "search_text",
        pattern="needle",
        path=".",
        project_root=str(root),
        fixed_string=True,
    )
    assert searched.success
    assert "src/alpha.py" in searched.output
    assert "1:needle here" in searched.output


def test_patch_file_requires_unique_anchor(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("same\nsame\n", encoding="utf-8")
    tools = ToolRegistry()

    ambiguous = tools.run(
        "patch_file",
        path="note.txt",
        old_string="same",
        new_string="different",
        project_root=str(tmp_path),
    )
    assert not ambiguous.success
    assert "2 times" in ambiguous.error

    patched = tools.run(
        "patch_file",
        path="note.txt",
        old_string="same",
        new_string="different",
        project_root=str(tmp_path),
        replace_all=True,
    )
    assert patched.success
    assert target.read_text(encoding="utf-8") == "different\ndifferent\n"


def test_maintenance_cleanup_preview_and_apply(tmp_path: pathlib.Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"cache")
    (tmp_path / "pkg" / "keep.py").write_text("x = 1\n", encoding="utf-8")
    tools = ToolRegistry()

    preview = tools.run(
        "maintenance_cleanup",
        action="preview",
        path=".",
        project_root=str(tmp_path),
        categories="caches",
    )
    assert preview.success
    assert "pkg/__pycache__" in preview.output or "__pycache__" in preview.output
    assert (tmp_path / "pkg" / "__pycache__").is_dir()

    refused = tools.run(
        "maintenance_cleanup",
        action="apply",
        path=".",
        project_root=str(tmp_path),
        categories="caches",
    )
    assert not refused.success
    assert "confirm" in refused.error
    assert (tmp_path / "pkg" / "__pycache__").is_dir()

    applied = tools.run(
        "maintenance_cleanup",
        action="apply",
        path=".",
        project_root=str(tmp_path),
        categories="caches",
        confirm=True,
    )
    assert applied.success
    assert not (tmp_path / "pkg" / "__pycache__").exists()
    assert (tmp_path / "pkg" / "keep.py").is_file()


def test_git_tools_report_outside_repo(tmp_path: pathlib.Path) -> None:
    tools = ToolRegistry()
    result = tools.run("git_status", path=".", project_root=str(tmp_path))
    assert not result.success


def test_body_and_toolchain_tools_answer() -> None:
    tools = ToolRegistry()
    for name in (
        "system_status",
        "process_list",
        "memory_status",
        "memory_gc",
        "disk_usage",
        "network_status",
        "toolchain_info",
    ):
        result = tools.run(name)
        assert result.success, f"{name}: {result.error}"

    hardware = tools.run("hardware_info")
    assert isinstance(hardware.success, bool)
