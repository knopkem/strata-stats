import os

from strata_stats.config import load_env_file


def test_load_env_file_does_not_override(tmp_path, monkeypatch) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "NEW_VALUE=from-file\nexisting=file-value\n# comment\nQUOTED='with spaces'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("existing", "real-value")
    monkeypatch.delenv("NEW_VALUE", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    load_env_file(path)
    assert os.environ["NEW_VALUE"] == "from-file"
    assert os.environ["existing"] == "real-value"
    assert os.environ["QUOTED"] == "with spaces"
