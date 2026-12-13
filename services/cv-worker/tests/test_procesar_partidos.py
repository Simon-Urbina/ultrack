import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "procesar_partidos.py"


def test_each_match_goes_to_its_next_step(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("procesar_partidos", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    video = tmp_path / "a.mp4"
    assert mod.pending_step(video, {"a.mp4"}) == "listo"
    assert mod.pending_step(video, set()) == "camara"
    video.with_suffix(".camara.npz").touch()
    assert mod.pending_step(video, set()) == "unir"
    video.with_suffix(".camara_separada.npz").touch()
    assert mod.pending_step(video, set()) == "calibrar"
    video.with_suffix(".campo.json").touch()
    monkeypatch.setattr(mod, "MATCHES", {"a": {"title": "A vs. B"}})
    assert mod.pending_step(video, set()) == "datos"
    monkeypatch.setattr(mod, "MATCHES", {"a": {"title": "A vs. B", "claro-ataca": "derecha"}})
    assert mod.pending_step(video, set()) == "proceso"
