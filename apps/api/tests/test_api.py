from fastapi.testclient import TestClient

from ultimate_api.app import app


def test_health():
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_process_rejects_missing_video(tmp_path):
    r = TestClient(app).post("/api/matches/process", json={"video_path": str(tmp_path / "x.mp4"), "title": "t"})
    assert r.status_code == 400
