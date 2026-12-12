from handwriting_ai.database import HistoryDB


def test_crud_search_export(tmp_path):
    db = HistoryDB(tmp_path / "h.db")
    a = db.add(image_path="/x/a.png", mode="text", text="hello world", confidence=0.9, quality_score=80, num_lines=1, model_name="m")
    b = db.add(image_path="/x/b.png", mode="digit", text="12345", confidence=0.7)
    assert db.get(a).recognized_text == "hello world" and db.get(a).final_text == "hello world"
    assert [r.id for r in db.list()] == [b, a]                              # newest first
    assert [r.id for r in db.list(search="1234")] == [b]
    assert db.update_correction(a, "hello, world") and db.get(a).final_text == "hello, world"
    assert db.get(a).recognized_text == "hello world"                       # original kept
    st = db.stats()
    assert st["total"] == 2 and st["corrected"] == 1 and abs(st["avg_confidence"] - 0.8) < 1e-9
    csv = db.export_csv(tmp_path / "out.csv")
    assert "hello, world" in csv.read_text(encoding="utf-8-sig")
    assert db.delete(b) and db.get(b) is None and not db.delete(b)
    db.clear()
    assert db.list() == []


def test_persistence_and_unicode(tmp_path):
    p = tmp_path / "h.db"
    HistoryDB(p).add(image_path="ü.png", mode="text", text="Grüße", confidence=1.0)
    assert HistoryDB(p).list()[0].recognized_text == "Grüße"
