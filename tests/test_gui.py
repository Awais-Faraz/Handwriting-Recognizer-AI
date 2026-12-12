"""GUI smoke tests. Skipped automatically when no display is available (e.g. headless CI)."""
import os
import time

import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("customtkinter")


def _display_ok() -> bool:
    try:
        r = tk.Tk()
        r.destroy()
        return True
    except tk.TclError:
        return False


pytestmark = pytest.mark.skipif(not _display_ok(), reason="no display available (use xvfb-run on Linux)")


@pytest.fixture(scope="session")
def _app_session(tiny_ckpt_dir, tmp_path_factory):
    """ONE shared App for the whole session (the real program also has exactly one Tk root;
    creating and destroying several roots in one process can deadlock worker threads)."""
    from handwriting_ai.config import Settings
    from handwriting_ai.database import HistoryDB
    from handwriting_ai.gui.app import App
    from handwriting_ai.recognition import RecognitionEngine
    s = Settings(device="cpu")
    a = App(settings=s, engine=RecognitionEngine(s, tiny_ckpt_dir), db=HistoryDB(tmp_path_factory.mktemp("gui") / "gui.db"))
    a.update()
    yield a
    a.destroy()


@pytest.fixture()
def app(_app_session, tmp_path):
    """The shared App with a fresh history database and cleared pages for every test."""
    from handwriting_ai.database import HistoryDB
    a = _app_session
    a.db = HistoryDB(tmp_path / "gui.db")
    a.pages["batch"].clear()
    a.pages["recognize"].editor.delete("1.0", "end")
    a.show_page("dashboard")
    a.update()
    return a


def _wait(app, cond, timeout=60):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        app.update()
        time.sleep(0.03)
    app.update()
    return cond()


def test_every_page_opens(app):
    for key in app.pages:
        app.show_page(key)
        app.update()
        assert app.current == key


def test_recognize_flow_saves_history_and_correction(app, tmp_path, monkeypatch):
    import cv2
    from tkinter import messagebox
    from handwriting_ai.data import synthetic
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: None)
    img = tmp_path / "p.png"
    cv2.imwrite(str(img), synthetic.render_page(["Hello world", "second line"], seed=1))
    page = app.pages["recognize"]
    app.show_page("recognize")
    page.load_path(str(img))
    assert page.pre is not None                                   # preprocessing preview is shown on load
    page.recognize()
    assert _wait(app, lambda: not page.busy and page.result is not None)
    assert len(page.result.lines) == 2 and app.db.stats()["total"] == 1
    page.editor.delete("1.0", "end")
    page.editor.insert("1.0", "corrected text")
    page.save_correction()
    assert app.db.list()[0].final_text == "corrected text"
    out = tmp_path / "out.txt"
    assert page.save_txt(str(out)) == str(out) and out.read_text(encoding="utf-8").strip() == "corrected text"


def test_bad_image_shows_error_not_crash(app, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(app, "show_error", lambda e, t="": shown.append(str(e)))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"junk")
    app.pages["recognize"].load_path(str(bad))
    assert shown and "not a valid image" in shown[0]


def test_batch_page_and_exports(app, tmp_path):
    import cv2
    from handwriting_ai.data import synthetic
    paths = []
    for i in range(2):
        p = tmp_path / f"b{i}.png"
        cv2.imwrite(str(p), synthetic.render_page(["batch line"], seed=i))
        paths.append(p)
    page = app.pages["batch"]
    page.add_paths(paths + [tmp_path / "notes.txt"])
    assert len(page.files) == 2
    page.run()
    assert _wait(app, lambda: not page.busy and len(page.results) == 2)
    page.export_csv(str(tmp_path / "r.csv"))
    page.export_txt(str(tmp_path / "r.txt"))
    assert (tmp_path / "r.csv").exists() and "b0.png" in (tmp_path / "r.txt").read_text(encoding="utf-8")


def test_history_page_search_and_models_page(app):
    app.db.add(image_path="x.png", mode="text", text="findme", confidence=0.9)
    h = app.pages["history"]
    app.show_page("history")
    h.search.insert(0, "findme")
    h.refresh()
    assert len(h.tree.get_children()) == 1
    app.show_page("models")
    assert len(app.pages["models"].tree.get_children()) == 3


def test_settings_save_and_theme(app):
    s = app.pages["settings"]
    s.v["theme"].set("light")
    s.save()
    assert app.settings.theme == "light"
    s.v["theme"].set("dark")
    s.save()


def test_training_page_short_run(app):
    t = app.pages["training"]
    app.show_page("training")
    for k, v in (("epochs", "1"), ("batch", "32"), ("samples", "120")):
        t.entries[k].delete(0, "end")
        t.entries[k].insert(0, v)
    t.dev_v.set("cpu")
    t.start()
    ok = _wait(app, lambda: t.btn_start.cget("state") == "normal" and bool(t.last_ckpt), timeout=120)
    assert ok, f"label={t.lbl.cget('text')!r} log={t.log.get('1.0', 'end')!r}"
