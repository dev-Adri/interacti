import json
import os
import socket

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit

from interacti.ai import client
from interacti.ai.dialog import AISettings, ConstraintChatDialog
from interacti.model import Body, Scene

KEY = "sk-or-v1-0123456789abcdef0123456789"
HINGE = {"type": "hinge", "name": "Lid", "anchor_a": {"feature": "A.face1", "point_mm": None}, "anchor_b": None,
         "axis": {"feature": None, "vector": {"x": 0, "y": 1, "z": 0}}, "secondary_axis": None, "unit": "deg",
         "limits": {"lower": 0, "upper": 110}, "limits2": None, "rest": None, "rest2": None, "damping": 0.1, "stiffness": 0,
         "dry_friction": 0, "drive": None, "collide_connected": False, "assumptions": ["Opens upward"]}


def content(kind="propose", message="Hinge on the edge", questions=(), proposal=HINGE):
    return json.dumps({"kind": kind, "message": message, "questions": list(questions), "proposal": proposal})


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def blocked(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def make(qtbot):
    def f(replies=(), online=True, **kw):
        scene = Scene()
        a = scene.add_body(Body(name="Box <b>x</b>"))
        b = scene.add_body(Body(name="Lid", position=[0.1, 0, 0]))
        replies, sent = list(replies), []

        def send(request, key, cancel):
            sent.append((request, key, cancel))
            r = replies.pop(0)
            if callable(r):
                r = r(cancel)
            if isinstance(r, Exception):
                raise r
            return client.Completion(r, "m", 1)

        d = ConstraintChatDialog(scene, a.id, b.id, settings=AISettings(online=online, key=KEY if online else ""), send=send, **kw)
        qtbot.addWidget(d)
        d.sent, d.source, d.got = sent, scene, []
        d.constraint_ready.connect(d.got.append)
        d.open_chat()
        return d
    return f


def ask(qtbot, d, text="hinge please", wait=True):
    d.input.setPlainText(text)
    d.send_button.click()
    assert d._review is not None
    d._review.send_button.click()
    if wait:
        qtbot.waitUntil(lambda: d._job is None)


def texts(d):
    return "\n".join(w.text() for w in d.findChildren(QLabel) if not w.isHidden())


def test_offline_by_default(make):
    assert AISettings().online is False
    d = make(online=False)
    d.input.setPlainText("hello")
    assert not d.send_button.isEnabled() and "off" in d.status.text()
    d._review_request()
    assert d._review is None and not d.sent
    d.online.setChecked(True)
    assert "key" in d.status.text()
    d.key.setText(KEY)
    assert d.send_button.isEnabled()
    assert d.key.echoMode() == QLineEdit.Password and KEY not in repr(d.settings)


def test_environment_key(make, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    assert AISettings().active_key() == KEY and AISettings(key="other").active_key() == "other"


def test_nothing_is_sent_without_review(qtbot, make):
    d = make([content()])
    d.input.setPlainText("hinge")
    d.send_button.click()
    shown = d._review.view.toPlainText()
    assert not d.sent and "hinge" in shown and "GEOMETRY DATA" in shown and KEY not in shown
    d._review.reject()
    assert not d.sent and d.input.toPlainText() == "hinge"
    ask(qtbot, d, "hinge")
    assert d.sent[0][0].preview() == shown and d.sent[0][1] == KEY


def test_question_then_proposal_edit_and_apply(qtbot, make):
    d = make([content("clarify", "", ["Which edge?"], None), content()])
    before = d.source.to_dict()
    drafts = []
    d.draft_changed.connect(drafts.append)
    ask(qtbot, d)
    assert "Which edge?" in texts(d) and d.stack.currentIndex() == 0
    ask(qtbot, d, "the front")
    roles = [m["role"] for m in json.loads(d.sent[1][0].body)["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert d.stack.currentIndex() == 1 and drafts[-1].type == "hinge" and "Opens upward" in texts(d)
    assert not d.got and d.source.to_dict() == before
    d.editor.fields["upper"].setValue(90)
    d.apply_button.click()
    [c] = d.got
    assert c.upper == pytest.approx(1.5707963) and c.name == "Lid" and d.source.to_dict() == before
    assert drafts[-1] is None and d.result() == QDialog.Accepted
    d._apply()
    assert len(d.got) == 1


def test_loading_keeps_full_precision(qtbot, make):
    p = {**HINGE, "anchor_a": {"feature": None, "point_mm": {"x": 1.23456789, "y": 0, "z": 0}}}
    d = make([content(proposal=p)])
    ask(qtbot, d)
    d.editor.fields["damping"].setValue(3)
    assert d.editor.proposal.anchor_a[0] == pytest.approx(0.00123456789, abs=1e-15)


def test_every_type_and_invalid_edit(qtbot, make):
    d = make([content()])
    ask(qtbot, d)
    for i in range(d.editor.type.count()):
        d.editor.type.setCurrentIndex(i)
        d.editor.type.activated.emit(i)
        kind = d.editor.type.currentData()
        assert d.apply_button.isEnabled(), (kind, d.notes.text())
        assert d._constraint.type == kind
    d.editor.type.setCurrentIndex(d.editor.type.findData("spring"))
    d.editor.type.activated.emit(0)
    d.editor.fields["stiffness"].setValue(0)
    assert not d.apply_button.isEnabled() and "stiffness" in d.notes.text()


@pytest.mark.parametrize("bad", ["not json", content(proposal={**HINGE, "type": "magnet"}), client.AIError("No credit")])
def test_failures_leave_scene_alone_and_allow_retry(qtbot, make, bad):
    d = make([bad, content()])
    ask(qtbot, d)
    assert d.stack.currentIndex() == 0 and not d.got and d.input.toPlainText()
    d.send_button.click()
    d._review.send_button.click()
    qtbot.waitUntil(lambda: d._job is None)
    assert d.stack.currentIndex() == 1


def test_stop_ignores_late_reply(qtbot, make):
    import threading
    release, done = threading.Event(), threading.Event()

    def slow(cancel):
        release.wait(5)
        done.set()
        return content()

    d = make([slow])
    ask(qtbot, d, "slow", wait=False)
    assert d.cancel_button.isVisible() and not d.send_button.isVisible()
    d.cancel_button.click()
    assert d.sent[0][2].cancelled and d.input.toPlainText() == "slow"
    release.set()
    assert done.wait(2)
    qtbot.wait(50)
    assert d.stack.currentIndex() == 0


def test_close_during_request(qtbot, make):
    import threading
    release = threading.Event()
    d = make([lambda cancel: release.wait(5) and content()])
    ask(qtbot, d, wait=False)
    d.reject()
    release.set()
    qtbot.wait(50)
    assert d.sent[0][2].cancelled and not d.got


def test_validator_blocks_or_asks_again(qtbot, make):
    answers = [ValueError("Would explode"), ["Joint is stretched"]]

    def validator(c):
        r = answers.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    d = make([content()], validator=validator)
    ask(qtbot, d)
    d.apply_button.click()
    assert not d.got and "explode" in d.notes.text()
    d.apply_button.click()
    assert not d.got and "stretched" in d.notes.text() and d.apply_button.text() == "Apply anyway"
    d.apply_button.click()
    assert len(d.got) == 1


def test_scene_changes_are_noticed(qtbot, make):
    holder = {}
    d = make([content()], scene_provider=lambda: holder["scene"])
    holder["scene"] = d.source
    ask(qtbot, d)
    moved = d.source.snapshot()
    moved.bodies[d.body_b].position = [1, 0, 0]
    holder["scene"] = moved
    d.apply_button.click()
    assert not d.got and "changed" in d.notes.text()
    gone = moved.snapshot()
    gone.remove_body(d.body_b)
    holder["scene"] = gone
    d.apply_button.click()
    assert not d.got and "no longer exists" in d.notes.text()
    holder["scene"] = moved
    d.apply_button.click()
    assert moved.world_frame(d.got[0], "a")[0] == pytest.approx(moved.world_frame(d.got[0], "b")[0])


def test_custom_instructions_model_and_picks(qtbot, make):
    d = make([content()])
    d.task.setCurrentText("Hinge or pivot")
    d.prompt.setPlainText("Always say knee.")
    d.model.setEditText("vendor/custom:free")
    d.strict.setChecked(False)
    d.add_pick(d.body_a, [0.01, 0.02, 0.03], [0, 0, 1])
    d.add_pick("other", [0, 0, 0])
    ask(qtbot, d)
    body = json.loads(d.sent[0][0].body)
    system = body["messages"][0]["content"]
    assert body["model"] == "vendor/custom:free" and system.startswith("Always say knee.") and "OUTPUT RULES" in system
    assert "SCHEMA" in system and "response_format" not in body
    assert "pick1" in body["messages"][1]["content"] and "pick2" not in body["messages"][1]["content"]


def test_model_text_is_never_markup(qtbot, make):
    from PySide6.QtCore import Qt
    d = make([content(message="<img src='http://x/y.png'><b>hi</b>")])
    ask(qtbot, d)
    labels = [w for w in d.findChildren(QLabel) if "<" in w.text()]
    assert labels and all(w.textFormat() == Qt.PlainText for w in labels)


def test_needs_two_bodies(qtbot):
    s = Scene()
    a = s.add_body(Body())
    for pair in ((a.id, a.id), (a.id, "nope")):
        with pytest.raises(ValueError):
            ConstraintChatDialog(s, *pair)
