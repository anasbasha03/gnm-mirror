"""The settings: password, sliders, colours, themes, saving, and what they do to the picture."""
import json

import glfw
import moderngl
import numpy as np
import pytest

from mirror import config
from mirror.look import AZURE, BLUE, CYAN, ORCHID, PAGES, SETTINGS, THEMES, VIOLET, Look, Store, as_hex, theme
from mirror.settings import IDLE_S, SAVE_S, TRIES, WAIT_S, Settings, scramble

DOWN, HELD, UP = glfw.PRESS, glfw.REPEAT, glfw.RELEASE


class Desk:
    """Somebody at the keyboard and mouse."""

    def __init__(self, path):
        self.shown, self.store = [], Store(path)
        self.s, self.t = Settings(self.store, self.shown.append), 100.0
        self.s.tick(self.t)

    def key(self, name, mods=0, action=DOWN):
        return self.s.key(getattr(glfw, "KEY_" + name), action, mods)

    def wait(self, seconds):
        self.t += seconds
        self.s.tick(self.t)

    def type(self, digits):
        return [self.key(d) for d in digits]

    def enter(self):
        self.key("P", glfw.MOD_SHIFT)
        self.type("1234")
        assert self.s.mode == "open"
        return self

    def item(self, kind, key=""):
        return next(i for i in self.s.items() if (i.kind, i.key) == (kind, key))

    def click(self, kind, key="", share=0.5, let_go=True):
        i = self.item(kind, key)
        assert self.s.press(i.x + 9 + share * (i.w - 18), i.y + i.h / 2)
        if let_go:
            self.s.release()


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr("mirror.settings.PASSWORD", scramble("1234"))        # whatever mirror/private.py says
    return Desk(tmp_path / "look.json")


def test_only_the_password_opens_the_settings(desk):
    assert not desk.key("P") and not desk.key("SPACE") and not desk.s.visible        # without Shift nothing happens
    assert desk.key("P", glfw.MOD_SHIFT) and desk.s.mode == "ask"
    assert all(desk.type("1235")) and desk.s.mode == "ask" and desk.s.typed == ""
    assert desk.key("R") and desk.key("Q")                                            # nothing reaches the program meanwhile
    assert not desk.s.press(*[desk.s.size[0] + 5, 5]) and desk.s.press(180, 110) and desk.s.mode == "ask"
    desk.type("12"); desk.key("BACKSPACE"); desk.type("234")
    assert desk.s.mode == "open"
    assert desk.key("P", glfw.MOD_SHIFT) and not desk.s.visible
    desk.key("P", glfw.MOD_SHIFT)
    assert desk.s.mode == "ask"                                                       # and it is asked again
    desk.type(["KP_1", "KP_2", "KP_3", "KP_4"])
    assert desk.s.mode == "open"


def test_guessing_is_slow(desk):
    desk.key("P", glfw.MOD_SHIFT)
    for _ in range(TRIES):
        desk.type("1111")
    desk.type("1234")
    assert desk.s.mode == "ask"
    desk.key("ESCAPE"); desk.key("P", glfw.MOD_SHIFT); desk.type("1234")
    assert desk.s.mode == "ask"                                                       # closing it does not help
    for _ in range(3):
        desk.wait(WAIT_S / 4 + 0.1); desk.key("0")
    desk.wait(WAIT_S / 4); desk.type("1234")
    assert desk.s.mode == "open"


def test_it_does_not_stay_open_unattended(desk):
    desk.enter().wait(IDLE_S - 1)
    assert desk.s.visible
    desk.click("tab", "Face"); desk.wait(IDLE_S - 1)
    assert desk.s.visible
    desk.wait(2)
    assert not desk.s.visible


def test_program_keys_still_work_beside_the_open_panel(desk):
    desk.enter()
    assert not desk.key("SPACE") and not desk.key("M") and not desk.key("F")
    assert desk.key("ESCAPE") and not desk.s.visible and not desk.key("ESCAPE")


def test_a_slider_follows_the_mouse_and_can_be_undone(desk):
    desk.enter().click("tab", "Face")
    s = SETTINGS["face"]
    desk.click("slider", "face", 0.9, let_go=False)
    assert abs(desk.store.look["face"] - (s.low + 0.9 * (s.high - s.low))) < 0.02 and desk.shown[-1] is desk.store.look
    i = desk.item("slider", "face")
    desk.s.move(-500, 0); assert desk.store.look["face"] == s.low                     # past the end of the rail
    desk.s.move(i.x + 9 + (1.02 - s.low) / (s.high - s.low) * (i.w - 18), 0)
    assert desk.store.look["face"] == 1.0                                             # catches at the usual value
    desk.s.move(i.x + 9 + 0.5 * (i.w - 18), 0); desk.s.release(); desk.s.move(0, 0)
    assert abs(desk.store.look["face"] - 1.6) < 0.02
    desk.click("undo")
    assert desk.store.look == Look()                                                  # one drag is one step


def test_keyboard_alone_is_enough(desk):
    desk.enter()
    desk.key("TAB"); desk.key("TAB")
    assert desk.s.page == "Face"
    desk.key("DOWN"); desk.key("RIGHT"); [desk.key("RIGHT", action=HELD) for _ in range(3)]
    assert desk.store.look["face"] == 1.2
    desk.key("Z", glfw.MOD_CONTROL)
    assert desk.store.look["face"] == 1.0
    desk.key("TAB", glfw.MOD_SHIFT); desk.key("TAB", glfw.MOD_SHIFT); desk.key("DOWN"); desk.key("RIGHT"); desk.key("ENTER")
    assert desk.s.page == "Looks" and desk.store.look["cool"] == THEMES["Ice"]["cool"]


def test_colours_by_slider_code_and_clipboard(desk):
    desk.enter().click("tab", "Eyes")
    desk.click("tone", 0, 0.0)
    assert desk.store.look["iris"].startswith("#ff")                                  # red
    desk.click("tone", 1, 0.0); grey = desk.store.look["iris"]
    desk.click("tone", 1, 1.0)
    assert grey == "#ffffff" and desk.store.look["iris"] == "#ff0000"                 # the hue survives a detour over white
    desk.click("colour", "pupil", 0.1)
    desk.click("hex", "pupil")
    for c in "#12G3zz4 56":
        desk.s.char(ord(c))
    assert desk.store.look["pupil"] == "#123456" and desk.s.hex is None
    desk.click("hex", "pupil"); desk.s.char(ord("f")); assert desk.key("SPACE"); desk.key("ESCAPE")
    assert desk.store.look["pupil"] == "#123456" and desk.s.visible                   # given up: nothing changes
    desk.click("hex", "pupil"); desk.s.paste(" ABC "); assert desk.store.look["pupil"] == "#aabbcc"
    assert as_hex("12345") is None and as_hex(None) is None and as_hex("#FFF") == "#ffffff"


def test_a_theme_changes_colours_only_and_own_looks_keep_everything(desk):
    desk.enter().click("tab", "Face"); desk.click("slider", "teeth", 1.0); desk.click("tab", "Looks")
    desk.click("theme", "Gold")
    gold = desk.store.look
    assert gold["cool"] == THEMES["Gold"]["cool"] and gold["teeth"] == SETTINGS["teeth"].high
    desk.click("slot", 1); desk.click("original")
    assert desk.store.look == Look() and desk.store.kept[1] == gold
    desk.click("slot", 1); assert desk.store.look == gold
    desk.click("drop", 1); assert desk.store.kept == [None] * 3 and desk.store.look == gold
    for name in THEMES:
        assert set(theme(name)) == {k for k, s in SETTINGS.items() if s.is_colour} and all(as_hex(c) == c for c in theme(name).values())


def test_changes_are_saved_by_themselves(desk, tmp_path):
    desk.enter().click("theme", "Ruby")
    assert not desk.store.path.exists()
    desk.wait(SAVE_S + 0.1)
    assert Store(desk.store.path).look == desk.store.look and desk.store.look["cool"] == THEMES["Ruby"]["cool"]
    desk.click("theme", "Ice"); desk.s.close()                                        # closing does not lose the last change
    assert Store(desk.store.path).look["cool"] == THEMES["Ice"]["cool"]
    desk.store.path = tmp_path / "missing" / "look.json"
    desk.enter().click("theme", "Gold"); desk.wait(SAVE_S + 0.1)
    assert desk.s.trouble and desk.s.paint(1.0).shape[2] == 4                         # says so instead of crashing


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"look": 5, "kept": 7}', '{"look": {"face": "x", "cool": 3, "size": NaN, "new": 1}, "kept": [3, {"face": 99}, null, {}, {}]}'])
def test_a_damaged_file_never_stops_the_hologram(tmp_path, text):
    path = tmp_path / "look.json"
    path.write_text(text)
    store = Store(path)
    assert store.look == Look() and len(store.kept) == 3
    if "99" in text:
        assert store.kept[1]["face"] == SETTINGS["face"].high


def test_the_original_palette_is_untouched():
    u = Look().uniforms()
    for name, colour in dict(uAzure=AZURE, uBlue=BLUE, uCyan=CYAN, uOrchid=ORCHID, uViolet=VIOLET).items():
        assert np.allclose(u[name], colour, atol=1e-6), name
    rng = np.random.default_rng(0)
    for _ in range(200):                                    # whatever is chosen gives numbers a shader can use
        look = Look({k: "#%06x" % rng.integers(0, 1 << 24) if s.is_colour else rng.uniform(s.low, s.high) for k, s in SETTINGS.items()})
        assert all(np.isfinite(v).all() and np.min(v) >= -1e-9 for v in look.uniforms().values()) and Look(json.loads(json.dumps(look.values))) == look


@pytest.fixture(scope="module")
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:
        pytest.skip(f"no OpenGL 3.3: {exc}")


@pytest.mark.parametrize("turn", [0, 1, 2, 3])
@pytest.mark.parametrize("window", [(1366, 768), (720, 1280)])
def test_the_mouse_hits_what_is_seen_also_on_a_turned_screen(ctx, desk, turn, window):
    from mirror.app import Overlay
    desk.enter()
    over, (w, h) = Overlay(ctx, desk.s), window
    target = ctx.framebuffer([ctx.texture(window, 4)])
    target.use(); target.clear(1, 0, 1, 1)
    over.draw(w, h, turn)
    seen = np.frombuffer(target.read(components=3, alignment=1), "u1").reshape(h, w, 3)[::-1].astype(int)
    hits = 0
    for x in range(8, w, 23):
        for y in range(8, h, 23):
            px, py = over.to_panel((x + 0.5) / w, (y + 0.5) / h, w, h, turn)
            inside = 6 < px < desk.s.size[0] - 6 and 6 < py < desk.s.size[1] - 6
            if inside:
                hits += 1
                want = np.asarray(desk.s.image)[int(py * desk.s.scale), int(px * desk.s.scale)]
                near = seen[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].reshape(-1, 3)
                if want[3] == 255:
                    assert np.abs(near - want[:3]).max(1).min() < 40, (x, y)
            elif not (-4 < px < desk.s.size[0] + 4 and -4 < py < desk.s.size[1] + 4):
                assert tuple(seen[y, x]) == (255, 0, 255), (x, y)
    assert hits > 250


def test_every_page_fits(desk):
    desk.enter()
    for box in (False, True):
        desk.s.box = box
        for page in ("Looks", *PAGES):
            desk.s.turn_to(page)
            for colour in [s.key for s in PAGES.get(page, ()) if s.is_colour] or [None]:
                desk.s.colour = colour
                rows = [i for i in desk.s.items() if i.kind not in ("undo", "original")]
                assert max(i.y + i.h for i in rows) <= desk.s.size[1] - 62, page
                assert all(i.x >= 0 and i.x + i.w <= desk.s.size[0] for i in rows)
                desk.s.by_keys = True; desk.key("DOWN")
                assert desk.s.paint(1.0).shape == (desk.s.size[1], desk.s.size[0], 4)


@pytest.fixture(scope="module")
def stage(ctx, head, bust):
    from mirror.fit import Camera
    from mirror.scene import Scene
    from mirror.sources import Performer
    who = Performer(head, Camera.from_fov(1280, 720, 60), seed=3)

    def build(**k):
        s = Scene(ctx, bust, config.DEFAULTS["render"] | dict(width=640, height=360, surface_particles=131072, free_particles=8192) | k)
        s.set_mesh(*bust.portrait(who.neutral, who.joints, who.pose_fit()), True)
        for i in range(3):
            s.step(12 + i / 30, 1 / 30, 3, -1)
        return s

    def shot(s, **values):
        s.set_look(Look(values))
        s.draw(13, 3)
        return s.image().astype(float)
    return build, shot


def test_the_picture_follows_the_settings(stage):
    build, shot = stage
    s = build()
    usual = shot(s)
    head = usual[60:240, 250:390]
    assert np.array_equal(shot(s), usual)
    assert shot(s, face=2.0)[60:240, 250:390].mean() > 1.15 * head.mean() > 1.3 * shot(s, face=0.3)[60:240, 250:390].mean()
    red = shot(s, **theme("Ruby"))
    assert red[..., 0].mean() > 1.5 * red[..., 2].mean() and usual[..., 2].mean() > 1.5 * usual[..., 0].mean()
    size = shot(s, size=2.5)
    assert 0.75 < size.mean() / usual.mean() < 1.3                                    # larger particles, not a brighter head
    few = shot(s, amount=0.15)[60:240, 250:390].mean(2)
    quarter = lambda x: np.array([x[:90, :70].mean(), x[:90, 70:].mean(), x[90:, :70].mean(), x[90:, 70:].mean()])
    assert (quarter(few) / quarter(head.mean(2)) > 0.5).all()                         # thinner everywhere, no missing parts
    middle = lambda p: float(np.average(np.arange(360), weights=np.maximum(p.mean((1, 2)) - 6, 0)))
    assert shot(s, scale=0.6)[:40].mean() < usual[:40].mean() and 20 < middle(usual) - middle(shot(s, height=0.1)) < 40
    blue = shot(s, background="#1b3fae")
    assert np.abs(blue[3, 3] - (0x1b, 0x3f, 0xae)).max() <= 2                         # exactly the chosen colour
    assert blue[60:240, 290:350, 2].mean() < 0xae                                     # the head stands in front of it
    s.set_look(Look()); s.draw(13, 3)
    assert np.array_equal(s.image(), usual)
    s.release()


def test_in_a_hologram_box_only_a_chosen_colour_reaches_the_edge(stage):
    build, shot = stage
    s = build(width=360, height=640, box=True)
    edge = lambda p: np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
    assert edge(shot(s, halo_light=1.0, scale=1.5, exposure=2.5)).max() == 0
    assert np.abs(edge(shot(s, background="#203060")) - (0x20, 0x30, 0x60)).max() <= 2
    s.release()
