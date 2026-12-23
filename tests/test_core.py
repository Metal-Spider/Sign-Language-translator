"""
Tests for the sign language translator, using simulated hands so they run
without a camera:   python -m unittest discover tests -v
"""

import math
import os
import random
import shutil
import sys
import tempfile
import time
import unittest
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from signlang import config as cfg                                   # noqa: E402
from signlang import storage, ui                                     # noqa: E402
from signlang.features import frame_features, hand_distance, hand_shape  # noqa: E402
from signlang.matcher import Recognition, Recognizer, find_lookalikes, match_static  # noqa: E402
from signlang.motion import make_entry, recent_speed                 # noqa: E402
from signlang.practice import PracticeSession                        # noqa: E402
from signlang.recorder import RecordingSession                       # noqa: E402
from signlang.sentence import Sentence, Suggester                    # noqa: E402
from signlang.speech import Speaker                                  # noqa: E402
from signlang.tracker import Hand                                    # noqa: E402

FPS = 30
DT = 1.0 / FPS


# -- Simulated hands -------------------------------------------------------------------

def make_hand(ox=600, oy=450, scale=90, curl=0.0, tilt=0.0, side="Right", depth=0.0):
    """21 realistic-ish landmarks. curl: 0 = open hand, 1 = fist. depth: fingers toward camera."""
    pts = [(0.0, 0.0, 0.0)]
    for f, fx in enumerate([-0.8, -0.35, 0.0, 0.35, 0.7]):
        for j in range(1, 5):
            if f == 0:                                  # thumb
                pts.append((fx + 0.15 * j, -j * 0.3, 0.0))
            elif j == 1:                                # knuckle never moves
                pts.append((fx, -1.0, 0.0))
            else:                                       # joints curl toward the palm
                pts.append((fx, -1.0 - (j - 1) * 0.4 * (1 - curl), -depth * (j - 1)))
    mirror = -1 if side == "Left" else 1
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    lm = []
    for x, y, z in pts:
        x *= mirror
        rx, ry = x * c - y * s, x * s + y * c
        lm.append([int(ox + rx * scale), int(oy + ry * scale), z * scale])
    return Hand(lm=lm, side=side, score=0.95)


def wave(t, period=1.0, amp=1.5):
    return amp * math.sin(2 * math.pi * t / period), 0.0


def circle(t, period=1.2, amp=1.3):
    a = 2 * math.pi * t / period
    return amp * (math.cos(a) - 1), amp * math.sin(a)


class TempDirMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._saved = (cfg.PROFILES_DIR, cfg.EXPORTS_DIR, cfg.LEGACY_FILE)
        cfg.PROFILES_DIR = os.path.join(self.tmp, "profiles")
        cfg.EXPORTS_DIR = os.path.join(self.tmp, "exports")
        cfg.LEGACY_FILE = os.path.join(self.tmp, "gestures.json")

    def tearDown(self):
        cfg.PROFILES_DIR, cfg.EXPORTS_DIR, cfg.LEGACY_FILE = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)


def static_sign(label, hands_list, samples=1):
    from signlang.features import average_static
    sample = average_static([frame_features(hands_list)] * 3)
    return {"label": label, "kind": "static", "n_hands": len(hands_list),
            "samples": [sample] * samples}


# -- Features & still-sign matching -----------------------------------------------------------

class TestFeatures(unittest.TestCase):
    def test_position_and_size_invariant(self):
        a = hand_shape(make_hand(600, 450, 90))
        b = hand_shape(make_hand(200, 250, 50))
        self.assertLess(hand_distance(a, b), 0.15)

    def test_tilt_tolerance(self):
        a = hand_shape(make_hand(curl=0.8))
        b = hand_shape(make_hand(curl=0.8, tilt=25))
        self.assertLess(hand_distance(a, b), 0.2)

    def test_depth_and_side_count(self):
        flat = hand_shape(make_hand())
        toward = hand_shape(make_hand(depth=0.8))
        self.assertGreater(hand_distance(flat, toward), 0.5)       # z separates these
        left = hand_shape(make_hand(side="Left"))
        same_shape_other_hand = dict(left, side="Right")
        self.assertAlmostEqual(hand_distance(left, same_shape_other_hand), cfg.SIDE_PENALTY)
        self.assertGreater(hand_distance(left, hand_shape(make_hand(side="Right"))), 1.0)

    def test_static_matching(self):
        signs = [
            static_sign("OPEN", [make_hand()]),
            static_sign("FIST", [make_hand(curl=0.9)]),
            static_sign("HELLO", [make_hand(400, side="Left"), make_hand(850)]),
            static_sign("YES", [make_hand(400, side="Left"), make_hand(850, curl=0.9)]),
        ]
        t = cfg.MATCH_THRESHOLD

        def check(hands, expected):
            self.assertEqual(match_static(frame_features(hands), signs, t)[0], expected)

        check([make_hand(300, 300, 60)], "OPEN")
        check([make_hand(curl=0.9, tilt=20)], "FIST")
        check([make_hand(420, side="Left"), make_hand(870)], "HELLO")
        check([make_hand(870), make_hand(420, side="Left")], "HELLO")           # order swapped
        check([make_hand(400, side="Left"), make_hand(850, curl=0.9)], "YES")
        check([make_hand(400, side="Left", curl=0.9), make_hand(850, curl=0.9)], "FIST")  # fallback
        check([], None)


# -- Recognizer: hold-to-add, smoothing, re-arm --------------------------------------------------

class TestRecognizer(unittest.TestCase):
    def test_hold_adds_once_then_rearms(self):
        signs = [static_sign("OPEN", [make_hand()])]
        r, t, tokens = Recognizer(), 0.0, []

        def run(hands_fn, secs):
            nonlocal t
            for _ in range(int(secs * FPS)):
                res = r.update(hands_fn(), t, signs, cfg.MATCH_THRESHOLD)
                if res.token:
                    tokens.append(res.token)
                t += DT

        run(lambda: [make_hand()], 2.5)
        self.assertEqual(tokens, ["OPEN"])              # held 2.5 s -> added only once
        run(lambda: [], 0.5)                            # hand away -> re-armed
        run(lambda: [make_hand()], 1.5)
        self.assertEqual(tokens, ["OPEN", "OPEN"])

    def test_no_add_while_moving(self):
        signs = [static_sign("OPEN", [make_hand()])]
        r, tokens = Recognizer(), []
        for i in range(int(2 * FPS)):
            t = i * DT
            dx, _ = wave(t, period=0.8, amp=2.0)
            res = r.update([make_hand(600 + dx * 90)], t, signs, cfg.MATCH_THRESHOLD)
            if res.token:
                tokens.append(res.token)
        self.assertEqual(tokens, [])


# -- Recording & moving signs ----------------------------------------------------------------------

def record(label, kind, pose_fn, motion_fn=None, samples=3):
    """Drive a RecordingSession with simulated frames. Returns the session."""
    t = 0.0
    session = RecordingSession(label, kind, t, samples_needed=samples)
    buf, move_start = deque(), None
    for _ in range(int(60 * FPS)):
        if motion_fn and session.phase == "wait_move" and move_start is None:
            move_start = t + 0.3
        if session.phase == "rest":
            move_start = None
        dx = dy = 0.0
        if motion_fn and move_start is not None and move_start <= t:
            period = getattr(motion_fn, "period", 1.0)
            if t - move_start <= period:
                dx, dy = motion_fn(t - move_start)
        hands = pose_fn(dx, dy)
        entry = make_entry(hands, t) if hands else {"t": t, "hands": []}
        buf.append(entry)
        while buf and buf[0]["t"] < t - 1.0:
            buf.popleft()
        phase = session.update(frame_features(hands), entry, recent_speed(buf, t), t)
        if phase in ("done", "failed"):
            break
        t += DT
    return session


def one_hand(dx, dy, scale=90):
    return [make_hand(600 + dx * scale, 450 + dy * scale)]


def run_live(signs, pose_fn, motion_fn, period, still=1.0):
    """Still -> movement -> still. Returns [(token, source)]."""
    r, out, t = Recognizer(), [], 0.0
    total = still + period + still
    while t < total:
        dx = dy = 0.0
        if still <= t <= still + period:
            dx, dy = motion_fn(t - still)
        res = r.update(pose_fn(dx, dy), t, signs, cfg.MATCH_THRESHOLD)
        if res.token:
            out.append((res.token, res.source))
        t += DT
    return out


class TestRecordingAndMotion(unittest.TestCase):
    def test_static_session(self):
        s = record("A", "static", lambda dx, dy: [make_hand(curl=0.5)])
        self.assertEqual(s.phase, "done")
        sign = s.result()
        self.assertEqual((sign["n_hands"], len(sign["samples"])), (1, 3))

    def test_two_hand_static_session(self):
        s = record("BOTH", "static",
                   lambda dx, dy: [make_hand(400, side="Left"), make_hand(850)])
        self.assertEqual(s.result()["n_hands"], 2)

    def test_motion_sessions_and_live_matching(self):
        wave_fn = lambda t: wave(t, 1.0)                            # noqa: E731
        wave_fn.period = 1.0
        circ_fn = lambda t: circle(t, 1.2)                          # noqa: E731
        circ_fn.period = 1.2

        hello = record("HELLO", "motion", one_hand, wave_fn)
        again = record("AGAIN", "motion", one_hand, circ_fn)
        self.assertEqual(hello.phase, "done", hello.error)
        self.assertEqual(again.phase, "done", again.error)
        self.assertEqual(len(hello.result()["samples"]), 3)
        self.assertGreater(hello.result()["samples"][0]["extent"], 1.0)
        signs = [hello.result(), again.result()]

        motion_tokens = lambda out: [tok for tok, src in out if src == "motion"]   # noqa: E731
        # a wave done a bit slower and smaller than recorded, somewhere else in the frame
        out = run_live(signs, lambda dx, dy: one_hand(dx, dy - 1.0, scale=70),
                       lambda t: wave(t, 1.25, amp=1.2), 1.25)
        self.assertEqual(motion_tokens(out), ["HELLO"])
        out = run_live(signs, one_hand, lambda t: circle(t, 1.2), 1.2)
        self.assertEqual(motion_tokens(out), ["AGAIN"])
        out = run_live(signs, one_hand, lambda t: (0.0, 0.0), 1.0)  # holding still
        self.assertEqual(motion_tokens(out), [])
        # a movement that was never recorded shouldn't trigger the other sign
        out = run_live([hello.result()], one_hand, lambda t: circle(t, 1.2), 1.2)
        self.assertEqual(motion_tokens(out), [])
        out = run_live([again.result()], one_hand, lambda t: wave(t, 1.0), 1.0)
        self.assertEqual(motion_tokens(out), [])

    def test_no_movement_fails(self):
        s = record("X", "motion", one_hand)                          # never moves
        self.assertEqual(s.phase, "failed")


# -- Look-alikes ----------------------------------------------------------------------------------

class TestLookalikes(unittest.TestCase):
    def test_flags_similar_signs_only(self):
        signs = [static_sign("B", [make_hand()]),
                 static_sign("HELLO", [make_hand(curl=0.05)]),
                 static_sign("FIST", [make_hand(curl=0.9)])]
        pairs = find_lookalikes(signs, cfg.MATCH_THRESHOLD)
        self.assertEqual([(a, b) for a, b, _ in pairs], [("B", "HELLO")])
        self.assertEqual(find_lookalikes(signs, cfg.MATCH_THRESHOLD, only="FIST"), [])


# -- Sentence, fingerspelling, suggestions ------------------------------------------------------

class TestSentence(unittest.TestCase):
    def test_words_spelling_and_controls(self):
        s = Sentence()
        s.add("HELLO")
        for c in "SAM":
            s.add(c)
        self.assertEqual(s.text(), "HELLO SAM")
        self.assertEqual(s.spelling, "SAM")
        s.add("#SPACE")
        s.add("YES")
        self.assertEqual(s.words, ["HELLO", "SAM", "YES"])
        s.add("#DEL")
        self.assertEqual(s.text(), "HELLO SAM")
        s.add("T")
        s.add("H")
        self.assertEqual(s.add("#OK", suggestions=["THANKS"]), ("word", "THANKS"))
        self.assertEqual(s.add("#SPEAK"), ("speak", "HELLO SAM THANKS"))
        s.add("#CLEAR")
        self.assertEqual(s.text(), "")

    def test_suggestions(self):
        sug = Suggester(["THE", "THANK", "THANKS", "THINK", "HELP"])
        self.assertEqual(sug.suggest("TH")[:2], ["THE", "THANK"])
        self.assertEqual(sug.suggest("TH", history={"THINK": 3})[0], "THINK")
        self.assertEqual(sug.suggest("SA", sign_labels=["SAM", "#SPACE"]), ["SAM"])
        self.assertTrue(len(Suggester().common) > 100)              # bundled word list loads


# -- Practice -----------------------------------------------------------------------------------

class TestPractice(unittest.TestCase):
    def test_hits_misses_and_stats(self):
        stats = {}
        p = PracticeSession(["A", "B", "C"], stats, 0.0, rng=random.Random(1))
        target = p.target
        self.assertEqual(p.update(Recognition(shown=target, token=target), 1.0), "hit")
        p.update(Recognition(), 1.0 + cfg.PRACTICE_FEEDBACK_SECS + 0.1)   # next round
        target2 = p.target
        wrong = next(l for l in "ABC" if l != target2)
        t = 3.0
        while p.update(Recognition(shown=wrong), t) is None:
            t += 0.1
        self.assertEqual(p.feedback, ("miss", wrong))
        self.assertEqual(stats[target]["hits"], 1)
        self.assertEqual(stats[target2]["confused"], {wrong: 1})
        self.assertEqual(p.score, (1, 2))
        self.assertIn("Score: 1/2", p.summary_lines()[0])


# -- Storage: profiles, migration, export/import ------------------------------------------------

class TestStorage(TempDirMixin, unittest.TestCase):
    def test_legacy_v1_migrates_and_mirrors(self):
        import json
        vec = [float(i) for i in range(42)]
        with open(cfg.LEGACY_FILE, "w") as f:
            json.dump({"A": vec}, f)
        prof = storage.load_profile(cfg.DEFAULT_PROFILE)
        hand = prof["signs"][0]["samples"][0]["hands"][0]
        self.assertEqual(hand["xy"][:4], [-0.0, 1.0, -2.0, 3.0])        # x mirrored
        self.assertTrue(os.path.exists(storage.profile_path(cfg.DEFAULT_PROFILE)))

    def test_legacy_v2_two_hands(self):
        old = {"version": 2, "signs": [{"label": "HI", "hands": [[1.0] * 42, [2.0] * 42],
                                        "rel": [3.0, 1.0]}]}
        sign = storage.convert_legacy(old)[0]
        self.assertEqual((sign["n_hands"], sign["samples"][0]["rel"]), (2, [-3.0, 1.0]))

    def test_add_merge_replace_delete(self):
        prof = storage.empty_profile("ME")
        one = static_sign("HI", [make_hand()])
        self.assertEqual(storage.add_sign(prof, one), "added")
        for _ in range(5):
            self.assertEqual(storage.add_sign(prof, static_sign("HI", [make_hand()], 2)), "merged")
        self.assertEqual(len(prof["signs"][0]["samples"]), cfg.MAX_SAMPLES)
        two = static_sign("HI", [make_hand(400, side="Left"), make_hand(850)])
        self.assertEqual(storage.add_sign(prof, two), "replaced")
        self.assertTrue(storage.delete_sign(prof, "HI"))
        self.assertFalse(storage.delete_sign(prof, "HI"))

    def test_profiles_export_import(self):
        a = storage.load_profile("alice")
        storage.add_sign(a, static_sign("HI", [make_hand()]))
        storage.add_sign(a, static_sign("BYE", [make_hand(curl=0.9)]))
        storage.save_profile(a)
        storage.save_last_profile_name("alice")
        self.assertEqual(storage.load_last_profile_name(), "ALICE")
        self.assertEqual(len(storage.load_profile("ALICE")["signs"]), 2)

        path = storage.export_profile(a)
        b = storage.load_profile("bob")
        storage.add_sign(b, static_sign("BYE", [make_hand(400, side="Left"), make_hand(850)]))
        found = storage.resolve_import_path("ALICE")
        self.assertEqual(os.path.abspath(found), os.path.abspath(path))
        self.assertEqual(storage.import_signs(b, found), (1, 0, 1))       # BYE differs -> skipped
        storage.save_profile(b)
        self.assertEqual(storage.list_profiles(), ["ALICE", "BOB"])


# -- Speech ---------------------------------------------------------------------------------------

class TestSpeech(unittest.TestCase):
    def test_queue_and_toggle(self):
        spoken = []
        sp = Speaker(backend=spoken.append)
        sp.say("HELLO")
        sp.toggle()
        sp.say("MUTED")
        sp.toggle()
        sp.say("Don't <b>")
        deadline = time.time() + 2
        while len(spoken) < 2 and time.time() < deadline:
            time.sleep(0.02)
        sp.close()
        self.assertEqual(spoken, ["hello", "don't b"])


# -- Full app, end to end (no camera) --------------------------------------------------------------

class TestAppEndToEnd(TempDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        import sign_translator
        self.spoken = []
        self._orig = sign_translator.Speaker
        sign_translator.Speaker = lambda **kw: Speaker(backend=self.spoken.append, **kw)
        self.app = sign_translator.App()
        self.t = 0.0

    def tearDown(self):
        import sign_translator
        self.app.close()
        sign_translator.Speaker = self._orig
        super().tearDown()

    def frames(self, hands_fn, secs, until_state=None):
        for _ in range(int(secs * FPS)):
            img = np.zeros((720, 1280, 3), np.uint8)
            self.app.step(img, hands_fn(), self.t)
            self.t += DT
            if until_state and self.app.state == until_state:
                return

    def keys(self, text):
        for ch in text:
            code = {"\n": 13, "\b": 8, "\x1b": 27}.get(ch, ord(ch))
            self.assertTrue(self.app.on_key(code, self.t))

    def record_sign(self, label, hands_fn):
        self.keys("n" + label + "\n")
        self.assertEqual(self.app.state, "RECORDING")
        self.frames(hands_fn, 15, until_state="DETECT")
        self.assertEqual(self.app.state, "DETECT")
        self.frames(lambda: [], 0.3)                     # put hands down

    def test_full_flow(self):
        app = self.app
        self.keys("h")                                  # help overlay renders
        self.frames(lambda: [], 0.1)
        self.keys("\x1b")
        self.assertFalse(app.show_help)

        self.record_sign("HI", lambda: [make_hand()])
        self.record_sign("A", lambda: [make_hand(curl=0.95)])
        self.assertEqual([s["label"] for s in app.signs], ["HI", "A"])
        self.assertEqual(len(app.signs[0]["samples"]), 3)

        # sign HI, release, then fingerspell A
        self.frames(lambda: [make_hand()], 1.6)
        self.frames(lambda: [], 0.3)
        self.frames(lambda: [make_hand(curl=0.95)], 1.6)
        self.assertEqual(app.sentence.text(), "HI A")
        self.keys("\b")                                  # backspace removes the letter
        self.assertEqual(app.sentence.text(), "HI")
        self.keys("s")
        time.sleep(0.2)
        self.assertIn("hi", self.spoken)                 # spoken when added + on S

        # practice: target shown, ESC -> summary -> any key back
        self.keys("l")
        self.assertEqual(app.state, "PRACTICE")
        target = app.practice.target
        pose = make_hand() if target == "HI" else make_hand(curl=0.95)
        self.frames(lambda: [pose], 1.5)
        self.assertGreaterEqual(app.practice.score[0], 1)
        self.keys("\x1b")
        self.assertEqual(app.state, "SUMMARY")
        self.frames(lambda: [], 0.1)
        self.keys(" ")
        self.assertEqual(app.state, "DETECT")

        # export, switch to a new profile, import
        self.keys("e")
        self.keys("pBOB\n")
        self.assertEqual((app.profile["name"], len(app.signs)), ("BOB", 0))
        self.keys("iDEFAULT\n")
        self.assertEqual(len(app.signs), 2)

        # delete, cancel a prompt, invalid control name
        self.keys("xHI\n")
        self.assertEqual([s["label"] for s in app.signs], ["A"])
        self.keys("nOOPS\x1b")
        self.assertEqual(app.state, "DETECT")
        self.keys("n#NOPE\n")
        self.assertEqual(app.state, "DETECT")

        # the remaining screens render without errors
        self.keys("m")
        self.frames(lambda: [], 0.1)
        self.keys("WAVE\n")
        self.frames(lambda: [make_hand()], 0.5)
        self.keys("\x1b")
        self.assertEqual(app.state, "DETECT")
        self.assertFalse(app.on_key(ord("q"), self.t))   # Q quits


if __name__ == "__main__":
    unittest.main()
