"""Layout of the comparison film, 1920 x 1080:
footage with the rig | the Moho file | the set from outside | camera numbers."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools import scene_film_look as look
from tools import scene_film_view as view

WIDTH, HEIGHT = 1920, 1080
BACKGROUND = (42, 34, 30)
SIDE = (34, 27, 24)
COLOURS = [(90, 170, 255), (250, 170, 70), (120, 220, 110), (220, 120, 230),
           (80, 230, 240), (240, 230, 90), (110, 110, 250), (200, 200, 200)]       # BGR
NO_CAMERA = "camera not solved"
BLANK = "text card, no camera"
KIND = {"rotation": "camera turns in place", "full3d": "camera moves in 3D", "planar": "2D camera",
        "static": "camera stands still", "blank": BLANK, "failed": NO_CAMERA, None: NO_CAMERA}
CONFIDENCE = {"high": "high", "medium": "medium", "low": "low", "none": "none"}
# Per graph of the numbers panel: its name, how a value is written and the least range shown.
TURNED = (("Pan", "{:+.0f}°", 10), ("Tilt", "{:+.0f}°", 10), ("Roll", "{:+.0f}°", 10))
FLAT = (("Across (% wide)", "{:+.0f}%", 10), ("Down (% high)", "{:+.0f}%", 10),
        ("Zoom (times)", "×{:.2f}", .2), ("Roll", "{:+.0f}°", 10))
ROW_COLOURS = ((255, 190, 90), (120, 220, 110), (200, 140, 230), (110, 140, 255))
FLAT_NOTE = "Against the shot's start; + is camera right, up"
NO_RIG = "no rig"
# Under the lens: what the camera drawn on a frame that was not measured is.
ESTIMATED_NOTE = "Not surely measured here: the camera is an estimate"
BLIND_NOTES = {"blended": "No background seen here: camera interpolated between the ends",
               "held": "No background seen here: camera held"}
HELD = "held"         # drawn as a guess: the last pose, which the exports hold over a short gap
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
MIN_FONT = 18
LEGEND_WIDTH = 318
# The key of the lines, at the top of the first panel: where each sample starts,
# its words and their place.
SAMPLE_WIDTH, GUESS_WIDTH, SAMPLE_Y = 34, 100, 24       # a guess needs room for its dashes
LEGEND = ((390, "left: light", "L", False), (550, "right: dark", "R", False), (710, "guessed, held", None, True))
KEY_COLOUR = (150, 150, 150)     # its two shades stand for those of any person


@lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(FONT.format("-Bold" if bold else ""), size)


def fitted(width, height, box_w=960, box_h=540):
    """Size and offset of a picture kept in proportion inside a box."""
    scale = min(box_w / width, box_h / height)
    w, h = max(2, round(width * scale)), max(2, round(height * scale))
    return w, h, (box_w - w) // 2, (box_h - h) // 2


def short(text, size, room, bold=False):
    """The text, cut with an ellipsis to fit `room` pixels."""
    if font(size, bold).getlength(text) <= room:
        return text
    while text and font(size, bold).getlength(text + "…") > room:
        text = text[:-1]
    return text + "…"


def _samples(panel):
    """A line of each kind, drawn like the figures' own."""
    strip = panel[SAMPLE_Y - 18:SAMPLE_Y + 18, LEGEND[0][0] - 12:]
    strip[:] = strip * .3 + np.array(BACKGROUND) * .7      # the words and samples stay readable on any picture
    for x, _word, side, guessed in LEGEND:
        ends = np.array([[x, SAMPLE_Y], [x + (GUESS_WIDTH if guessed else SAMPLE_WIDTH), SAMPLE_Y]], float)
        colour = view.shade(KEY_COLOUR, side)
        pieces, hollow = look.line(*ends, 8, look.margin(8)) if guessed else ([tuple(ends)], False)
        look.paint(panel, [(pieces, colour, side == "R", hollow)], 8 if guessed else 10)
        for end in ends if guessed else ():
            look.joint(panel, end, 8, colour)


class Film:
    """compose(t, footage) -> one 1920 x 1080 BGR frame. `texts` holds what it wrote."""

    def __init__(self, scene, moho=None):
        self.scene, self.moho, self.texts = scene, moho, []
        self.size = fitted(scene.doc["width"], scene.doc["height"])
        self._stages, self._values, self._canvases = {}, {}, {}

    def _canvas(self, name, height, width, colour=BACKGROUND):
        """A plain picture, the same buffer for every frame: a fresh one each
        time costs more than the drawing on it."""
        key = name, height, width
        if key not in self._canvases:
            plain = np.full((height, width, 3), colour, np.uint8)
            self._canvases[key] = plain, plain.copy()
        plain, canvas = self._canvases[key]
        np.copyto(canvas, plain)
        return canvas

    def _stage(self, shot):
        if shot["index"] not in self._stages:
            self._stages[shot["index"]] = view.stage(self.scene, shot)
        return self._stages[shot["index"]]

    def _footage(self, t, footage, box=(960, 540)):
        w, h, x, y = fitted(self.scene.doc["width"], self.scene.doc["height"], *box)
        image = cv2.resize(footage, (w, h), interpolation=cv2.INTER_AREA)
        for i, person in enumerate(self.scene.people):
            if person.shown[t]:
                points = person.screen[t] * [h / 2, -h / 2] + [w / 2, h / 2]
                head = (np.linalg.norm(points[person.head] - points[person.neck]) * .25 if person.top is None
                        else np.linalg.norm(points[person.top] - points[person.head]))
                view.figure(image, person, points, COLOURS[i % len(COLOURS)], 10, head, t)
        panel = self._canvas("footage", box[1], box[0])
        panel[y:y + h, x:x + w] = image
        _samples(panel)
        return panel

    def _moho(self, t, shot, solved):
        panel = self._canvas("moho", 540, 960)
        if shot["kind"] == "blank":
            return panel
        w, h, x, y = self.size
        image = self.moho.render(t, w, h).copy()
        if solved:
            empty = np.abs(image.astype(int) - BACKGROUND).max(2) <= 2
            floor = self._canvas("floor", h, w)
            camera = self.scene.position[t], self.scene.rotation[t], self.scene.fov[t]
            view.floor_grid(floor, camera, self._stage(shot)[1], self.scene.up(shot), self.scene.floor(shot),
                            self.scene.body(shot) * .5, (100, 88, 78))
            image[empty] = floor[empty]
        panel[y:y + h, x:x + w] = image
        return panel

    def _graphs(self, shot):
        """(rows, (frames, rows) values) of a solved shot's camera: a 2D camera
        does not turn, so it is told by where it is over the picture."""
        if shot["index"] not in self._values:
            self._values[shot["index"]] = ((FLAT, self.scene.flat_values(shot)) if self.scene.flat(shot)
                                           else (TURNED, self.scene.angles(shot)))
        return self._values[shot["index"]]

    @staticmethod
    def _row(rows, row):
        """(top in the numbers panel, height) of one graph."""
        return (200 + row * 108, 80) if len(rows) == 3 else (178 + row * 89, 68)

    def _numbers(self, t, shot, solved):
        panel = self._canvas("numbers", 540, 640, SIDE)
        if not solved:
            return panel
        rows, values = self._graphs(shot)
        k = t - shot["start"]
        for row, (_name, _form, least) in enumerate(rows):
            (top, height), v = self._row(rows, row), values[:, row]
            colour = ROW_COLOURS[row if len(rows) == 4 or row < 2 else 3]
            middle, half = (v.max() + v.min()) / 2, max(np.ptp(v), least) / 2
            centre, reach = top - 6 + height / 2, height / 2 - 6
            line = np.stack([np.linspace(190, 610, len(v)), centre - (v - middle) / half * reach], 1).astype(int)
            cv2.rectangle(panel, (190, top - 6), (610, top - 6 + height), (50, 42, 38), -1)
            cv2.polylines(panel, [line], False, tuple(int(c * .45) for c in colour), 1, cv2.LINE_AA)
            cv2.polylines(panel, [line[:k + 1]], False, colour, 2, cv2.LINE_AA)
            cv2.circle(panel, tuple(line[k].tolist()), 5, colour, -1, cv2.LINE_AA)
        return panel

    def _write(self, draw, xy, text, size=20, colour=(235, 235, 240), bold=False):
        self.texts.append((xy, text, size, bold))
        draw.text((xy[0] + 1, xy[1] + 1), text, font=font(size, bold), fill=(0, 0, 0))
        draw.text(xy, text, font=font(size, bold), fill=colour)

    def _centre(self, draw, box, text, size=30):
        x, y, w, h = box
        self._write(draw, (int(x + (w - font(size, True).getlength(text)) / 2), y + h // 2 - size // 2), text, size,
                    (255, 190, 110), True)

    def _labels(self, draw, t, shot):
        """The names, each with a note where its figure is held or missing."""
        for i, person in enumerate(self.scene.people):
            per_row = 1280 // LEGEND_WIDTH
            rows = (len(self.scene.people) - 1) // per_row + 1
            row, column = divmod(i, per_row)
            colour = COLOURS[i % len(COLOURS)][::-1]
            x, y = 16 + column * LEGEND_WIDTH, HEIGHT - 8 - 26 * (rows - row)
            # Somebody with no rig anywhere in the shot is not in it: nothing is missing.
            said = (HELD if person.held[t] else
                    NO_RIG if not person.shown[t] and person.present[shot["start"]:shot["end"]].any() else "")
            room = int(font(MIN_FONT, True).getlength(said)) + 10 if said else 0
            name = short(person.label, MIN_FONT, LEGEND_WIDTH - 14 - room)
            self._write(draw, (x, y), name, MIN_FONT, colour)
            if said:
                self._write(draw, (int(x + font(MIN_FONT).getlength(name)) + 10, y), said, MIN_FONT,
                            (255, 255, 255), True)

    def _words(self, draw, t, shot, solved):
        wide = self.moho is None        # no Moho panel: the numbers sit under the view from outside
        up = 270 if wide else 0
        self._write(draw, (16, 12), "1. Original video + rig", 24, bold=True)
        if wide:
            self._write(draw, (1296, 12), "2. From outside: camera (red) and characters", 22, bold=True)
        else:
            self._write(draw, (976, 12), "2. Exported Moho file", 24, bold=True)
            self._write(draw, (16, 552), "3. From outside: camera (red) and characters", 24, bold=True)
        self._labels(draw, t, shot)
        for x, word, _side, guessed in LEGEND:
            self._write(draw, (x + (GUESS_WIDTH if guessed else SAMPLE_WIDTH) + 12, SAMPLE_Y - 12), word, MIN_FONT)
        self._write(draw, (1300, 552 - up), short(f"Shot {self.scene.number(shot)}: {KIND[shot['kind']]}", 22, 604, True),
                    22, bold=True)
        self._write(draw, (1300, 616 - up), f"Frame {t + 1} (tool: {t})  {t / self.scene.fps:.1f} s")
        if not wide and shot["kind"] == "blank":
            self._centre(draw, (960, 0, 960, 540), BLANK)
        if not solved:
            message = BLANK if shot["kind"] == "blank" else NO_CAMERA
            if self.moho is not None and shot["kind"] != "blank":
                self._write(draw, (976, 500), f"{NO_CAMERA}: kept in place on screen", 20, (255, 190, 110), True)
            self._centre(draw, (1280, 40, 640, 200) if wide else (0, 540, 1280, 540), message, 26 if wide else 30)
            self._centre(draw, (1280, 760 - up, 640, 100), message, 28)
            return
        self._write(draw, (1300, 588 - up), f"Confidence: {CONFIDENCE[shot['confidence']]}")
        rows, values = self._graphs(shot)
        self._write(draw, (1300, 646 - up), FLAT_NOTE if rows is FLAT
                    else f"Focal length: vertical view {self.scene.fov[t]:.0f}°")
        if not self.scene.valid[t]:
            note = BLIND_NOTES.get(self.scene.state[t], ESTIMATED_NOTE)
            self._write(draw, (1300, 676 - up), note, MIN_FONT,
                        (255, 170, 90))
        if "rollParted" in (shot.get("quality") or {}):
            self._write(draw, (1300, 702 - up), "The camera tilt of this shot needs a look", MIN_FONT,
                        (255, 170, 90))
        for row, ((name, form, _least), value) in enumerate(zip(rows, values[t - shot["start"]])):
            y = 540 - up + self._row(rows, row)[0]
            self._write(draw, (1300, y + 4), name, MIN_FONT)
            # no "-0" for a camera that has not moved
            digits = 2 if form.startswith("×") else 0
            self._write(draw, (1300, y + 28), form.format(round(float(value), digits) + 0.), 30, bold=True)

    def compose(self, t, footage):
        shot = self.scene.shot_of(t)
        solved = self.scene.solved(shot)
        outside = self._canvas("outside", 540, 1280)
        if solved:
            view.outside(outside, self.scene, shot, t, self._stage(shot), COLOURS)
        out = self._canvas("film", HEIGHT, WIDTH)
        if self.moho is None:
            out[:, :1280] = self._footage(t, footage, (1280, HEIGHT))
            out[:270, 1280:] = cv2.resize(outside, (640, 270), interpolation=cv2.INTER_AREA)
            out[270:810, 1280:] = self._numbers(t, shot, solved)
            out[269:271, 1280:] = 12
            out[:, 1279:1281] = 12
        else:
            out[:540, :960] = self._footage(t, footage)
            out[:540, 960:] = self._moho(t, shot, solved)
            out[540:, :1280] = outside
            out[540:, 1280:] = self._numbers(t, shot, solved)
            out[539:541] = 12
            out[:540, 959:961] = 12
            out[540:, 1279:1281] = 12
        picture = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        self.texts = []
        self._words(ImageDraw.Draw(picture), t, shot, solved)
        return cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
