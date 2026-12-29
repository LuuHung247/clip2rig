"""The pages under /outputs: every product in words and links, made by the server.
No JavaScript, nothing told only by colour or picture, nothing that changes data.
They are what the owner gives to an AI that browses, and what a screen reader reads."""

from datetime import datetime, timedelta, timezone
from html import escape

from clip2rig.outputs import words

# The container runs on UTC; the reader is in Vietnam.
HERE = timezone(timedelta(hours=7))
STYLE = """
:root{color-scheme:dark;font:16px/1.55 'IBM Plex Sans','Segoe UI',sans-serif;color:#f3f1f7;background:#13131a}
body{max-width:1100px;margin:0 auto;padding:24px 20px 60px}a{color:#cdb9ff}h1{line-height:1.15;margin:0 0 8px}
article{margin-top:34px;padding-top:26px;border-top:1px solid #343242}h2{margin:0 0 4px}h2{margin-top:20px}h3,article h1~h2{margin:20px 0 4px;font-size:1rem}
p{margin:4px 0}ul,ol{margin:4px 0;padding-left:22px}img,video{max-width:100%;height:auto;border-radius:8px;background:#0d0c13}
.files li{display:inline-block;margin:0 16px 6px 0}.files{padding:0;list-style:none}small,.muted{color:#b3afc2}
dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 16px;margin:8px 0}dt{color:#b3afc2}dd{margin:0}
"""
RELOAD_SECONDS, RELOADS = 10, 20
# The icon of ui/index.html. Without one a browser asks for /favicon.ico, which is not there.
ICON = ("data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 16 16%27%3E%3Crect width=%2716%27 "
        "height=%2716%27 rx=%274%27 fill=%27%23221d31%27/%3E%3Cpath d=%27M4 12 8 4l4 8%27 fill=%27none%27 "
        "stroke=%27%23cdb9ff%27 stroke-width=%272%27/%3E%3C/svg%3E")
MEANING = """<h2>How to read this</h2>
<ul>
<li>Passed: the automatic check saw no fault. Needs a look: there are doubts, watch the video. Not passed: there is a clear fault.
Not checked, waiting to be checked, being checked: no result for the current data yet; an "earlier result" is for data
or a way of checking from before, and is out of date. Reading again: reload the page in a few seconds.</li>
<li>Frames count from 1. Times are minutes:seconds.</li>
<li>Picture sheet: 12 frames spread over the clip, with the skeleton drawn on the person. Preview film: top left is the video with the skeleton,
top right the Moho file, bottom left the camera and characters seen from outside, bottom right the camera numbers.</li>
<li>This page is for reading and downloading only. The same content as JSON: <a href="/api/outputs">/api/outputs</a>.</li>
</ul>"""


def _link(url, text):
    return f'<a href="{escape(url)}">{escape(text)}</a>'


def _day(stamp):
    return f"{datetime.fromtimestamp(stamp, HERE):%d/%m/%Y %H:%M}"


def _people(product):
    """Named only when the label says more than the ID."""
    if not product["people"]:
        return "nobody has a skeleton yet"
    named = [person["label"] if person["label"].startswith(person["id"]) or product["kind"] == "video"
             else f"{person['id']} {person['label']}" for person in product["people"]]
    return f"{len(named)} people ({', '.join(named)})" if product["kind"] == "scene" else "1 person"


def _place(place):
    frames = f"frames {place['from']}" + (f" to {place['to']}" if place["to"] != place["from"] else "")
    times = place["fromTime"] + (f" to {place['toTime']}" if place["toTime"] != place["fromTime"] else "")
    who = f"{place['person']}, " if place["person"] else ""
    kind = "Fault" if place["serious"] else "Needs a look"
    note = f" ({place['note']})" if place.get("note") else ""
    picture = f" {_link(place['picture'], 'picture of this stretch')}" if place.get("picture") else ""
    return f"<li>{kind}: {escape(who)}{frames}, {times}. {escape(place['what'])}{escape(note)}{picture}</li>"


def _quality(product):
    quality = product["quality"]
    if quality is None:
        return ""
    out = [f"<h3>Quality: {escape(quality['text'])}</h3>"]
    if quality["blockers"]:
        out.append("<p>Not passed because:</p><ul>" + "".join(f"<li>{escape(item)}</li>" for item in quality["blockers"])
                   + "</ul>")
    if quality["places"]:
        out.append("<ol>" + "".join(_place(place) for place in quality["places"]) + "</ol>")
    elif quality["verdict"] == "PASS":
        out.append("<p>Nothing needs a look.</p>")
    if quality["unchecked"]:
        out.append(f"<p>Not checked: {escape(quality['unchecked'])}.</p>")
    return "".join(out)


def _files(title, exports):
    if not exports:
        return ""
    links = "".join(f"<li>{_link(item['url'], item['label'])}</li>" for item in exports)
    return f'<h3>{escape(title)}</h3><ul class="files">{links}</ul>'


def _watch(product):
    film, links = product["film"], []
    if film:
        links.append(_link(film["url"], f"{film['text']} (mp4)"))
    if product["video"]:
        links.append(_link(product["video"], "Original video (mp4)"))
    if product["pictures"]:
        links.append(_link(product["pictures"]["sheetUrl"], "Sheet of 12 frames with skeleton (jpg)"))
        links.append(_link(product["pictures"]["posterUrl"], f"Frame {product['pictures']['poster']} with skeleton (jpg)"))
    links.append(_link(product["url"], "Open in clip2rig"))
    missing = "" if film or not product["tracked"] else f"<p>{_no_film(product['filmJob'])}</p>"
    return f"<h3>Watch</h3>{missing}<ul>" + "".join(f"<li>{link}</li>" for link in links) + "</ul>"


def _no_film(job):
    if job["state"] == "running":
        return "The preview film is waiting for the machine to be free." if job["waiting"] else \
            f"Making the preview film, {words.percent(job['progress'])}."
    return "No preview film yet. See the picture sheet and the original video."


def _product(product, heading="h2"):
    facts = [("State", product["state"]["text"]),
             ("Length", f"{words.clock(product['seconds'])}, {product['frameCount']} frames, "
                        f"{product['fps']:.4g} frames per second" if product["seconds"] else "unknown"),
             ("Picture size", f"{product['width']} × {product['height']}" if product["width"] else "unknown"),
             ("People", _people(product)), ("Camera", "yes" if product["camera"] else "not solved"),
             ("Created", _day(product["createdAt"]))]
    pictures = product["pictures"]
    shown = "".join(f"<dt>{name}</dt><dd>{escape(str(value))}</dd>" for name, value in facts)
    sheet = "" if not pictures else (
        f'<p><img loading="lazy" src="{escape(pictures["sheetUrl"])}" width="{pictures["tile"][0] * pictures["columns"]}" '
        f'height="{pictures["tile"][1] * 3}" alt="12 frames of {escape(product["name"])}, skeleton drawn on the person: frames '
        f'{", ".join(map(str, pictures["frames"]))}"></p>')
    old = "".join(f"<li>{_link(item['page'], item['name'])}, {_day(item['createdAt'])}</li>" for item in product["versions"])
    note = "<p>Reading this product's results again. Reload the page in a few minutes.</p>" if product["updating"] else ""
    return (f'<article id="{product["kind"]}-{escape(product["id"])}"><{heading}>'
            f'{_link(product["page"], product["name"]) if heading == "h2" else escape(product["name"])}</{heading}>'
            f"<dl>{shown}</dl>{note}{sheet}{_watch(product)}{_quality(product)}"
            f"{_files('Download the whole product' if product['kind'] == 'scene' else 'Download', product['exports'])}"
            + "".join(_files(f"Download {person['id']} alone", person.get("exports")) for person in product["people"])
            + _files("Download the camera alone", product["cameraExports"])
            + (f"<h3>Older versions of this clip</h3><ul>{old}</ul>" if old else "") + "</article>")


def _document(title, body, reading="", tried=0):
    """reading: the address to load again while something on the page is still being read. tried: how many
    times it has loaded itself; it stops when that does not help."""
    again = ""
    if reading:
        told = "Still not read after several reloads."
        if tried < RELOADS:
            again = f'<meta http-equiv="refresh" content="{RELOAD_SECONDS};url={escape(reading)}?tried={tried + 1}">'
            told = f"The page reloads itself in {RELOAD_SECONDS} seconds."
        body = (f"<p>Reading the results again, what is ready is shown below. {told} {_link(reading, 'Reload now')}</p>{body}")
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>{escape(title)}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="{ICON}">{again}<style>{STYLE}</style></head>'
            f"<body><main>{body}</main></body></html>")


def index(products, broken=(), tried=0):
    rows = "".join(
        f'<li><a href="#{product["kind"]}-{escape(product["id"])}">{escape(product["name"])}</a>: '
        f'{escape(product["state"]["text"] if product["state"]["code"] != "done" else product["quality"]["text"])}</li>'
        for product in products)
    damaged = f"<p>Damaged scene files that cannot be read: {escape(', '.join(broken))}.</p>" if broken else ""
    return _document(
        f"clip2rig results ({len(products)} products)",
        f"<h1>clip2rig results</h1><p>Each product is one clip: a video turned into 2D skeletons and a camera for use "
        f"in Moho, Blender, After Effects and other software. {_link('/', 'To clip2rig')}</p>{damaged}{MEANING}"
        f"<h2>{len(products)} products</h2><ol>{rows}</ol>" + "".join(_product(product) for product in products),
        "/outputs" if any(product["updating"] for product in products) else "", tried)


def single(product, tried=0):
    # Its name is the heading of the page, so its parts are one level up from the list.
    shown = _product(product, "h1").replace("<h3>", "<h2>").replace("</h3>", "</h2>")
    return _document(f"{product['name']} · clip2rig results",
                     f"<p>{_link('/outputs', 'All products')}</p>{shown}", product["page"] if product["updating"] else "", tried)
