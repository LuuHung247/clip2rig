"""/api/outputs (JSON) and /outputs (HTML). Reading starts no work a person would
notice: a summary that is out of date is read again on its own thread. Names and
the bin change by PATCH, DELETE and POST only, so no link on a page can do it."""

from flask import abort, make_response, request, send_file

from clip2rig import scenes as scene_store
from clip2rig.camera import service as camera_service
from clip2rig.interchange import quality
from clip2rig.interchange import service as motion_service
from clip2rig.outputs import page, words
from clip2rig.outputs.catalog import KINDS, MARK, Catalog, Refused
from clip2rig.outputs.summary import POSTER, SHEET, Summaries

MAX_NAME = 120
KIND = f"<any({', '.join(KINDS)}):kind>"


class Products:
    """What the pages and the list say. host: the server module."""

    def __init__(self, host):
        self.host = host
        self.catalog, self.summaries = Catalog(host), Summaries(host)

    def camera_running(self, entry):
        with self.host.cameras.lock:
            live = self.host.cameras.running.get(str(self.host.JOBS / entry["cameraJob"]))
            return dict(live) if live else None

    def brief(self, entry):
        """What the list shows of a product."""
        kind, product_id, jobs = entry["kind"], entry["id"], entry["members"]
        known, media = self.summaries.of(entry), entry["media"]
        store, version = str(self.summaries.store(entry)), known["pictures"] and known["pictures"]["stamp"]
        state = words.state(entry, self.camera_running(entry))
        here = f"/api/outputs/{kind}/{product_id}"
        unmade = entry.get("build") and kind == "video"       # its page shows the people being made
        tracked = not unmade and state["code"] != "ready" and any(member["job"]["tracked"] for member in jobs)
        film, drawing = known["film"], self.host.films.status(store)
        quality = words.checking(known["quality"], self.host.checks.status(store))
        if known["updating"]:
            quality, film = words.reading(), film and words.earlier(film)
        return {
            "kind": kind, "id": product_id, "name": entry["name"], "createdAt": entry["createdAt"],
            "url": f"/?{'people' if unmade else kind}={product_id}", "page": f"/outputs/{kind}/{product_id}", "api": here,
            "seconds": media["frameCount"] / media["fps"] if media else None,
            "people": [{"id": member["id"], "label": member.get("label") or member["id"],
                        "url": f"/?video={member['job']['id']}"} for member in jobs] if tracked else [],
            "camera": (self.host.JOBS / entry["cameraJob"] / camera_service.CAMERA_FILE).is_file(),
            "tracked": tracked, "state": state,
            "quality": quality if tracked else None,
            "updating": known["updating"],
            "base": f"/api/{'scenes' if kind == 'scene' else 'videos'}/{product_id}",
            "video": f"/api/videos/{jobs[0]['job']['id']}/video" if jobs[0]["job"]["previewSize"] else None,
            "pictures": {**known["pictures"], "posterUrl": f"{here}/{POSTER}?v={version}",
                         "sheetUrl": f"{here}/{SHEET}?v={version}"} if version else None,
            "film": {**film, "url": f"{here}/film.mp4?v={film['sha'][:12]}"} if film else None,
            "filmJob": {key: drawing[key] for key in ("state", "progress", "error")} | {
                "waiting": bool(drawing.get("waiting") or drawing.get("queued"))},
        }

    def listed(self, entry):
        """For the web page: no single findings, which only the product's own page shows."""
        found = self.brief(entry)
        if found["quality"]:
            found["quality"] = {key: value for key, value in found["quality"].items() if key not in ("places", "blockers")}
        return {**found, "versions": self.versions(entry)}

    @staticmethod
    def versions(entry):
        """The older ones of this clip. Named only: their pictures are made when somebody opens one."""
        return [{"kind": older["kind"], "id": older["id"], "name": older["name"], "createdAt": older["createdAt"],
                 "url": f"/?{older['kind']}={older['id']}", "page": f"/outputs/{older['kind']}/{older['id']}",
                 "state": words.state(older)} for older in entry["versions"]]

    def full(self, entry):
        """Everything, with an address for every file."""
        found, media = self.brief(entry), entry["media"]
        base, camera = found["base"], found["camera"]
        if found["quality"]:
            shown = [{**place, "picture": f"{base}/motion/quality/{place['picture']}"} if "picture" in place else place
                     for place in found["quality"]["places"]]
            found["quality"] = {**found["quality"], "places": shown}
        formats = [item.FORMAT for item in motion_service.registry().values()]
        whole = [{"key": item["key"], "label": item["label"], "url": f"{base}/motion/export?format={item['key']}"}
                 for item in formats if camera or "characters" in item["carries"]] if found["tracked"] else []
        people = found["people"]
        if entry["kind"] == "scene" and len(people) > 1:
            people = [{**person, "exports": [
                {"key": item["key"], "label": item["label"],
                 "url": f"{base}/motion/export?format={item['key']}&member={person['id']}"}
                for item in formats if "characters" in item["carries"]]} for person in people]
        solved = f"/api/videos/{entry['cameraJob']}/camera/export?format="
        return {**found, "people": people, "exports": whole,
                "cameraExports": [{"key": item["key"], "label": item["label"], "url": solved + item["key"]}
                                  for item in camera_service.format_list(camera_service.registry())] if camera else [],
                "width": media["width"] if media else None, "height": media["height"] if media else None,
                "fps": media["fps"] if media else None, "frameCount": media["frameCount"] if media else None,
                "versions": self.versions(entry)}

    def opened(self, kind, product_id):
        """of(), for someone who looks at this one: a result of older rules is checked again."""
        entry = self.of(kind, product_id)
        self.host.recheck(kind, product_id)
        return entry

    def of(self, kind, product_id):
        """The product with the older versions of its clip, or 404."""
        entry = next((entry for entry in self.catalog.products() if (entry["kind"], entry["id"]) == (kind, product_id)),
                     None) or self.catalog.find(kind, product_id)
        if entry is None:
            abort(404)
        return entry


def register(app, host):
    """Adds the routes; host is the server module. Returns the Products."""
    products = Products(host)
    broken = lambda: scene_store.broken_files(host.SCENES)  # noqa: E731

    def everything(entries):
        return [products.full(entry) for entry in entries]

    @app.get("/api/outputs")
    def list_outputs():
        """All products with every address. ?view=list: as the web page needs them; ?view=removed: the bin."""
        view = request.args.get("view", "")
        if view not in ("", "list", "removed"):
            return {"error": "view is list or removed."}, 400
        known = products.catalog.entries()
        entries = products.catalog.products(view == "removed", known)
        found = everything(entries) if not view else [products.listed(entry) for entry in entries]
        return {"products": found, "broken": broken(),
                **({"formats": [{key: item.FORMAT[key] for key in ("key", "label", "carries")}
                                for item in motion_service.registry().values()],
                    "removed": len(products.catalog.products(True, known)),
                    "stopped": host.stopped_uploads(), "notice": host.book_notice()} if view == "list" else {})}

    @app.get(f"/api/outputs/{KIND}/<product_id>")
    def show_output(kind, product_id):
        return everything([products.opened(kind, product_id)])[0]

    def sent():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="JSON data is needed.")
        return payload

    def person_only(payload):
        if payload.get("by") != "user":
            abort(403, description="Only a person can delete or restore a product.")

    @app.patch(f"/api/outputs/{KIND}/<product_id>")
    def rename_output(kind, product_id):
        name = sent().get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > MAX_NAME:
            return {"error": f"The name needs 1 to {MAX_NAME} characters."}, 400
        products.of(kind, product_id)
        if kind == "scene":
            scene_store.rename_scene(host.SCENES, scene_store.load_scene(host.SCENES, product_id), name.strip())
        else:
            host.rename_job(product_id, name.strip())
        return {"name": name.strip()}

    @app.delete(f"/api/outputs/{KIND}/<product_id>")
    def remove_output(kind, product_id):
        """{"by": "user", "clip": true}: with the older versions of the clip."""
        payload = sent()
        person_only(payload)
        try:
            gone = products.catalog.remove(kind, product_id, payload.get("clip") is True)
        except Refused as error:
            return {"error": str(error)}, 409
        return {"removed": len(gone)} if gone else (abort(404))

    @app.post(f"/api/outputs/{KIND}/<product_id>/restore")
    def restore_output(kind, product_id):
        payload = sent()
        person_only(payload)
        back = products.catalog.restore(kind, product_id, payload.get("clip") is True)
        return {"restored": len(back)} if back else (abort(404))

    @app.get(f"/api/outputs/{KIND}/<product_id>/<any('{POSTER}', '{SHEET}'):name>")
    def output_picture(kind, product_id, name):
        path = products.summaries.picture(products.of(kind, product_id), name)
        if path is None:
            abort(404)
        # The address names the drawing, so a browser may keep it.
        kept = request.args.get("v") == path.parent.name
        return send_file(path, mimetype="image/jpeg", max_age=31536000 if kept else 0)

    @app.get(f"/api/outputs/{KIND}/<product_id>/film.mp4")
    def output_film(kind, product_id):
        entry = products.of(kind, product_id)
        path = products.summaries.film(entry)
        asked = request.args.get("v")       # the start of the name of the data the film was drawn from
        if asked and (path is None or not path.parent.name.startswith(asked)):
            path = next((film for film in products.summaries.store(entry).glob(f"*/{quality.FILM}")
                         if len(asked) >= 12 and film.parent.name.startswith(asked)), None)
            if path is None:
                return {"error": host.NEWER_FILM}, 409
        if path is None:
            abort(404)
        return send_file(path, mimetype="video/mp4", conditional=True, max_age=0)

    def html(text):
        response = make_response(text)
        response.headers["Cache-Control"] = "no-store"
        return response

    def tried():
        return max(0, request.args.get("tried", 0, type=int))

    @app.get("/outputs")
    def outputs_page():
        return html(page.index(everything(products.catalog.products()), broken(), tried()))

    @app.get(f"/outputs/{KIND}/<product_id>")
    def output_page(kind, product_id):
        return html(page.single(everything([products.opened(kind, product_id)])[0], tried()))

    return products


__all__ = ["MARK", "Products", "register"]
