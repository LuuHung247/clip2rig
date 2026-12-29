"""What the screen "people of a scene" needs: one more job on an uploaded video, and a scene whose people change."""

import unittest
from unittest import mock

import server
from clip2rig.web import job_records, check_runs
from tests.test_interchange_api import HOST, MEDIA, SCENE, Base


class MorePeople(Base):
    def setUp(self):
        super().setUp()
        (self.jobs / "alpha" / "preview.mp4").write_bytes(b"video")
        job_records.jobs["alpha"]["media"] = MEDIA

    def copy(self, job="alpha", **body):
        return self.client.post(f"/api/videos/{job}/copy", headers=HOST, json=body)

    def test_the_next_person_gets_a_job_on_the_same_video_without_another_upload(self):
        answer = self.copy(name="zoë.mp4 · Ann")
        self.assertEqual(answer.status_code, 201)
        made = answer.get_json()
        self.assertNotEqual(made["id"], "alpha")
        self.assertEqual((made["status"], made["name"], made["media"]), ("ready", "zoë.mp4 · Ann", MEDIA))
        preview = self.jobs / made["id"] / "preview.mp4"
        self.assertEqual(preview.read_bytes(), b"video")
        self.assertFalse(made.get("subjectAnchors"))
        with mock.patch.dict(job_records.jobs, {}, clear=True):       # after a restart
            self.assertEqual(job_records.disk_job(made["id"])["status"], "ready")

    def test_a_video_not_yet_prepared_cannot_be_copied(self):
        job_records.jobs["alpha"] = {"id": "alpha", "name": "a", "status": "preparing"}
        self.assertEqual(self.copy().status_code, 409)
        self.assertEqual(self.copy("nobody").status_code, 404)

    def test_a_name_that_is_no_text_is_refused(self):
        self.assertEqual(self.copy(name=["x"]).status_code, 400)


class ChangedPeople(Base):
    def setUp(self):
        super().setUp()
        job_records.jobs["gamma"] = {"id": "gamma", "name": "g", "status": "complete", "media": MEDIA}
        patch = mock.patch.object(check_runs, "check_scene")
        self.checked = patch.start()
        self.addCleanup(patch.stop)

    def put(self, *jobs, scene=SCENE):
        return self.client.put(f"/api/scenes/{scene}", headers=HOST,
                               json={"members": [{"job": job, "label": job} for job in jobs], "by": "user"})

    def test_who_stays_keeps_the_id_and_a_newcomer_gets_an_unused_one(self):
        answer = self.put("beta", "gamma")
        self.assertEqual(answer.status_code, 200)
        self.assertEqual([(m["id"], m["job"]) for m in answer.get_json()["members"]], [("P2", "beta"), ("P3", "gamma")])
        self.assertEqual(self.get(f"scenes/{SCENE}").get_json()["name"], "Zoë & Björn")
        self.checked.assert_called_once_with(SCENE)

    def test_a_refused_change_leaves_the_scene_as_it_was(self):
        job_records.jobs["gamma"]["status"] = "running"
        for jobs in ((), ("alpha", "gamma"), ("alpha", "alpha")):
            self.assertEqual(self.put(*jobs).status_code, 400, jobs)
        self.assertEqual(len(self.get(f"scenes/{SCENE}").get_json()["members"]), 2)
        self.assertEqual(self.put("alpha", scene="0" * 32).status_code, 404)


if __name__ == "__main__":
    unittest.main()
