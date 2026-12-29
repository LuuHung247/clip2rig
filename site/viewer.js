"use strict";
// Draws the exported rigs over the film and from outside. Data: data/*.json, made from motion.json.
const $ = id => document.getElementById(id);
const film = $("film"), over = $("over"), turn = $("turn"), dope = $("dope"), time = $("time"), play = $("play");
const CLIPS = [["three_people", "Three people, six shots"], ["hold_hands", "Two people"], ["boxing_moving_camera", "Moving camera"]];
const PARTS = [["head", ["neck", "head"]], ["body", ["hip", "spine", "shoulder_L", "shoulder_R"]],
  ["left arm", ["upper_arm_L", "forearm_L", "hand_L"]], ["right arm", ["upper_arm_R", "forearm_R", "hand_R"]],
  ["left leg", ["hip_L", "thigh_L", "shin_L", "foot_L"]], ["right leg", ["hip_R", "thigh_R", "shin_R", "foot_R"]]];
const MEASURED = 0, INFERRED = 1, MISSING = 2;
const START = { yaw: -.7, pitch: .3 };
let clip = null, frame = 0, view = { ...START }, showRig = true;

const color = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const sideColor = bone => /_L$/.test(bone) ? color("--blue") : /_R$/.test(bone) ? color("--red") : null;

function surface(canvas) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h); g.lineCap = g.lineJoin = "round";
  return { g, w, h };
}

function drawFigure(g, person, points, middle, width) {
  person.joints.forEach((joint, j) => {
    if (joint.parent < 0 || !points[j] || !points[joint.parent]) return;
    const guess = person.guess[frame][j] === "1";
    g.strokeStyle = sideColor(joint.bone) || middle; g.lineWidth = width;
    g.setLineDash(guess ? [width, width * 2] : []);
    g.beginPath(); g.moveTo(...points[joint.parent]); g.lineTo(...points[j]); g.stroke();
  });
  g.setLineDash([]); g.fillStyle = middle;
  points.forEach(p => { if (p) { g.beginPath(); g.arc(p[0], p[1], width * .75, 0, 7); g.fill(); } });
}

function drawName(g, name, points, w) {
  const [x, y] = points.reduce((top, p) => p[1] < top[1] ? p : top);
  g.font = "600 13px system-ui, sans-serif";
  const wide = g.measureText(name).width + 10, left = Math.max(2, Math.min(x - wide / 2, w - wide - 2)), top = Math.max(2, y - 30);
  g.fillStyle = "#1c2427"; g.fillRect(left, top, wide, 19);
  g.fillStyle = "#fff"; g.fillText(name, left + 5, top + 14);
}

const triple = (list, i) => [list[3 * i], list[3 * i + 1], list[3 * i + 2]];
const pair = (list, i) => [list[2 * i], list[2 * i + 1]];

function drawOver() {
  const { g, w, h } = surface(over);
  if (!showRig) return;
  for (const person of clip.people) {
    if (person.visible[frame] !== "1") continue;
    const points = person.joints.map((_, j) => pair(person.screen[frame], j)).map(([x, y]) => [x * w / 1e4, y * h / 1e4]);
    g.globalAlpha = .55; drawFigure(g, person, points, "#fff", Math.max(5, w / 90)); g.globalAlpha = 1;
    drawFigure(g, person, points, "#fff", Math.max(2.5, w / 190));
    drawName(g, person.name, points, w);
  }
}

function drawTurn() {
  const { g, w, h } = surface(turn);
  const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
  const flat = ([x, y, z]) => [x * cy + z * sy, (z * cy - x * sy) * sp - y * cp];
  // Fit the whole film into the pane from this side.
  const all = clip.outline.map(flat), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const size = Math.min(w * .86 / (right - left), h * .84 / (bottom - top));
  const project = p => {
    const [x, y] = flat(p);
    return [w / 2 + (x - (left + right) / 2) * size, h / 2 + (y - (top + bottom) / 2) * size];
  };
  const line = (points, stroke, width, close) => {
    g.strokeStyle = stroke; g.lineWidth = width; g.beginPath();
    points.map(project).forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p));
    if (close) g.closePath(); g.stroke();
  };
  const camera = clip.camera[frame], eye = camera.slice(0, 3), corners = [0, 1, 2, 3].map(i => triple(camera, i + 1));
  line(clip.camera.map(c => c.slice(0, 3)), color("--rule"), 2);
  corners.forEach(c => line([eye, c], color("--rule"), 1));
  line(corners, color("--soft"), 1.5, true);
  for (const person of clip.people)
    if (person.visible[frame] === "1")
      drawFigure(g, person, person.joints.map((_, j) => project(triple(person.world[frame], j))), color("--ink"), Math.max(2.5, w / 200));
  const [x, y] = project(eye);
  g.fillStyle = color("--ink"); g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.fill();
  g.font = "13px system-ui, sans-serif"; g.fillText("camera", Math.min(x + 9, w - 52), y + 4);
}

// Points that bound the film in space: every tenth frame of the cameras and the people.
function outlineOf(next) {
  const points = [];
  for (let t = 0; t < next.frames; t += 10) {
    for (let i = 0; i < 5; i++) points.push(triple(next.camera[t], i));
    for (const person of next.people)
      if (person.visible[t] === "1") person.joints.forEach((_, j) => points.push(triple(person.world[t], j)));
  }
  return points;
}

function drawRun(g, state, x, y, width) {
  if (state === MISSING) { g.strokeStyle = color("--red"); g.lineWidth = 1; g.strokeRect(x + .5, y + 1.5, Math.max(1, width - 1), 7); return; }
  g.fillStyle = color("--blue");
  if (state === MEASURED) g.fillRect(x, y + 1, width, 8);
  else for (let at = x + 1; at < x + width; at += 4) g.fillRect(at, y + 1, 2, 8);
}

const LABELS = 78;
function drawDope() {
  dope.style.height = `${clip.people.length * PARTS.length * 11 + clip.people.length * 20}px`;
  const { g, w } = surface(dope), step = (w - LABELS) / clip.frames;
  const ink = color("--ink"), soft = color("--soft");
  let y = 0;
  for (const person of clip.people) {
    g.font = "600 12px system-ui, sans-serif"; g.fillStyle = ink; g.fillText(person.name, 0, y + 13); y += 18;
    g.font = "11px system-ui, sans-serif";
    for (const [label, bones] of PARTS) {
      g.fillStyle = soft; g.fillText(label, 0, y + 9);
      const own = person.joints.flatMap((joint, j) => bones.includes(joint.bone) ? [j] : []);
      const stateAt = t => person.visible[t] === "1" ? Math.max(...own.map(j => +person.states[t][j])) : null;
      for (let start = 0, end; start < clip.frames; start = end) {
        const state = stateAt(start);
        for (end = start + 1; end < clip.frames && stateAt(end) === state; end++);
        if (state !== null) drawRun(g, state, LABELS + start * step, y, (end - start) * step);
      }
      y += 11;
    }
  }
  g.fillStyle = ink; g.fillRect(LABELS + (frame + .5) * step - 1, 0, 2, y);
}

const shotText = () => clip.cuts ? `Shot ${clip.cuts.filter(cut => cut <= frame).length} of ${clip.cuts.length} · ` : "";

function draw() {
  if (!clip) return;
  drawOver(); drawTurn(); drawDope();
  time.value = frame; $("frame").textContent = shotText() + `Frame ${frame} of ${clip.frames - 1}`;
}

function show(t, seek) {
  frame = Math.max(0, Math.min(clip.frames - 1, t));
  if (seek) film.currentTime = (frame + .5) / clip.fps;
  draw();
}

const frameAt = seconds => Math.floor(seconds * clip.fps + .01);
function follow() {
  // The callback says which picture is on the screen, so the rig never runs ahead of the film.
  if (film.requestVideoFrameCallback) film.requestVideoFrameCallback((_, meta) => { if (clip) show(frameAt(meta.mediaTime)); follow(); });
  else { if (clip && !film.paused) show(frameAt(film.currentTime)); requestAnimationFrame(follow); }
}

async function load(name) {
  clip = null; film.pause(); $("frame").textContent = "Loading";
  for (const b of $("clips").children) b.setAttribute("aria-pressed", b.value === name);
  const answer = await fetch(`data/${name}.json`);
  if (!answer.ok) throw new Error(`data/${name}.json: ${answer.status}`);
  const next = await answer.json();
  film.src = `media/${name}.mp4`; film.poster = `media/${name}.jpg`;
  clip = { ...next, outline: outlineOf(next) }; view = { ...START }; time.max = clip.frames - 1;
  $("files").innerHTML = `Take the files of this film: ${clip.files.map(([file, label]) => `<a href="files/${file}" download>${label}</a>`).join(", ")}.`;
  show(0, true);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) film.play().catch(() => {});
}
const open = name => load(name).catch(error => { $("frame").textContent = `Could not load the film (${error.message})`; });

for (const [name, label] of CLIPS) {
  const button = document.createElement("button");
  button.type = "button"; button.value = name; button.textContent = label;
  button.addEventListener("click", () => open(name));
  $("clips").append(button, " ");
}
play.addEventListener("click", () => film.paused ? film.play() : film.pause());
film.addEventListener("play", () => { play.textContent = "Pause"; });
film.addEventListener("pause", () => { play.textContent = "Play"; });
$("rig").addEventListener("click", () => { showRig = !showRig; $("rig").setAttribute("aria-pressed", showRig); draw(); });
time.addEventListener("input", () => { film.pause(); show(+time.value, true); });
dope.addEventListener("pointerdown", scrub);
dope.addEventListener("pointermove", event => { if (event.buttons) scrub(event); });
function scrub(event) {
  if (!clip) return;
  film.pause(); show(Math.floor((event.offsetX - LABELS) / (dope.clientWidth - LABELS) * clip.frames), true);
}
turn.addEventListener("pointerdown", event => turn.setPointerCapture(event.pointerId));
turn.addEventListener("pointermove", event => { if (event.buttons) rotate(event.movementX * .01, event.movementY * .01); });
turn.addEventListener("keydown", event => {
  const move = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[event.key];
  if (move) { event.preventDefault(); rotate(...move); }
});
function rotate(yaw, pitch) {
  view = { yaw: view.yaw + yaw, pitch: Math.max(-1.4, Math.min(1.4, view.pitch + pitch)) };
  if (clip) drawTurn();
}
addEventListener("resize", draw);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
follow();
open(CLIPS[0][0]);
