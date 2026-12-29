# clip2rig and other tools

Tools that turn a video into motion, and how they differ from clip2rig. All of these are worth a look. Read on their own pages on 28 December 2026.

| Tool | How it differs |
|---|---|
| [DeepMotion Animate 3D](https://www.deepmotion.com/animate-3d) | Runs in the cloud, in your browser. Up to 8 people from one video. FBX, BVH, GLB. Nothing to install; your video is uploaded |
| [Rokoko Vision](https://www.rokoko.com/products/vision) | In the browser, processed online. FBX and BVH. The free plan has 30 seconds a month |
| [FreeMoCap](https://github.com/freemocap/freemocap) | Free, on your own machine, AGPL-3.0. Made for recording yourself; one camera is the minimum, three are recommended |
| [RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap) | A Windows app for NVIDIA cards (Linux and macOS are experimental) around several 3D models. One or several people, fingers, faces, foot contacts you can correct, moving cameras. Puts the motion on Mixamo, Unreal, VRM and PMX characters; exports FBX, BVH and Blender projects with the video and camera. Has a command line and a guide for agents. **For many readers the better choice**: take it if you want a character at the end, work on Windows, or have one continuous shot. Its guides warn that cuts can break the tracking of a moving camera in one model, and tell you to trim to a continuous shot for another; we found nothing in them on keeping who is who across cuts |
| [Cascadeur](https://cascadeur.com/blog/view/cascadeur-2026-3-mcp-facial-animation-creature-animation) | A full animation program. Its MCP server lets an agent such as Claude Code create and edit animation in it, and it has mocap cleaning. Video mocap runs online, on credits. The free plan is for non-commercial use and has no FBX export. A good place to go on with a 3D rig |
| [Kinesia](https://github.com/flyaurelien/kinesia) | Several people as 3D bodies (SAM 3D Body) on one floor, onto your characters in Blender, with skills for Claude Code. Its code is CC0. Published benchmark results: its 3D evidence is stronger than ours. It asks for an NVIDIA card or a Mac with 32 GB, and used 24 to 30 GB in its own tests; the full pipeline is for a fixed camera |
| [Motion2MixamoRig](https://github.com/MaxLiu22/Motion2MixamoRig) | One person, in the picture from head to toe, onto a Mixamo character you can use at once. Has a Blender extension that installs in a few clicks, runs without an NVIDIA card, and has a page for agents. You fetch the SMPL-X body model yourself |
| [mixamo-llm-mocap](https://github.com/squall01337/mixamo-llm-mocap) | One or two people filmed by a locked camera, onto any Mixamo character, with foot locks and fingers. Built to be run by an AI agent. Needs about 8 GB of card memory |
| [GVHMR](https://github.com/zju3dv/GVHMR) | Research code: 3D body motion in the world from one video, also with a moving camera. Its licence rules out animation production |
| [Mocapy](https://github.com/justinjohn0306/Mocapy) | Video or webcam to BVH with MediaPipe. Light, no graphics card needed |

Several people, camera files and a small graphics card are not special: tools above have them too. Take clip2rig when your clip has cuts and
people who come back after them, when an agent should do the work, or when you need to see which joints were guessed. Take another one when
you want the motion on a character at once, or have one person in one shot.
