-- clip2rig camera calibration for Moho.
--
-- Sets known pan / tilt / roll / track values on an EMPTY scratch document,
-- reads doc:GetCameraMatrix(frame, m) and writes the results to
-- clip2rig_camera_calibration.txt in your home folder. Then run:
--   python -m clip2rig.camera.export.moho_calibration <that file>
--
-- Install: copy into <custom content>/scripts/menu/ and reload scripts.
-- NOT yet run in a real Moho.

ScriptName = "RS_CameraCalibration"

RS_CameraCalibration = {}

function RS_CameraCalibration:Name() return "clip2rig Camera Calibration" end
function RS_CameraCalibration:Version() return "1.0" end
function RS_CameraCalibration:Description() return "Measure the camera angle conventions" end
function RS_CameraCalibration:Creator() return "clip2rig" end
function RS_CameraCalibration:UILabel() return "clip2rig Camera Calibration" end

-- track x, y, z, roll, tilt, pan (radians). Zoom stays 2 so that whatever
-- constant scale the matrix contains cancels out. The first row is the baseline.
local PROBES = {
	{0, 0, 3.732051, 0, 0, 0},
	{0.7, -0.4, 3.0, 0, 0, 0.4},
	{-0.5, 0.6, 4.0, 0, 0.3, 0},
	{0.3, 0.2, 3.5, 0.5, 0, 0},
	{0.9, 0.5, 2.5, 0, 0.3, 0.4},
	{-0.8, -0.3, 3.2, 0.5, 0, 0.4},
	{0.4, -0.7, 4.4, 0.5, 0.3, 0},
	{-0.2, 0.8, 2.8, 0.5, 0.3, 0.4},
	{0.6, 0.1, 3.9, -0.7, -0.45, 0.9},
}

local function row(doc, frame)
	local m = LM.Matrix:new_local()
	doc:GetCameraMatrix(frame, m)
	local p = PROBES[frame]
	local out = {frame, p[1], p[2], p[3], 2, p[4], p[5], p[6]}
	local points = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	for _, point in ipairs(points) do
		local v = LM.Vector3:new_local()
		v:Set(point[1], point[2], point[3])
		m:Transform(v)
		table.insert(out, v.x)
		table.insert(out, v.y)
		table.insert(out, v.z)
	end
	return table.concat(out, " ")
end

local function setKeys(doc, frame)
	local p = PROBES[frame]
	local track = LM.Vector3:new_local()
	track:Set(p[1], p[2], p[3])
	doc.fCameraTrack:SetValue(frame, track)
	doc.fCameraZoom:SetValue(frame, 2)
	doc.fCameraRoll:SetValue(frame, p[4])
	local panTilt = LM.Vector2:new_local()
	panTilt:Set(p[5], p[6])  -- x = tilt, y = pan
	doc.fCameraPanTilt:SetValue(frame, panTilt)
end

function RS_CameraCalibration:Run(moho)
	local doc = moho.document
	if doc.fCameraTrack:CountKeys() > 1 or doc.fCameraPanTilt:CountKeys() > 1 then
		LM.GUI.Alert(LM.GUI.ALERT_WARNING, "Open a new, empty project first: this script keys the camera.")
		return
	end
	doc:PrepUndo(moho.layer)
	doc:SetDirty()
	local home = os.getenv("USERPROFILE") or os.getenv("HOME") or "."
	local path = home .. "/clip2rig_camera_calibration.txt"
	local file, problem = io.open(path, "w")
	if not file then
		LM.GUI.Alert(LM.GUI.ALERT_WARNING, "Cannot write " .. path .. ": " .. tostring(problem))
		return
	end
	for frame = 1, #PROBES do
		setKeys(doc, frame)
		moho:SetCurFrame(frame)
		file:write(row(doc, frame), "\n")
	end
	file:close()
	moho:SetCurFrame(0)
	LM.GUI.Alert(LM.GUI.ALERT_INFO, "Written: " .. path)
end
