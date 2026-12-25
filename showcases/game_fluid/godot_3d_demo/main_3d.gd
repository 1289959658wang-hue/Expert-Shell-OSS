extends Node3D

# Real 3D Glass Water Tank + Real 3D Ray-Marched Volumetric Cloud Showcase (Godot 4.7.2)
# Drives side-by-side 3D chambers directly from exact 32x32 Ground-Truth PDE vs
# expert-shell V2 Translation-Equivariant Sparse MoE ONNX rollout binary filmstrips!

const TANK_SIZE: float = 3.60
const TANK_WATER_H: float = 0.82
const TANK_GLASS_H: float = 1.24
const CLOUD_BOX_H: float = 2.10
const CHAMBER_X_OFFSET: float = 2.28

var manifest: Dictionary = {}
var scenarios: Array = []
var frames_dir: String = ""
var current_sc_idx: int = 0
var current_raw_bytes: PackedByteArray = PackedByteArray()
var current_n_frames: int = 0
var grid_w: int = 32
var grid_h: int = 32

var sim_frame_float: float = 0.0
var sim_fps: float = 15.0
var is_paused: bool = false
var is_movie_mode: bool = false
var movie_frame_idx: int = 0
var movie_clip_frames: int = 120  # 4.0 seconds @ 30 FPS per clip x 6 clips = 24.0s full cinema reel!
var movie_playlist: Array[int] = []

# Orbit camera state
var cam_pivot: Node3D
var camera: Camera3D
var cam_yaw: float = 0.0
var cam_pitch: float = -0.44
var cam_dist: float = 8.95
var dragging_orbit: bool = false

# Lighting & sky
var world_env: WorldEnvironment
var sky_mat: ProceduralSkyMaterial
var sun_light: DirectionalLight3D

# Textures & Images (side 0 = GT Left, side 1 = ONNX Right)
var img_gt: Image
var img_ox: Image
var tex_gt: ImageTexture
var tex_ox: ImageTexture

# Chamber node groups
var water_group: Node3D
var cloud_group: Node3D
var water_obstacles: Array[MeshInstance3D] = []
var cloud_obstacles: Array[MeshInstance3D] = []
var cloud_mats: Array[ShaderMaterial] = []

# HUD Controls
var lbl_title: Label
var lbl_badge: Label
var lbl_scenario: Label
var lbl_left_sub: Label
var lbl_right_sub: Label
var lbl_metrics: Label
var lbl_footer: Label
var progress_fill: ColorRect
var progress_bg: ColorRect


func _ready() -> void:
	is_movie_mode = OS.has_feature("movie") or ("--movie-reel" in OS.get_cmdline_user_args())
	_resolve_frames_dir()
	_load_manifest()
	_setup_environment_and_camera()
	_setup_studio_stage()
	_init_fluid_textures()
	_build_water_tank_pair()
	_build_volumetric_cloud_pair()
	_build_cinema_hud()

	# Curated 3D cinema playlist: 2 Water Tank + 2 Volumetric Cloud + 1 Unseen Figure-8!
	var want_keys: PackedStringArray = PackedStringArray([
		"water_obstacle_diffraction",
		"water_raindrop_interference",
		"smoke_obstacle_wake",
		"smoke_twin_vortex",
		"water_unseen_boat_wake",
		"smoke_unseen_emitter",
	])
	for wk in want_keys:
		for i in range(scenarios.size()):
			if String(scenarios[i].get("key", "")) == wk:
				movie_playlist.append(i)
				break
	if movie_playlist.is_empty():
		for i in range(scenarios.size()):
			movie_playlist.append(i)

	if scenarios.size() > 0:
		_load_scenario(movie_playlist[0] if is_movie_mode else 0)
	else:
		_load_fallback_procedural_demo()


func _resolve_frames_dir() -> void:
	# Project sits at showcases/game_fluid/godot_3d_demo -> repo root is 3 levels up
	var proj_dir: String = ProjectSettings.globalize_path("res://")
	var repo_root: String = proj_dir.path_join("../../..").simplify_path()
	var cand: String = repo_root.path_join("artifacts/showcases/game_fluid/godot_3d_frames")
	if DirAccess.dir_exists_absolute(cand):
		frames_dir = cand
	else:
		frames_dir = proj_dir.path_join("frames")


func _load_manifest() -> void:
	var mpath: String = frames_dir.path_join("manifest.json")
	if not FileAccess.file_exists(mpath):
		return
	var txt: String = FileAccess.get_file_as_string(mpath)
	var parsed: Variant = JSON.parse_string(txt)
	if typeof(parsed) == TYPE_DICTIONARY:
		manifest = parsed
		scenarios = manifest.get("scenarios", [])


func _setup_environment_and_camera() -> void:
	world_env = WorldEnvironment.new()
	var env := Environment.new()
	var sky := Sky.new()
	sky_mat = ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.14, 0.36, 0.72)
	sky_mat.sky_horizon_color = Color(0.62, 0.79, 0.94)
	sky_mat.ground_bottom_color = Color(0.05, 0.08, 0.13)
	sky_mat.ground_horizon_color = Color(0.24, 0.34, 0.46)
	sky_mat.sun_angle_max = 18.0
	sky.sky_material = sky_mat
	env.sky = sky
	env.background_mode = Environment.BG_SKY
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.65
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 1.05
	world_env.environment = env
	add_child(world_env)

	sun_light = DirectionalLight3D.new()
	sun_light.light_color = Color(1.0, 0.96, 0.88)
	sun_light.light_energy = 2.05
	sun_light.shadow_enabled = true
	sun_light.shadow_blur = 1.8
	sun_light.look_at_from_position(Vector3(6.0, 9.5, 5.2), Vector3.ZERO, Vector3.UP)
	add_child(sun_light)

	var rim_light := DirectionalLight3D.new()
	rim_light.light_color = Color(0.58, 0.78, 1.0)
	rim_light.light_energy = 0.55
	rim_light.look_at_from_position(Vector3(-6.0, 4.5, -5.0), Vector3.ZERO, Vector3.UP)
	add_child(rim_light)

	cam_pivot = Node3D.new()
	cam_pivot.position = Vector3(0.0, 0.44, 0.0)
	add_child(cam_pivot)

	camera = Camera3D.new()
	camera.fov = 38.0
	camera.near = 0.1
	camera.far = 120.0
	cam_pivot.add_child(camera)
	_update_camera_transform()


func _update_camera_transform() -> void:
	var dir := Vector3(
		sin(cam_yaw) * cos(cam_pitch),
		-sin(cam_pitch),
		cos(cam_yaw) * cos(cam_pitch)
	)
	camera.position = dir * cam_dist
	camera.look_at(cam_pivot.position, Vector3.UP)


func _setup_studio_stage() -> void:
	# Sleek dark basalt studio tabletop
	var floor_mi := MeshInstance3D.new()
	var floor_mesh := PlaneMesh.new()
	floor_mesh.size = Vector2(40.0, 40.0)
	floor_mi.mesh = floor_mesh
	floor_mi.position = Vector3(0.0, -0.22, 0.0)
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.075, 0.095, 0.135)
	floor_mat.roughness = 0.55
	floor_mat.metallic = 0.12
	floor_mi.material_override = floor_mat
	add_child(floor_mi)

	# Dual beveled studio plinths with glowing Left (Sky Blue) / Right (Amber Gold) accent strips
	var sides: Array = [
		[-CHAMBER_X_OFFSET, Color(0.18, 0.68, 1.0)],
		[ CHAMBER_X_OFFSET, Color(0.98, 0.68, 0.16)],
	]
	for s_info in sides:
		var sx: float = float(s_info[0])
		var accent: Color = s_info[1]

		var plinth := MeshInstance3D.new()
		var pm := BoxMesh.new()
		pm.size = Vector3(TANK_SIZE + 0.34, 0.22, TANK_SIZE + 0.34)
		plinth.mesh = pm
		plinth.position = Vector3(sx, -0.11, 0.0)
		var pmat := StandardMaterial3D.new()
		pmat.albedo_color = Color(0.10, 0.13, 0.18)
		pmat.roughness = 0.38
		pmat.metallic = 0.25
		plinth.material_override = pmat
		add_child(plinth)

		var strip := MeshInstance3D.new()
		var sm := BoxMesh.new()
		sm.size = Vector3(TANK_SIZE + 0.36, 0.032, 0.045)
		strip.mesh = sm
		strip.position = Vector3(sx, -0.02, (TANK_SIZE + 0.34) * 0.5 + 0.01)
		var smat := StandardMaterial3D.new()
		smat.albedo_color = accent
		smat.emission_enabled = true
		smat.emission = accent
		smat.emission_energy_multiplier = 1.8
		strip.material_override = smat
		add_child(strip)


func _init_fluid_textures() -> void:
	img_gt = Image.create(grid_w, grid_h, false, Image.FORMAT_RGBA8)
	img_ox = Image.create(grid_w, grid_h, false, Image.FORMAT_RGBA8)
	img_gt.fill(Color(0.5, 0.5, 0.5, 0.0))
	img_ox.fill(Color(0.5, 0.5, 0.5, 0.0))
	tex_gt = ImageTexture.create_from_image(img_gt)
	tex_ox = ImageTexture.create_from_image(img_ox)


func _build_water_tank_pair() -> void:
	water_group = Node3D.new()
	water_group.name = "WaterTankPair"
	add_child(water_group)

	var surf_shader: Shader = load("res://shaders/water_surface_3d.gdshader")
	var floor_shader: Shader = load("res://shaders/water_floor_caustics.gdshader")
	var side_shader: Shader = load("res://shaders/water_volume_sides.gdshader")

	var glass_mat := StandardMaterial3D.new()
	glass_mat.albedo_color = Color(0.84, 0.95, 1.0, 0.13)
	glass_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	glass_mat.roughness = 0.04
	glass_mat.metallic = 0.10
	glass_mat.cull_mode = BaseMaterial3D.CULL_DISABLED

	var frame_mat := StandardMaterial3D.new()
	frame_mat.albedo_color = Color(0.14, 0.18, 0.24)
	frame_mat.roughness = 0.28
	frame_mat.metallic = 0.72

	var obs_mat := StandardMaterial3D.new()
	obs_mat.albedo_color = Color(0.24, 0.28, 0.34)
	obs_mat.roughness = 0.26
	obs_mat.metallic = 0.45

	var texs: Array[ImageTexture] = [tex_gt, tex_ox]
	var xs: Array[float] = [-CHAMBER_X_OFFSET, CHAMBER_X_OFFSET]

	for i in range(2):
		var tank := Node3D.new()
		tank.position = Vector3(xs[i], 0.0, 0.0)
		water_group.add_child(tank)

		# 1. Tiled Pool Floor with Real-Time Animated Caustics
		var floor_mi := MeshInstance3D.new()
		var fm := PlaneMesh.new()
		fm.size = Vector2(TANK_SIZE - 0.04, TANK_SIZE - 0.04)
		floor_mi.mesh = fm
		floor_mi.position = Vector3(0.0, 0.015, 0.0)
		var fmat := ShaderMaterial.new()
		fmat.shader = floor_shader
		fmat.set_shader_parameter("fluid_tex", texs[i])
		fmat.set_shader_parameter("grid_res", float(grid_w))
		floor_mi.material_override = fmat
		tank.add_child(floor_mi)

		# 2. 64x64 Vertex-Displaced 3D Liquid Water Surface
		var surf_mi := MeshInstance3D.new()
		var sm := PlaneMesh.new()
		sm.size = Vector2(TANK_SIZE - 0.05, TANK_SIZE - 0.05)
		sm.subdivide_width = 64
		sm.subdivide_depth = 64
		surf_mi.mesh = sm
		surf_mi.position = Vector3(0.0, TANK_WATER_H, 0.0)
		var smat := ShaderMaterial.new()
		smat.shader = surf_shader
		smat.set_shader_parameter("fluid_tex", texs[i])
		smat.set_shader_parameter("grid_res", float(grid_w))
		smat.set_shader_parameter("wave_scale", 0.78)
		surf_mi.material_override = smat
		tank.add_child(surf_mi)

		# 3. Four 3D Translucent Water Volume Side Skirts hugging the wave height
		var half_in: float = (TANK_SIZE - 0.06) * 0.5
		var side_configs: Array = [
			[0, Vector3(0.0, TANK_WATER_H * 0.5,  half_in), Vector3(0.0, 0.0, 0.0)],
			[1, Vector3(0.0, TANK_WATER_H * 0.5, -half_in), Vector3(0.0, PI, 0.0)],
			[2, Vector3(-half_in, TANK_WATER_H * 0.5, 0.0), Vector3(0.0, -PI * 0.5, 0.0)],
			[3, Vector3( half_in, TANK_WATER_H * 0.5, 0.0), Vector3(0.0,  PI * 0.5, 0.0)],
		]
		for sc in side_configs:
			var sk := MeshInstance3D.new()
			var qm := QuadMesh.new()
			qm.size = Vector2(TANK_SIZE - 0.06, TANK_WATER_H)
			qm.subdivide_width = 48
			qm.subdivide_depth = 4
			sk.mesh = qm
			sk.position = sc[1]
			sk.rotation = sc[2]
			var skm := ShaderMaterial.new()
			skm.shader = side_shader
			skm.set_shader_parameter("fluid_tex", texs[i])
			skm.set_shader_parameter("side_id", int(sc[0]))
			skm.set_shader_parameter("wave_scale", 0.78)
			skm.set_shader_parameter("grid_res", float(grid_w))
			sk.material_override = skm
			tank.add_child(sk)

		# 4. Physical Glass Aquarium Walls & Anodized Corner Braces
		var half_g: float = TANK_SIZE * 0.5
		var glass_walls: Array = [
			[Vector3(0.0, TANK_GLASS_H * 0.5,  half_g), Vector3(0.0, 0.0, 0.0)],
			[Vector3(0.0, TANK_GLASS_H * 0.5, -half_g), Vector3(0.0, PI, 0.0)],
			[Vector3(-half_g, TANK_GLASS_H * 0.5, 0.0), Vector3(0.0, -PI * 0.5, 0.0)],
			[Vector3( half_g, TANK_GLASS_H * 0.5, 0.0), Vector3(0.0,  PI * 0.5, 0.0)],
		]
		for gw in glass_walls:
			var gm_mi := MeshInstance3D.new()
			var qg := QuadMesh.new()
			qg.size = Vector2(TANK_SIZE, TANK_GLASS_H)
			gm_mi.mesh = qg
			gm_mi.position = gw[0]
			gm_mi.rotation = gw[1]
			gm_mi.material_override = glass_mat
			tank.add_child(gm_mi)

		# Four slim corner posts + top/bottom glass rim bars
		for cx_s in [-1.0, 1.0]:
			for cz_s in [-1.0, 1.0]:
				var post := MeshInstance3D.new()
				var bpm := BoxMesh.new()
				bpm.size = Vector3(0.048, TANK_GLASS_H + 0.03, 0.048)
				post.mesh = bpm
				post.position = Vector3(cx_s * half_g, TANK_GLASS_H * 0.5, cz_s * half_g)
				post.material_override = frame_mat
				tank.add_child(post)

		for ry in [0.02, TANK_GLASS_H]:
			for axis_z in [-1.0, 1.0]:
				var bar := MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(TANK_SIZE + 0.05, 0.036, 0.036)
				bar.mesh = bm
				bar.position = Vector3(0.0, ry, axis_z * half_g)
				bar.material_override = frame_mat
				tank.add_child(bar)
			for axis_x in [-1.0, 1.0]:
				var bar2 := MeshInstance3D.new()
				var bm2 := BoxMesh.new()
				bm2.size = Vector3(0.036, 0.036, TANK_SIZE + 0.05)
				bar2.mesh = bm2
				bar2.position = Vector3(axis_x * half_g, ry, 0.0)
				bar2.material_override = frame_mat
				tank.add_child(bar2)

		# 5. Real 3D Solid Cylindrical Obstacle Pillar standing inside the water!
		var obs_mi := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.42
		cm.bottom_radius = 0.44
		cm.height = 1.18
		cm.radial_segments = 36
		obs_mi.mesh = cm
		obs_mi.position = Vector3(0.0, 0.59, 0.0)
		obs_mi.material_override = obs_mat
		obs_mi.visible = false
		tank.add_child(obs_mi)
		water_obstacles.append(obs_mi)


func _build_volumetric_cloud_pair() -> void:
	cloud_group = Node3D.new()
	cloud_group.name = "VolumetricCloudPair"
	add_child(cloud_group)

	var cloud_shader: Shader = load("res://shaders/volumetric_cloud_3d.gdshader")

	var base_mat := StandardMaterial3D.new()
	base_mat.albedo_color = Color(0.11, 0.15, 0.22)
	base_mat.roughness = 0.65

	var pillar_mat := StandardMaterial3D.new()
	pillar_mat.albedo_color = Color(0.28, 0.32, 0.38)
	pillar_mat.roughness = 0.32
	pillar_mat.metallic = 0.55

	var rail_mat := StandardMaterial3D.new()
	rail_mat.albedo_color = Color(0.32, 0.42, 0.58, 0.42)
	rail_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	rail_mat.roughness = 0.25

	var texs: Array[ImageTexture] = [tex_gt, tex_ox]
	var xs: Array[float] = [-CHAMBER_X_OFFSET, CHAMBER_X_OFFSET]

	for i in range(2):
		var ch := Node3D.new()
		ch.position = Vector3(xs[i], 0.0, 0.0)
		cloud_group.add_child(ch)

		# Dark sky-chamber floor deck
		var deck := MeshInstance3D.new()
		var dm := PlaneMesh.new()
		dm.size = Vector2(TANK_SIZE, TANK_SIZE)
		deck.mesh = dm
		deck.position = Vector3(0.0, 0.015, 0.0)
		deck.material_override = base_mat
		ch.add_child(deck)

		# Slim subtle corner guide posts framing the 3D volumetric cloud space
		var half_g: float = TANK_SIZE * 0.5
		for cx_s in [-1.0, 1.0]:
			for cz_s in [-1.0, 1.0]:
				var post := MeshInstance3D.new()
				var pm := BoxMesh.new()
				pm.size = Vector3(0.028, CLOUD_BOX_H, 0.028)
				post.mesh = pm
				post.position = Vector3(cx_s * half_g, CLOUD_BOX_H * 0.5 + 0.02, cz_s * half_g)
				post.material_override = rail_mat
				ch.add_child(post)

		# 3D Solid Cylindrical Obstacle splitting the volumetric cloud wake
		var obs_mi := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = 0.40
		cm.bottom_radius = 0.42
		cm.height = 1.65
		cm.radial_segments = 36
		obs_mi.mesh = cm
		obs_mi.position = Vector3(0.0, 0.84, 0.0)
		obs_mi.material_override = pillar_mat
		obs_mi.visible = false
		ch.add_child(obs_mi)
		cloud_obstacles.append(obs_mi)

		# True 3D Ray-Marched Volumetric Cloud Volume Box
		var box_mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(TANK_SIZE, CLOUD_BOX_H, TANK_SIZE)
		box_mi.mesh = bm
		box_mi.position = Vector3(0.0, CLOUD_BOX_H * 0.5 + 0.04, 0.0)
		var cmat := ShaderMaterial.new()
		cmat.shader = cloud_shader
		cmat.set_shader_parameter("fluid_tex", texs[i])
		cmat.set_shader_parameter("grid_res", float(grid_w))
		cmat.set_shader_parameter("density_mult", 5.6)
		box_mi.material_override = cmat
		box_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		ch.add_child(box_mi)
		cloud_mats.append(cmat)

	cloud_group.visible = false


func _build_cinema_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)

	# Top dark glassmorphic header bar
	var top_bar := Panel.new()
	top_bar.position = Vector2(18.0, 14.0)
	top_bar.size = Vector2(1244.0, 74.0)
	var sb_top := StyleBoxFlat.new()
	sb_top.bg_color = Color(0.04, 0.07, 0.12, 0.82)
	sb_top.border_color = Color(0.24, 0.42, 0.64, 0.55)
	sb_top.set_border_width_all(1)
	sb_top.set_corner_radius_all(10)
	top_bar.add_theme_stylebox_override("panel", sb_top)
	canvas.add_child(top_bar)

	lbl_title = Label.new()
	lbl_title.position = Vector2(18.0, 10.0)
	lbl_title.text = "expert-shell V2  |  Real-Time 3D Game Fluid VFX  (32x32 Translation-Equivariant Sparse MoE ONNX)"
	lbl_title.add_theme_font_size_override("font_size", 19)
	lbl_title.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
	top_bar.add_child(lbl_title)

	lbl_scenario = Label.new()
	lbl_scenario.position = Vector2(18.0, 41.0)
	lbl_scenario.text = "Loading scenario..."
	lbl_scenario.add_theme_font_size_override("font_size", 15)
	lbl_scenario.add_theme_color_override("font_color", Color(0.68, 0.84, 0.98))
	top_bar.add_child(lbl_scenario)

	lbl_badge = Label.new()
	lbl_badge.position = Vector2(960.0, 20.0)
	lbl_badge.size = Vector2(266.0, 34.0)
	lbl_badge.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	lbl_badge.text = "3D GLASS WATER TANK"
	lbl_badge.add_theme_font_size_override("font_size", 17)
	lbl_badge.add_theme_color_override("font_color", Color(0.28, 0.88, 1.0))
	top_bar.add_child(lbl_badge)

	# Left & Right chamber comparison tags pinned cleanly above tanks
	var left_pill := Panel.new()
	left_pill.position = Vector2(54.0, 94.0)
	left_pill.size = Vector2(520.0, 44.0)
	var sb_l := StyleBoxFlat.new()
	sb_l.bg_color = Color(0.04, 0.11, 0.20, 0.78)
	sb_l.border_color = Color(0.22, 0.72, 1.0, 0.75)
	sb_l.set_border_width_all(2)
	sb_l.set_corner_radius_all(8)
	left_pill.add_theme_stylebox_override("panel", sb_l)
	canvas.add_child(left_pill)

	var l_head := Label.new()
	l_head.position = Vector2(14.0, 4.0)
	l_head.text = "LEFT: Ground-Truth 2D PDE Solver (Reference)"
	l_head.add_theme_font_size_override("font_size", 15)
	l_head.add_theme_color_override("font_color", Color(0.50, 0.86, 1.0))
	left_pill.add_child(l_head)

	lbl_left_sub = Label.new()
	lbl_left_sub.position = Vector2(14.0, 24.0)
	lbl_left_sub.text = "32x32 Iterative Solver"
	lbl_left_sub.add_theme_font_size_override("font_size", 13)
	lbl_left_sub.add_theme_color_override("font_color", Color(0.82, 0.90, 0.96))
	left_pill.add_child(lbl_left_sub)

	var right_pill := Panel.new()
	right_pill.position = Vector2(706.0, 94.0)
	right_pill.size = Vector2(520.0, 44.0)
	var sb_r := StyleBoxFlat.new()
	sb_r.bg_color = Color(0.16, 0.10, 0.03, 0.80)
	sb_r.border_color = Color(0.98, 0.72, 0.18, 0.85)
	sb_r.set_border_width_all(2)
	sb_r.set_corner_radius_all(8)
	right_pill.add_theme_stylebox_override("panel", sb_r)
	canvas.add_child(right_pill)

	var r_head := Label.new()
	r_head.position = Vector2(14.0, 4.0)
	r_head.text = "RIGHT: expert-shell V2 Sparse MoE ONNX (Autoregressive)"
	r_head.add_theme_font_size_override("font_size", 15)
	r_head.add_theme_color_override("font_color", Color(1.0, 0.84, 0.36))
	right_pill.add_child(r_head)

	lbl_right_sub = Label.new()
	lbl_right_sub.position = Vector2(14.0, 24.0)
	lbl_right_sub.text = "Zero-PyTorch ONNX | Domain-Routed 6E/Top-2"
	lbl_right_sub.add_theme_font_size_override("font_size", 13)
	lbl_right_sub.add_theme_color_override("font_color", Color(0.96, 0.92, 0.82))
	right_pill.add_child(lbl_right_sub)

	# Bottom live telemetry bar
	var bot_bar := Panel.new()
	bot_bar.position = Vector2(18.0, 646.0)
	bot_bar.size = Vector2(1244.0, 58.0)
	var sb_bot := StyleBoxFlat.new()
	sb_bot.bg_color = Color(0.04, 0.07, 0.12, 0.84)
	sb_bot.border_color = Color(0.24, 0.42, 0.64, 0.55)
	sb_bot.set_border_width_all(1)
	sb_bot.set_corner_radius_all(10)
	bot_bar.add_theme_stylebox_override("panel", sb_bot)
	canvas.add_child(bot_bar)

	lbl_metrics = Label.new()
	lbl_metrics.position = Vector2(18.0, 8.0)
	lbl_metrics.text = "PSNR: -- dB | SSIM: --"
	lbl_metrics.add_theme_font_size_override("font_size", 16)
	lbl_metrics.add_theme_color_override("font_color", Color(0.42, 0.96, 0.72))
	bot_bar.add_child(lbl_metrics)

	lbl_footer = Label.new()
	lbl_footer.position = Vector2(18.0, 32.0)
	lbl_footer.text = "ONE Unified Zero-PyTorch ONNX handles BOTH 3D Water Waves & 3D Volumetric Clouds  |  Keys: [1-6] Scenario  [Space] Pause  [Drag] Orbit"
	lbl_footer.add_theme_font_size_override("font_size", 12)
	lbl_footer.add_theme_color_override("font_color", Color(0.66, 0.76, 0.88))
	bot_bar.add_child(lbl_footer)

	progress_bg = ColorRect.new()
	progress_bg.position = Vector2(18.0, 51.0)
	progress_bg.size = Vector2(1208.0, 4.0)
	progress_bg.color = Color(0.14, 0.22, 0.34, 0.8)
	bot_bar.add_child(progress_bg)

	progress_fill = ColorRect.new()
	progress_fill.position = Vector2(18.0, 51.0)
	progress_fill.size = Vector2(0.0, 4.0)
	progress_fill.color = Color(0.26, 0.86, 1.0, 0.95)
	bot_bar.add_child(progress_fill)


func _load_scenario(idx: int) -> void:
	if scenarios.is_empty():
		return
	current_sc_idx = posmod(idx, scenarios.size())
	var sc: Dictionary = scenarios[current_sc_idx]
	var bin_path: String = frames_dir.path_join(String(sc.get("bin_file", "")))
	if FileAccess.file_exists(bin_path):
		current_raw_bytes = FileAccess.get_file_as_bytes(bin_path)
	else:
		current_raw_bytes = PackedByteArray()

	grid_w = int(sc.get("grid_w", 32))
	grid_h = int(sc.get("grid_h", 32))
	current_n_frames = int(sc.get("n_frames", 1))
	sim_frame_float = 0.0

	var is_water: bool = (String(sc.get("regime", "water")) == "water")
	water_group.visible = is_water
	cloud_group.visible = not is_water

	# Adjust atmospheric sky palette to match regime (Crisp sunlit azure for Water, Golden-hour sky for Volumetric Clouds!)
	if is_water:
		sky_mat.sky_top_color = Color(0.12, 0.36, 0.74)
		sky_mat.sky_horizon_color = Color(0.62, 0.82, 0.96)
		sun_light.light_color = Color(1.0, 0.97, 0.90)
		sun_light.light_energy = 2.15
		lbl_badge.text = "3D GLASS WATER TANK"
		lbl_badge.add_theme_color_override("font_color", Color(0.26, 0.90, 1.0))
		progress_fill.color = Color(0.24, 0.88, 1.0, 0.95)
	else:
		sky_mat.sky_top_color = Color(0.18, 0.42, 0.78)
		sky_mat.sky_horizon_color = Color(0.92, 0.80, 0.68)
		sun_light.light_color = Color(1.0, 0.94, 0.82)
		sun_light.light_energy = 2.15
		lbl_badge.text = "3D VOLUMETRIC CLOUD"
		lbl_badge.add_theme_color_override("font_color", Color(1.0, 0.84, 0.40))
		progress_fill.color = Color(1.0, 0.76, 0.28, 0.95)

	# Position 3D cylindrical solid obstacle cleanly inside both Left & Right chambers
	var has_obs: bool = bool(sc.get("has_obstacle", false))
	var ox: float = (float(sc.get("obs_cx", 0.5)) - 0.5) * TANK_SIZE
	var oz: float = (float(sc.get("obs_cy", 0.5)) - 0.5) * TANK_SIZE
	var orad: float = float(sc.get("obs_r", 0.12)) * TANK_SIZE * 0.96
	for mi in water_obstacles:
		mi.visible = has_obs
		mi.position = Vector3(ox, 0.59, oz)
		var cm := mi.mesh as CylinderMesh
		if cm != null:
			cm.top_radius = orad
			cm.bottom_radius = orad * 1.04
	for mi in cloud_obstacles:
		mi.visible = has_obs
		mi.position = Vector3(ox, 0.84, oz)
		var cm2 := mi.mesh as CylinderMesh
		if cm2 != null:
			cm2.top_radius = orad * 0.94
			cm2.bottom_radius = orad * 0.98

	lbl_scenario.text = "%s  —  %s  [%s]" % [
		String(sc.get("title", "")),
		String(sc.get("subtitle", "")),
		String(sc.get("badge", "")),
	]

	var sv_ms: float = float(manifest.get("water_solver_ms" if is_water else "smoke_solver_ms", 1.5))
	var sv_fps: float = float(manifest.get("water_solver_fps" if is_water else "smoke_solver_fps", 600.0))
	var ox_ms: float = float(manifest.get("onnx_4t_ms", 1.2))
	var ox_fps: float = float(manifest.get("onnx_4t_fps", 800.0))
	var spd: float = float(manifest.get("speedup_water" if is_water else "speedup_smoke", 1.5))
	var spd_pt: float = float(manifest.get("speedup_pytorch", 3.5))
	var tot_k: float = float(manifest.get("param_count", 220000)) / 1000.0
	var act_k: float = float(manifest.get("active_param_count", 160000)) / 1000.0

	var pde_name: String = "Shallow-Water PDE (16 substeps)" if is_water else "Stable Fluids PDE (30-iter Proj)"
	lbl_left_sub.text = "%s  |  %.2f ms/frame  (%.0f FPS)" % [pde_name, sv_ms, sv_fps]
	lbl_right_sub.text = "ONNX %.2f ms (%.0f FPS)  |  %.2fx vs Solver  |  %.2fx vs PyTorch  |  %.0fK/%.0fK act" % [
		ox_ms, ox_fps, spd, spd_pt, tot_k, act_k
	]

	_upload_frame(0)


func _upload_frame(f_idx: int) -> void:
	if current_raw_bytes.is_empty() or current_n_frames <= 0:
		return
	var fi: int = clampi(f_idx, 0, current_n_frames - 1)
	var side_bytes: int = grid_w * grid_h * 4
	var frame_offset: int = fi * 2 * side_bytes
	if frame_offset + 2 * side_bytes > current_raw_bytes.size():
		return

	var gt_slice: PackedByteArray = current_raw_bytes.slice(frame_offset, frame_offset + side_bytes)
	var ox_slice: PackedByteArray = current_raw_bytes.slice(frame_offset + side_bytes, frame_offset + 2 * side_bytes)
	img_gt.set_data(grid_w, grid_h, false, Image.FORMAT_RGBA8, gt_slice)
	img_ox.set_data(grid_w, grid_h, false, Image.FORMAT_RGBA8, ox_slice)
	tex_gt.update(img_gt)
	tex_ox.update(img_ox)

	for cm in cloud_mats:
		cm.set_shader_parameter("sim_time", float(fi) * 0.14)

	var sc: Dictionary = scenarios[current_sc_idx]
	var fpsnr_arr: Array = sc.get("frame_psnr", [])
	var fssim_arr: Array = sc.get("frame_ssim", [])
	var p_now: float = float(fpsnr_arr[min(fi, fpsnr_arr.size() - 1)]) if fpsnr_arr.size() > 0 else 0.0
	var s_now: float = float(fssim_arr[min(fi, fssim_arr.size() - 1)]) if fssim_arr.size() > 0 else 0.0
	var p30: float = float(sc.get("rollout_30_psnr", 0.0))
	var s30: float = float(sc.get("rollout_30_ssim", 0.0))

	var disp_max: int = 36 if is_movie_mode else (current_n_frames - 1)
	lbl_metrics.text = "Step %02d / %02d   |   Instant PSNR: %5.2f dB   SSIM: %.4f   |   30-Step Avg: %5.2f dB / SSIM %.4f   |   True Autoregressive Closed-Loop Rollout" % [
		fi, disp_max, p_now, s_now, p30, s30
	]
	progress_fill.size.x = 1208.0 * clampf(float(fi) / float(max(1, disp_max)), 0.0, 1.0)


func _load_fallback_procedural_demo() -> void:
	lbl_scenario.text = "Offline Preview Mode (run run_v2_showcase.py to generate exact 32x32 GT vs ONNX frames)"
	water_group.visible = true
	cloud_group.visible = false


func _process(delta: float) -> void:
	if is_movie_mode and movie_playlist.size() > 0:
		# Deterministic cinema choreography for Godot --write-movie @ 30 FPS!
		var clip_idx: int = (movie_frame_idx / movie_clip_frames) % movie_playlist.size()
		var local_f: int = movie_frame_idx % movie_clip_frames
		var target_sc: int = movie_playlist[clip_idx]
		if target_sc != current_sc_idx:
			_load_scenario(target_sc)

		# Map 120 video frames smoothly across steps 1..36 (crisp slow-motion 3D physics cinema!)
		var frac: float = float(local_f) / float(max(1, movie_clip_frames - 1))
		var max_f: int = mini(36, current_n_frames - 1)
		var sim_i: int = clampi(int(round(1.0 + frac * float(max(1, max_f - 1)))), 0, current_n_frames - 1)
		_upload_frame(sim_i)

		# Subtle cinematic camera sweep with clean breathing room below HUD
		var is_water: bool = water_group.visible
		cam_yaw = sin(frac * PI - PI * 0.5) * 0.16
		cam_pitch = (-0.50 if is_water else -0.38) + 0.04 * sin(frac * PI)
		cam_dist = 9.45 if is_water else 9.65
		_update_camera_transform()
		movie_frame_idx += 1
		return

	if not is_paused and current_n_frames > 1:
		sim_frame_float = fmod(sim_frame_float + delta * sim_fps, float(current_n_frames))
		_upload_frame(int(sim_frame_float))


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			dragging_orbit = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			cam_dist = clampf(cam_dist - 0.5, 5.5, 16.0)
			_update_camera_transform()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			cam_dist = clampf(cam_dist + 0.5, 5.5, 16.0)
			_update_camera_transform()
	elif event is InputEventMouseMotion and dragging_orbit:
		var mm := event as InputEventMouseMotion
		cam_yaw -= mm.relative.x * 0.006
		cam_pitch = clampf(cam_pitch - mm.relative.y * 0.005, -1.25, -0.10)
		_update_camera_transform()
	elif event is InputEventKey and event.pressed and not event.echo:
		var ke := event as InputEventKey
		if ke.keycode == KEY_SPACE:
			is_paused = not is_paused
		elif ke.keycode == KEY_R:
			sim_frame_float = 0.0
			_upload_frame(0)
		elif ke.keycode == KEY_TAB or ke.keycode == KEY_RIGHT:
			_load_scenario(current_sc_idx + 1)
		elif ke.keycode == KEY_LEFT:
			_load_scenario(current_sc_idx - 1)
		elif ke.keycode >= KEY_1 and ke.keycode <= KEY_6:
			_load_scenario(int(ke.keycode - KEY_1))
