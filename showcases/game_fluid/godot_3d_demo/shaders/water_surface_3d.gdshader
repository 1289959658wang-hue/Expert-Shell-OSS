shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, specular_schlick_ggx;

uniform sampler2D fluid_tex : filter_linear, repeat_disable;
uniform float wave_scale = 0.78;
uniform float grid_res = 32.0;
uniform vec3 sun_dir = vec3(0.48, 0.76, 0.44);

varying vec2 v_uv;
varying float v_height;
varying vec2 v_vel;
varying float v_obs;
varying vec3 v_world_pos;

float sample_h_smooth(vec2 uv) {
	float px = 1.0 / grid_res;
	float c  = texture(fluid_tex, uv).r;
	float l  = texture(fluid_tex, uv + vec2(-px, 0.0)).r;
	float r  = texture(fluid_tex, uv + vec2( px, 0.0)).r;
	float u  = texture(fluid_tex, uv + vec2(0.0, -px)).r;
	float d  = texture(fluid_tex, uv + vec2(0.0,  px)).r;
	float raw = (c * 4.0 + l + r + u + d) * 0.125;
	return (raw * 1.70) - 0.85;
}

void vertex() {
	v_uv = UV;
	vec4 tex = texture(fluid_tex, UV);
	float obs = tex.a;
	float h = sample_h_smooth(UV) * (1.0 - smoothstep(0.35, 0.65, obs));
	float edge_x = smoothstep(0.0, 0.035, UV.x) * smoothstep(1.0, 0.965, UV.x);
	float edge_y = smoothstep(0.0, 0.035, UV.y) * smoothstep(1.0, 0.965, UV.y);
	float rim = mix(0.68, 1.0, edge_x * edge_y);

	VERTEX.y += h * wave_scale * rim;
	v_height = h * rim;
	v_vel = (tex.gb * 5.0) - 2.5;
	v_obs = obs;

	float e = 1.0 / grid_res;
	float hL = sample_h_smooth(UV + vec2(-e, 0.0));
	float hR = sample_h_smooth(UV + vec2( e, 0.0));
	float hU = sample_h_smooth(UV + vec2(0.0, -e));
	float hD = sample_h_smooth(UV + vec2(0.0,  e));
	float cell_world = 3.56 / grid_res;
	float dHx = (hR - hL) * wave_scale * 1.45 / (2.0 * cell_world);
	float dHz = (hD - hU) * wave_scale * 1.45 / (2.0 * cell_world);
	NORMAL = normalize(vec3(-dHx, 1.0, -dHz));
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	if (v_obs > 0.54) {
		discard;
	}

	// Crisp per-pixel analytic liquid normal with rich slope contrast
	float e = 0.85 / grid_res;
	float hC = sample_h_smooth(v_uv);
	float hL = sample_h_smooth(v_uv + vec2(-e, 0.0));
	float hR = sample_h_smooth(v_uv + vec2( e, 0.0));
	float hU = sample_h_smooth(v_uv + vec2(0.0, -e));
	float hD = sample_h_smooth(v_uv + vec2(0.0,  e));
	float cell_w = 3.56 / grid_res;
	float dHx = (hR - hL) * wave_scale * 1.85 / (2.0 * cell_w);
	float dHz = (hD - hU) * wave_scale * 1.85 / (2.0 * cell_w);

	vec3 n_local = normalize(vec3(-dHx, 1.0, -dHz));
	vec3 n_world = normalize((MODEL_MATRIX * vec4(n_local, 0.0)).xyz);
	vec3 v_world = normalize(CAMERA_POSITION_WORLD - v_world_pos);
	vec3 l_world = normalize(sun_dir);

	float ndotv = clamp(dot(n_world, v_world), 0.0, 1.0);
	float fresnel = pow(1.0 - ndotv, 4.2);

	// Rich crystal-clear turquoise/sapphire liquid shading with strong slope shading
	float ndotl = clamp(dot(n_world, l_world), 0.0, 1.0);
	vec3 col_trough = vec3(0.01, 0.16, 0.31);
	vec3 col_mid    = vec3(0.03, 0.42, 0.58);
	vec3 col_crest  = vec3(0.10, 0.72, 0.82);
	float h_t = clamp(0.45 + v_height * 1.25, 0.0, 1.0);
	vec3 body_col = mix(col_trough, col_mid, smoothstep(0.10, 0.60, h_t));
	body_col = mix(body_col, col_crest, smoothstep(0.55, 1.0, h_t));
	body_col *= (0.58 + 0.65 * ndotl);

	// Realistic sky reflection (only strong at grazing wave facets!)
	vec3 r_dir = reflect(-v_world, n_world);
	float sky_t = clamp(r_dir.y * 0.5 + 0.5, 0.0, 1.0);
	vec3 sky_refl = mix(vec3(0.42, 0.68, 0.90), vec3(0.09, 0.30, 0.62), pow(sky_t, 0.8));

	// Razor-sharp dancing sun specular glints across wave crests
	vec3 h_vec = normalize(l_world + v_world);
	float spec_razor = pow(max(dot(n_world, h_vec), 0.0), 260.0);
	float spec_gloss = pow(max(dot(n_world, h_vec), 0.0), 42.0);
	vec3 sun_col = vec3(1.0, 0.98, 0.90);

	// Subtle white foam ONLY on sharp wave peaks and obstacle splash collar
	float lap = max(0.0, -((hL + hR + hU + hD) - 4.0 * hC));
	float obs_ring = smoothstep(0.20, 0.52, v_obs);
	float crest_foam = smoothstep(0.24, 0.50, v_height + lap * 1.35);
	float foam = clamp(crest_foam * 0.55 + obs_ring * 0.65, 0.0, 0.88);

	vec3 final_col = mix(body_col, sky_refl, clamp(0.08 + 0.78 * fresnel, 0.0, 0.86));
	final_col += sun_col * (spec_razor * 2.4 + spec_gloss * 0.28);
	final_col = mix(final_col, vec3(0.95, 0.99, 1.0), foam * 0.85);

	ALBEDO = final_col;
	ROUGHNESS = mix(0.03, 0.35, foam);
	METALLIC = 0.04;
	SPECULAR = 0.92;
	EMISSION = sun_col * spec_razor * 0.65 + vec3(0.04, 0.22, 0.28) * clamp(v_height * 0.45, 0.0, 0.14);
	// Crystal-clear transparency looking straight down so animated floor caustics shine through!
	ALPHA = clamp(0.38 + 0.50 * fresnel + foam * 0.42 + spec_razor * 0.40, 0.34, 0.94);
}
