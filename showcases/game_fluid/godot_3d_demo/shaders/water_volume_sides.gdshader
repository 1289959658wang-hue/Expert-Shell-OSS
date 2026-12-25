shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_disabled, unshaded;

uniform sampler2D fluid_tex : filter_linear, repeat_disable;
uniform float wave_scale = 0.56;
uniform float grid_res = 32.0;
// side_id: 0 = front (+Z, uv.y=1), 1 = back (-Z, uv.y=0), 2 = left (-X, uv.x=0), 3 = right (+X, uv.x=1)
uniform int side_id = 0;

varying float v_depth_t;
varying float v_h;

float sample_edge_h(vec2 uv) {
	float px = 1.0 / grid_res;
	float c = texture(fluid_tex, uv).r;
	float l = texture(fluid_tex, uv + vec2(-px, 0.0)).r;
	float r = texture(fluid_tex, uv + vec2( px, 0.0)).r;
	float u = texture(fluid_tex, uv + vec2(0.0, -px)).r;
	float d = texture(fluid_tex, uv + vec2(0.0,  px)).r;
	return ((c * 4.0 + l + r + u + d) * 0.125) * 1.70 - 0.85;
}

void vertex() {
	// UV.y = 0 at top edge of side water skirt, 1 at floor bottom
	v_depth_t = UV.y;
	vec2 f_uv;
	if (side_id == 0) {
		f_uv = vec2(UV.x, 0.965);
	} else if (side_id == 1) {
		f_uv = vec2(1.0 - UV.x, 0.035);
	} else if (side_id == 2) {
		f_uv = vec2(0.035, UV.x);
	} else {
		f_uv = vec2(0.965, 1.0 - UV.x);
	}
	float h = sample_edge_h(f_uv) * 0.72;
	v_h = h;
	// Displace ONLY the top edge (UV.y == 0) so it hugs the 3D water surface seamlessly!
	VERTEX.y += (1.0 - UV.y) * h * wave_scale;
}

void fragment() {
	vec3 top_col = vec3(0.14, 0.68, 0.82);
	vec3 bot_col = vec3(0.02, 0.20, 0.36);
	vec3 col = mix(top_col, bot_col, smoothstep(0.0, 1.0, v_depth_t));
	// Bright aqua meniscus highlight line right where water touches glass!
	float meniscus = smoothstep(0.075, 0.0, v_depth_t);
	col = mix(col, vec3(0.72, 0.96, 1.0), meniscus * 0.65);
	ALBEDO = col;
	ALPHA = mix(0.42, 0.62, v_depth_t) + meniscus * 0.22;
}
