shader_type spatial;
render_mode specular_schlick_ggx;

uniform sampler2D fluid_tex : filter_linear, repeat_disable;
uniform float grid_res = 32.0;

float sample_h(vec2 uv) {
	return texture(fluid_tex, uv).r * 1.70 - 0.85;
}

void fragment() {
	// Crisp swimming-pool ceramic tile grid with rich contrast
	vec2 tile_uv = UV * 10.0;
	vec2 cell = floor(tile_uv);
	vec2 frac = fract(tile_uv);
	float grout = smoothstep(0.0, 0.06, frac.x) * smoothstep(1.0, 0.94, frac.x)
				* smoothstep(0.0, 0.06, frac.y) * smoothstep(1.0, 0.94, frac.y);
	float checker = mod(cell.x + cell.y, 2.0);
	vec3 tile_a = vec3(0.42, 0.64, 0.74);
	vec3 tile_b = vec3(0.32, 0.54, 0.66);
	vec3 base_tile = mix(vec3(0.14, 0.26, 0.34), mix(tile_a, tile_b, checker), grout);

	// Bright Snell-refracted underwater caustics driven directly by wave height Laplacian!
	float e = 1.0 / grid_res;
	vec2 refr_uv = clamp(UV + vec2(-0.03, -0.025), vec2(0.0), vec2(1.0));
	float hC = sample_h(refr_uv);
	float hL = sample_h(refr_uv + vec2(-e, 0.0));
	float hR = sample_h(refr_uv + vec2( e, 0.0));
	float hU = sample_h(refr_uv + vec2(0.0, -e));
	float hD = sample_h(refr_uv + vec2(0.0,  e));
	float lap = -((hL + hR + hU + hD) - 4.0 * hC);
	float slope = length(vec2(hR - hL, hD - hU));

	float caustic_a = smoothstep(0.01, 0.14, lap * 1.4 + 0.42 * slope);
	float caustic_b = smoothstep(0.03, 0.20, abs(lap) * 2.0);
	float caustic = clamp(caustic_a * 1.05 + caustic_b * 0.55, 0.0, 1.5);

	float obs = texture(fluid_tex, UV).a;
	float wall_ao = smoothstep(0.0, 0.12, UV.x) * smoothstep(1.0, 0.88, UV.x)
				  * smoothstep(0.0, 0.12, UV.y) * smoothstep(1.0, 0.88, UV.y);
	float ao = mix(0.62, 1.0, wall_ao) * (1.0 - 0.55 * obs);

	vec3 caustic_col = vec3(0.65, 0.98, 1.0) * caustic;
	ALBEDO = base_tile * ao + caustic_col * 0.72;
	ROUGHNESS = 0.42;
	EMISSION = caustic_col * 0.46;
}
