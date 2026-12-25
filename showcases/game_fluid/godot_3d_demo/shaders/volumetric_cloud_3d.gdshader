shader_type spatial;
render_mode unshaded, cull_front, depth_draw_never, blend_mix;

uniform sampler2D fluid_tex : filter_linear, repeat_disable;
uniform vec3 sun_dir = vec3(0.54, 0.76, 0.36);
uniform float sim_time = 0.0;
uniform float density_mult = 6.2;
uniform float grid_res = 32.0;

varying vec3 v_local_pos;
varying vec3 v_cam_local;

float hash31(vec3 p) {
	p = fract(p * 0.1031);
	p += dot(p, p.yzx + 33.33);
	return fract((p.x + p.y) * p.z);
}

float noise3d(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
	float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
	float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
	float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
	float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
	float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
	float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
	float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
	float nx00 = mix(n000, n100, f.x);
	float nx10 = mix(n010, n110, f.x);
	float nx01 = mix(n001, n101, f.x);
	float nx11 = mix(n011, n111, f.x);
	float nxy0 = mix(nx00, nx10, f.y);
	float nxy1 = mix(nx01, nx11, f.y);
	return mix(nxy0, nxy1, f.z);
}

float fbm_cumulus(vec3 p) {
	// 4-octave billowing cauliflower cumulus noise
	float v = 0.0;
	float a = 0.52;
	for (int i = 0; i < 4; i++) {
		float n = noise3d(p);
		// Billowy ridge puffiness: 1 - |2n - 1|
		v += a * (1.0 - abs(n * 2.0 - 1.0) * 0.55);
		p = p * 2.08 + vec3(11.3, 5.7, 17.9);
		a *= 0.49;
	}
	return v;
}

float sample_cloud_density(vec3 p_local) {
	vec2 uv = p_local.xz + 0.5;
	if (uv.x < 0.015 || uv.x > 0.985 || uv.y < 0.015 || uv.y > 0.985) {
		return 0.0;
	}
	float px = 0.75 / grid_res;
	vec4 c = texture(fluid_tex, uv);
	float d_smooth = (c.r * 4.0
		+ texture(fluid_tex, uv + vec2(-px, 0.0)).r
		+ texture(fluid_tex, uv + vec2( px, 0.0)).r
		+ texture(fluid_tex, uv + vec2(0.0, -px)).r
		+ texture(fluid_tex, uv + vec2(0.0,  px)).r) * 0.125;

	if (c.a > 0.48 || d_smooth < 0.014) {
		return 0.0;
	}

	// Lift 2D fluid plume into lush 3D billowing cumulus towers with flat condensation base
	float y01 = p_local.y + 0.5;
	float dome_top = clamp(0.20 + 0.78 * pow(d_smooth, 0.58), 0.20, 0.97);
	float base_fade = smoothstep(0.04, 0.16, y01);
	float top_fade = 1.0 - smoothstep(dome_top * 0.36, dome_top, y01);
	float vert_profile = base_fade * top_fade;
	if (vert_profile <= 0.004) {
		return 0.0;
	}

	// Advect rich 3D cumulus puffs along fluid velocity (vx, vy)
	vec2 vel = (c.gb * 5.0) - 2.5;
	vec3 np = vec3(p_local.x * 6.4 - vel.x * 0.32, p_local.y * 6.8 - sim_time * 0.18, p_local.z * 6.4 - vel.y * 0.32);
	float puff = fbm_cumulus(np);

	// Crisp cumulus carving: fluffy distinct cloud tufts + wispy tendrils!
	float shape = d_smooth * vert_profile;
	float eroded = shape - (1.0 - puff) * 0.34 * (0.45 + 0.55 * y01);
	float dens = smoothstep(0.01, 0.22, eroded);
	return dens * (0.55 + 1.45 * shape);
}

float hg_phase(float cos_theta, float g) {
	float g2 = g * g;
	return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(0.05, 1.0 + g2 - 2.0 * g * cos_theta), 1.5));
}

void vertex() {
	v_local_pos = VERTEX;
	v_cam_local = (inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)).xyz;
}

void fragment() {
	vec3 box_size = vec3(3.6, 2.1, 3.6);
	vec3 ro = v_cam_local / box_size;
	vec3 p_end = v_local_pos / box_size;
	vec3 rd = normalize(p_end - ro);

	vec3 inv_rd = 1.0 / (rd + vec3(1e-6));
	vec3 t0s = (vec3(-0.5) - ro) * inv_rd;
	vec3 t1s = (vec3( 0.5) - ro) * inv_rd;
	vec3 tmin_v = min(t0s, t1s);
	vec3 tmax_v = max(t0s, t1s);
	float t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
	float t_exit  = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
	if (t_exit <= t_enter) {
		discard;
	}

	const int STEPS = 48;
	float dt = (t_exit - t_enter) / float(STEPS);
	float jitter = fract(52.9829189 * fract(dot(FRAGCOORD.xy, vec2(0.06711056, 0.00583715))));
	float t = t_enter + jitter * dt;

	vec3 sun_l = normalize(sun_dir);
	vec3 sun_local = normalize(sun_l / box_size);
	float cos_th = dot(rd, sun_l);
	float phase = mix(hg_phase(cos_th, 0.62), hg_phase(cos_th, -0.25), 0.32);
	float silver = 0.78 + 1.65 * clamp(phase, 0.0, 1.6);

	vec3 sun_col = vec3(1.00, 0.96, 0.88) * 1.55;
	vec3 sky_top = vec3(0.68, 0.82, 1.00);
	vec3 shadow_col = vec3(0.24, 0.34, 0.54);

	vec3 accum_light = vec3(0.0);
	float trans = 1.0;

	for (int i = 0; i < STEPS; i++) {
		vec3 pos = ro + rd * t;
		float dens = sample_cloud_density(pos);
		if (dens > 0.004) {
			float sun_od = 0.0;
			float ldt = 0.068;
			for (int j = 1; j <= 6; j++) {
				vec3 lp = pos + sun_local * (float(j) * ldt);
				if (abs(lp.x) < 0.5 && abs(lp.y) < 0.5 && abs(lp.z) < 0.5) {
					sun_od += sample_cloud_density(lp) * ldt * density_mult * 0.95;
				}
			}
			float beer = exp(-sun_od * 1.45);
			float powder = 1.0 - 0.52 * exp(-sun_od * 2.6);
			float h_lit = clamp(pos.y + 0.55, 0.0, 1.0);

			vec3 direct = sun_col * beer * powder * silver;
			vec3 ambient = mix(shadow_col, sky_top, h_lit) * (0.56 + 0.44 * exp(-sun_od * 0.42));
			vec3 step_col = direct + ambient;

			float sigma = dens * dt * density_mult;
			float step_trans = exp(-sigma);
			accum_light += trans * step_col * (1.0 - step_trans);
			trans *= step_trans;
			if (trans < 0.012) {
				break;
			}
		}
		t += dt;
	}

	float alpha = 1.0 - trans;
	if (alpha < 0.005) {
		discard;
	}
	vec3 final_col = accum_light / max(alpha, 1e-4);
	final_col = final_col / (vec3(1.0) + final_col * 0.22);
	ALBEDO = final_col;
	ALPHA = clamp(alpha, 0.0, 0.985);
}
