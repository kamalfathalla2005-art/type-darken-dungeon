"""GLSL 3.30 shaders.

WORLD   - flat-shaded low-poly geometry, player lantern + flickering torches, exponential fog.
DECAL   - textured quads on walls (the mask-only code digits), alpha faded in by the mask.
POST    - full-screen pass: tunnel vision, radial blur, chromatic aberration, mask view,
          damage flash, film grain, fades.
UI      - 2D HUD quads, optionally textured (text).
"""

WORLD_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_nrm;
layout(location=2) in vec3 a_col;
layout(location=3) in float a_emit;
uniform mat4 u_proj, u_view, u_model;
out vec3 v_wpos; out vec3 v_nrm; out vec3 v_col; out float v_emit; out float v_vdist; out vec3 v_opos;
void main(){
    v_opos = a_pos;
    vec4 w = u_model * vec4(a_pos, 1.0);
    v_wpos = w.xyz;
    v_nrm = transpose(inverse(mat3(u_model))) * a_nrm;
    v_col = a_col;
    v_emit = a_emit;
    vec4 vp = u_view * w;
    v_vdist = length(vp.xyz);
    gl_Position = u_proj * vp;
}
"""

WORLD_FS = """
#version 330 core
in vec3 v_wpos; in vec3 v_nrm; in vec3 v_col; in float v_emit; in float v_vdist; in vec3 v_opos;
uniform int u_skin;          // 1 = the monster: procedural mottled, grimy, wet skin
uniform vec3 u_eye;
uniform vec3 u_lantern_pos;
uniform float u_lantern;
uniform int u_nlights;
uniform vec3 u_lpos[16];
uniform vec3 u_lcol[16];
uniform vec3 u_ambient;
uniform float u_fog;
uniform vec3 u_fog_col;     // this depth's fog colour
uniform vec3 u_tint;
uniform float u_emit_boost;
uniform float u_mask;
uniform float u_ghost;      // strength of the through-wall outline (u_skin == 2)
uniform float u_time;
uniform float u_wet;        // how wet this depth's floors are (glossy, catching the light)
uniform int u_plain;        // 1 = presentation / low quality: flat colours, no procedural detail
uniform float u_lantern_yaw;   // which way the lantern faces (its cage shadows turn with it)
uniform float u_lantern_cage;  // 1 = light comes through the lantern's wire cage, 0 = a bare flame (lighter)
out vec4 frag;

float hash3(vec3 p){
    p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.13));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x){
    vec3 i = floor(x); vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p){
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++){ v += a * vnoise(p); p *= 2.07; a *= 0.5; }
    return v;
}

void main(){
    vec3 n = normalize(v_nrm);
    if (u_skin == 3){
        // black water: a rippling surface that catches the lantern and the torches
        vec2 q = v_wpos.xz;
        float t = u_time;
        vec3 wn = normalize(vec3(0.07 * sin(q.x * 6.3 + t * 1.6) + 0.05 * sin(q.y * 10.7 - t * 2.2 + q.x * 2.0),
                                 1.0,
                                 0.07 * cos(q.y * 5.9 + t * 1.3) + 0.05 * cos(q.x * 9.1 + t * 1.9 - q.y * 1.5)));
        vec3 V = normalize(u_eye - v_wpos);
        vec3 c = v_col * (u_ambient * 4.0 + 0.04);
        vec3 Ll = u_lantern_pos - v_wpos;
        float dl = length(Ll); Ll /= dl;
        float al = 1.0 / (1.0 + 0.25 * dl + 0.12 * dl * dl);
        c += vec3(1.0, 0.8, 0.55) * pow(max(dot(wn, normalize(Ll + V)), 0.0), 90.0) * u_lantern * al * 5.0;
        c += vec3(1.0, 0.72, 0.42) * u_lantern * al * 0.08;
        for (int i = 0; i < u_nlights; i++){
            vec3 Lt = u_lpos[i] - v_wpos;
            float dt_ = length(Lt); Lt /= dt_;
            float at = 1.0 / (1.0 + 0.2 * dt_ + 0.09 * dt_ * dt_);
            c += u_lcol[i] * pow(max(dot(wn, normalize(Lt + V)), 0.0), 70.0) * at * 2.5;
            c += u_lcol[i] * at * 0.03;
        }
        float fres = pow(1.0 - max(dot(wn, V), 0.0), 4.0);
        c += vec3(0.10, 0.14, 0.16) * fres;
        float fog = exp(-pow(u_fog * v_vdist, 1.6));
        frag = vec4(mix(u_fog_col, c, fog), 1.0);
        return;
    }
    if (u_skin == 2){
        // seen through the mask, through stone: a faint, cold, smeared outline
        vec3 Vg = normalize(u_eye - v_wpos);
        float rim = pow(1.0 - abs(dot(n, Vg)), 3.0);
        frag = vec4(vec3(0.50, 0.62, 0.72) * (0.03 + 0.97 * rim) * u_ghost, 1.0);
        return;
    }
    vec3 base = v_col;
    float spec_k = 0.0;
    if (u_skin == 1 && u_plain == 0){
        // rotting skin: blotchy, grimy, darker in the creases, with a wet sheen
        float big = fbm(v_opos * 8.0);
        float fine = fbm(v_opos * 34.0 + 5.0);
        float spots = smoothstep(0.48, 0.72, fbm(v_opos * 14.0 + 11.0));
        base *= 0.3 + 1.05 * big;                                                               // blotchy
        base *= 0.7 + 0.55 * fine;                                                              // grainy, cracked
        base = mix(base, base * vec3(1.05, 1.0, 0.55), smoothstep(0.45, 0.75, big) * 0.7);   // jaundiced
        base = mix(base, base * vec3(0.55, 0.62, 0.42), smoothstep(0.35, 0.15, big) * 0.6);  // greenish rot
        base = mix(base, vec3(0.06, 0.03, 0.02), spots * 0.7);                                  // dark rot / bruising
        float blood = smoothstep(0.64, 0.8, fbm(v_opos * 5.0 + 23.0)) * (1.0 - smoothstep(0.5, 0.9, v_col.r - v_col.g));
        base = mix(base, vec3(0.24, 0.02, 0.02), blood * 0.7);
        base *= 0.62 + 0.38 * (n.y * 0.5 + 0.5);                                                // shadow in the creases
        // veins under the skin, open wet sores, and a wrinkled, glistening surface
        float vein = 1.0 - smoothstep(0.0, 0.025, abs(fbm(v_opos * 5.5 + 40.0) - 0.5));
        vein *= smoothstep(0.3, 0.6, fbm(v_opos * 3.0 + 7.0));
        base = mix(base, vec3(0.10, 0.04, 0.08), vein * 0.65);
        float sore = smoothstep(0.70, 0.80, fbm(v_opos * 11.0 + 60.0));
        base = mix(base, vec3(0.34, 0.03, 0.03), sore * 0.85);
        vec3 wr = vec3(fbm(v_opos * 42.0), fbm(v_opos * 42.0 + 1.7), fbm(v_opos * 42.0 + 3.1)) - 0.5;
        n = normalize(n + wr * 0.7);
        spec_k = 0.12 + 0.35 * fine * fine + sore * 0.6;
    }
    // ---- surface detail, drawn procedurally from world position (no textures needed)
    float em = max(v_emit, 0.0);
    int mat = (v_emit < -0.5 && u_plain == 0) ? int(-v_emit + 0.5) : 0;
    vec3 P = v_wpos;
    if (u_skin == 0 && mat == 1){
        // dressed stone blocks with recessed mortar, worn edges, grime streaks
        bool xn = abs(n.x) > abs(n.z);
        float u = xn ? P.z : P.x;
        vec3 T = xn ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        float bh = 0.27, bw = 0.52;
        float row = floor(P.y / bh);
        float uu = u / bw + mod(row, 2.0) * 0.5 + hash3(vec3(row, 7.0, xn ? 1.0 : 2.0)) * 0.3;
        float fu = fract(uu), fv = fract(P.y / bh);
        float eu = min(fu, 1.0 - fu) * bw, ev = min(fv, 1.0 - fv) * bh;
        float m = min(eu, ev);
        float h = hash3(vec3(floor(uu), row, xn ? 3.0 : 5.0));
        base *= 0.66 + 0.4 * h;
        base *= mix(vec3(1.0), vec3(1.06, 0.98, 0.9), hash3(vec3(row, floor(uu), 9.0)));
        base *= 0.75 + 0.35 * vnoise(P * 1.7);                                     // large damp patches
        float nn = vnoise(P * 11.0);
        base *= 0.82 + 0.34 * nn;
        float streak = vnoise(vec3(u * 7.0, P.y * 0.8, 3.0));
        base *= mix(1.0, 0.4, smoothstep(0.5, 0.85, streak));
        float chip = smoothstep(0.62, 0.78, vnoise(P * 24.0)) * (1.0 - smoothstep(0.015, 0.05, m));
        base *= 1.0 - chip * 0.45;
        float mortar = 1.0 - smoothstep(0.007, 0.02, m);
        base = mix(base, base * 0.3, mortar);
        float bev = 1.0 - smoothstep(0.0, 0.04, m);
        vec3 bump = (eu < ev ? T * (fu < 0.5 ? -1.0 : 1.0) : vec3(0.0, fv < 0.5 ? -1.0 : 1.0, 0.0)) * bev * 0.7;
        bump += (T * (vnoise(P * 17.0) - 0.5) + vec3(0.0, vnoise(P * 17.0 + 3.1) - 0.5, 0.0)) * 0.35;
        n = normalize(n + bump);
        spec_k = 0.03 + u_wet * 0.08 * (1.0 - mortar);
    } else if (u_skin == 0 && mat == 2){
        // worn flagstones with cracks; wet depths shine
        float row = floor(P.z / 0.78);
        float uu = P.x / 0.78 + mod(row, 2.0) * 0.41;
        float fu = fract(uu), fv = fract(P.z / 0.78);
        float m = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv)) * 0.78;
        float h = hash3(vec3(floor(uu), row, 11.0));
        base *= 0.65 + 0.42 * h;
        base *= 0.75 + 0.35 * vnoise(P * 7.0);
        float crack = 1.0 - smoothstep(0.0, 0.018, abs(vnoise(P * 2.3 + h * 7.0) - 0.5));
        base *= 1.0 - crack * 0.55 * step(0.5, h);
        float mortar = 1.0 - smoothstep(0.008, 0.024, m);
        base = mix(base, base * 0.28, mortar);
        float bev = 1.0 - smoothstep(0.0, 0.045, m);
        vec3 bump = (min(fu, 1.0 - fu) < min(fv, 1.0 - fv) ? vec3(fu < 0.5 ? -1.0 : 1.0, 0.0, 0.0)
                                                            : vec3(0.0, 0.0, fv < 0.5 ? -1.0 : 1.0)) * bev * 0.8;
        bump += vec3(vnoise(P * 13.0) - 0.5, 0.0, vnoise(P * 13.0 + 5.0) - 0.5) * 0.3;
        n = normalize(n + bump);
        float puddle = smoothstep(0.45, 0.7, vnoise(P * 0.9 + 2.0));
        spec_k = u_wet * (0.12 + 0.6 * puddle) * (1.0 - mortar);
        base *= 1.0 - u_wet * puddle * 0.35;
    } else if (u_skin == 0 && mat == 6){
        // rough vaulted ceiling
        base *= 0.6 + 0.6 * vnoise(P * 3.5) * (0.7 + 0.3 * vnoise(P * 15.0));
        float fu = fract(P.x / 1.2 + floor(P.z / 0.9) * 0.5), fv = fract(P.z / 0.9);
        float m = min(min(fu, 1.0 - fu) * 1.2, min(fv, 1.0 - fv) * 0.9);
        base = mix(base, base * 0.35, 1.0 - smoothstep(0.01, 0.03, m));
    } else if (u_skin == 0 && mat == 3){
        // old wood: grain, plank seams, the odd knot
        bool vert = abs(n.y) < 0.5;
        float gc = vert ? (abs(n.x) > abs(n.z) ? P.z : P.x) : P.x;
        float along = vert ? P.y : P.z;
        float wob = vnoise(vec3(gc * 3.0, along * 0.6, 1.0)) * 6.0;
        float grain = 0.5 + 0.5 * sin(gc * 140.0 + wob + vnoise(vec3(gc * 30.0, along * 2.0, 0.0)) * 4.0);
        base *= 0.78 + 0.3 * grain;
        float seam = 1.0 - smoothstep(0.003, 0.009, min(fract(gc / 0.16), 1.0 - fract(gc / 0.16)) * 0.16);
        base = mix(base, base * 0.35, seam);
        float knot = smoothstep(0.82, 0.9, vnoise(P * 9.0));
        base = mix(base, base * 0.45, knot);
        base *= 0.85 + 0.25 * vnoise(P * 4.0);
        spec_k = 0.04;
    } else if (u_skin == 0 && mat == 4){
        // pitted, rusting iron
        float rust = smoothstep(0.45, 0.75, vnoise(P * 6.0) * 0.7 + vnoise(P * 23.0) * 0.3);
        base *= 0.7 + 0.5 * vnoise(P * 30.0);
        base = mix(base, vec3(0.30, 0.13, 0.06), rust * 0.8);
        spec_k = 0.25 * (1.0 - rust);
    } else if (u_skin == 0 && mat == 7){
        // glass: dark, coloured by what's behind it, all highlights and edge glints
        base *= 0.55;
        spec_k = 1.6;
    }

    // ambient: a little more from above than below (light bouncing off the floor is dim and warm)
    float hemi = 0.62 + 0.38 * (n.y * 0.5 + 0.5);
    vec3 light = u_ambient * hemi + vec3(0.05, 0.07, 0.10) * u_mask;
    vec3 L = u_lantern_pos - v_wpos;
    float d = length(L);
    L /= max(d, 1e-4);
    // inverse-square falloff, softened near the source and faded to zero at the light's reach
    float win = clamp(1.0 - pow(d / 9.0, 4.0), 0.0, 1.0);
    float att = win * win / (1.0 + 0.15 * d + 0.55 * d * d);
    // the lantern's cage, cap and tank throw shadows: dark spokes on the walls from the guard wires and
    // side tubes, a dim ceiling above the cap, a dim patch of floor under the tank
    vec3 D = -L;
    float ang = atan(D.x, -D.z) - u_lantern_yaw;
    float wires = pow(max(cos(4.0 * (ang - 0.7854)), 0.0), 70.0) * 0.35;
    float tubes = pow(max(cos(2.0 * ang), 0.0), 160.0) * 0.55;
    float cage = 1.0 - (wires + tubes) * u_lantern_cage;
    cage *= mix(1.0, 0.42, smoothstep(0.62, 0.9, D.y) * u_lantern_cage);
    cage *= mix(1.0, 0.55, smoothstep(-0.72, -0.95, D.y) * u_lantern_cage);
    light += vec3(1.0, 0.70, 0.40) * u_lantern * max((dot(n, L) + 0.15) / 1.15, 0.0) * att * 3.4 * cage;
    for (int i = 0; i < u_nlights; i++){
        vec3 Lt = u_lpos[i] - v_wpos;
        float dt = length(Lt);
        Lt /= max(dt, 1e-4);
        float wt = clamp(1.0 - pow(dt / 11.0, 4.0), 0.0, 1.0);
        float at = wt * wt / (1.0 + 0.2 * dt + 0.6 * dt * dt);
        light += u_lcol[i] * max((dot(n, Lt) + 0.1) / 1.1, 0.0) * at * 1.6;
    }
    vec3 c = base * light * u_tint + v_col * em * u_emit_boost;
    if (u_skin == 1){
        // thin flesh lets the lantern light through, faintly red
        float dl = length(u_lantern_pos - v_wpos);
        c += base * vec3(0.9, 0.22, 0.14) * u_lantern * 0.35 / (1.0 + 0.3 * dl + 0.25 * dl * dl);
    }
    if (spec_k > 0.0){
        vec3 V = normalize(u_eye - v_wpos);
        vec3 Hh = normalize(L + V);
        float att_s = 1.0 / (1.0 + 0.30 * d + 0.22 * d * d);
        float shin = u_skin == 1 ? 28.0 : (mat == 7 ? 120.0 : 48.0);
        c += vec3(1.0, 0.85, 0.6) * pow(max(dot(n, Hh), 0.0), shin) * spec_k * u_lantern * att_s * 2.0;
        if (mat == 7){
            // glass edges catch whatever light there is
            float fr = pow(1.0 - max(dot(n, V), 0.0), 4.0);
            c += (u_ambient * 2.5 + vec3(1.0, 0.8, 0.55) * u_lantern * att_s * 1.2) * fr * 0.8;
        }
        if (u_skin == 1){
            // rim light so its silhouette reads in the dark
            c += base * pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.15 * u_lantern * att_s * 3.0;
        } else {
            // wet stone and iron catch the torches too
            for (int i = 0; i < u_nlights; i++){
                vec3 Lt = u_lpos[i] - v_wpos;
                float dl = length(Lt); Lt /= dl;
                float at = 1.0 / (1.0 + 0.2 * dl + 0.09 * dl * dl);
                c += u_lcol[i] * pow(max(dot(n, normalize(Lt + V)), 0.0), shin) * spec_k * at * 1.5;
            }
        }
    }
    float fog = exp(-pow(u_fog * v_vdist, 1.6));
    fog = max(fog, min(em * u_emit_boost * 0.6, 1.0));     // glowing things cut through the fog
    c = mix(u_fog_col, c, fog);
    frag = vec4(c, 1.0);
}
"""

DECAL_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_uv;
uniform mat4 u_proj, u_view, u_model;
out vec2 v_uv; out float v_vdist;
void main(){
    vec4 vp = u_view * u_model * vec4(a_pos, 1.0);
    v_uv = a_uv;
    v_vdist = length(vp.xyz);
    gl_Position = u_proj * vp;
}
"""

DECAL_FS = """
#version 330 core
in vec2 v_uv; in float v_vdist;
uniform sampler2D u_tex;
uniform vec3 u_color;
uniform float u_alpha;
uniform float u_time;
out vec4 frag;
void main(){
    vec4 t = texture(u_tex, v_uv);
    float flick = 0.85 + 0.15 * sin(u_time * 9.0 + v_uv.x * 6.0);
    float fog = exp(-pow(0.06 * v_vdist, 1.5));
    float a = t.a * u_alpha * fog;
    if (a < 0.01) discard;
    frag = vec4(u_color * flick * 1.6, a);
}
"""

POST_VS = """
#version 330 core
layout(location=0) in vec2 a_pos;
out vec2 v_uv;
void main(){ v_uv = a_pos * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); }
"""

POST_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_res;
uniform float u_time;
uniform float u_dread;      // 0..1 monster proximity
uniform float u_mask;       // 0..1 mask worn
uniform float u_mask_pain;  // 0..1 mask overstayed
uniform float u_damage;     // 0..1 recent damage flash
uniform float u_lowhp;      // 0..1 low health
uniform float u_fade;       // 0..1 fade to black
uniform float u_death;      // 0..1 death red-out
uniform sampler2D u_bloom;  // blurred bright parts of the scene (glow around flames, lantern, daylight)
uniform float u_bloom_k;
uniform vec3 u_grade;       // this depth's colour grade
uniform float u_sat;
uniform float u_gamma;      // brightness setting
uniform float u_exposure;   // HDR exposure before tone mapping
out vec4 frag;

float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main(){
    vec2 uv = v_uv;
    float aspect = u_res.x / u_res.y;

    // mask view: the world wobbles slightly as if seen through old glass
    if (u_mask > 0.0){
        uv += u_mask * 0.004 * vec2(sin(uv.y * 30.0 + u_time * 2.0), cos(uv.x * 24.0 + u_time * 1.7));
    }

    vec2 c = uv - 0.5; c.x *= aspect;
    float r = length(c);

    // chromatic aberration grows toward the edges with dread
    float ca = (0.010 * u_dread + 0.003 * u_mask + 0.006 * u_damage) * r;
    vec2 dir = normalize(uv - 0.5 + 1e-5);
    vec3 col;
    col.r = texture(u_scene, uv + dir * ca).r;
    col.g = texture(u_scene, uv).g;
    col.b = texture(u_scene, uv - dir * ca).b;

    // tunnel vision: radial zoom blur on the periphery
    if (u_dread > 0.01){
        float edge = smoothstep(0.12, 0.55, r) * u_dread;
        vec3 acc = col; float wsum = 1.0;
        for (int i = 1; i < 10; i++){
            float s = 1.0 - float(i) * 0.014 * edge;
            acc += texture(u_scene, 0.5 + (uv - 0.5) * s).rgb;
            wsum += 1.0;
        }
        col = acc / wsum;
    }

    // glow + this depth's colour grade
    col += texture(u_bloom, v_uv).rgb * u_bloom_k;
    // filmic tone mapping (ACES fit): bright flames roll off softly instead of clipping flat
    // filmic curve on brightness only, so warm flames and lamplight stay orange instead of bleaching white
    col *= u_exposure;
    float Lin = max(dot(col, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
    float Lout = clamp((Lin * (2.51 * Lin + 0.03)) / (Lin * (2.43 * Lin + 0.59) + 0.14), 0.0, 1.0);
    vec3 hue = col * (Lout / Lin);
    vec3 per = clamp((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0);
    col = clamp(mix(hue, per, 0.25), 0.0, 1.0);
    col *= u_grade;
    col = mix(vec3(dot(col, vec3(0.299, 0.587, 0.114))), col, u_sat);

    // desaturate under stress
    float g = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(col, vec3(g), clamp(0.9 * u_dread + 0.5 * u_lowhp, 0.0, 0.95));

    // vignette that closes into a tunnel; pulses with the heartbeat
    float beat = pow(abs(sin(u_time * (2.2 + 2.0 * u_dread))), 8.0);
    float inner = mix(0.62, 0.20, u_dread) - beat * 0.05 * u_dread;
    float outer = inner + mix(0.75, 0.38, u_dread);
    float vig = 1.0 - smoothstep(inner, outer, r);
    col *= vig;
    // darkened vision: the whole picture sinks toward black as it gets closer, and the
    // darkness at the edges swells inward with each heartbeat (no colour, just dark)
    col *= mix(1.0, 0.72, u_dread) * (1.0 - 0.15 * beat * u_dread);
    col = pow(max(col, 0.0), vec3(1.0 + 0.25 * u_dread));   // crush the shadows

    // mask: the eyeholes are the clearest view; everything around them is seen dimly and
    // blurred through the edges of the mask, rather than blacked out
    if (u_mask > 0.0){
        vec2 e1 = c - vec2(-0.27, 0.03); vec2 e2 = c - vec2(0.27, 0.03);
        e1.x *= 0.85; e2.x *= 0.85;
        float hole = max(1.0 - smoothstep(0.20, 0.42, length(e1)), 1.0 - smoothstep(0.20, 0.42, length(e2)));
        // soft blur for the dim outer area
        vec3 blur = vec3(0.0);
        for (int i = 0; i < 8; i++){
            float a = float(i) * 0.785;
            blur += texture(u_scene, uv + vec2(cos(a), sin(a)) * 0.006).rgb;
        }
        blur /= 8.0;
        vec3 graded = vec3(dot(col, vec3(0.2, 0.5, 0.3))) * vec3(0.55, 0.85, 1.15) * 1.5 + col * 0.4;
        vec3 gblur = vec3(dot(blur, vec3(0.2, 0.5, 0.3))) * vec3(0.55, 0.85, 1.15) * 1.5 + blur * 0.4;
        vec3 outer = gblur * 0.28;
        // faint bone-coloured inner edge of the mask
        float rim = smoothstep(0.30, 0.42, min(length(e1), length(e2))) * (1.0 - smoothstep(0.42, 0.6, min(length(e1), length(e2))));
        outer += vec3(0.10, 0.08, 0.06) * rim;
        vec3 masked = mix(outer, graded, hole);
        float pain = u_mask_pain * (0.5 + 0.5 * sin(u_time * 10.0));
        masked += vec3(0.5, 0.0, 0.0) * pain * (1.0 - hole * 0.6);
        col = mix(col, masked, u_mask);
    }

    // damage + low health: red at the edges
    col += vec3(0.6, 0.0, 0.0) * u_damage * smoothstep(0.2, 0.9, r);
    col *= 1.0 - u_lowhp * (0.25 + 0.15 * sin(u_time * 4.0)) * smoothstep(0.1, 0.8, r);   // low health: dark, throbbing edges

    // death: everything drains to black
    col = mix(col, vec3(0.0), u_death);

    // film grain
    float n = hash(uv * u_res + fract(u_time) * 100.0) - 0.5;
    col += n * (0.035 + 0.06 * u_dread) * (0.4 + 0.6 * vig);

    col *= (1.0 - u_fade);
    col = pow(max(col, 0.0), vec3(1.0 / u_gamma));
    frag = vec4(col, 1.0);
}
"""

# bloom: keep only the bright parts (flames, lantern glass, daylight), then blur them
BRIGHT_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
out vec4 frag;
void main(){
    vec3 c = texture(u_scene, v_uv).rgb;
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    frag = vec4(c * smoothstep(0.85, 1.7, l), 1.0);       // only flames, lantern glass, daylight (HDR)
}
"""

BLUR_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_dir;      // one texel step, horizontal or vertical
out vec4 frag;
void main(){
    float w[5] = float[](0.227, 0.194, 0.121, 0.054, 0.016);
    vec3 c = texture(u_src, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++){
        c += texture(u_src, v_uv + u_dir * float(i) * 1.6).rgb * w[i];
        c += texture(u_src, v_uv - u_dir * float(i) * 1.6).rgb * w[i];
    }
    frag = vec4(c, 1.0);
}
"""

UI_VS = """
#version 330 core
layout(location=0) in vec2 a_pos;
layout(location=1) in vec2 a_uv;
uniform mat4 u_proj;
uniform vec4 u_rect;   // x, y, w, h in pixels
uniform float u_rot;
out vec2 v_uv;
void main(){
    vec2 p = a_pos - 0.5;
    p *= u_rect.zw;
    float c = cos(u_rot), s = sin(u_rot);
    p = vec2(c * p.x - s * p.y, s * p.x + c * p.y);
    p += u_rect.xy + 0.5 * u_rect.zw;
    v_uv = a_uv;
    gl_Position = u_proj * vec4(p, 0.0, 1.0);
}
"""

UI_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform int u_use_tex;
uniform vec4 u_color;
out vec4 frag;
void main(){
    vec4 c = u_color;
    if (u_use_tex == 1) c *= texture(u_tex, v_uv);
    if (c.a < 0.004) discard;
    frag = c;
}
"""

# simple coloured 2D geometry (for lockpicking dial etc.), positions already in pixels
UIGEO_VS = """
#version 330 core
layout(location=0) in vec2 a_pos;
layout(location=1) in vec4 a_col;
uniform mat4 u_proj;
out vec4 v_col;
void main(){ v_col = a_col; gl_Position = u_proj * vec4(a_pos, 0.0, 1.0); }
"""

UIGEO_FS = """
#version 330 core
in vec4 v_col;
out vec4 frag;
void main(){ frag = v_col; }
"""
