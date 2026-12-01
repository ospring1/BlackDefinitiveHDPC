// Auto-aim switch, off by default (PC SETTINGS > AUDIO AND GAME, --autoaim / --no-autoaim).
//
// The game's auto-aim. Each player update (FUN_001ec450, ebx = player controller), while a stick is moved (any
// look/move axis) or the button at action table +0x24 is held, it clears the picked target [ebx+0xAC] and casts a
// 30 m cone along the camera (FUN_001cda30 with the camera matrix [ebx+0x8C]+0xD0, radius 0x2F57E8, callback
// FUN_001bd3a0). The query walks the AI characters (*0x2D1980 +0x79BC, +0x79B4 of them) and hands the callback
// each of 11 skeleton points inside the cone: bone i's matrix [[[e+0xBC]+0x40]+0x30] + i*0x60 times the
// character's matrix e+0x70 (FUN_00012500), {point, depth along the aim line, squared distance from it, e}.
// FUN_001bd3a0 kept the entity with an AI part [+0x39C] nearest the line in +0xAC / +0xB0 / +0xB4, and then
// FUN_001d1e40(ebx) turned the view by the target's motion, not toward the target: the AI controller's wanted move
// direction (FUN_001ccdd0: [e+0x324]+0x60, normalised, times e+0x2D8) less the player's, in camera space, as kicks
// on the turn rates (pitch +0xA0, yaw +0xA4). The view followed where the enemy meant to go, never where its body
// was, and the pick took dead ones (bodies thrown by an explosion), things behind walls, and a far enemy on the
// line over a near one just off it, picked anew each update. The other caller of the query (0x1DCDF4,
// FUN_001dc910) is the weapon's own target under the reticle; nothing else reads +0xAC.
//
// The port's auto-aim:
// - the query's callback (push 1BD3A0h at 0x1ECF16) is the port's: it keeps each live character with an AI part
//   (+0xC4 1, the reticle's test; health +0x2F0 above 0) at its point nearest the aim line;
// - FUN_001d1e40 is replaced: the candidates are ranked by their angle from the aim line plus a little for the
//   distance, the target held so far ranked ahead; the best ones are tested for a clear line from the eye
//   (camera +0x100) with the game's own test FUN_001d6dd0 (mask 0x23, as the weapon's target does); the first in
//   sight is the target, kept a quarter of a second after it slips out of the cone;
// - the view turns toward the target's body as it is this frame (the base of the neck: the middle of its 11 skeleton
//   points moved most of the way to the highest one, the head, which is left for the player to aim): it follows
//   the body's angular motion since the last update and closes a share of the remaining angle, in degrees added to
//   the view update like the mouse (mouselook.cpp), so it is the same at any frame rate.
// When auto-aim is off FUN_001d1e40 returns at once. The flag is read on every call, so the menu switches it live;
// in the "controller only" mode it follows the device used last (autoaim_note_input, once per pad poll).
#include "input/autoaim.h"

#include "common.h"
#include "fe/prompts.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {
volatile uint8_t g_autoaim_off; // read by the thunk on every call
extern float g_ml_pending_yaw, g_ml_pending_pitch; // mouselook.cpp: degrees for the next view update
}

namespace {

void update(); // the thunk's flag from the settings and the device in use (below)

constexpr uint32_t kSite = 0x001D1E40;
const uint8_t kExpect[6] = {0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0}; // push ebp; mov ebp,esp; and esp,-16 (replaced)
constexpr uint32_t kCallbackPush = 0x001ECF16, kGameCallback = 0x001BD3A0, kLineBlocked = 0x001D6DD0, kWorld = 0x002D45D4;
bool g_installed;

// What the query hands its callback for each point inside its cone.
struct QueryPoint {
    float pos[4];
    float depth; // along the aim line, metres
    float off2;  // squared distance from the aim line
    uint32_t entity;
};

struct Candidate {
    uint32_t entity;
    alignas(16) float pos[4];
    float depth, off2, tan2; // tan2: (off / depth)^2, the angle from the aim line
};

constexpr int kMaxCandidates = 48, kMaxSightTests = 4;
constexpr float kPerMetre = 0.004f; // a metre farther weighs as much as this much more of the angle (tangent)
constexpr float kHeld = 0.7f;       // the target held so far ranks with this share of its score
constexpr ULONGLONG kGraceMs = 250; // the target stays this long after it was last seen in the cone
constexpr float kFollow = 0.85f;    // share of the body's angular motion the view follows
constexpr float kCentre = 2.5f;     // per second: the share of the remaining angle closed (exponential)
constexpr float kRad = 57.29578f;
Candidate g_cand[kMaxCandidates];
int g_count;
uint32_t g_held; // the target picked at the last update
ULONGLONG g_held_until;
float g_last_dir[3]; // the held target's body direction from the eye at the last update (world, unit)
bool g_have_dir;
LARGE_INTEGER g_last_qpc;

bool live_enemy(uint32_t e)
{
    return *(const uint32_t *)(uintptr_t)(e + 0x39C) && *(const int32_t *)(uintptr_t)(e + 0xC4) == 1 &&
           *(const float *)(uintptr_t)(e + 0x2F0) > 0.0f;
}

void __cdecl collect(const QueryPoint *p)
{
    // off: FUN_001d1e40 (choose) does not run, so nothing would take these
    if (g_autoaim_off || !p->entity || p->depth <= 0.0f || !live_enemy(p->entity)) return;
    float tan2 = p->off2 / (p->depth * p->depth);
    int i = 0;
    while (i < g_count && g_cand[i].entity != p->entity) i++;
    if (i == g_count) {
        if (g_count == kMaxCandidates) return;
        g_count++;
    } else if (g_cand[i].tan2 <= tan2) return;
    Candidate &c = g_cand[i];
    c.entity = p->entity;
    memcpy(c.pos, p->pos, sizeof c.pos);
    c.depth = p->depth;
    c.off2 = p->off2;
    c.tan2 = tan2;
}

// FUN_001d6dd0: eax = from, ecx = to (16-byte aligned), stack (world, mask, character to leave out, 1); al = blocked.
bool line_blocked(const float *from, const float *to, uint32_t self)
{
    uint32_t world = *(const uint32_t *)(uintptr_t)kWorld, fn = kLineBlocked;
    uint8_t r;
    __asm {
        push 1
        push self
        push 23h
        push world
        mov eax, from
        mov ecx, to
        call fn
        mov r, al
    }
    return r != 0;
}

constexpr float kNeck = 0.7f; // the aim point: this share of the way from the body's middle to its highest point (the head)

// Still one of the AI characters the query walks (*0x2D1980 +0x79BC, +0x79B4 of them): a target held from an earlier
// update may have been freed since (the end of a level frees them all).
bool in_ai_list(uint32_t e)
{
    uint32_t list = *(const uint32_t *)(uintptr_t)0x002D1980;
    if (!list) return false;
    int n = *(const int32_t *)(uintptr_t)(list + 0x79B4);
    const uint32_t *a = *(const uint32_t *const *)(uintptr_t)(list + 0x79BC);
    for (int i = 0; a && i < n && i < 1024; i++)
        if (a[i] == e) return true;
    return false;
}

// A pointer into the game's memory: its 64 MB of RAM (0x80000000) or its image.
bool game_pointer(uint32_t p) { return (p >= 0x80000000u && p < 0x84000000u) || (p >= 0x00010000u && p < 0x00588000u); }

// The base of the neck, from the character's 11 skeleton points as the query computes them, this frame: the
// middle of the points, moved toward the highest one (world Y is up).
bool aim_point(uint32_t e, float *c)
{
    uint32_t r = *(const uint32_t *)(uintptr_t)(e + 0xBC);
    uint32_t skel = game_pointer(r) ? *(const uint32_t *)(uintptr_t)(r + 0x40) : 0;
    uint32_t bones = game_pointer(skel) ? *(const uint32_t *)(uintptr_t)(skel + 0x30) : 0;
    if (!game_pointer(bones)) return false;
    const float *m = (const float *)(uintptr_t)(e + 0x70);
    float mid[3] = {}, top[3] = {};
    for (int i = 0; i < 11; i++) {
        const float *b = (const float *)(uintptr_t)(bones + i * 0x60 + 0x30);
        float p[3];
        for (int k = 0; k < 3; k++) p[k] = b[0] * m[k] + b[1] * m[4 + k] + b[2] * m[8 + k] + m[12 + k];
        for (int k = 0; k < 3; k++) mid[k] += p[k] / 11.0f;
        if (i == 0 || p[1] > top[1]) memcpy(top, p, sizeof top);
    }
    for (int k = 0; k < 3; k++) c[k] = mid[k] + (top[k] - mid[k]) * kNeck;
    return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]);
}

// aim_point, but a character torn down under it (bad skeleton pointers) costs the pull, not the game.
bool aim_point_safe(uint32_t e, float *c)
{
    __try {
        return aim_point(e, c);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Turn the view toward the target's body: follow its angular motion since the last update, close part of the rest.
// Camera rows (+0xD0): row 0 points left, row 1 up, row 2 forward, row 3 the eye. The view's yaw grows to the
// left and its pitch downwards (mouselook.h).
void pull(uint32_t chr, uint32_t e, bool same, float dt)
{
    float c[3];
    if (!aim_point_safe(e, c)) {
        g_have_dir = false;
        return;
    }
    const float *m = (const float *)(uintptr_t)(chr + 0xD0);
    float d[3] = {c[0] - m[12], c[1] - m[13], c[2] - m[14]};
    float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (len < 0.5f) {
        g_have_dir = false;
        return;
    }
    for (float &v : d) v /= len;
    auto angles = [&](const float *v, float &yaw, float &pitch) { // the direction's angles from the aim line, degrees
        float x = v[0] * m[0] + v[1] * m[1] + v[2] * m[2];
        float y = v[0] * m[4] + v[1] * m[5] + v[2] * m[6];
        float z = v[0] * m[8] + v[1] * m[9] + v[2] * m[10];
        yaw = std::atan2(x, z) * kRad;     // > 0: to the left, as the view's yaw
        pitch = -std::atan2(y, z) * kRad;  // > 0: below, as the view's pitch
    };
    float yaw, pitch;
    angles(d, yaw, pitch);
    float turn_yaw = 0.0f, turn_pitch = 0.0f;
    if (same && g_have_dir) { // the body's motion across the view since the last update (the view's own turn cancels)
        float py, pp;
        angles(g_last_dir, py, pp);
        turn_yaw += (yaw - py) * kFollow;
        turn_pitch += (pitch - pp) * kFollow;
    }
    float share = 1.0f - std::exp(-kCentre * dt);
    turn_yaw += yaw * share;
    turn_pitch += pitch * share;
    g_ml_pending_yaw += std::clamp(turn_yaw, -10.0f, 10.0f);
    g_ml_pending_pitch += std::clamp(turn_pitch, -10.0f, 10.0f);
    memcpy(g_last_dir, d, sizeof d);
    g_have_dir = true;
}

void __cdecl choose(uint8_t *ctl)
{
    int n = g_count;
    g_count = 0;
    *(uint32_t *)(ctl + 0xAC) = 0;
    uint32_t chr = *(const uint32_t *)(ctl + 0x8C);
    ULONGLONG now = GetTickCount64();
    LARGE_INTEGER qpc, freq;
    QueryPerformanceCounter(&qpc);
    QueryPerformanceFrequency(&freq);
    float dt = g_last_qpc.QuadPart ? (float)(qpc.QuadPart - g_last_qpc.QuadPart) / (float)freq.QuadPart : 0.0f;
    g_last_qpc = qpc;
    dt = std::clamp(dt, 0.0f, 0.05f);
    uint32_t pick = 0;
    if (n && chr) {
        alignas(16) float eye[4]; // the camera matrix (character +0xD0): position row +0x100
        memcpy(eye, (const void *)(uintptr_t)(chr + 0x100), sizeof eye);
        float score[kMaxCandidates];
        int order[kMaxCandidates];
        for (int i = 0; i < n; i++) {
            score[i] = std::sqrt(g_cand[i].tan2) + g_cand[i].depth * kPerMetre;
            if (g_cand[i].entity == g_held) score[i] *= kHeld;
            order[i] = i;
        }
        std::sort(order, order + n, [&](int a, int b) { return score[a] < score[b]; });
        for (int k = 0; k < n && k < kMaxSightTests && !pick; k++) {
            const Candidate &c = g_cand[order[k]];
            if (line_blocked(eye, c.pos, chr)) continue;
            pick = c.entity;
            if (c.entity != g_held)
                logf("autoaim: target %08x at %.1f m, %.1f degrees (health %.0f; %d found, %d tested)", c.entity, c.depth,
                     std::atan(std::sqrt(c.tan2)) * kRad, *(const float *)(uintptr_t)(c.entity + 0x2F0), n, k + 1);
        }
    }
    // None in sight this update: the target of a moment ago stays briefly (it slipped out of the cone for a frame or
    // two), so the pull does not stutter on and off.
    if (!pick && g_held && now < g_held_until && in_ai_list(g_held) && live_enemy(g_held)) pick = g_held;
    else if (pick) g_held_until = now + kGraceMs;
    if (!pick || !chr) {
        g_held = 0;
        g_have_dir = false;
        return;
    }
    *(uint32_t *)(ctl + 0xAC) = pick;
    pull(chr, pick, pick == g_held, dt);
    g_held = pick;
}

// FUN_001d1e40 is stdcall with one argument (the player controller); the port's choose replaces it (ret 4).
__declspec(naked) void assist_thunk()
{
    __asm {
        cmp byte ptr [g_autoaim_off], 0
        jne skip
        pushad
        push dword ptr [esp + 36]
        call choose
        add esp, 4
        popad
    skip:
        ret 4
    }
}

} // namespace

void install_autoaim_patch()
{
    auto *code = (uint8_t *)(uintptr_t)kSite;
    if (memcmp(code, kExpect, sizeof kExpect) != 0) {
        logf("autoaim: code at 0x%08x does not match this build; the auto-aim switch does nothing", kSite);
        return;
    }
    auto *push = (uint8_t *)(uintptr_t)kCallbackPush;
    if (push[0] != 0x68 || *(const uint32_t *)(push + 1) != kGameCallback) {
        logf("autoaim: the query's callback at 0x%08x does not match this build; the auto-aim switch does nothing", kCallbackPush);
        return;
    }
    update();
    uint32_t cb = (uint32_t)(uintptr_t)collect;
    memcpy(push + 1, &cb, 4); // push collect: the port keeps the candidates
    code[0] = 0xE9; // jmp thunk, then a nop over the rest of the 6-byte prologue
    int32_t rel = (int32_t)((uintptr_t)assist_thunk - (kSite + 5));
    memcpy(code + 1, &rel, 4);
    code[5] = 0x90;
    g_installed = true;
    logf("autoaim: switch installed at FUN_001d1e40 (auto-aim %s)", !g_cfg.autoaim ? "off" : g_cfg.autoaim_pad_only ? "controller only" : "on");
}

namespace {
bool g_pad_last; // the controller, not the keyboard / mouse, was the last used

void update()
{
    bool on = g_cfg.autoaim && (!g_cfg.autoaim_pad_only || g_pad_last);
    g_autoaim_off = on ? 0 : 1;
}
} // namespace

void autoaim_set(bool on)
{
    g_cfg.autoaim = on;
    if (!on) g_cfg.autoaim_pad_only = false;
    update();
}

void autoaim_set_mode(int mode)
{
    g_cfg.autoaim = mode != 0;
    g_cfg.autoaim_pad_only = mode == 2;
    update();
}

int autoaim_mode() { return !g_cfg.autoaim ? 0 : g_cfg.autoaim_pad_only ? 2 : 1; }

bool pad_in_use() { return g_pad_last; }

void autoaim_note_input(bool pad, bool keyboard_mouse)
{
    prompts::note_input(pad, keyboard_mouse);
    bool last = g_pad_last;
    if (pad) g_pad_last = true;
    else if (keyboard_mouse) g_pad_last = false;
    if (g_pad_last != last) {
        update();
        if (g_cfg.autoaim_pad_only) logf("autoaim: %s (controller only)", g_pad_last ? "on, the controller is in use" : "off, the keyboard / mouse is in use");
    }
}
