"""CPU verification harness for the Alpamayo-R1 action space (unicycle a / kappa).

Runs on CPU only: no GPU, no model weights, no dataset.  Needs torch, einops,
numpy, scipy, colorlog, hydra-core and imports the unmodified repo modules from
src/alpamayo_r1.

    PYTHONPATH=<repo>/src python verify_action_space.py            # all sections
    PYTHONPATH=<repo>/src python verify_action_space.py S7 S12     # selected sections

Sections
    S1  forward integration vs documented scheme vs continuous ODE
    S2  round trip with regularisers off (pure algebra)  |
    S3  round trip with the repo default regularisers    |
    S4  per-stage error attribution                      | one command: S2 S3
    S5  curvature conditioning vs speed / sign of s      |
    S7  lambda vs ridge: origin of the round-trip error
    S8  t0 state estimation (v0) and its sensitivity
    S9  bounds: is_within_bounds() semantics, absence of clamping
    S10 t0 local frame, rotation alignment, z handling, heading wrap
    S11 evaluation-protocol semantics of minADE
    S12 boundary / exception case table
"""
import math
import sys

import numpy as np
import scipy.spatial.transform as spt
import torch

import math

import torch

from alpamayo_r1.action_space import UnicycleAccelCurvatureActionSpace
from alpamayo_r1.geometry.rotation import rotation_matrix_torch, rot_2d_to_3d, so3_to_yaw_torch

import math

import torch

from alpamayo_r1.action_space import UnicycleAccelCurvatureActionSpace
from alpamayo_r1.geometry.rotation import rotation_matrix_torch, rot_2d_to_3d, so3_to_yaw_torch

DT = 0.1
N = 64


def make_space(**kw):
    """Real class from the repo; defaults == repo defaults unless overridden."""
    return UnicycleAccelCurvatureActionSpace(**kw)


def ident_rot(shape, dtype=torch.float32):
    """Identity rotation matrices with leading shape."""
    R = torch.eye(3, dtype=dtype).expand(*shape, 3, 3).clone()
    return R


def hist_t0(n_hist=16, dtype=torch.float32):
    """History whose last point is the t0 origin with identity rotation (contract of the code)."""
    xyz = torch.zeros(1, n_hist, 3, dtype=dtype)
    rot = ident_rot((1, n_hist), dtype)
    return xyz, rot


def ref_forward(a, kappa, v0, dt=DT, n=N, dtype=torch.float32):
    """Reference discrete unicycle integration == documented scheme of action_to_traj().

    v_{t+1} = v_t + a_t dt
    th_{t+1} = th_t + kappa_t (v_t dt + a_t dt^2/2)
    p_{t+1} = p_t + dt/2 (v_t u_t + v_{t+1} u_{t+1})
    Returns xyz (n,3) and yaw (n,) for the future only (t=1..n).
    """
    v = torch.empty(n + 1, dtype=torch.float64)
    th = torch.empty(n + 1, dtype=torch.float64)
    v[0], th[0] = float(v0), 0.0
    for t in range(n):
        v[t + 1] = v[t] + float(a[t]) * dt
        th[t + 1] = th[t] + float(kappa[t]) * (v[t] * dt + 0.5 * float(a[t]) * dt**2)
    x = torch.zeros(n + 1, dtype=torch.float64)
    y = torch.zeros(n + 1, dtype=torch.float64)
    for t in range(n):
        x[t + 1] = x[t] + 0.5 * dt * (v[t] * math.cos(th[t]) + v[t + 1] * math.cos(th[t + 1]))
        y[t + 1] = y[t] + 0.5 * dt * (v[t] * math.sin(th[t]) + v[t + 1] * math.sin(th[t + 1]))
    xyz = torch.stack([x[1:], y[1:], torch.zeros(n, dtype=torch.float64)], dim=-1)
    rot = rot_2d_to_3d(rotation_matrix_torch(th[1:]))
    return xyz.to(dtype), rot.to(dtype), v, th


def rk4_forward(a_fn, kappa_fn, v0, dt=DT, n=N, sub=200):
    """Continuous unicycle ODE integrated with RK4 at fine sub-steps, sampled at 10 Hz.

    dv/dt = a(t); dth/dt = kappa(t) v(t); dx/dt = v cos th; dy/dt = v sin th.
    Returns xyz (n,3), yaw_at_samplepoints (n,), heading at sub-step resolution.
    """
    h = dt / sub
    v, th, x, y = float(v0), 0.0, 0.0, 0.0
    xs, ys, ths = [], [], []
    for t in range(n):
        for k in range(sub):
            tau = t * dt + k * h
            a0 = a_fn(tau)
            k0 = kappa_fn(tau)

            def f(vv, tt):
                return (a0, k0 * vv, vv * math.cos(tt), vv * math.sin(tt))

            dv1, dt1, dx1, dy1 = f(v, th)
            dv2, dt2, dx2, dy2 = f(v + 0.5 * h * dv1, th + 0.5 * h * dt1)
            dv3, dt3, dx3, dy3 = f(v + 0.5 * h * dv2, th + 0.5 * h * dt2)
            dv4, dt4, dx4, dy4 = f(v + h * dv3, th + h * dt3)
            v += h / 6 * (dv1 + 2 * dv2 + 2 * dv3 + dv4)
            th += h / 6 * (dt1 + 2 * dt2 + 2 * dt3 + dt4)
            x += h / 6 * (dx1 + 2 * dx2 + 2 * dx3 + dx4)
            y += h / 6 * (dy1 + 2 * dy2 + 2 * dy3 + dy4)
        xs.append(x)
        ys.append(y)
        ths.append(th)
    xyz = torch.stack(
        [torch.tensor(xs), torch.tensor(ys), torch.zeros(n, dtype=torch.float64)], dim=-1
    ).float()
    rot = rot_2d_to_3d(rotation_matrix_torch(torch.tensor(ths))).float()
    return xyz, rot, torch.tensor(ths)


def yaw_of(rot):
    return so3_to_yaw_torch(rot)


def ade(pred_xy, gt_xy):
    """Test-script metric: mean over 64 steps of per-step L2 in xy, then min over samples."""
    d = torch.linalg.norm(pred_xy - gt_xy, axis=1).mean(-1)
    return d.min().item(), d


def scen_const_accel(v0=8.0, accel=1.0, n=N, dt=DT):
    a = torch.full((n,), float(accel))
    k = torch.zeros(n)
    return a, k, v0


def scen_brake(v0=12.0, a0=-1.0, a1=-2.5, n=N):
    a = torch.linspace(a0, a1, n)
    return a, torch.zeros(n), v0


def scen_const_curve(v0=8.0, kappa=0.05, accel=0.0, n=N):
    return torch.full((n,), float(accel)), torch.full((n,), float(kappa)), v0


def scen_sine_curve(v0=8.0, amp=0.05, period=6.4, n=N, dt=DT):
    t = torch.arange(1, n + 1) * dt
    return torch.zeros(n), amp * torch.sin(2 * torch.pi * t / period), v0


def quintic_curv(v0, lat, dur, n=N, dt=DT):
    """Analytic quintic lane change: y(s)=lat(10s^3-15s^4+6s^5), s=t/dur clamped to [0,1]."""
    t = (torch.arange(1, n + 1) * dt)
    s = (t / dur).clamp(0.0, 1.0)
    y1 = lat * (30 * s**2 - 60 * s**3 + 30 * s**4) / dur
    y2 = lat * (60 * s - 180 * s**2 + 120 * s**3) / dur**2
    # path curvature with x = v t, y = y(t):  kappa = y'' * v / (v^2 + y'^2)^{3/2}
    kappa = y2 * v0 / (v0**2 + y1**2) ** 1.5
    return torch.zeros(n), kappa, v0


def scen_lane_change(v0=15.0, lat=3.5, dur=5.0, n=N, dt=DT):
    return quintic_curv(v0, lat, dur, n, dt)


def scen_sharp_swerve(v0=15.0, lat=3.5, dur=2.0, n=N, dt=DT):
    return quintic_curv(v0, lat, dur, n, dt)


def scen_jerk(v0=10.0, amp=2.0, period=3.2, n=N, dt=DT):
    t = torch.arange(1, n + 1) * dt
    return amp * torch.sin(2 * torch.pi * t / period), 0.01 * torch.sin(2 * torch.pi * t / 6.4), v0


def scen_low_speed_turn(v0=0.5, kappa=0.3, n=N):
    return torch.zeros(n), torch.full((n,), float(kappa)), v0


def scen_stop(v0=8.0, accel=-4.0, n=N):
    """Brake to standstill at t=2.0 s, then hold v=0 for the remaining 4.4 s."""
    a = torch.zeros(n)
    a[:20] = accel
    return a, torch.zeros(n), v0


def scen_from_standstill(v0=0.0, accel=1.5, kappa=0.05, n=N):
    return torch.full((n,), float(accel)), torch.full((n,), float(kappa)), v0


def scen_highway(v0=30.0, kappa=0.002, n=N):
    return torch.zeros(n), torch.full((n,), float(kappa)), v0


def scen_urban_turn(v0=5.0, kappa=0.1, accel=0.5, n=N):
    return torch.full((n,), float(accel)), torch.full((n,), float(kappa)), v0


SCENARIOS = {
    "straight_cruise": lambda: (torch.zeros(N), torch.zeros(N), 8.0),
    "const_accel": scen_const_accel,
    "brake_ramp": scen_brake,
    "const_curve_R20": scen_const_curve,
    "urban_turn_R10": scen_urban_turn,
    "highway_30ms": scen_highway,
    "sine_curve": scen_sine_curve,
    "lane_change": scen_lane_change,
    "sharp_swerve": scen_sharp_swerve,
    "jerk_rich": scen_jerk,
    "low_speed_turn": scen_low_speed_turn,
    "emergency_stop": scen_stop,
    "from_standstill": scen_from_standstill,
}


def stack_action(a, k, space):
    """Physical (a,kappa) -> normalized action tensor as traj_to_action would emit."""
    accel = (a - space.accel_mean) / space.accel_std
    kappa = (k - space.curvature_mean) / space.curvature_std
    return torch.stack([accel, kappa], dim=-1).unsqueeze(0)  # (1,N,2)


def section_S1():
    torch.set_printoptions(precision=6, sci_mode=False)

    sp = make_space()
    h_xyz, h_rot = hist_t0()

    print("=" * 96)
    print("S1-a: action_to_traj() vs reference discrete scheme (same math, independent impl)")
    print("=" * 96)
    print(f"{'scenario':<20}{'max|dxy| (m)':>16}{'max|dyaw| (rad)':>18}{'max|dx|':>12}")
    for name, fn in SCENARIOS.items():
        a, k, v0 = fn()
        act = stack_action(a, k, sp)
        xyz, rot = sp.action_to_traj(act, h_xyz, h_rot, t0_states={"v": torch.tensor([v0])})
        rxyz, rrot, _, _ = ref_forward(a, k, v0)
        dxy = (xyz[0] - rxyz).abs().max()
        dyaw = (yaw_of(rot[0]) - yaw_of(rrot)).abs().max()
        print(f"{name:<20}{dxy:>16.3e}{dyaw:>18.3e}{(xyz[0,:,:2]-rxyz[:,:2]).abs().max():>12.3e}")

    print()
    print("=" * 96)
    print("S1-b: discrete scheme error vs continuous ODE (RK4, 200 substeps/h) -- model discretization")
    print("=" * 96)
    print(f"{'scenario':<20}{'ADE (m)':>12}{'max (m)':>12}{'end (m)':>12}{'max|dyaw|':>12}")
    for name, fn in SCENARIOS.items():
        a, k, v0 = fn()
        # interpolate the per-step control profiles to a continuous-time function
        # piecewise-constant control (faithful continuous limit of the discrete scheme)
        af = lambda tau, _a=a: float(_a[min(int(float(tau) / DT), N - 1)])
        kf = lambda tau, _k=k: float(_k[min(int(float(tau) / DT), N - 1)])
        rxyz, rrot, _ = rk4_forward(af, kf, v0)
        act = stack_action(a, k, sp)
        xyz, rot = sp.action_to_traj(act, h_xyz, h_rot, t0_states={"v": torch.tensor([v0])})
        d = torch.linalg.norm(xyz[0, :, :2] - rxyz[:, :2], dim=-1)
        dyaw = (yaw_of(rot[0]) - yaw_of(rrot)).abs().max()
        print(f"{name:<20}{d.mean():>12.3e}{d.max():>12.3e}{d[-1]:>12.3e}{dyaw:>12.3e}")


def section_S2():
    torch.set_printoptions(precision=6, sci_mode=False)

    h_xyz, h_rot = hist_t0()

    NO_REG = dict(theta_lambda=0.0, theta_ridge=1e-10, v_lambda=0.0, v_ridge=1e-10,
                  a_lambda=0.0, a_ridge=1e-10, kappa_lambda=0.0, kappa_ridge=1e-10)


    def rt_case(sp, name, a, k, v0):
        """GT traj from documented scheme -> traj_to_action -> action_to_traj -> compare."""
        gt_xyz, gt_rot, gv, gth = ref_forward(a, k, v0)
        t0s = {"v": torch.tensor([v0])}
        act = sp.traj_to_action(h_xyz, h_rot, gt_xyz.unsqueeze(0), gt_rot.unsqueeze(0), t0_states=t0s)
        pr_xyz, pr_rot = sp.action_to_traj(act, h_xyz, h_rot, t0_states=t0s)
        pr_xyz, pr_rot = pr_xyz[0], pr_rot[0]
        d = torch.linalg.norm(pr_xyz[:, :2] - gt_xyz[:, :2], dim=-1)
        dyaw = (yaw_of(pr_rot) - yaw_of(gt_rot)).abs()
        a_rec = act[0, :, 0] * sp.accel_std + sp.accel_mean
        k_rec = act[0, :, 1] * sp.curvature_std + sp.curvature_mean
        err_a = (a_rec - a).abs().max().item()
        err_k = (k_rec - k).abs().max().item()
        return dict(ade=d.mean().item(), mx=d.max().item(), end=d[-1].item(),
                    dyaw=dyaw.max().item(), ea=err_a, ek=err_k)


    def table(sp, title):
        print("=" * 104)
        print(title)
        print("=" * 104)
        print(f"{'scenario':<20}{'ADE(m)':>11}{'max(m)':>11}{'end(m)':>11}"
              f"{'max dyaw(rad)':>15}{'max|a err|':>12}{'max|k err|':>12}")
        rows = {}
        for name, fn in SCENARIOS.items():
            a, k, v0 = fn()
            r = rt_case(sp, name, a, k, v0)
            rows[name] = r
            print(f"{name:<20}{r['ade']:>11.3e}{r['mx']:>11.3e}{r['end']:>11.3e}"
                  f"{r['dyaw']:>15.3e}{r['ea']:>12.3e}{r['ek']:>12.3e}")
        return rows


    sp_noreg = make_space(**NO_REG)
    table(sp_noreg, "S2: RT with regularizers DISABLED (lam=0, ridge=1e-10) -- pure algebra check")

    sp_def = make_space()
    table(sp_def, "S3: RT with REPO DEFAULT regularizers (theta 1e-6, v 1e-6, a 1e-4, kappa 1e-4)")


def section_S3():
    torch.set_printoptions(precision=6, sci_mode=False)

    h_xyz, h_rot = hist_t0()
    V0 = {"v": None}


    def run(sp, a, k, v0, t0s=None):
        gt_xyz, gt_rot, gv, gth = ref_forward(a, k, v0)
        t0s = {"v": torch.tensor([v0])} if t0s is None else t0s
        act, st = sp.traj_to_action(h_xyz, h_rot, gt_xyz.unsqueeze(0), gt_rot.unsqueeze(0),
                                    t0_states=t0s, output_all_states=True)
        pr_xyz, pr_rot = sp.action_to_traj(act, h_xyz, h_rot, t0_states=t0s)
        pr_xyz, pr_rot = pr_xyz[0], pr_rot[0]
        d = torch.linalg.norm(pr_xyz[:, :2] - gt_xyz[:, :2], dim=-1)
        k_rec = act[0, :, 1] * sp.curvature_std + sp.curvature_mean
        a_rec = act[0, :, 0] * sp.accel_std + sp.accel_mean
        return dict(
            ade=d.mean().item(), mx=d.max().item(),
            eth=(st[0, :, 2] - gth[:-1]).abs().max().item(),
            ev=(st[0, :, 0] - gv[:-1]).abs().max().item(),
            ea=(a_rec - a).abs().max().item(),
            ek=(k_rec - k).abs().max().item(),
        )


    def attribution():
        print("=" * 118)
        print("S4: per-stage error attribution with repo defaults; last 4 columns = only that stage's "
              "regularizer disabled")
        print("=" * 118)
        hdr = (f"{'scenario':<18}{'ADE all':>11}{'ADE th=0':>11}{'ADE v=0':>11}"
               f"{'ADE a=0':>11}{'ADE k=0':>11}{'E_th':>10}{'E_v':>10}{'E_a':>9}{'E_k':>10}")
        print(hdr)
        cases = SCENARIOS
        for name, fn in cases.items():
            a, k, v0 = fn()
            base = make_space()
            r = run(base, a, k, v0)
            r_th = run(make_space(theta_lambda=0.0), a, k, v0)
            r_v = run(make_space(v_lambda=0.0), a, k, v0)
            r_a = run(make_space(a_lambda=0.0), a, k, v0)
            r_k = run(make_space(kappa_lambda=0.0), a, k, v0)
            print(f"{name:<18}{r['ade']:>11.3e}{r_th['ade']:>11.3e}{r_v['ade']:>11.3e}"
                  f"{r_a['ade']:>11.3e}{r_k['ade']:>11.3e}"
                  f"{r['eth']:>10.2e}{r['ev']:>10.2e}{r['ea']:>9.2e}{r['ek']:>10.2e}")


    def low_speed():
        print()
        print("=" * 108)
        print("S5: curvature recovery vs speed (kappa=0.2 1/m, a=0, 64 steps). s_t = dt*v_t ~ arc step")
        print("=" * 108)
        print(f"{'v0 (m/s)':>10}{'s (m/step)':>13}{'ADE(m)':>11}{'max(m)':>11}"
              f"{'E_kappa':>11}{'E_kappa rel':>13}{'ADE k=0':>11}")
        for v0 in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            a, k, _ = scen_const_curve(v0=v0, kappa=0.2)
            r = run(make_space(), a, k, v0)
            r0 = run(make_space(kappa_lambda=0.0), a, k, v0)
            print(f"{v0:>10}{DT*v0:>13.4f}{r['ade']:>11.3e}{r['mx']:>11.3e}"
                  f"{r['ek']:>11.3e}{r['ek']/0.2:>13.2%}{r0['ade']:>11.3e}")

        print()
        print("=" * 108)
        print("S5b: stopped vehicle with heading jitter (v=0, a=0, positions identical, yaw jittered)")
        print("      s_t = dt*v_t + dt^2 a_t/2 == 0, so the data term of kappa is identically zero")
        print("=" * 108)
        print(f"{'yaw jitter (deg)':>18}{'max|kappa_rec|':>16}{'final yaw err (deg)':>21}"
              f"{'ADE(m)':>11}")
        hx, hr = hist_t0()
        sp = make_space()
        for jdeg in [0.0, 0.3, 1.0, 5.0]:
            j = math.radians(jdeg)
            yaw = torch.tensor([j * ((-1) ** i) for i in range(N)])
            rot = rot_2d_to_3d(rotation_matrix_torch(yaw)).unsqueeze(0)
            act = sp.traj_to_action(hx, hr, torch.zeros(1, N, 3), rot,
                                    t0_states={"v": torch.tensor([0.0])})
            k_rec = act[0, :, 1] * sp.curvature_std + sp.curvature_mean
            px, pr = sp.action_to_traj(act, hx, hr, t0_states={"v": torch.tensor([0.0])})
            ye = (yaw_of(pr[0]) - yaw).abs().max()
            print(f"{jdeg:>18.1f}{k_rec.abs().max():>16.3e}"
                  f"{math.degrees(ye.item()):>21.3f}{px[0, :, :2].abs().max():>11.3e}")
        print("  -> at standstill any heading change is silently discarded (kappa solves to 0):")
        print("     the heading channel is unobservable and the decoded yaw is 0.")

        print()
        print("=" * 108)
        print("S5c: yaw-noise amplification at low speed (truth: kappa=0.2, a=0); iid noise on GT yaw")
        print("=" * 108)
        print(f"{'v0 (m/s)':>10}{'yaw noise (deg)':>18}{'E_kappa':>12}{'E_kappa rel':>13}"
              f"{'ADE(m)':>11}")
        for v0 in [0.5, 2.0, 8.0, 15.0]:
            for jdeg in [0.0, 0.2, 1.0]:
                a = torch.zeros(N)
                k = torch.full((N,), 0.2)
                gt_xyz, gt_rot, gv, gth = ref_forward(a, k, v0)
                j = math.radians(jdeg)
                yaw = yaw_of(gt_rot) + torch.tensor([j * ((-1) ** i) for i in range(N)])
                rot = rot_2d_to_3d(rotation_matrix_torch(yaw)).unsqueeze(0)
                act = sp.traj_to_action(hx, hr, gt_xyz.unsqueeze(0), rot,
                                        t0_states={"v": torch.tensor([v0])})
                k_rec = act[0, :, 1] * sp.curvature_std + sp.curvature_mean
                px, _ = sp.action_to_traj(act, hx, hr, t0_states={"v": torch.tensor([v0])})
                d = torch.linalg.norm(px[0, :, :2] - gt_xyz[:, :2], dim=-1)
                ek = (k_rec - k).abs().max()
                print(f"{v0:>10}{jdeg:>18.1f}{ek:>12.3e}{ek/0.2:>13.2%}{d.mean():>11.3e}")


    attribution()
    low_speed()


def section_S7():
    torch.set_printoptions(precision=6, sci_mode=False)



    def rt(sp, a, k, v0, dtype=torch.float32):
        hx, hr = hist_t0(dtype=dtype)
        gt_xyz, gt_rot, gv, gth = ref_forward(a, k, v0, dtype=dtype)
        t0s = {"v": torch.tensor([v0], dtype=dtype)}
        act = sp.traj_to_action(hx, hr, gt_xyz.unsqueeze(0), gt_rot.unsqueeze(0), t0_states=t0s)
        px, pr = sp.action_to_traj(act, hx, hr, t0_states=t0s)
        d = torch.linalg.norm(px[0, :, :2].double() - gt_xyz[:, :2].double(), dim=-1)
        a_rec = act[0, :, 0].double() * sp.accel_std + sp.accel_mean
        k_rec = act[0, :, 1].double() * sp.curvature_std + sp.curvature_mean
        return dict(ade=d.mean().item(), mx=d.max().item(),
                    ea=(a_rec - a.double()).abs().max().item(),
                    ek=(k_rec - k.double()).abs().max().item())


    print("=" * 100)
    print("S7-a: effective smoothing weight = lam / dt^(2k) for the repo defaults (dt=0.1)")
    print("=" * 100)
    for nm, lam, order in [("theta", 1e-6, 3), ("v", 1e-6, 3), ("a", 1e-4, 2), ("kappa", 1e-4, 2)]:
        print(f"  {nm:<6} lam={lam:<8g} order={order}  ->  lam/dt^{2*order} = "
              f"{lam / DT**(2 * order):.4g}   (data-term weight is 1.0)")

    print()
    print("=" * 100)
    print("S7-b: pure algebra check -- all regs off, float64 (tolerance floor of the math itself)")
    print("=" * 100)
    NO = dict(theta_lambda=0.0, theta_ridge=1e-12, v_lambda=0.0, v_ridge=1e-12,
              a_lambda=0.0, a_ridge=1e-12, kappa_lambda=0.0, kappa_ridge=1e-12)
    print(f"{'scenario':<20}{'ADE f64':>13}{'max f64':>13}{'max|a err|':>13}{'max|k err|':>13}")
    for name, fn in SCENARIOS.items():
        a, k, v0 = fn()
        try:
            r = rt(make_space(**NO), a, k, v0, torch.float64)
            print(f"{name:<20}{r['ade']:>13.3e}{r['mx']:>13.3e}{r['ea']:>13.3e}{r['ek']:>13.3e}")
        except Exception as e:  # singular normal equations without any ridge
            print(f"{name:<20}  FAILED: {type(e).__name__}: {str(e)[:50]}")

    print()
    print("=" * 100)
    print("S7-c: ridge-only sweep (lam=0): uncentred L2 shrinkage of v/a/kappa toward zero")
    print("=" * 100)
    print(f"{'ridge':>9}{'ADE straight':>15}{'E_v straight':>14}{'E_k lowspd':>12}"
          f"{'ADE lowspd':>12}{'E_k R20':>11}")
    for ridge in [1e-12, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        kw = dict(theta_lambda=0.0, theta_ridge=ridge, v_lambda=0.0, v_ridge=ridge,
                  a_lambda=0.0, a_ridge=ridge, kappa_lambda=0.0, kappa_ridge=ridge)
        sp = make_space(**kw)
        a1, k1, v1 = SCENARIOS["straight_cruise"]()
        a2, k2, v2 = SCENARIOS["low_speed_turn"]()
        a3, k3, v3 = SCENARIOS["const_curve_R20"]()
        try:
            r1 = rt(sp, a1, k1, v1, torch.float64)
            r2 = rt(sp, a2, k2, v2, torch.float64)
            r3 = rt(sp, a3, k3, v3, torch.float64)
            print(f"{ridge:>9.0e}{r1['ade']:>15.3e}{r1['ek']:>14.3e}{r2['ek']:>12.3e}"
                  f"{r2['ade']:>12.3e}{r3['ek']:>11.3e}")
        except Exception as e:
            print(f"{ridge:>9.0e}  FAILED: {type(e).__name__}: {str(e)[:60]}")

    print()
    print("=" * 100)
    print("S7-d: lambda-only sweep (ridge=1e-8): smoothing bias vs smoothness")
    print("=" * 100)
    print(f"{'lam_scale':>10}{'ADE straight':>15}{'ADE shore_swerve':>18}{'E_th swerve':>14}"
          f"{'ADE lowspd':>13}{'E_k lowspd':>13}")
    for s in [1e-6, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        sp = make_space(theta_lambda=1e-6 * s, theta_ridge=1e-8, v_lambda=1e-6 * s, v_ridge=1e-8,
                        a_lambda=1e-4 * s, a_ridge=1e-8, kappa_lambda=1e-4 * s, kappa_ridge=1e-8)
        a1, k1, v1 = SCENARIOS["straight_cruise"]()
        a2, k2, v2 = SCENARIOS["sharp_swerve"]()
        a3, k3, v3 = SCENARIOS["low_speed_turn"]()
        r1 = rt(sp, a1, k1, v1, torch.float64)
        r2 = rt(sp, a2, k2, v2, torch.float64)
        r3 = rt(sp, a3, k3, v3, torch.float64)
        print(f"{s:>10.2g}{r1['ade']:>15.3e}{r2['ade']:>18.3e}{r2['ek']:>14.3e}"
              f"{r3['ade']:>13.3e}{r3['ek']:>13.3e}")


def section_S8():
    torch.set_printoptions(precision=6, sci_mode=False)

    sp = make_space()

    print("=" * 100)
    print("S8-a: estimate_t0_states() from a synthetic, noise-free 16-step history at 10 Hz")
    print("=" * 100)
    print(f"{'true v0':>9}{'v0_hat':>12}{'abs err':>12}{'rel err':>10}")
    for v0 in [0.0, 0.2, 1.0, 5.0, 8.0, 15.0, 30.0]:
        # history: constant speed straight line ending at the t0 origin
        t = torch.arange(-15, 1) * DT
        xyz = torch.zeros(1, 16, 3)
        xyz[0, :, 0] = v0 * t
        rot = ident_rot((1, 16))
        out = sp.estimate_t0_states(xyz, rot)
        print(f"{v0:>9.1f}{out['v'].item():>12.6f}{abs(out['v'].item()-v0):>12.3e}"
              f"{abs(out['v'].item()-v0)/max(v0,1e-9):>10.2%}")

    print()
    print("=" * 100)
    print("S8-b: same, with 5 mm i.i.d. position noise on the history (realistic pose noise)")
    print("=" * 100)
    torch.manual_seed(0)
    print(f"{'true v0':>9}{'v0_hat mean':>14}{'std over 200 draws':>20}{'max |err|':>12}")
    for v0 in [1.0, 5.0, 15.0, 30.0]:
        t = torch.arange(-15, 1) * DT
        est = []
        for _ in range(200):
            xyz = torch.zeros(1, 16, 3)
            xyz[0, :, 0] = v0 * t + 0.005 * torch.randn(16)
            xyz[0, :, 1] = 0.005 * torch.randn(16)
            est.append(sp.estimate_t0_states(xyz, ident_rot((1, 16)))["v"])
        e = torch.stack(est)
        print(f"{v0:>9.1f}{e.mean().item():>14.5f}{e.std().item():>20.3e}"
              f"{(e - v0).abs().max().item():>12.3e}")

    print()
    print("=" * 100)
    print("S8-c: sensitivity of the decoded trajectory to a wrong v0 (a + dkappa=0, 6.4 s)")
    print("=" * 100)
    print(f"{'dv0 (m/s)':>10}{'ADE (m)':>12}{'end (m)':>12}")
    a = torch.zeros(N)
    k = torch.zeros(N)
    for dv in [0.0, 0.01, 0.05, 0.1, 0.5]:
        act = stack_action(a, k, sp)
        px, _ = sp.action_to_traj(act, *hist_t0(), t0_states={"v": torch.tensor([8.0 + dv])})
        pr, _ = sp.action_to_traj(act, *hist_t0(), t0_states={"v": torch.tensor([8.0])})
        d = torch.linalg.norm(px[0, :, :2] - pr[0, :, :2], dim=-1)
        print(f"{dv:>10.2f}{d.mean():>12.3e}{d[-1]:>12.3e}")

    print()
    print("=" * 100)
    print("S9-a: is_within_bounds() semantics -- input must be NORMALIZED, output is per-sample AND")
    print("=" * 100)
    spn = make_space(accel_mean=0.0, accel_std=2.0, curvature_mean=0.0, curvature_std=0.05)
    cases = {
        "a_norm=0.5 (a=1.0 m/s2)": torch.tensor([[[0.5, 0.0]] * N]),
        "a_norm=5.0 (a=10 m/s2)": torch.tensor([[[5.0, 0.0]] * N]),
        "kappa_norm=5.0 (k=0.25 1/m)": torch.tensor([[[0.0, 5.0]] * N]),
        "physical a=10 passed directly": torch.tensor([[[10.0, 0.0]] * N]),
        "one bad step out of 64": torch.tensor([[[0.0, 0.0]] * 63 + [[9.0, 0.0]]]),
    }
    for nm, act in cases.items():
        print(f"  {nm:<34} -> within_bounds = {bool(spn.is_within_bounds(act))}")
    print("  NOTE: bounds are accel +-9.8 m/s^2 (=1 g) and |kappa| <= 0.2 (R >= 5 m);")
    print("        is_within_bounds() is never called anywhere in the release inference path.")

    print()
    print("=" * 100)
    print("S9-b: there is NO clamping in action_to_traj(): out-of-range actions pass straight through")
    print("=" * 100)
    print(f"{'a (m/s2)':>10}{'kappa':>9}{'v_end':>10}{'x_end':>12}{'y_end':>12}{'turns':>8}")
    for a_, k_ in [(1.0, 0.0), (10.0, 0.0), (100.0, 0.0), (0.0, 0.2), (0.0, 2.0), (0.0, 20.0)]:
        act = torch.tensor([[[a_, k_]] * N])
        px, pr = sp.action_to_traj(act, *hist_t0(), t0_states={"v": torch.tensor([8.0])})
        th = yaw_of(pr[0])
        turns = float(th.abs().max()) / (2 * torch.pi)
        print(f"{a_:>10.1f}{k_:>9.2f}{8 + a_ * 6.4:>10.1f}{px[0, -1, 0]:>12.1f}"
              f"{px[0, -1, 1]:>12.1f}{turns:>8.2f}")


def section_S10():
    torch.set_printoptions(precision=6, sci_mode=False)

    sp = make_space()

    print("=" * 100)
    print("S10-a: so3_to_yaw_torch() vs scipy 'xyz' euler yaw for rotations with pitch/roll")
    print("=" * 100)
    print(f"{'roll':>7}{'pitch':>7}{'yaw':>7}{'repo yaw':>12}{'scipy yaw':>12}{'diff':>10}")
    for roll, pitch, yaw in [(0, 0, 0.3), (0.05, 0.02, 1.2), (0.1, -0.1, -2.9), (0.0, 0.3, 3.1),
                             (0.0, 0.0, -3.14159), (0.2, 0.0, 0.0)]:
        R = spt.Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix().astype(np.float32)
        Rt = torch.from_numpy(R)
        yr = float(yaw_of(Rt))
        ys = float(spt.Rotation.from_matrix(R[None]).as_euler("xyz")[0, 2])
        print(f"{roll:>7.2f}{pitch:>7.2f}{yaw:>7.2f}{yr:>12.6f}{ys:>12.6f}{abs(yr - ys):>10.2e}")
    print("  (atan2(R[1,0], R[0,0]) == yaw of RzRyRx for any |pitch| < pi/2 -> flat-road assumption holds)")

    print()
    print("=" * 100)
    print("S10-b: action_to_traj() silently IGNORES a non-zero t0 origin/heading in the history")
    print("=" * 100)
    a = torch.full((N,), 1.0)
    k = torch.full((N,), 0.02)
    act = stack_action(a, k, sp)
    hx0, hr0 = hist_t0()
    px0, pr0 = sp.action_to_traj(act, hx0, hr0, t0_states={"v": torch.tensor([8.0])})

    hx1, hr1 = hist_t0()
    hx1[0, -1] = torch.tensor([100.0, -50.0, 1.5])          # t0 not at origin
    hr1[0, -1] = torch.tensor(spt.Rotation.from_euler("z", 0.7).as_matrix(), dtype=torch.float32)
    px1, pr1 = sp.action_to_traj(act, hx1, hr1, t0_states={"v": torch.tensor([8.0])})
    print(f"  max|xy difference| when history t0 is moved to (100,-50) and yawed 0.7 rad: "
          f"{(px1[0,:,:2]-px0[0,:,:2]).abs().max().item():.3e} m")
    print(f"  -> output is identical: the decoder is hard-wired to 't0 at origin, yaw 0'.")
    print(f"  z output: history z=1.5 -> future z = {px1[0,0,2].item():.3f} (constant, no z motion)")

    print()
    print("=" * 100)
    print("S10-c: traj_to_action() DOES use history[-1] as the starting point -> contract violation is")
    print("        one-sided and silently corrupts the action")
    print("=" * 100)
    gt_xyz, gt_rot, gv, gth = ref_forward(a, k, 8.0)
    print(f"{'history t0 offset':>22}{'max|dxy injected|':>20}{'ADE after RT':>15}{'max|a err|':>13}"
          f"{'max|k err|':>13}")
    for off in [0.0, 0.001, 0.01, 0.1, 1.0]:
        hx, hr = hist_t0()
        hx[0, -1, 0] = off
        act2 = sp.traj_to_action(hx, hr, gt_xyz.unsqueeze(0), gt_rot.unsqueeze(0),
                                 t0_states={"v": torch.tensor([8.0])})
        px, _ = sp.action_to_traj(act2, *hist_t0(), t0_states={"v": torch.tensor([8.0])})
        d = torch.linalg.norm(px[0, :, :2] - gt_xyz[:, :2], dim=-1)
        a_rec = act2[0, :, 0] * sp.accel_std
        k_rec = act2[0, :, 1] * sp.curvature_std
        print(f"{off:>22.3f}{off:>20.3e}{d.mean():>15.3e}"
              f"{(a_rec - a).abs().max():>13.3e}{(k_rec - k).abs().max():>13.3e}")
    print("  -> a non-zero history origin is NOT detected; it is injected as a fake first displacement")

    print()
    print("=" * 100)
    print("S10-d: ego-frame-at-t0 transform used by load_physical_aiavdataset (round trip on synthetic data)")
    print("=" * 100)
    # 1) build the trajectory in the local (t0) frame, straight along +x
    loc_true = np.stack([np.arange(1, N + 1) * DT * 10.0, np.zeros(N), np.zeros(N)], axis=-1)
    rot_true = np.tile(np.eye(2), (N, 1, 1))
    # 2) lift it into the "world" frame with an arbitrary t0 pose
    yaw0, pitch0 = 0.9, 0.03
    R0 = spt.Rotation.from_euler("xyz", [0.0, pitch0, yaw0])
    t0 = np.array([412.5, -88.2, 3.1])
    world = R0.apply(loc_true) + t0
    rot_world = np.stack([(R0 * spt.Rotation.identity()).as_matrix()] * N)
    # 3) apply the loader transform: xyz_local = R_t0^-1 (xyz - xyz_t0); rot_local = R_t0^-1 R
    R0i = R0.inv()
    loc_rec = R0i.apply(world - t0)
    rot_rec = (R0i * spt.Rotation.from_matrix(rot_world)).as_matrix()
    print(f"  max|recovered local xyz - true local xyz| = {np.abs(loc_rec - loc_true).max():.3e} m")
    print(f"  max|recovered local rot - identity|       = {np.abs(rot_rec - np.eye(3)).max():.3e}")
    print(f"  yaw at t0 after transform                 = "
          f"{float(yaw_of(torch.from_numpy(rot_rec.astype(np.float32)))[0]):.3e} rad")
    print("  -> t0 pose maps to (0,0,0) + identity rotation, i.e. exactly the contract that")
    print("     action_to_traj() hard-codes (start at origin, heading 0).")

    print()
    print("=" * 100)
    print("S10-e: heading output is a rotation matrix only modulo 2*pi; yaw is not recoverable after wrap")
    print("=" * 100)
    act = torch.tensor([[[0.0, 3.0]] * N])   # |kappa| = 3 1/m -> tight spin
    px, pr = sp.action_to_traj(act, *hist_t0(), t0_states={"v": torch.tensor([8.0])})
    y = yaw_of(pr[0])
    print(f"  yaw range from so3_to_yaw: [{y.min().item():.3f}, {y.max().item():.3f}] rad "
          f"(always inside (-pi, pi])")
    print(f"  total |dtheta| from summing wrapped diffs: "
          f"{torch.diff(y).abs().sum().item():.2f} rad != true turn "
          f"{float(3.0*8.0*0.1*N):.1f} rad  -> use rot matrices / unwrap for heading metrics")


def section_S11():
    torch.set_printoptions(precision=6, sci_mode=False)

    rng = np.random.default_rng(0)
    N, DT = 64, 0.1

    print("=" * 100)
    print("S11-a: what 'minADE' in test_inference.py actually computes")
    print("=" * 100)
    print("""  gt_xy   = ego_future_xyz[0,0,:,:2].T                  -> (2, 64), metres, ego frame at t0
      pred_xy = pred_xyz[0,0,:,:,:2].transpose(0,2,1)        -> (S, 2, 64)
      diff    = norm(pred_xy - gt_xy[None], axis=1).mean(-1) -> (S,), mean over 64 steps
      min_ade = diff.min()                                   -> scalar, min over S samples
      => "minADE_S, 6.4 s, xy-only, uniform-in-time mean, ego frame at t0, no heading term\"""")

    print()
    print("=" * 100)
    print("S11-b: mean-over-steps equals the error at the mid-horizon point; it is NOT the end-point error")
    print("=" * 100)
    t = (np.arange(N) + 1) * DT
    for shape_name, grow in [("linear", t * 0.2), ("quadratic", (t**2) * 0.03),
                             ("saturating", 1.0 * (1 - np.exp(-t)))]:
        print(f"  error profile {shape_name:<12} mean={grow.mean():.4f} m  "
              f"err@3.2s={grow[31]:.4f}  err@end={grow[-1]:.4f}  "
              f"mean/end={grow.mean()/grow[-1]:.2f}")
    print("  For a linear error profile mean == value at t = 3.2 s == half of the end-point error.")

    print()
    print("=" * 100)
    print("S11-c: min over samples -- bias and variance w.r.t. the number of samples S")
    print("=" * 100)
    print(f"{'S':>4}{'E[minADE_S]':>14}{'std':>10}{'E[ADE of sample 0]':>21}{'ratio':>9}")
    for S in [1, 2, 3, 6, 12, 32]:
        trials = 4000
        m = []
        for _ in range(trials):
            # per-sample ADE ~ Gamma(shape=8, scale=0.125) => mean 1.0 m, std 0.35 m
            s = rng.gamma(8.0, 0.125, size=S)
            m.append(s.min())
        m = np.array(m)
        print(f"{S:>4}{m.mean():>14.4f}{m.std():>10.4f}{1.0:>21.4f}{m.mean():>9.3f}")
    print("  minADE_S is a monotone-decreasing, positively-biased order statistic: it measures")
    print("  'best of S' recall, so S must be reported together with the number or it is meaningless.")

    print()
    print("=" * 100)
    print("S11-d: the metric ignores z and heading; the z channel of pred is not even predicted")
    print("=" * 100)
    gt = torch.zeros(1, 2, N)
    pred = torch.zeros(1, 2, N)
    gt[:, 0] = torch.arange(1, N + 1) * DT * 10.0
    pred[:, 0] = gt[:, 0] + 0.5
    print(f"  ADE with xy offset 0.5 m                       : "
          f"{torch.linalg.norm(pred-gt, dim=1).mean().item():.4f} m")
    gt3 = torch.stack([gt[0, 0], gt[0, 1], torch.zeros(N)])
    pr3 = torch.stack([pred[0, 0], pred[0, 1], torch.full((N,), 2.0)])   # 2 m of z error
    d3 = torch.linalg.norm(pr3 - gt3, dim=0).mean().item()
    d2 = torch.linalg.norm(pr3[:2] - gt3[:2], dim=0).mean().item()
    print(f"  same numbers including a 2 m z error: 3-D = {d3:.4f} m, xy-only = {d2:.4f} m"
          f"  -> z error invisible in the reported metric")

    print()
    print("=" * 100)
    print("S11-e: horizon bookkeeping")
    print("=" * 100)
    print(f"  future timestamps used by the loader: t0 + 0.1, t0 + 0.2, ..., t0 + {N*DT:.1f} s  "
          f"({N} points, no t0 sample)")
    print(f"  history: t0 - {(16-1)*DT:.1f} ... t0  (16 points, last one == t0 == origin)")
    print(f"  ADE weights every one of the {N} points equally; {int(N/2)} of them lie in the first 3.2 s")


def section_S12():
    torch.set_printoptions(precision=6, sci_mode=False)

    sp = make_space()
    a0 = torch.zeros(N)
    k0 = torch.zeros(N)
    gt_xyz, gt_rot, _, _ = ref_forward(a0, k0, 8.0)
    ACT = stack_action(a0, k0, sp)
    HX, HR = hist_t0()
    T0 = {"v": torch.tensor([8.0])}


    def probe(name, fn):
        try:
            out = fn()
            print(f"  [OK ] {name:<52} {out}")
        except Exception as e:
            print(f"  [ERR] {name:<52} {type(e).__name__}: {str(e)[:80]}")


    print("=" * 100)
    print("S12-a: shape / length contract")
    print("=" * 100)
    probe("traj_to_action, future length 63",
          lambda: sp.traj_to_action(HX, HR, gt_xyz[:63].unsqueeze(0), gt_rot[:63].unsqueeze(0),
                                    t0_states=T0).shape)
    probe("traj_to_action, future length 65",
          lambda: sp.traj_to_action(HX, HR, torch.cat([gt_xyz, gt_xyz[-1:]]).unsqueeze(0),
                                    torch.cat([gt_rot, gt_rot[-1:]]).unsqueeze(0),
                                    t0_states=T0).shape)
    probe("traj_to_action, unbatched (64,3)",
          lambda: sp.traj_to_action(HX[0], HR[0], gt_xyz, gt_rot,
                                    t0_states={"v": torch.tensor(8.0)}).shape)
    HX4 = HX.unsqueeze(0).repeat(2, 1, 1, 1)
    HR4 = HR.unsqueeze(0).repeat(2, 1, 1, 1, 1)
    GX4 = gt_xyz[None, None].repeat(2, 1, 1, 1)
    GR4 = gt_rot[None, None].repeat(2, 1, 1, 1, 1)
    probe("traj_to_action, 4D batch (2,1,64,3)",
          lambda: sp.traj_to_action(HX4, HR4, GX4, GR4,
                                    t0_states={"v": torch.tensor([8.0, 8.0])}).shape)
    probe("traj_to_action, 4D batch + output_all_states=True",
          lambda: [tuple(t.shape) for t in sp.traj_to_action(
              HX4, HR4, GX4, GR4, t0_states={"v": torch.tensor([8.0, 8.0])},
              output_all_states=True)])
    probe("action_to_traj, unbatched (64,2)",
          lambda: [t.shape for t in sp.action_to_traj(ACT[0], HX[0], HR[0],
                                                      t0_states={"v": torch.tensor(8.0)})])
    probe("action_to_traj, 4D batch (2,1,64,2)",
          lambda: [tuple(t.shape) for t in sp.action_to_traj(
              ACT.unsqueeze(0).repeat(2, 1, 1, 1), HX4, HR4,
              t0_states={"v": torch.tensor([8.0, 8.0])})])

    print()
    print("=" * 100)
    print("S12-b: numerical / physical edge cases")
    print("=" * 100)
    probe("v0 = 0, a = 0, kappa = 0 (fully stationary)",
          lambda: [f"{t.shape}" for t in sp.action_to_traj(
              stack_action(torch.zeros(N), torch.zeros(N), sp), HX, HR,
              t0_states={"v": torch.tensor([0.0])})])
    probe("v0 = 0, kappa = 0.1, a = 0 (turn in place -> kappa*v = 0)",
          lambda: sp.action_to_traj(stack_action(torch.zeros(N), torch.full((N,), 0.1), sp),
                                    HX, HR, t0_states={"v": torch.tensor([0.0])})[0][0, -1].tolist())
    ZR = torch.eye(3).expand(1, N, 3, 3).clone()
    probe("traj_to_action on a fully stationary future (xyz all zero)",
          lambda: torch.round(sp.traj_to_action(HX, HR, torch.zeros(1, N, 3), ZR,
                                               t0_states={"v": torch.tensor([0.0])}), decimals=6
                              ).abs().max().item())
    probe("traj_to_action with future_rot length 16 (only xyz is validated)",
          lambda: sp.traj_to_action(HX, HR, gt_xyz.unsqueeze(0), HR, t0_states=T0).shape)
    probe("t0_states missing the 'v' key",
          lambda: sp.action_to_traj(ACT, HX, HR, t0_states={})[0].shape)
    probe("t0_states v0 scalar against a batch of 2",
          lambda: sp.action_to_traj(ACT.repeat(2, 1, 1), HX.repeat(2, 1, 1), HR.repeat(2, 1, 1, 1),
                                    t0_states={"v": torch.tensor(8.0)})[0].shape)
    probe("history of length 1 (estimate v0 from 1 point)",
          lambda: sp.estimate_t0_states(HX[:, -1:], HR[:, -1:])["v"].item())
    probe("action contains NaN",
          lambda: torch.isnan(sp.action_to_traj(
              torch.full((1, N, 2), float("nan")), HX, HR, t0_states=T0)[0]).any().item())
    probe("action contains +inf",
          lambda: sp.action_to_traj(torch.full((1, N, 2), float("inf")), HX, HR,
                                    t0_states=T0)[0][0, -1].tolist())
    probe("history t0 rotation = yaw 1.0 rad (ignored by decode)",
          lambda: float(yaw_of(sp.action_to_traj(
              ACT, HX, torch.cat([HR[:, :-1], torch.tensor([[[[0.5403, -0.8415, 0.0],
                                                             [0.8415, 0.5403, 0.0],
                                                             [0.0, 0.0, 1.0]]]])], dim=1),
              t0_states=T0)[1][0, -1])))


    probe("history z = 3.0 -> future z", lambda: sp.action_to_traj(
        ACT, torch.cat([HX[:, :-1], torch.tensor([[[0.0, 0.0, 3.0]]])], dim=1), HR,
        t0_states=T0)[0][0, 0, 2].item())
    probe("dt = 0.05 space decoding a 0.1 s action", lambda: make_space(dt=0.05).action_to_traj(
        ACT, HX, HR, t0_states=T0)[0][0, -1, 0].item())
    probe("float16 decode", lambda: sp.action_to_traj(
        ACT.half(), HX.half(), HR.half(), t0_states={"v": torch.tensor([8.0], dtype=torch.float16)}
    )[0][0, -1].tolist())

    print()
    print("=" * 100)
    print("S12-c: n_waypoints != 64")
    print("=" * 100)
    sp32 = make_space(n_waypoints=32)
    try:
        act32 = sp32.traj_to_action(HX, HR, gt_xyz[:32].unsqueeze(0), gt_rot[:32].unsqueeze(0),
                                    t0_states=T0)
        print(f"  [OK ] 32-waypoint space encodes -> {tuple(act32.shape)}")
        print(f"  [ERR] decode those 32 steps with the 64-waypoint space -> "
              f"{tuple(sp.action_to_traj(act32, HX, HR, t0_states=T0)[0].shape)}"
              "  (silently wrong: 32 real steps + 32 zeros)")
    except Exception as e:
        print(f"  [ERR] {type(e).__name__}: {e}")

SECTIONS = {"S1": section_S1, "S2": section_S2, "S3": section_S3, "S4": section_S3,
            "S5": section_S3, "S7": section_S7, "S8": section_S8, "S9": section_S8,
            "S10": section_S10, "S11": section_S11, "S12": section_S12}

if __name__ == "__main__":
    want = [a.upper() for a in sys.argv[1:]] or list(dict.fromkeys(SECTIONS))
    for k in want:
        SECTIONS[k]()
