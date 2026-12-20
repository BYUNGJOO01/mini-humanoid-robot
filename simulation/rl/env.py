"""MuJoCo 전신 V1. 50 Hz로 하체 10축을 보정한다."""
from pathlib import Path
from collections import deque
import numpy as np
import gymnasium as gym
import mujoco as mj
from reward import score

ROOT = Path(__file__).resolve().parent
XML = ROOT.parent / "v1" / "Humanoid.xml"
NAMES = [s+"_"+j for s in "LR" for j in
         ("hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]


def gait(t):
    # v1/run.py의 walk와 같은 1초 주기. 좌우 다리 순서로 반환한다.
    phase = 2*np.pi*t
    r = 8*np.sin(phase)
    angles = []
    for side in (1, -1):
        k = 10 + 20*max(0, side*np.sin(phase))**2
        x = 5*side*np.cos(phase)*min(1, t)
        angles.extend([r, x-k/2, k, -x-k/2, -r])
    return np.deg2rad(angles)


class Walker(gym.Env):
    def __init__(self, level=0, horizon=500):
        self.m = m = mj.MjModel.from_xml_path(str(XML))
        self.d = mj.MjData(m)
        self.level, self.horizon = level, horizon
        self.action_space = gym.spaces.Box(-1., 1., (10,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (41,), dtype=np.float32)
        self.ids = [m.actuator(n).id for n in NAMES]
        self.q = [m.joint(n).qposadr[0] for n in NAMES]
        self.v = [m.joint(n).dofadr[0] for n in NAMES]
        self.low, self.high = m.actuator_ctrlrange[self.ids].T
        self.soles = [m.geom(s+'_sole').id for s in 'LR']
        self.floor = m.geom('floor').id
        self.substeps = round(.02/m.opt.timestep)
        self.mass, self.inertia = m.body_mass.copy(), m.body_inertia.copy()
        self.limits = m.actuator_forcerange.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d, rand = self.m, self.d, self.np_random.uniform
        self.stage = self.level
        self.goal = rand(.015, .04) if self.stage >= 2 else .03
        if options:
            self.goal = options.get("goal", self.goal)
        scale = rand(.9, 1.1) if self.stage >= 3 else 1
        m.body_mass[:] = self.mass*scale
        m.body_inertia[:] = self.inertia*scale
        m.actuator_forcerange[:] = self.limits*(rand(.85, 1.15) if self.stage >= 3 else 1)
        m.geom_friction[[self.floor, *self.soles], 0] = rand(.5, 1.) if self.stage >= 3 else .85
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        if self.stage:
            d.qvel[:2] = rand(-.01, .01, 2)
        mj.mj_forward(m, d)
        self.a = np.zeros(10)
        self.n = 0
        self.history = deque([0.], maxlen=51)
        self.feet_state()
        return self.observe(), {}

    def feet_state(self):
        d = self.d
        ids = d.contact.geom.ravel()
        self.touch = np.array([i in ids for i in self.soles])
        R = d.geom_xmat[self.soles].reshape(2,3,3)
        self.height = d.geom_xpos[self.soles,2] - (abs(R[:,2])*self.m.geom_size[self.soles]).sum(1)
        self.R = d.body("base").xmat.reshape(3,3).copy()

    def observe(self):
        d = self.d
        p = 2*np.pi*d.time
        return np.r_[-self.R[2], d.qvel[3:6], d.qpos[self.q], d.qvel[self.v],
                     self.a, np.sin(p), np.cos(p), self.touch, self.goal*30].astype(np.float32)

    def step(self, action):
        d, m = self.d, self.m
        old = self.a
        self.a = .75*old + .25*np.clip(action, -1, 1)
        # 두 보행 모두 같은 직진 제어를 쓴다. 시뮬레이터의 세계 좌표가 필요하다.
        base = gait(d.time)
        turn = np.clip(.35*self.R[1,0] + 1.5*d.qpos[1], -.04, .04)*np.cos(2*np.pi*d.time)
        base[[1,6]] += turn
        base[[3,8]] -= turn
        target = base + np.deg2rad(5)*self.a
        d.ctrl[self.ids] = np.clip(target, self.low, self.high)
        xy = d.geom_xpos[self.soles,:2].copy()
        contact = self.touch
        mj.mj_step(m, d, nstep=self.substeps)
        mj.mj_forward(m, d)
        self.n += 1
        self.feet_state()
        slip = np.linalg.norm(d.geom_xpos[self.soles,:2]-xy, axis=1)/.02
        slip = float(np.sum(slip*self.touch*contact))
        self.history.append(d.qpos[0])
        vx = (self.history[-1]-self.history[0])/(.02*(len(self.history)-1))
        tilt = np.arccos(np.clip(self.R[2,2], -1, 1))
        fall = bool(d.qpos[2] < .12 or tilt > np.deg2rad(40))
        reward = score(self, vx, tilt, slip, old, fall)
        info = dict(x_mm=d.qpos[0]*1000, y_mm=d.qpos[1]*1000, tilt_deg=np.rad2deg(tilt),
                    slip_mm_s=slip*1000, lift_mm=max(self.height)*1000,
                    fall=int(fall), support=int(self.touch[0])+2*int(self.touch[1]))
        return self.observe(), reward, fall, self.n >= self.horizon, info
