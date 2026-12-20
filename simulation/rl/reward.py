"""점수는 20 ms마다 계산한다. 거리와 속도의 단위는 m, m/s."""
import numpy as np


def score(env, vx, tilt, slip, old, fall):
    d = env.d
    speed = np.exp(-((vx-env.goal)/.02)**2)
    progress = np.clip(vx/env.goal, 0, 1)
    upright = np.exp(-(tilt/np.deg2rad(10))**2)
    height = np.exp(-((d.qpos[2]-.170)/.01)**2)
    phase = np.sin(2*np.pi*d.time)
    swing = int(phase < 0)
    # 발을 내딛는 구간에만 반대 발 지지와 발 들기를 함께 평가한다.
    alternate = float(env.touch[1-swing] and not env.touch[swing])
    lift = np.clip(env.height[swing]/.003, 0, 1)
    heading = np.clip(env.R[0,0], 0, 1)**8
    reward = 3*speed + .2 + progress*(
        1.5*upright + .5*height + .5*heading +
        abs(phase)*alternate*(1 + .8*lift))
    reward -= .5*min(1, abs(d.qpos[1])/.04)
    reward -= .5*min(1, np.linalg.norm(d.qvel[3:6])/4)
    reward -= .3*np.mean((d.actuator_force[env.ids]/.18)**2)
    reward -= .5*np.mean(((env.a-old)/.5)**2)
    reward -= 1.5*min(1, slip/.05)
    q = d.qpos[env.q]
    reward -= .5*np.mean(np.minimum(q-env.low, env.high-q) < np.deg2rad(1))
    reward -= .5*float(not env.touch.any())
    return float(reward - 50*fall)
