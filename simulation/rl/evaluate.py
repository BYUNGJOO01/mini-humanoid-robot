"""같은 초기 상태에서 기본 보행과 학습 보행을 비교한다."""
import numpy as np
from env import ROOT, Walker


def evaluate(policy=None, level=0, seed=42, goal=.03, horizon=500):
    e = Walker(level, horizon)
    obs, _ = e.reset(seed=seed, options={"goal": goal})
    total, rows = 0., []
    while True:
        action = np.zeros(10) if policy is None else policy.predict(obs, deterministic=True)[0]
        obs, r, fall, end, info = e.step(action)
        total += r
        rows.append(info)
        if end or fall:
            break
    return dict(score=round(total,2), distance_mm=round(float(info["x_mm"]),2),
                drift_mm=round(float(info["y_mm"]),2), fall=int(fall),
                tilt_deg=round(float(np.mean([x["tilt_deg"] for x in rows])),3),
                slip_mm_s=round(float(np.mean([x["slip_mm_s"] for x in rows])),3),
                peak_mm=round(float(max(x["lift_mm"] for x in rows)),3),
                both_sides=int({1,2} <= {x["support"] for x in rows}))


if __name__ == "__main__":
    from stable_baselines3 import PPO
    print("baseline", evaluate())
    for name in ("best_model", "latest_model"):
        path = ROOT/"models"/(name+".zip")
        if path.exists():
            print(name, evaluate(PPO.load(path, device="cpu")))
