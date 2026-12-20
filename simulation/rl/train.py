"""실행하면 최근 모델에서 재개한다. STOP 파일을 만들면 다음 저장 후 종료한다."""
import argparse
import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from torch.utils.tensorboard import SummaryWriter
from env import ROOT, Walker
from evaluate import evaluate

MODELS = ROOT/"models"
STOP = ROOT/"STOP"


def save(model, name):
    path = MODELS/(name+".zip")
    tmp = MODELS/(name+".tmp.zip")
    model.save(tmp)
    os.replace(tmp, path)


def train(workers, rounds):
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True)
    STOP.unlink(missing_ok=True)
    vec = SubprocVecEnv if workers > 1 else DummyVecEnv
    env = VecMonitor(vec([Walker]*workers))
    latest = MODELS/"latest_model.zip"
    if latest.exists():
        model = PPO.load(latest, env=env, device="cpu", n_envs=workers,
                         tensorboard_log=str(ROOT/"logs"))
    else:
        model = PPO("MlpPolicy", env, device="cpu", seed=21, n_steps=512,
                    batch_size=256, n_epochs=6, learning_rate=.0003,
                    policy_kwargs=dict(net_arch=[128,128,64], log_std_init=-1.4),
                    tensorboard_log=str(ROOT/"logs"))
        model.level, model.best, model.streak, model.cycles = 0, -float("inf"), 0, 0
    model.set_logger(configure(str(ROOT/"logs"/"walk_0"), ["tensorboard"]))
    writer = SummaryWriter(str(ROOT/"logs"/"evaluation"))
    try:
        baseline = evaluate()
        best_path = MODELS/"best_model.zip"
        if best_path.exists():
            model.best = evaluate(PPO.load(best_path, device="cpu"))["score"]
        print("Baseline", baseline, flush=True)
        for k, v in baseline.items():
            writer.add_scalar("baseline/"+k, v, model.num_timesteps)
        env.set_attr("level", model.level)
        model._last_obs = None
        count = 0
        while not STOP.exists() and (not rounds or count < rounds):
            model.learn(total_timesteps=512*workers, reset_num_timesteps=False,
                        tb_log_name="walk", log_interval=1)
            count += 1
            model.cycles += 1
            # 최고 기록은 항상 같은 평지 시험에서 선정한다.
            result = evaluate(model)
            step = model.num_timesteps
            print(step, "level", model.level, result, flush=True)
            for k, v in result.items():
                writer.add_scalar("test/"+k, v, step)
            writer.add_scalar("training/level", model.level, step)
            writer.flush()
            if not result["fall"] and result["both_sides"] and result["distance_mm"] > 100 and result["score"] > model.best:
                model.best = result["score"]
                save(model, "best_model")
            # 평지 → 초기 속도 변화 → 목표 속도 변화 → 질량·토크·마찰 변화
            if model.level < 3:
                goal = [.02, .03, .035][model.cycles % 3] if model.level == 2 else .03
                trial = result if not model.level else evaluate(model, model.level, 100+model.cycles, goal)
                ok = (not trial["fall"] and trial["both_sides"] and trial["tilt_deg"] < 3
                      and abs(trial["drift_mm"]) < 25 and trial["distance_mm"] > goal*6500)
                model.streak = model.streak+1 if ok else 0
                if model.streak >= 4:
                    model.level += 1
                    model.streak = 0
                    env.set_attr("level", model.level)
            save(model, "latest_model")
            if model.cycles % 10 == 0:
                save(model, "checkpoint_"+str(model.cycles//10 % 5))
    finally:
        model.logger.close()
        writer.close()
        env.close()


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1,9), default=4)
    parser.add_argument("--rounds", type=int, default=0, help="0 = keep learning")
    args = parser.parse_args()
    with (ROOT/"train.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Training already running")
        train(args.workers, args.rounds)
