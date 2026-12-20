"""두 물리 환경을 독립적으로 계산해 한 화면에 재생한다."""
import time
import queue
import copy
import xml.etree.ElementTree as ET
import torch
from stable_baselines3 import PPO
import mujoco.viewer
from env import Walker, ROOT, XML, mj, np


def scene():
    xml = ET.parse(XML).getroot()
    xml.find("compiler").set("meshdir", str(XML.parent/"meshes"))
    world = xml.find("worldbody")
    twin = copy.deepcopy(world.find("body"))
    for node in twin.iter():
        if "name" in node.attrib:
            node.set("name", "ai_"+node.get("name"))
        if node.tag == "geom" and node.get("type") == "mesh":
            if node.get("rgba","").startswith(".06 "):
                node.set("rgba", ".35 .55 1 1")
    world.append(twin)
    xml.set("model", "Base vs PPO")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def main():
    torch.set_num_threads(1)
    model = scene()
    data = mj.MjData(model)
    envs = [Walker(), Walker()]
    keys = queue.SimpleQueue()
    paused, restart, stamp = False, True, None
    path = ROOT/"models"/"best_model.zip"
    if not path.exists():
        raise SystemExit("Wait for the first successful evaluation.")
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
            show_left_ui=False, show_right_ui=False) as view:
        view.cam.azimuth, view.cam.elevation, view.cam.distance = 125, -17, .85
        view.cam.lookat[:] = [.10, 0, .14]
        while view.is_running():
            start = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                if key == 82:
                    restart, paused = True, False
            if restart:
                if stamp != path.stat().st_mtime_ns:
                    stamp = path.stat().st_mtime_ns
                    policy = PPO.load(path, device="cpu")
                for e in envs:
                    obs, _ = e.reset(seed=42)
                restart = False
                totals = [0., 0.]
            if not paused:
                actions = [np.zeros(10), policy.predict(obs, deterministic=True)[0]]
                labels = []
                with view.lock():
                    for i, e in enumerate(envs):
                        obs, r, fall, end, info = e.step(actions[i])
                        totals[i] += r
                        restart |= fall or end
                        q = data.qpos.reshape(2, -1)[i]
                        q[:] = e.d.qpos
                        q[1] += .16 if i == 0 else -.16
                        labels.append("%s   %.0f mm   %.0f pts" % (
                            ["Base (teal)", "PPO (blue)"][i], info["x_mm"], totals[i]))
                    mj.mj_forward(model, data)
                view.set_texts([(0,0, "Walk   %.2fs   |   PPO %d steps\n" % (
                    e.d.time, policy.num_timesteps)+"\n".join(labels), ""),
                    (0,2,"Space pause    R restart + load best","")])
            view.sync()
            time.sleep(max(0, .02-(time.monotonic()-start)))


if __name__ == "__main__":
    main()
