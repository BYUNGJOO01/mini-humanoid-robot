import sys,math,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'lib'))
import numpy as np,mujoco as m
model=m.MjModel.from_xml_path(str(D/'Humanoid.xml'))
d=m.MjData(model)
def walk(t):
    # One full left/right cycle per second. Angles below are in degrees.
    period = 1.0
    phase = 2 * math.pi * t / period
    roll = 8 * math.sin(phase)
    for side, sign in [('L', 1), ('R', -1)]:
        knee = 10 + 20 * max(0, sign * math.sin(phase)) ** 2
        swing = 5 * sign * math.cos(phase) * min(1, t / period)
        # Cancel the hip and knee rotations at the ankle to keep the sole level.
        angles = [roll, swing - knee/2, knee, -swing - knee/2, -roll]
        names = ['hip_roll', 'hip_pitch', 'knee', 'ankle_pitch', 'ankle_roll']
        for name, angle in zip(names, angles):
            d.actuator(side + '_' + name).ctrl[0] = math.radians(angle)

def drive(mode,t):
    a=(1-math.cos(math.pi*min(t,2)))/2
    d.ctrl[:]=0
    if mode == 4:
        walk(t)
        return
    for side in ['L','R']:
        if mode==1:
            for n,q in zip(['hip_pitch','knee','ankle_pitch'],[-11,22,-11]):
                d.actuator(side+'_'+n).ctrl[0]=math.radians(a*q)
        if mode==2:
            d.actuator(side+'_shoulder').ctrl[0]=math.radians(a*(35 if side=='L' else -20))
            d.actuator(side+'_elbow').ctrl[0]=math.radians(a*45)
        if mode==3:
            a=(1-math.cos(math.pi*min(t,1)))/2
            for n,q in zip(['hip_roll','hip_pitch','knee','ankle_pitch','ankle_roll'],[4,-20,30,-10,-4] if side=='L' else [4,0,0,0,-4]):
                d.actuator(side+'_'+n).ctrl[0]=math.radians(a*q)
    if mode==2:d.actuator('neck').ctrl[0]=math.radians(30*a)
def reset():
    m.mj_resetData(model,d);m.mj_forward(model,d)
if __name__=='__main__' and '--test' in sys.argv:
    print('mass',model.body_mass.sum(),model.nu)
    for mode in [0,1,2,3,4]:
        reset()
        for i in range(6000 if mode==4 else 4000):
            drive(mode,d.time if mode>=3 else d.time%2);m.mj_step(model,d)
            if i%500==499:print(mode,round(d.time,1),d.qpos[:3].round(4),d.ncon,round(max(abs(d.actuator_force)),4),d.subtree_com[1].round(4))
def feet():
    ids=set(d.contact.geom.flatten())
    return ''.join(side if model.geom(side+'_sole').id in ids else '-' for side in 'LR')
def viewer():
    import mujoco.viewer as gui
    from queue import SimpleQueue
    q=SimpleQueue()
    reset()
    mode=4 if '--walk' in sys.argv else 2
    paused=False
    with gui.launch_passive(model,d,key_callback=q.put,show_left_ui=False,show_right_ui=False) as v:
        v.cam.azimuth=153;v.cam.elevation=-12;v.cam.distance=.55
        v.cam.lookat[:]=[0,0,.154]
        prev=time.monotonic();budget=0
        while v.is_running():
            now=time.monotonic()
            budget+=min(.04,now-prev);prev=now
            with v.lock():
                while not q.empty():
                    k=q.get()
                    if 49<=k<=53:mode=k-49;reset();paused=False
                    if k==32:paused=not paused
                v.opt.geomgroup[:]=1
                while budget>=model.opt.timestep:
                    if not paused:
                        drive(mode,d.time if mode>=3 else d.time%2)
                        m.mj_step(model,d)
                    budget-=model.opt.timestep
                label=['Stand','Knee bend','Arms + neck','Left lift attempt','Walk'][mode]
                status='%s   %.2f s   %s\nSole contact: %s   CoM height: %.0f mm'%(label,d.time,'PAUSED' if paused else '',feet(),1000*d.subtree_com[1,2])
                if mode==4:
                    v.cam.lookat[:2]=d.qpos[:2]
                    status+='\nForward: %.0f mm'% (1000*d.qpos[0])
                else:
                    v.cam.lookat[:2]=0
            v.set_texts([(0,0,'HUMANOID   /   15 DOF\n'+status,''),(0,2,'1 Stand     2 Bend     3 Arms     4 Lift test     5 Walk\nSpace Pause / Resume     Drag Orbit     Wheel Zoom','')])
            v.sync()
            time.sleep(.009)
if __name__=='__main__' and '--test' not in sys.argv:viewer()
