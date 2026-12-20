from run import *
import csv
with (D/'results.csv').open('w',newline='') as f:
    out=csv.writer(f);out.writerow(['mode','s','feet','com_x_mm','com_y_mm','com_z_mm','max_abs_Nm','left_sole_center_z_mm'])
    for mode in range(4):
        reset()
        labels=set()
        for i in range(4000):
            drive(mode,d.time if mode==3 else d.time%2);m.mj_step(model,d)
            labels.add(feet())
            if i%20==19:out.writerow([mode+1,round(d.time,3),feet(),*np.round(d.subtree_com[1]*1000,3),round(max(abs(d.actuator_force)),5),round(d.geom('L_sole').xpos[2]*1000,3)])
        print(mode+1,labels,feet(),d.geom('L_sole').xpos)
