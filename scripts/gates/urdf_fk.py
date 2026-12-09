#!/usr/bin/env python3
"""Forward kinematics straight off a RENDERED urdf, with no ROS and no sim.

Written for Gate 1, where the question was "is the composed transform through
the new two-joint bracket still bit-identical to the single joint it replaced?"
Answering that from a running simulator would have measured the simulator;
answering it from the URDF text measures the change.

Usage:  urdf_fk.py OLD.urdf NEW.urdf

Prints base_link -> {camera_link, camera_optical_frame,
camera_left_optical_frame} for both files at the sim_params.yaml home pose,
then the max element-wise difference between them.
"""
import sys, numpy as np, xml.etree.ElementTree as ET

def rpy(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp,   cp*sr,          cp*cr]])

def load(path):
    root=ET.parse(path).getroot(); J={}
    for j in root.findall("joint"):
        o=j.find("origin")
        if o is not None:
            xyz=np.array([float(v) for v in o.get("xyz","0 0 0").split()])
            r,p,y=[float(v) for v in o.get("rpy","0 0 0").split()]
        else:
            xyz=np.zeros(3); r=p=y=0.0
        a=j.find("axis")
        ax=np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None
        J[j.get("name")]=dict(parent=j.find("parent").get("link"),
                              child=j.find("child").get("link"),
                              xyz=xyz, R=rpy(r,p,y), axis=ax, type=j.get("type"))
    return J

def chain(J,target):
    byc={v["child"]:(k,v) for k,v in J.items()}; out=[]
    while target in byc:
        n,v=byc[target]; out.append((n,v)); target=v["parent"]
    return list(reversed(out)), target

def fk(J,target,q,stop=None):
    ch,root=chain(J,target); T=np.eye(4); started=(stop is None)
    for n,v in ch:
        if not started:
            if v["parent"]==stop: started=True
            else: continue
        A=np.eye(4); A[:3,:3]=v["R"]; A[:3,3]=v["xyz"]
        if v["type"]=="revolute" and n in q:
            th=q[n]; k=v["axis"]/np.linalg.norm(v["axis"])
            K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
            A[:3,:3]=v["R"]@(np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K)
        T=T@A
    return T,root

def rpy_of(R):
    p=-np.arcsin(np.clip(R[2,0],-1,1))
    return np.array([np.arctan2(R[2,1],R[2,2]), p, np.arctan2(R[1,0],R[0,0])])

Q=dict(base_z=0.0, base_y=-2.0995, shoulder_y=2.7322, elbow_y=1.3708, wrist_rot=0.0)
res={}
for tag,path in (("OLD",sys.argv[1]),("NEW",sys.argv[2])):
    J=load(path); res[tag]={}
    print("=== %s ==="%tag)
    for frame in ("camera_link","camera_optical_frame","camera_left_optical_frame"):
        T,_=fk(J,frame,Q); res[tag][frame]=T
        r=rpy_of(T[:3,:3])
        print("  base_link -> %-26s  xyz [% .9f % .9f % .9f]  rpy [% .6f % .6f % .6f]"
              %(frame,*T[:3,3],*r))
    Tw,_=fk(J,"camera_link",Q,stop="wrist_rot_link"); res[tag]["wrist->cam"]=Tw
    print("  wrist_rot_link -> camera_link          xyz [% .9f % .9f % .9f]  rpy [% .6f % .6f % .6f]"
          %(*Tw[:3,3],*rpy_of(Tw[:3,:3])))
    print()

print("=== OLD vs NEW ===")
for k in ("wrist->cam","camera_link","camera_optical_frame","camera_left_optical_frame"):
    d=np.abs(res["NEW"][k]-res["OLD"][k]).max()
    dt=np.linalg.norm(res["NEW"][k][:3,3]-res["OLD"][k][:3,3])
    verdict = "IDENTICAL" if d<1e-12 else "MOVED %.4f mm"%(1000*dt)
    print("  %-28s max|delta| = %.3e   %s"%(k,d,verdict))
