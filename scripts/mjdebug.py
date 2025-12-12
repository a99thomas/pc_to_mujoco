import mujoco
import numpy as np
from pathlib import Path

# adjust to your actual file
xml_path = Path("/Users/aaronthomas/Downloads/3DGS Living Room/seg/world_color.xml")
model = mujoco.MjModel.from_xml_path(str(xml_path))
data  = mujoco.MjData(model)

dof_idx = 138
nv = model.nv
print("model.nv =", nv)
assert 0 <= dof_idx < nv, f"dof_idx {dof_idx} out of range"

# map DOF -> joint id (on model, NOT data)
joint_id = int(model.dof_jntid[dof_idx])
print("joint id:", joint_id)

# get joint name
joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
print("joint name:", joint_name)

# joint qpos and dof addresses
qpos_addr = model.jnt_qposadr[joint_id]     # address into qpos (may be -1 for some joints)
dof_addr  = model.jnt_dofadr[joint_id]      # address into qvel/qacc
print("jnt_qposadr:", qpos_addr, "jnt_dofadr:", dof_addr)

# size of joint DOF: to inspect nearby values we can print a small neighborhood
# qpos length = model.nq, qvel/qacc length = model.nv
print("model.nq =", model.nq, "model.nv =", model.nv)

# show the qpos slice (if applicable)
if qpos_addr >= 0:
    # guess how many qpos entries the joint uses: look at next joint's qposadr or model.nq
    # safe slice: qpos_addr : qpos_addr+7 (won't error if shortened)
    print("qpos slice:", np.array(data.qpos[qpos_addr:qpos_addr+7]))

# show qvel and qacc values around dof
print("qvel[dof]:", float(data.qvel[dof_idx]))
print("qacc[dof]:", float(data.qacc[dof_idx]))

# print small window around the DOF to see neighbors
start = max(0, dof_idx-2)
end   = min(nv, dof_idx+3)
print(f"qvel[{start}:{end}] = {np.array(data.qvel[start:end])}")
print(f"qacc[{start}:{end}] = {np.array(data.qacc[start:end])}")

# check for NaN/Inf anywhere
bad_qacc = np.where(~np.isfinite(np.array(data.qacc)))[0]
bad_qvel = np.where(~np.isfinite(np.array(data.qvel)))[0]
bad_qpos = np.where(~np.isfinite(np.array(data.qpos)))[0]
print("bad qacc indices:", bad_qacc)
print("bad qvel indices:", bad_qvel)
print("bad qpos indices:", bad_qpos)
