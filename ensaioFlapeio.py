import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# --- CONFIGURAÇÕES DO BATIMENTO (FLAPPING) ---
FREQUENCIA = 2.5    # Hz (Batimentos por segundo) A máxima deve ser de 3.33Hz
AMPLITUDE = 0.2     # Fração do range total da junta (0.0 a 1.0)
TAXA_CAUDA = 0.5     # Velocidade de resposta da cauda

xml_path = "Modelos XML/Current_Model.xml"
keys_pressed = set()
ctrl_cauda = 0.300 # Quase Trimado 2Hz
# ctrl_cauda = 0.08 # Quase Trimado 3Hz

limites_graus = np.array([50.0, 35.0, 50.0, 35.0, 40.0])
limites_rad = np.deg2rad(limites_graus)

def on_press(key):
    try:
        if hasattr(key, 'char'): keys_pressed.add(key.char.lower())
    except AttributeError: pass

def on_release(key):
    try:
        if hasattr(key, 'char'): keys_pressed.discard(key.char.lower())
    except AttributeError: pass

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

def test_flapping_flight(v_initial):
    global ctrl_cauda
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 25.0
    data.qvel[0] = v_initial
    
    # IDs dos Atuadores
    f_esq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q1')
    p_esq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q2')
    f_dir = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q3')
    cauda = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q5')

    # IDs das Juntas
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "asa_esq_pitch")
    dof_id = model.jnt_dofadr[jnt_id]

    max_torque = 0.0
    max_vel = 0.0

    print(f"\n--- DECOLAGEM: V0 = {v_initial} m/s | Freq = {FREQUENCIA}Hz ---")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:

        # viewer.cam.lookat = data.body('torso').xpos
        viewer.cam.distance = 8.0
        time.sleep(10)

        while viewer.is_running() and data.qpos[2] > 0.3:
            step_start = time.time()
            
            # 1. CÁLCULO DA SENOIDE (Flapping)
            # q(t) = A * sin(2 * pi * f * t)
            rampa = min(1.0, data.time / 0.3)
            sinal_asa = rampa * AMPLITUDE * np.sin(2 * np.pi * FREQUENCIA * data.time)
            sinal_asa = 1 if sinal_asa > 0 else -1
            
            # data.ctrl[f_esq] = -sinal_asa * limites_rad[0]
            # data.ctrl[f_dir] = sinal_asa * limites_rad[2] # Asas batem em fase
            
            # 2. CONTROLE MANUAL DA CAUDA (W/S)
            if 's' in keys_pressed: ctrl_cauda += TAXA_CAUDA * model.opt.timestep
            if 'x' in keys_pressed: ctrl_cauda -= TAXA_CAUDA * model.opt.timestep
            ctrl_cauda = np.clip(ctrl_cauda, -1.0, 1.0)
            data.ctrl[cauda] = ctrl_cauda

            data.ctrl[0] = -sinal_asa * limites_rad[0]
            data.ctrl[1] = AMPLITUDE * np.deg2rad(0.0)
            data.ctrl[2] = sinal_asa * limites_rad[2]
            data.ctrl[3] = AMPLITUDE * np.deg2rad(0.0)
            
            mujoco.mj_step(model, data)
            
            # 3. PITCH CORRIGIDO
            mat = data.body('torso').xmat.reshape(3, 3)
            pitch = np.degrees(np.arcsin(mat[2, 0]))

            torque_asa = data.actuator_force[p_esq]
            vel_asa = data.qvel[dof_id]

            if data.time > 2.0:
                max_torque = max(max_torque, abs(torque_asa))
                max_vel = max(max_vel, abs(vel_asa))

            if round(data.time * 1000) % 10 == 0:
                # print(f"T: {data.time:.1f}s | Alt: {data.qpos[2]:.2f}m | Dist: {data.qpos[0]:.2f}m | VelX: {data.qvel[0]:.1f}m/s | Pitch: {pitch:.1f}° | Cntrl Cauda: {ctrl_cauda:.3f}")
                print(f"T: {data.time:.3f}s | Alt: {data.qpos[2]:.2f}m | Torque: {torque_asa:.3f}Nm | Vel_junta: {vel_asa:.3f}rad/s | Torque_max: {max_torque:.3f}Nm | Vel_max: {max_vel:.3f}rad/s | Cntrl Cauda: {ctrl_cauda:.3f}")
           
            viewer.cam.lookat = data.body('torso').xpos
            viewer.cam.distance = 4.0
            # time.sleep(0.05)
            viewer.sync()
            
            time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))

test_flapping_flight(3.8)