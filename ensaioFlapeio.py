import mujoco
import mujoco.viewer
import numpy as np
import time
from pynput import keyboard

# --- CONFIGURAÇÕES DO BATIMENTO (FLAPPING) ---
FREQUENCIA = 5.0    # Hz (Batimentos por segundo) A máxima deve ser de 3.33Hz
AMPLITUDE = 0.5     # Fração do range total da junta (0.0 a 1.0)
TAXA_CAUDA = 0.5     # Velocidade de resposta da cauda

xml_path = "Modelos XML/Peregrin_Model_ScotchYoke.xml"
keys_pressed = set()
# ctrl_cauda = 0.350 # Quase Trimado 2Hz
# ctrl_cauda = 0.08 # Quase Trimado 3Hz
ctrl_cauda = 0.05 # Quase Trimado 4.55Hz
ctrl_pitch = np.deg2rad(0.0)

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
    global ctrl_cauda, ctrl_pitch
    inner_counter = 0
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 50.0
    data.qvel[0] = v_initial
    
    # IDs dos Atuadores
    f_esq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q1')
    p_esq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q2')
    f_dir = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q3')
    p_dir = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q4')
    cauda = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'motor_q5')

    # IDs das Juntas
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "asa_esq_pitch")
    dof_id = model.jnt_dofadr[jnt_id]

    max_torque = 0.0
    max_vel = 0.0

    ultimo_x = 0.0
    ultimo_z = 25.0
    agora_x = 0.0
    agora_z = 25.0

    print(f"\n--- DECOLAGEM: V0 = {v_initial} m/s | Freq = {FREQUENCIA}Hz ---")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:

        viewer.cam.lookat = data.body('torso').xpos
        viewer.cam.distance = 8.0
        # time.sleep(10)

        while viewer.is_running() and data.qpos[2] > 0.3:
            step_start = time.time()

            if inner_counter%500 == 0:
                ultimo_x = agora_x
                ultimo_z = agora_z
                agora_x = data.qpos[0]
                agora_z = data.qpos[2]

            inner_counter += 1
            
            rampa = min(1.0, data.time / 0.3)
            # sinal_asa = (16*np.asin(np.sin(2*np.pi*4.55*data.time-1.55)) + 20.5)*np.pi/180.0
            # sinal_pitch = (11*np.sin(2*np.pi*4.55*data.time-2.7) - 24)*np.pi/180.0

            # 1. CÁLCULO DA SENOIDE (Flapping)
            # q(t) = A * sin(2 * pi * f * t)
            sinal_asa = rampa * AMPLITUDE * np.sin(2 * np.pi * FREQUENCIA * data.time)
            sinal_asa = 1 if sinal_asa > 0 else -1
            
            # 2. CONTROLE MANUAL DA CAUDA (W/S)
            if 's' in keys_pressed: ctrl_cauda += TAXA_CAUDA * model.opt.timestep
            if 'x' in keys_pressed: ctrl_cauda -= TAXA_CAUDA * model.opt.timestep
            ctrl_cauda = np.clip(ctrl_cauda, -1.0, 1.0)
            data.ctrl[cauda] = ctrl_cauda * np.deg2rad(40)

            # data.ctrl[f_esq] = sinal_asa*limites_rad[0]
            # data.ctrl[f_dir] = -sinal_asa*limites_rad[2]

            data.ctrl[f_esq] = 30.0
            data.ctrl[f_dir] = 30.0

            # 2. CONTROLE MANUAL DO PITCH (D/C)
            rampa2 = min(1.0, data.time / 0.05)
            if 'd' in keys_pressed: ctrl_pitch += TAXA_CAUDA * model.opt.timestep
            if 'c' in keys_pressed: ctrl_pitch -= TAXA_CAUDA * model.opt.timestep
            ctrl_pitch = np.clip(ctrl_pitch, -1.0, 1.0)
            data.ctrl[p_esq] = -rampa2 * ctrl_pitch * np.deg2rad(35)
            data.ctrl[p_dir] = rampa2 * ctrl_pitch * np.deg2rad(35)

            mujoco.mj_step(model, data)

            mat = data.body('torso').xmat.reshape(3, 3)

            pitch = np.degrees(np.arcsin(mat[2, 0]))
            
            torque_asa = data.actuator_force[p_esq]
            vel_asa = data.qvel[dof_id]

            if data.time > 2.0:
                max_torque = max(max_torque, abs(torque_asa))
                max_vel = max(max_vel, abs(vel_asa))

            pitch_efetivo = 0.0 if (agora_x - ultimo_x) == 0 else np.rad2deg(np.atan((agora_z - ultimo_z)/(agora_x - ultimo_x)))

            if round(data.time * 1000) % 10 == 0:
                # print(f"T: {data.time:.3f}s | Alt: {data.qpos[2]:.3f}m | Dist: {data.qpos[0]:.3f}m | VelX: {data.qvel[0]:.1f}m/s | Pitch: {pitch:.1f}° | Cntrl Cauda: {ctrl_cauda:.3f}")
                print(f"T: {data.time:.3f}s | Alt: {data.qpos[2]:.3f}m | Dist: {data.qpos[0]:.3f}m | VelX: {data.qvel[0]:.1f}m/s | VelZ: {data.qvel[2]:.1f}m/s | Pitch_Efetivo: {pitch_efetivo:.3f}°")
                # print(f"Pitch da asa: {data.ctrl[p_dir]}")
                # print(f"T: {data.time:.3f}s | Alt: {data.qpos[2]:.2f}m | Torque: {torque_asa:.3f}Nm | Vel_junta: {vel_asa:.3f}rad/s | Torque_max: {max_torque:.3f}Nm | Vel_max: {max_vel:.3f}rad/s | Cntrl Cauda: {ctrl_cauda:.3f}")
           
            viewer.cam.lookat = data.body('torso').xpos
            viewer.cam.distance = 4.0
            time.sleep(0.002/1.0)
            viewer.sync()
            
            # time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))

test_flapping_flight(5.0)