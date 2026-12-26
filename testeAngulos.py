import mujoco
import mujoco.viewer
import numpy as np
import time

xml_path = "Modelos XML/Peregrin_Model_ScotchYoke.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# Desativa a gravidade e trava o torso no ar apenas para observar os servos na bancada
model.opt.gravity[:] = [0, 0, 0]

# Limites reais definidos no seu XML para as 5 juntas (em graus e em radianos)
limites_graus = np.array([50.0, 35.0, 50.0, 35.0, 40.0])
limites_rad = np.deg2rad(limites_graus)

print("\n=== TESTE DE BANCADA DOS SERVOS NO MUJOCO ===")
print("Limites configurados no XML (graus):", limites_graus)
print("Limites no model.jnt_range (rad):   ", np.round(model.jnt_range[1:, 1], 4))
print("Limites no actuator_ctrlrange:      ", model.actuator_ctrlrange[:, 1])

# --- FASE 1: TESTANDO COMO ESTÁ HOJE (data.ctrl = 1.0 direto) ---
mujoco.mj_resetData(model, data)
data.qpos[2] = 50.0

for _ in range(1000):
    data.ctrl[:] = 1.0  # Comando 1.0 puro (1 rad = 57.3 graus)
    data.qvel[:6] = 0   # Mantém a fuselagem parada na bancada
    mujoco.mj_step(model, data)

angulos_atuais_graus = np.rad2deg(data.qpos[7:12])
torques_atuais = data.actuator_force

print("\n--- CASO 1: Enviando data.ctrl = 1.0 puro (sem converter para radianos) ---")
for i, nome in enumerate(['q1_flap_esq (max 45°)', 'q2_pitch_esq (max 35°)',
                          'q3_flap_dir (max 45°)', 'q4_pitch_dir (max 35°)',
                          'q5_tail (max 40°)']):
    print(f"{nome:24s} -> Parou em: {angulos_atuais_graus[i]:6.2f}° | Torque forçando batente: {torques_atuais[i]:6.3f} N.m")

# --- FASE 2: TESTANDO COM A ESCALA CORRETA (1.0 mapeado para o limite em radianos) ---
mujoco.mj_resetData(model, data)
data.qpos[2] = 50.0

for _ in range(1000):
    Acao_IA = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    data.ctrl[:] = Acao_IA * limites_rad  # Converte [-1, 1] para os radianos de cada junta!
    data.qvel[:6] = 0
    mujoco.mj_step(model, data)

angulos_corrigidos_graus = np.rad2deg(data.qpos[7:12])
torques_corrigidos = data.actuator_force

print("\n--- CASO 2: Enviando data.ctrl = 1.0 * limite_rad (Mapeamento Correto) ---")
for i, nome in enumerate(['q1_flap_esq (max 45°)', 'q2_pitch_esq (max 35°)', 
                          'q3_flap_dir (max 45°)', 'q4_pitch_dir (max 35°)', 
                          'q5_tail (max 40°)']):
    print(f"{nome:24s} -> Parou em: {angulos_corrigidos_graus[i]:6.2f}° | Torque em repouso:       {torques_corrigidos[i]:6.3f} N.m")

# --- VISUALIZAÇÃO 3D SENOIDAL LENTA NA BANCADA ---
print("\nAbrindo Viewer 3D com senoide lenta (0.5 Hz) usando o mapeamento correto...")
with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat = data.body('torso').xpos
    viewer.cam.distance = 1.5
    while viewer.is_running():
        step_start = time.time()
        # Senoide de -1 a +1
        acao_senoide = np.sin(2 * np.pi * 0.5 * data.time)
        
        # Mapeia [-1, 1] para os radianos máximos de cada junta
        # data.ctrl[:] = acao_senoide * limites_rad
        data.ctrl[0] = acao_senoide * limites_rad[0]
        data.ctrl[1] = -acao_senoide * limites_rad[1]
        data.ctrl[2] = -acao_senoide * limites_rad[2]
        data.ctrl[3] = -acao_senoide * limites_rad[3]
        data.ctrl[4] = acao_senoide * limites_rad[4]
        
        # Mantém a fuselagem fixa no ar como numa bancada
        data.qpos[:3] = [0, 0, 50]
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qvel[:6] = 0
        
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))