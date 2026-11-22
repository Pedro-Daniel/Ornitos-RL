import mujoco
import mujoco.viewer
import numpy as np
import time
import matplotlib.pyplot as plt

xml_path = "Modelos XML/Current_Model.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

JUNTA_IDX = 4          # 0=q1_flap_esq, 1=q2_pitch_esq, 2=q3_flap_dir, 3=q4_pitch_dir, 4=q5_tail

# Se quiser testar diferentes sintonias de Kp, Damping e Armature sem editar o XML, descomente abaixo:

amplitude = 1.0

# kp = 1.926
# kv = 0.0

# model.actuator_gainprm[JUNTA_IDX, 0] = kp        # Kp (N.m/rad)
# model.actuator_biasprm[JUNTA_IDX, 0] = 0.0
# model.actuator_biasprm[JUNTA_IDX, 1] = -kp        # Kp (N.m/rad)
# model.actuator_biasprm[JUNTA_IDX, 2] = -kv          # Kv (não precisa ser negativo no XML)
# model.dof_damping[6 + JUNTA_IDX] = 0.0320            # b / Kv (N.m.s/rad)
# model.dof_armature[6 + JUNTA_IDX] = 0.000393         # Inércia interna refletida das engrenagens (kg.m^2)
# model.actuator_forcelimited[JUNTA_IDX] = True          # Habilita a limitação da força
# model.actuator_forcerange[JUNTA_IDX] = (-0.216, 0.216)      # Coloca intervalos de força igual a força máxima do servo.

# 1. Isola o ambiente de bancada (sem gravidade)
model.opt.gravity[:] = [0, 0, 0]
model.opt.density = 0.0

# Atualiza a cinemática e a Matriz de Inércia M(q) na posição neutra
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

# 2. Extrai os parâmetros físicos exatos de 2ª ordem: J * theta_ddot + b * theta_dot + Kp * theta = Kp * u
dof_adr = 6 + JUNTA_IDX
qpos_adr = 7 + JUNTA_IDX

J_total = model.dof_M0[dof_adr]                      # Momento de inércia efetivo na junta (kg.m^2)
Kp = model.actuator_gainprm[JUNTA_IDX, 0]            # Ganho proporcional (N.m/rad)
Kv_act = -model.actuator_biasprm[JUNTA_IDX, 2]       # Ganho derivativo no atuador (se houver)
b_jnt = model.dof_damping[dof_adr]                   # Amortecimento passivo na junta (N.m.s/rad)
b_eq = b_jnt + Kv_act                                # Amortecimento viscoso total equivalente

omega_n = np.sqrt(Kp / J_total)                      # Frequência natural não-amortecida (rad/s)
zeta = b_eq / (2.0 * np.sqrt(Kp * J_total))          # Fator de amortecimento adimensional
b_critico = 2.0 * np.sqrt(Kp * J_total)              # Amortecimento necessário para zeta = 1.0 (sem overshoot)

if zeta < 1.0:
    overshoot_teorico = np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta**2)) * 100.0
    omega_d = omega_n * np.sqrt(1.0 - zeta**2)
    periodo_osc = (2.0 * np.pi) / omega_d
else:
    overshoot_teorico = 0.0
    periodo_osc = np.inf

limites_graus = np.array([50.0, 35.0, 50.0, 35.0, 40.0])
limites_rad = np.deg2rad(limites_graus)

print("\n" + "="*68)
print(f"   DIAGNÓSTICO DE 2ª ORDEM (LGR) — JUNTA {JUNTA_IDX} (DOF {dof_adr})")
print("="*68)
print(f"Inércia Total na Junta (J) : {J_total:.6f} kg·m² ({J_total*1e4:.2f} kg·cm²)")
print(f"Ganho Proporcional (Kp)    : {Kp:.2f} N·m/rad")
print(f"Amortecimento Atual (b_eq) : {b_eq:.4f} N·m·s/rad")
print("-"*68)
print(f"Frequência Natural (ω_n)   : {omega_n:.2f} rad/s ({omega_n/(2*np.pi):.2f} Hz)")
print(f"Fator de Amortecimento (ζ) : {zeta:.4f} ({'Subamortecido' if zeta < 1 else 'Superamortecido/Crítico'})")
print(f"Overshoot Teórico (%Mp)    : {overshoot_teorico:.1f} %")
if zeta < 1.0:
    print(f"Período de Oscilação (T_d) : {periodo_osc*1000:.1f} ms (~{periodo_osc/model.opt.timestep:.1f} amostras)")
print(f"Damping Crítico (p/ ζ=1.0) : {b_critico:.4f} N·m·s/rad (elimina 100% do overshoot)")
print("="*68)

tempo_log = []
target = []
actual = []

# Inicia já em -0.2 dos limites para que todos os degraus tenham a mesma excursão simétrica
data.qpos[qpos_adr] = -amplitude * limites_rad[JUNTA_IDX]
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat = data.body('torso').xpos
    viewer.cam.distance = 1.5
    while viewer.is_running() and data.time <= 4.0:
        step_start = time.time()

        # Onda quadrada de 0.5 Hz com amplitude de 20% do curso máximo
        acao_quadrada = (1.0 if np.sin(2.0 * np.pi * 0.5 * data.time) >= 0 else -1.0) * amplitude
        # acao_quadrada = 0
        cmd_rad = acao_quadrada * limites_rad[JUNTA_IDX]
        data.ctrl[JUNTA_IDX] = cmd_rad

        # Mantém a fuselagem travada no suporte da bancada
        data.qpos[:3] = [0, 0, 50]
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qvel[:6] = 0

        tempo_log.append(data.time)
        target.append(cmd_rad)
        actual.append(data.qpos[qpos_adr])

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - step_start)))

# Plotagem da Resposta ao Degrau
plt.figure(figsize=(11, 5))
plt.plot(tempo_log, target, label='Comando (Referência)', color='blue', lw=1.8, linestyle='--')
plt.plot(tempo_log, actual, label=f'Resposta Real (ζ={zeta:.3f}, Mp={overshoot_teorico:.1f}%)', color='orange', lw=2.0)
plt.title(f'Ensaio de Onda Quadrada — Junta q{JUNTA_IDX+1} (Kp={Kp}, Kv={Kv_act}, b={b_jnt}, J={J_total:.5f} kg·m²)')
plt.xlabel('Tempo (s)')
plt.ylabel('Ângulo (rad)')
plt.legend()
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()