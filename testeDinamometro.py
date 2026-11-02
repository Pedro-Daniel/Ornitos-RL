import mujoco
import numpy as np
import matplotlib.pyplot as plt

xml_path = "Modelos XML/Current_Model.xml"

def analisar_curvas_servos():
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Dados da sua Tabela (Operação em 6.0V - UBEC)
    # 1. TowerPro MG995 (Flap: q1, q3)
    tau_stall_995 = 1.472                  # N.m (15.0 kgf.cm)
    vel_max_deg_995 = 461.54               # graus/s
    vel_max_rad_995 = np.deg2rad(vel_max_deg_995) # 8.055 rad/s
    damping_ideal_995 = tau_stall_995 / vel_max_rad_995 # 0.1827 N.m.s/rad

    # 2. TowerPro MG90S (Pitch e Cauda: q2, q4, q5)
    tau_stall_90s = 0.216                  # N.m (2.2 kgf.cm)
    vel_max_deg_90s = 750.0                # graus/s
    vel_max_rad_90s = np.deg2rad(vel_max_deg_90s) # 13.090 rad/s
    damping_ideal_90s = tau_stall_90s / vel_max_rad_90s # 0.0165 N.m.s/rad

    # Lê os parâmetros atuais diretamente do seu XML (Current_Model_3.xml)
    kp_xml_flap = model.actuator_gainprm[0, 0]
    kp_xml_pitch = model.actuator_gainprm[1, 0]
    damping_xml_flap = model.dof_damping[6]  # q1_flap_esq
    damping_xml_pitch = model.dof_damping[7] # q2_pitch_esq

    print("\n" + "="*70)
    print("   DIAGNÓSTICO DOS SERVOMOTORES: TABELA (6.0V) vs. MUJOCO XML")
    print("="*70)
    print(f"[MG995 - FLAP (q1, q3)]")
    print(f"  -> Torque Stall : {tau_stall_995:.3f} N.m | Vel. No-Load: {vel_max_deg_995:.1f}°/s ({vel_max_rad_995:.2f} rad/s)")
    print(f"  -> Kp no XML    : {kp_xml_flap:.1f} N.m/rad (Atinge 100% de força com erro de {np.rad2deg(tau_stall_995/kp_xml_flap):.2f}°)")
    print(f"  -> Damping XML  : {damping_xml_flap:.4f} | Damping Ideal p/ Datasheet: {damping_ideal_995:.4f} N.m.s/rad")
    print("-"*70)
    print(f"[MG90S - PITCH/CAUDA (q2, q4, q5)]")
    print(f"  -> Torque Stall : {tau_stall_90s:.3f} N.m | Vel. No-Load: {vel_max_deg_90s:.1f}°/s ({vel_max_rad_90s:.2f} rad/s)")
    print(f"  -> Kp no XML    : {kp_xml_pitch:.1f} N.m/rad (Atinge 100% de força com erro de {np.rad2deg(tau_stall_90s/kp_xml_pitch):.2f}°)")
    print(f"  -> Damping XML  : {damping_xml_pitch:.4f} | Damping Ideal p/ Datasheet: {damping_ideal_90s:.4f} N.m.s/rad")
    print("="*70)

    # --- ENSAIO 1 NO MUJOCO: Curva Torque vs. Erro Angular (Efeito do Kp e forcerange) ---
    erros_deg = np.linspace(-15.0, 15.0, 301)
    erros_rad = np.deg2rad(erros_deg)
    torque_mj_flap = []
    torque_mj_pitch = []

    for erro in erros_rad:
        mujoco.mj_resetData(model, data)
        data.qpos[7:12] = 0.0   # Junta parada em 0 rad
        data.qvel[6:11] = 0.0   # Velocidade zero (Stall)
        data.ctrl[0] = erro     # Comando = erro na junta q1 (MG995)
        data.ctrl[1] = erro     # Comando = erro na junta q2 (MG90S)
        mujoco.mj_forward(model, data)
        torque_mj_flap.append(data.actuator_force[0])
        torque_mj_pitch.append(data.actuator_force[1])

    # --- ENSAIO 2 NO MUJOCO: Dinamômetro Torque Líquido vs. Velocidade Angular ---
    vels_deg_995 = np.linspace(0, 550, 200)
    vels_deg_90s = np.linspace(0, 850, 200)

    # No MuJoCo, quando o servo está com comando saturado (erro > 6°), o torque líquido
    # entregue ao eixo contra o ar é: tau_net = actuator_force - dof_damping * qvel
    tau_net_xml_995 = []
    tau_net_ideal_995 = []
    for v_deg in vels_deg_995:
        v_rad = np.deg2rad(v_deg)
        mujoco.mj_resetData(model, data)
        data.qpos[7] = 0.0
        data.qvel[6] = v_rad
        data.ctrl[0] = 1.0 # Comando alto para saturar a Ponte H em 100%
        mujoco.mj_forward(model, data)
        
        # Força líquida na junta (Atuador - Amortecimento passivo da junta)
        f_atuador = data.actuator_force[0]
        f_damping_xml = model.dof_damping[7] * v_rad
        tau_net_xml_995.append(max(0.0, f_atuador - f_damping_xml))
        tau_net_ideal_995.append(max(0.0, f_atuador - damping_ideal_995 * v_rad))

    tau_net_xml_90s = []
    tau_net_ideal_90s = []
    for v_deg in vels_deg_90s:
        v_rad = np.deg2rad(v_deg)
        mujoco.mj_resetData(model, data)
        data.qpos[8] = 0.0
        data.qvel[7] = v_rad
        data.ctrl[1] = 1.0
        mujoco.mj_forward(model, data)
        
        f_atuador = data.actuator_force[1]
        f_damping_xml = model.dof_damping[7] * v_rad
        tau_net_xml_90s.append(max(0.0, f_atuador - f_damping_xml))
        tau_net_ideal_90s.append(max(0.0, f_atuador - damping_ideal_90s * v_rad))

    # --- PLOTAGEM DOS 3 GRÁFICOS EXPLICATIVOS ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Comportamento Físico dos Servos Simulados no MuJoCo vs. Tabela de Datasheets (6.0V)", fontsize=13, fontweight='bold')

    # Gráfico 1: O que o Kp faz (Torque vs Erro Angular)
    axes[0].plot(erros_deg, torque_mj_flap, 'b-', lw=2.5, label=f'MG995 (Kp={kp_xml_flap:.0f}, Max={tau_stall_995} N·m)')
    axes[0].plot(erros_deg, torque_mj_pitch, 'r-', lw=2.5, label=f'MG90S (Kp={kp_xml_pitch:.0f}, Max={tau_stall_90s} N·m)')
    axes[0].axvline(np.rad2deg(tau_stall_995/kp_xml_flap), color='b', ls=':', alpha=0.7, label=f'Saturação MG995 (±{np.rad2deg(tau_stall_995/kp_xml_flap):.1f}°)')
    axes[0].axvline(np.rad2deg(tau_stall_90s/kp_xml_pitch), color='r', ls=':', alpha=0.7, label=f'Saturação MG90S (±{np.rad2deg(tau_stall_90s/kp_xml_pitch):.1f}°)')
    axes[0].axhline(0, color='k', lw=0.5)
    axes[0].axvline(0, color='k', lw=0.5)
    axes[0].set_title("1. Papel do 'kp' e 'forcerange'\n(Torque vs. Erro Angular em Stall)")
    axes[0].set_xlabel("Erro de Posição (Comando - Ângulo Real) [graus]")
    axes[0].set_ylabel("Torque do Atuador (N·m)")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend(fontsize=8.5)

    # Gráfico 2: Curva Torque x Velocidade do MG995 (Flap)
    axes[1].plot(vels_deg_995, tau_net_xml_995, 'b--', lw=2, label=f'XML Atual (damping={damping_xml_flap})')
    axes[1].plot(vels_deg_995, tau_net_ideal_995, 'b-', lw=2.5, label=f'Datasheet MG995 (damping={damping_ideal_995:.4f})')
    axes[1].scatter([0, vel_max_deg_995], [tau_stall_995, 0], color='black', zorder=5, s=50, label='Pontos da sua Tabela (6V)')
    axes[1].set_title("2. Curva Torque × Velocidade: MG995 (Flap)\n[Efeito do atributo 'damping' na junta]")
    axes[1].set_xlabel("Velocidade Angular da Asa (°/s)")
    axes[1].set_ylabel("Torque Líquido Disponível (N·m)")
    axes[1].set_xlim(0, 550)
    axes[1].set_ylim(0, 1.6)
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(fontsize=8.5)

    # Gráfico 3: Curva Torque x Velocidade do MG90S (Pitch/Cauda)
    axes[2].plot(vels_deg_90s, tau_net_xml_90s, 'r--', lw=2, label=f'XML Atual (damping={damping_xml_pitch})')
    axes[2].plot(vels_deg_90s, tau_net_ideal_90s, 'r-', lw=2.5, label=f'Datasheet MG90S (damping={damping_ideal_90s:.4f})')
    axes[2].scatter([0, vel_max_deg_90s], [tau_stall_90s, 0], color='black', zorder=5, s=50, label='Pontos da sua Tabela (6V)')
    axes[2].set_title("3. Curva Torque × Velocidade: MG90S (Pitch/Cauda)\n[Efeito do atributo 'damping' na junta]")
    axes[2].set_xlabel("Velocidade Angular da Junta (°/s)")
    axes[2].set_ylabel("Torque Líquido Disponível (N·m)")
    axes[2].set_xlim(0, 850)
    axes[2].set_ylim(0, 0.25)
    axes[2].grid(True, alpha=0.4)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    analisar_curvas_servos()