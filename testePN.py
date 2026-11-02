import mujoco
import numpy as np
import matplotlib.pyplot as plt

xml_path = "Modelos XML/Current_Model.xml"

def executar_tunel_de_vento(v_vento=3.8):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 1. Posiciona a aeronave na origem para medir CG e Massa da subárvore 'torso'
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:12] = 0.0
    mujoco.mj_forward(model, data)

    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
    cg_pos = np.copy(data.subtree_com[torso_id])
    x_cg = cg_pos[0]
    z_cg = cg_pos[2]

    # Posição longitudinal atual da asa no XML (para referência relativa)
    asa_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'asa_esq')
    x_asa = data.xpos[asa_id, 0]

    massa_aeronave = model.body_subtreemass[torso_id]
    peso_N = massa_aeronave * 9.81

    # Cordas de referência (CMG vs. CMA)
    c_smg = 0.1700                        # Corda Média Geométrica (Cai et al.)
    c_0 = 2.0 * 0.1139                    # Corda na raiz da elipse no XML (0.2278 m)
    c_mac = (8.0 / (3.0 * np.pi)) * c_0   # Corda Média Aerodinâmica verdadeira (0.1934 m)

    # 2. Varredura do Ângulo de Ataque (alpha) de -10° a +15°
    alphas_deg = np.linspace(-10.0, 15.0, 251)
    alphas_rad = np.deg2rad(alphas_deg)

    def varrer_alpha(desativar_cauda=False):
        m_temp = mujoco.MjModel.from_xml_path(xml_path)
        d_temp = mujoco.MjData(m_temp)
        
        if desativar_cauda:
            tail_gid = mujoco.mj_name2id(m_temp, mujoco.mjtObj.mjOBJ_GEOM, 'tail_geom')
            m_temp.geom_fluid[tail_gid, :] = 0.0

        L_list, D_list, Fz_body_list, My_cg_list = [], [], [], []

        for alpha in alphas_rad:
            mujoco.mj_resetData(m_temp, d_temp)
            d_temp.qpos[0:3] = [0.0, 0.0, 50.0]
            d_temp.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d_temp.qpos[7:12] = 0.0

            vx = v_vento * np.cos(alpha)
            vz = -v_vento * np.sin(alpha)
            d_temp.qvel[0:3] = [vx, 0.0, vz]
            d_temp.qvel[3:11] = 0.0

            mujoco.mj_forward(m_temp, d_temp)

            Fx_body = d_temp.qfrc_fluid[0]
            Fz_body = d_temp.qfrc_fluid[2]
            
            # Sustentação e Arrasto nos eixos do vento
            L = Fz_body * np.cos(alpha) - Fx_body * np.sin(alpha)
            D = -Fx_body * np.cos(alpha) - Fz_body * np.sin(alpha)

            # Momento aerodinâmico na origem do torso (x = 0) [Cabrar +]
            My_origem = -d_temp.qfrc_fluid[4]

            # Teorema de Varignon: Transfere o momento da origem (x=0) para o CG real (x_cg, z_cg)
            My_cg = My_origem - (x_cg * Fz_body) + (z_cg * Fx_body)

            L_list.append(L)
            D_list.append(D)
            Fz_body_list.append(Fz_body)
            My_cg_list.append(My_cg)

        return np.array(L_list), np.array(D_list), np.array(Fz_body_list), np.array(My_cg_list)

    # Ensaios: Aeronave Completa e Sem Cauda
    L_full, D_full, Fz_full, My_full = varrer_alpha(desativar_cauda=False)
    L_notail, D_notail, Fz_notail, My_notail = varrer_alpha(desativar_cauda=True)

    # 3. Cálculo do Ponto Neutro na região linear (-3° <= alpha <= +3°)
    mask_linear = (alphas_deg >= -3.0) & (alphas_deg <= +3.0)
    
    # Como My_cg já está referenciado ao CG, d(My_cg)/d(Fz) = x_NP - x_CG
    dMcg_dFz_full = np.polyfit(Fz_full[mask_linear], My_full[mask_linear], 1)[0]
    dMcg_dFz_notail = np.polyfit(Fz_notail[mask_linear], My_notail[mask_linear], 1)[0]

    x_np_full = x_cg + dMcg_dFz_full
    x_np_notail = x_cg + dMcg_dFz_notail

    # Reserva de estabilidade (x_CG - x_NP) e Margem Estática (CMG vs CMA)
    dist_estatica = x_cg - x_np_full
    me_smg = (dist_estatica / c_smg) * 100.0
    me_mac = (dist_estatica / c_mac) * 100.0

    # 4. Relatório no Terminal
    print("\n" + "="*68)
    print(f"   RELATÓRIO DO TÚNEL DE VENTO VIRTUAL MUJOCO (V = {v_vento} m/s)")
    print("="*68)
    print(f"Massa Real da Aeronave  : {massa_aeronave*1000:.2f} g ({peso_N:.3f} N)")
    print(f"Corda Média Geométrica  : {c_smg*100:.2f} cm (CMG - Cai et al.)")
    print(f"Corda Média Aerodinâmica: {c_mac*100:.2f} cm (CMA - Elipse 8/(3*pi)*c0)")
    print("-"*68)
    print(f"Posição do Centro da Asa (x_asa)      : {x_asa*100:+6.2f} cm")
    print(f"Posição do CG (x_CG)                  : {x_cg*100:+6.2f} cm")
    print(f"Ponto Neutro Asa+Fuselagem (sem cauda): {x_np_notail*100:+6.2f} cm")
    print(f"Ponto Neutro Aeronave Completa (x_NP) : {x_np_full*100:+6.2f} cm")
    print(f"Reserva de Estabilidade (x_CG - x_NP) : {dist_estatica*100:+6.2f} cm")
    print("-"*68)
    print(f"MARGEM ESTÁTICA (base CMG = 17.00 cm) : {me_smg:+6.2f} %")
    print(f"MARGEM ESTÁTICA (base CMA = 19.34 cm) : {me_mac:+6.2f} %")
    print("="*68)

    # 5. Plotagem Gráfica
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        f"Análise Aerodinâmica e de Estabilidade Estática no MuJoCo "
        f"(V = {v_vento} m/s | Massa = {massa_aeronave*1000:.1f} g)",
        fontsize=12, fontweight='bold'
    )

    # Gráfico 1: Sustentação e Arrasto vs Alpha
    axes[0].plot(alphas_deg, L_full, 'b-', lw=2, label='Sustentação (L)')
    axes[0].plot(alphas_deg, D_full, 'r--', lw=2, label='Arrasto (D)')
    axes[0].axhline(peso_N, color='g', linestyle=':', lw=2, label=f'Peso ({peso_N:.2f} N)')
    axes[0].axhline(0, color='k', lw=0.5)
    axes[0].set_xlabel("Ângulo de Ataque α (graus)")
    axes[0].set_ylabel("Força (N)")
    axes[0].set_title("Sustentação e Arrasto vs. α")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend()

    # Gráfico 2: Momento de Arfagem no CG vs Alpha
    axes[1].plot(alphas_deg, My_full, 'purple', lw=2, label='Aeronave Completa')
    axes[1].plot(alphas_deg, My_notail, 'orange', linestyle='--', lw=2, label='Sem Cauda (Asa+Fuselagem)')
    axes[1].axhline(0, color='k', lw=0.8)
    axes[1].set_xlabel("Ângulo de Ataque α (graus)")
    axes[1].set_ylabel("Momento no CG M_y,CG (N·m) [Cabrar +]")
    axes[1].set_title("Estabilidade Longitudinal no CG (dM_CG/dα)")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend()

    # Gráfico 3: Momento no CG vs Força Normal (Determinação do Ponto Neutro)
    axes[2].plot(Fz_full, My_full, 'purple', lw=2, label=f'Completa (x_NP = {x_np_full*100:+.1f} cm)')
    axes[2].plot(Fz_notail, My_notail, 'orange', linestyle='--', lw=2, label=f'Sem Cauda (x_NP = {x_np_notail*100:+.1f} cm)')
    axes[2].axhline(0, color='k', lw=0.8)
    axes[2].axvline(0, color='k', lw=0.8)
    axes[2].set_xlabel("Força Normal F_z (N)")
    axes[2].set_ylabel("Momento no CG M_y,CG (N·m)")
    axes[2].set_title(f"ME: {me_smg:+.1f}% CMG | {me_mac:+.1f}% CMA")
    axes[2].grid(True, alpha=0.4)
    axes[2].legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    executar_tunel_de_vento(v_vento=3.8)