import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider, Button

class TelemetriaOrnitos:
    """Coleta dados a 500Hz no MuJoCo e identifica os instantes exatos de 50Hz da IA."""
    def __init__(self, env):
        self.env = env.unwrapped
        self.reset_logs()

        # Parâmetros de Datasheet (6.0V) para [q1_flap_L, q2_pitch_L, q3_flap_R, q4_pitch_R, q5_tail]
        # MG995 nos Flaps (q1, q3) | MG90S nos Pitches e Cauda (q2, q4, q5)
        self.v_nominal = 6.0
        self.tau_stall = np.array([1.472, 0.216, 1.472, 0.216, 0.216])                   # N.m
        self.omega_noload = np.deg2rad(np.array([461.54, 750.0, 461.54, 750.0, 750.0]))   # rad/s
        self.i_stall = np.array([2.50, 1.20, 2.50, 1.20, 1.20])                          # Amperes (6V)
        self.i_idle = np.array([0.01, 0.01, 0.01, 0.01, 0.01])                           # Corrente em repouso (A)

    def reset_logs(self):
        self.time = []
        self.ep_steps = []        # Guarda o número do passo da IA (50Hz) para filtrar o ZOH
        self.action_ia_rad = []   # Comando da IA após rate-limiter (pré-LPF) em rad
        self.ctrl_lpf_rad = []    # Comando após filtro passa-baixa a 500Hz (enviado ao PD) em rad
        self.qpos_real_rad = []   # Posição real da junta a 500Hz (qpos[7:12]) em rad
        self.qvel_real_rads = []  # Velocidade angular real a 500Hz (qvel[6:11]) em rad/s
        self.torque_nm = []       # Torque real aplicado pelo atuador a 500Hz (actuator_force) em N.m

    def registrar_passo(self):
        """Lê o estado instantâneo diretamente do MuJoCo (chamado a 500Hz)."""
        d = self.env.data
        
        if hasattr(self.env, 'amplitude_rad'):
            meia_amp_rad = self.env.amplitude_rad / 2.0
        else:
            meia_amp_rad = np.deg2rad(self.env.model.actuator_ctrlrange[:, 1] - self.env.model.actuator_ctrlrange[:, 0]) / 2.0

        self.time.append(d.time)
        self.ep_steps.append(self.env.ep_step)
        self.action_ia_rad.append(np.copy(self.env.last_policy_action * meia_amp_rad))
        self.ctrl_lpf_rad.append(np.copy(d.ctrl[:5]))
        self.qpos_real_rad.append(np.copy(d.qpos[7:12]))
        self.qvel_real_rads.append(np.copy(d.qvel[6:11]))
        self.torque_nm.append(np.copy(d.actuator_force[:5]))

    def processar_dados_eletricos(self):
        """Converte o histórico mecânico de 500Hz em Tensão (V) e Corrente (A) reais do motor CC."""
        tau_act = np.array(self.torque_nm)        # d.actuator_force = tau_stall * (V / V_nom)
        omega = np.array(self.qvel_real_rads)     # Velocidade angular real (rad/s)
        b_juntas = self.env.model.dof_damping[6:11]

        # 1. Tensão aplicada pela Ponte H (já limitada em ±6.0V pela saturação do XML)
        frac_tensao = tau_act / self.tau_stall
        tensao_aplicada = self.v_nominal * frac_tensao

        # 2. Torque líquido no eixo (descontando a FCEM modelada pelo damping da junta)
        tau_eixo = tau_act - (b_juntas * omega)
        frac_corrente = np.abs(tau_eixo) / self.tau_stall

        # 3. Corrente de armadura estimada e dreno total no barramento do UBEC
        corrente_motor = self.i_idle + (self.i_stall - self.i_idle) * frac_corrente
        corrente_total_ubec = np.sum(corrente_motor, axis=1)

        return tensao_aplicada, corrente_motor, corrente_total_ubec


def handle_flight_plots(telemetria: TelemetriaOrnitos, flag="action_4_actual", janela_s=1.0):
    if len(telemetria.time) < 2:
        print("[AVISO] Dados insuficientes para plotagem.")
        return

    t = np.array(telemetria.time)
    ep_steps = np.array(telemetria.ep_steps)
    act_ia = np.array(telemetria.action_ia_rad)
    ctrl_lpf = np.array(telemetria.ctrl_lpf_rad)
    qpos = np.array(telemetria.qpos_real_rad)
    torque_arr = np.array(telemetria.torque_nm)

    tensao, corrente, corrente_ubec = telemetria.processar_dados_eletricos()

    # print(f"Corrente máxima UBEC {max(corrente_ubec)}")
    # print(f"Corrente média UBEC {sum(corrente_ubec)/len(corrente_ubec)}")

    # Identifica apenas os índices onde a IA atualizou a ação (1ª amostra de cada ep_step -> 50Hz)
    # Isso elimina os degraus horizontais do ZOH e traça a reta na frequência da IA!
    mask_50hz_global = np.concatenate(([True], ep_steps[1:] != ep_steps[:-1]))

    t_min, t_max = t[0], t[-1]
    duracao_janela = min(janela_s, t_max - t_min)

    estado_ui = {
        "modo": flag if flag in ["action_4_actual", "voltage_and_current"] else "action_4_actual",
        "lado": "Asa Direita (q3, q4, q5)",
        "referencia_cmd": "Ação IA 50Hz (Linear)",
        "unidade_ang": "Radianos (rad)",
        "t_inicio": max(t_min, min(1.0, t_max - duracao_janela))
    }

    fig = plt.figure(figsize=(14, 7.5))
    fig.canvas.manager.set_window_title("Telemetria Multi-Taxa (50Hz IA / 500Hz Física) - Ornitóptero UnB")

    ax1 = plt.axes([0.25, 0.56, 0.71, 0.36])
    ax2 = plt.axes([0.25, 0.14, 0.71, 0.35], sharex=ax1)

    # --- WIDGETS INTERATIVOS NA LATERAL ESQUERDA ---
    ax_modo = plt.axes([0.02, 0.73, 0.18, 0.15], facecolor="#f4f4f4")
    ax_modo.set_title("Modo de Gráfico (Flag)", fontsize=9, fontweight="bold")
    radio_modo = RadioButtons(ax_modo, ("action_4_actual", "voltage_and_current"),
                              active=0 if estado_ui["modo"] == "action_4_actual" else 1)

    ax_lado = plt.axes([0.02, 0.52, 0.18, 0.15], facecolor="#f4f4f4")
    ax_lado.set_title("Conjunto de Servos", fontsize=9, fontweight="bold")
    radio_lado = RadioButtons(ax_lado, ("Asa Direita (q3, q4, q5)", "Asa Esquerda (q1, q2, q5)"), active=0)

    ax_ref = plt.axes([0.02, 0.30, 0.18, 0.16], facecolor="#f4f4f4")
    ax_ref.set_title("Linha Tracejada (Cmd)", fontsize=9, fontweight="bold")
    radio_ref = RadioButtons(ax_ref, (
        "Ação IA 50Hz (Linear)",
        "Alvo LPF 500Hz (7Hz)"
    ), active=0)

    ax_unid = plt.axes([0.02, 0.14, 0.18, 0.11], facecolor="#f4f4f4")
    ax_unid.set_title("Unidade Angular", fontsize=9, fontweight="bold")
    radio_unid = RadioButtons(ax_unid, ("Radianos (rad)", "Graus (°)"), active=0)

    ax_slider = plt.axes([0.25, 0.04, 0.55, 0.03])
    slider_t = Slider(ax_slider, "Início (s) ", t_min, max(t_min + 0.01, t_max - duracao_janela),
                      valinit=estado_ui["t_inicio"], valstep=0.02)

    ax_btn_save = plt.axes([0.84, 0.03, 0.12, 0.045])
    btn_save = Button(ax_btn_save, "Salvar PNG/PDF", color="#d9ead3", hovercolor="#b6d7a8")

    def atualizar_graficos(_=None):
        ax1.clear()
        ax2.clear()

        t0 = slider_t.val
        t1 = t0 + duracao_janela
        
        # Máscara de 500Hz (para física contínua, filtro LPF, torque, tensão e corrente)
        mask_500 = (t >= t0) & (t <= t1)
        t_500 = t[mask_500]

        # Máscara de 50Hz (apenas os vértices de decisão da IA, igual à linha roxa)
        mask_50 = mask_500 & mask_50hz_global
        t_50 = t[mask_50]

        if "Direita" in estado_ui["lado"]:
            idx_flap, idx_pitch, idx_tail = 2, 3, 4
            nomes = ["Flap Dir (q3 - MG995)", "Pitch Dir (q4 - MG90S)", "Cauda (q5 - MG90S)"]
        else:
            idx_flap, idx_pitch, idx_tail = 0, 1, 4
            nomes = ["Flap Esq (q1 - MG995)", "Pitch Esq (q2 - MG90S)", "Cauda (q5 - MG90S)"]

        cores = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        indices = [idx_flap, idx_pitch, idx_tail]

        # =====================================================================
        # MODO 1: "action_4_actual"
        # =====================================================================
        if estado_ui["modo"] == "action_4_actual":
            fator = 1.0 if "rad" in estado_ui["unidade_ang"] else (180.0 / np.pi)
            unid_str = "rad" if fator == 1.0 else "graus (°)"
            labels_fig4 = ["Wing Flap Angle", "Wing Pitch Angle", "Tail Angle"]

            for idx, cor, lbl in zip(indices, cores, labels_fig4):
                # 1. Plota a linha tracejada de comando conforme a seleção do usuário:
                if estado_ui["referencia_cmd"] == "Ação IA 50Hz (Linear)":
                    # Plota na frequência nativa de 50Hz da IA (sem os degraus ZOH)
                    ax1.plot(t_50, act_ia[mask_50, idx] * fator, linestyle="--", color=cor, alpha=0.6, lw=1.8)
                elif estado_ui["referencia_cmd"] == "Alvo LPF 500Hz (7Hz)":
                    # Plota a saída do filtro passa-baixa a 500Hz
                    ax1.plot(t_500, ctrl_lpf[mask_500, idx] * fator, linestyle="--", color=cor, alpha=0.6, lw=1.8)

                # 2. Plota a posição real da junta sempre em alta resolução (500Hz)
                ax1.plot(t_500, qpos[mask_500, idx] * fator, linestyle="-", color=cor, lw=2.2, label=lbl)

            ax1.set_title(f"Rastreamento Angular — {estado_ui['lado']} | Cmd: {estado_ui['referencia_cmd']}",
                          fontsize=11, fontweight="bold")
            ax1.set_ylabel(f"Joint Angle ({unid_str})")
            ax1.grid(True, alpha=0.4)
            ax1.legend(loc="upper right", ncol=3)

            # Gráfico inferior (ax2): Torque mecânico a 500Hz
            for idx, cor, lbl in zip(indices, cores, nomes):
                ax2.plot(t_500, torque_arr[mask_500, idx], color=cor, lw=1.8, label=f"Torque {lbl}")

            ax2.axhline(0, color="k", lw=0.6)
            ax2.set_title("Torque Mecânico Exigido nos Atuadores a 500Hz (data.actuator_force)",
                          fontsize=10, fontweight="bold")
            ax2.set_ylabel("Torque (N·m)")
            ax2.set_xlabel("Time (s)")
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper right", ncol=3, fontsize=8.5)

        # =====================================================================
        # MODO 2: "voltage_and_current"
        # =====================================================================
        elif estado_ui["modo"] == "voltage_and_current":
            for idx, cor, lbl in zip(indices, cores, nomes):
                ax1.plot(t_500, tensao[mask_500, idx], color=cor, lw=2.0, label=lbl)

            ax1.axhline(6.0, color="r", linestyle="--", lw=1.2, alpha=0.7, label="Limite UBEC (+6.0V)")
            ax1.axhline(-6.0, color="r", linestyle="--", lw=1.2, alpha=0.7, label="Limite UBEC (-6.0V)")
            ax1.axhline(0.0, color="k", lw=0.5)
            ax1.set_title(f"Tensão Elétrica Exigida nos Terminais do Motor CC (500Hz) — {estado_ui['lado']}",
                          fontsize=11, fontweight="bold")
            ax1.set_ylabel("Tensão Exigida (V)")
            ax1.grid(True, alpha=0.4)
            ax1.legend(loc="upper right", ncol=3, fontsize=8.5)

            for idx, cor, lbl in zip(indices, cores, nomes):
                ax2.plot(t_500, corrente[mask_500, idx], color=cor, lw=1.8, label=lbl)

            ax2.plot(t_500, corrente_ubec[mask_500], color="black", linestyle=":", lw=2.0,
                     label="Soma Total (5 Servos no UBEC)")
            ax2.set_title("Corrente Elétrica Exigida pelos Servos e Dreno Total no UBEC (500Hz)",
                          fontsize=10, fontweight="bold")
            ax2.set_ylabel("Corrente (A)")
            ax2.set_xlabel("Time (s)")
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper right", ncol=2, fontsize=8.5)

        ax1.set_xlim(t0, t1)
        fig.canvas.draw_idle()

    def on_modo_change(label):
        estado_ui["modo"] = label
        atualizar_graficos()

    def on_lado_change(label):
        estado_ui["lado"] = label
        atualizar_graficos()

    def on_ref_change(label):
        estado_ui["referencia_cmd"] = label
        atualizar_graficos()

    def on_unid_change(label):
        estado_ui["unidade_ang"] = label
        atualizar_graficos()

    def on_save_clicked(event):
        nome_base = f"grafico_{estado_ui['modo']}_t{slider_t.val:.1f}s"
        fig.savefig(f"{nome_base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{nome_base}.pdf", bbox_inches="tight")
        print(f"[SALVO] Figuras exportadas como '{nome_base}.png' e '{nome_base}.pdf'!")

    radio_modo.on_clicked(on_modo_change)
    radio_lado.on_clicked(on_lado_change)
    radio_ref.on_clicked(on_ref_change)
    radio_unid.on_clicked(on_unid_change)
    slider_t.on_changed(atualizar_graficos)
    btn_save.on_clicked(on_save_clicked)

    atualizar_graficos()
    plt.show()