import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider, Button


class TelemetriaOrnitos:
    """Coleta dados a 500Hz no MuJoCo e registra ações e recompensas a 50Hz da IA."""

    R_MAX_PASSO = 0.80  # Teto teórico de _compute_reward: 0.5 (pos) + 0.1 (omega) + 0.2 (att)

    def __init__(self, env):
        self.env = env.unwrapped
        self.reset_logs()

        # Parâmetros de Datasheet (7.4V) para [q1_flap_L, q2_pitch_L, q3_flap_R, q4_pitch_R, q5_tail]
        # SDS6302 nos Flaps (q1, q3) | SDS1601 nos Pitches e Cauda (q2, q4, q5)
        self.v_nominal = 7.4
        self.tau_stall = np.array([2.943, 0.687, 2.943, 0.687, 0.687])                   # N.m
        self.omega_noload = np.deg2rad(np.array([545.45, 750.0, 545.45, 750.0, 750.0]))   # rad/s
        self.i_stall = np.array([4.80, 1.40, 4.80, 1.40, 1.40])                          # Amperes
        self.i_idle = np.array([0.01, 0.01, 0.01, 0.01, 0.01])                           # Corrente em repouso (A)

    def reset_logs(self):
        self.time = []
        self.ep_steps = []         # Número do passo da IA (50Hz) para identificar instantes de decisão
        self.action_ia_rad = []    # Comando alvo da IA (50Hz) em rad
        self.qpos_real_rad = []    # Posição real da junta a 500Hz (qpos[7:12]) em rad
        self.qvel_real_rads = []   # Velocidade angular real a 500Hz (qvel[6:11]) em rad/s
        self.torque_nm = []        # Torque real aplicado pelo atuador a 500Hz (actuator_force) em N.m

        # Logs de pontuação por passo da IA (50Hz)
        self.reward_time = []
        self.reward_step = []
        self._ultimo_ep_step_reward = -1

    def registrar_recompensa(self, reward: float, tempo: float = None):
        """Registra a pontuação instantânea de um passo de 50Hz da IA."""
        t_atual = float(self.env.data.time) if tempo is None else float(tempo)
        ep_atual = int(self.env.ep_step)
        if ep_atual == self._ultimo_ep_step_reward and len(self.reward_step) > 0:
            self.reward_step[-1] = float(reward)
            self.reward_time[-1] = t_atual
        else:
            self.reward_time.append(t_atual)
            self.reward_step.append(float(reward))
            self._ultimo_ep_step_reward = ep_atual

    def registrar_passo(self):
        """Lê o estado instantâneo diretamente do MuJoCo (chamado a 500Hz)."""
        d = self.env.data

        if hasattr(self.env, "semiamplitude_rad"):
            meia_amp_rad = self.env.semiamplitude_rad
        elif hasattr(self.env, "amplitude_rad"):
            meia_amp_rad = self.env.amplitude_rad / 2.0
        else:
            meia_amp_rad = np.deg2rad(
                self.env.model.actuator_ctrlrange[:, 1] - self.env.model.actuator_ctrlrange[:, 0]
            ) / 2.0

        ep_atual = int(self.env.ep_step)
        self.time.append(d.time)
        self.ep_steps.append(ep_atual)
        self.action_ia_rad.append(np.copy(self.env.my_policy_action * meia_amp_rad))
        self.qpos_real_rad.append(np.copy(d.qpos[7:12]))
        self.qvel_real_rads.append(np.copy(d.qvel[6:11]))
        self.torque_nm.append(np.copy(d.actuator_force[:5]))

        # Fallback automático: calcula a recompensa instantânea a cada novo passo de 50Hz
        if ep_atual != self._ultimo_ep_step_reward and hasattr(self.env, "_compute_reward"):
            try:
                r_inst = float(self.env._compute_reward(self.env.my_policy_action))
                self.registrar_recompensa(r_inst, tempo=d.time)
            except Exception:
                pass

    def processar_dados_eletricos(self):
        """Converte o histórico mecânico de 500Hz em Tensão (V) e Corrente (A) reais do motor CC."""
        tau_act = np.array(self.torque_nm)        # d.actuator_force = tau_stall * (V / V_nom)
        omega = np.array(self.qvel_real_rads)     # Velocidade angular real (rad/s)
        b_juntas = self.env.model.dof_damping[6:11]

        # 1. Tensão aplicada pela Ponte H (já limitada em ±7.4V pela saturação do XML)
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
    qpos = np.array(telemetria.qpos_real_rad)
    torque_arr = np.array(telemetria.torque_nm)

    tensao, corrente, corrente_ubec = telemetria.processar_dados_eletricos()

    # Identifica apenas os índices onde a IA atualizou a ação (1ª amostra de cada ep_step -> 50Hz)
    mask_50hz_global = np.concatenate(([True], ep_steps[1:] != ep_steps[:-1]))

    t_min, t_max = float(t[0]), float(t[-1])
    span_total = max(0.05, t_max - t_min)
    duracao_inicial = min(max(0.2, float(janela_s)), span_total)

    modos_disponiveis = ("action_4_actual", "voltage_and_current", "reward_analysis")
    estado_ui = {
        "modo": flag if flag in modos_disponiveis else "action_4_actual",
        "lado": "Asa Direita (q3, q4, q5)",
        "unidade_ang": "Radianos (rad)",
        "duracao_janela": duracao_inicial,
        "t_inicio": max(t_min, min(1.0, t_max - duracao_inicial)),
        "atualizando_sliders": False,
    }

    fig = plt.figure(figsize=(14.5, 8.2))
    fig.canvas.manager.set_window_title("Telemetria Multi-Taxa (50Hz IA / 500Hz Física) - Ornitóptero UnB")

    ax1 = plt.axes([0.27, 0.59, 0.70, 0.34])
    ax2 = plt.axes([0.27, 0.13, 0.70, 0.34])

    # --- WIDGETS INTERATIVOS NA LATERAL ESQUERDA ---
    ax_modo = plt.axes([0.02, 0.71, 0.17, 0.18], facecolor="#f4f4f4")
    ax_modo.set_title("Modo de Gráfico (Flag)", fontsize=9, fontweight="bold")
    radio_modo = RadioButtons(
        ax_modo,
        modos_disponiveis,
        active=modos_disponiveis.index(estado_ui["modo"]),
    )

    ax_lado = plt.axes([0.02, 0.51, 0.17, 0.15], facecolor="#f4f4f4")
    ax_lado.set_title("Conjunto de Servos", fontsize=9, fontweight="bold")
    radio_lado = RadioButtons(
        ax_lado,
        ("Asa Direita (q3, q4, q5)", "Asa Esquerda (q1, q2, q5)"),
        active=0,
    )

    ax_unid = plt.axes([0.02, 0.35, 0.17, 0.11], facecolor="#f4f4f4")
    ax_unid.set_title("Unidade Angular", fontsize=9, fontweight="bold")
    radio_unid = RadioButtons(ax_unid, ("Radianos (rad)", "Graus (°)"), active=0)

    # Controle dinâmico da largura da janela temporal (Δt)
    janela_min = min(0.20, span_total)
    ax_janela = plt.axes([0.02, 0.22, 0.17, 0.032], facecolor="#eef3f8")
    ax_janela.set_title("Largura da Janela Δt (s)", fontsize=9, fontweight="bold")
    slider_janela = Slider(
        ax_janela,
        "",
        janela_min,
        span_total,
        valinit=duracao_inicial,
        valstep=0.05 if span_total > 0.5 else 0.01,
    )

    ax_btn_full = plt.axes([0.02, 0.145, 0.17, 0.042])
    btn_full = Button(ax_btn_full, "Episódio Completo", color="#e8eef5", hovercolor="#cfe0f5")

    # Slider inferior de posição inicial t0
    ax_slider = plt.axes([0.27, 0.035, 0.54, 0.03])
    slider_t = Slider(
        ax_slider,
        "Início (s) ",
        t_min,
        max(t_min + 0.001, t_max - duracao_inicial),
        valinit=estado_ui["t_inicio"],
        valstep=0.02,
    )

    ax_btn_save = plt.axes([0.85, 0.028, 0.12, 0.045])
    btn_save = Button(ax_btn_save, "Salvar PNG/PDF", color="#d9ead3", hovercolor="#b6d7a8")

    def atualizar_graficos(_=None):
        if estado_ui["atualizando_sliders"]:
            return

        ax1.clear()
        ax2.clear()

        duracao = estado_ui["duracao_janela"]
        t0 = slider_t.val
        t1 = min(t_max, t0 + duracao)

        # Máscara de 500Hz (física contínua, torque, tensão e corrente)
        mask_500 = (t >= t0) & (t <= t1)
        t_500 = t[mask_500]

        # Máscara de 50Hz (vértices de decisão da IA)
        mask_50 = mask_500 & mask_50hz_global
        t_50 = t[mask_50]

        if "Direita" in estado_ui["lado"]:
            idx_flap, idx_pitch, idx_tail = 2, 3, 4
            nomes = ["Flap Dir (q3 - SDS6302)", "Pitch Dir (q4 - SDS1601)", "Cauda (q5 - SDS1601)"]
        else:
            idx_flap, idx_pitch, idx_tail = 0, 1, 4
            nomes = ["Flap Esq (q1 - SDS6302)", "Pitch Esq (q2 - SDS1601)", "Cauda (q5 - SDS1601)"]

        cores = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        indices = [idx_flap, idx_pitch, idx_tail]

        # =====================================================================
        # MODO 1: "action_4_actual" (Rastreamento Angular Direto + Torque)
        # =====================================================================
        if estado_ui["modo"] == "action_4_actual":
            fator = 1.0 if "rad" in estado_ui["unidade_ang"] else (180.0 / np.pi)
            unid_str = "rad" if fator == 1.0 else "graus (°)"
            labels_fig4 = ["Wing Flap Angle", "Wing Pitch Angle", "Tail Angle"]

            for idx, cor, lbl in zip(indices, cores, labels_fig4):
                ax1.plot(t_50, act_ia[mask_50, idx] * fator, linestyle="--", color=cor, alpha=0.65, lw=1.7)
                ax1.plot(t_500, qpos[mask_500, idx] * fator, linestyle="-", color=cor, lw=2.2, label=lbl)

            ax1.set_title(
                f"Rastreamento Angular — {estado_ui['lado']} (Tracejado: Cmd IA 50Hz | Contínuo: Junta 500Hz)",
                fontsize=10.5,
                fontweight="bold",
            )
            ax1.set_ylabel(f"Joint Angle ({unid_str})")
            ax1.set_xlim(t0, max(t0 + 1e-4, t1))
            ax1.grid(True, alpha=0.4)
            ax1.legend(loc="upper right", ncol=3)

            for idx, cor, lbl in zip(indices, cores, nomes):
                ax2.plot(t_500, torque_arr[mask_500, idx], color=cor, lw=1.8, label=f"Torque {lbl}")

            ax2.axhline(0, color="k", lw=0.6)
            ax2.set_title(
                "Torque Mecânico Exigido nos Atuadores a 500Hz (data.actuator_force)",
                fontsize=10,
                fontweight="bold",
            )
            ax2.set_ylabel("Torque (N·m)")
            ax2.set_xlabel("Time (s)")
            ax2.set_xlim(t0, max(t0 + 1e-4, t1))
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper right", ncol=3, fontsize=8.5)

        # =====================================================================
        # MODO 2: "voltage_and_current"
        # =====================================================================
        elif estado_ui["modo"] == "voltage_and_current":
            for idx, cor, lbl in zip(indices, cores, nomes):
                ax1.plot(t_500, tensao[mask_500, idx], color=cor, lw=2.0, label=lbl)

            ax1.axhline(7.4, color="r", linestyle="--", lw=1.2, alpha=0.7, label="(+7.4V)")
            ax1.axhline(-7.4, color="r", linestyle="--", lw=1.2, alpha=0.7, label="(-7.4V)")
            ax1.axhline(0.0, color="k", lw=0.5)
            ax1.set_title(
                f"Tensão Elétrica Exigida nos Terminais do Motor CC (500Hz) — {estado_ui['lado']}",
                fontsize=10.5,
                fontweight="bold",
            )
            ax1.set_ylabel("Tensão Exigida (V)")
            ax1.set_xlim(t0, max(t0 + 1e-4, t1))
            ax1.grid(True, alpha=0.4)
            ax1.legend(loc="upper right", ncol=3, fontsize=8.5)

            for idx, cor, lbl in zip(indices, cores, nomes):
                ax2.plot(t_500, corrente[mask_500, idx], color=cor, lw=1.8, label=lbl)

            i_ubec_win = corrente_ubec[mask_500]
            i_media = float(np.mean(i_ubec_win)) if len(i_ubec_win) > 0 else 0.0
            i_max = float(np.max(i_ubec_win)) if len(i_ubec_win) > 0 else 0.0

            ax2.plot(
                t_500,
                i_ubec_win,
                color="black",
                linestyle=":",
                lw=2.0,
                label=f"Soma Total 5 Servos (Máx: {i_max:.3f} A)",
            )
            ax2.axhline(
                i_media,
                color="green",
                linestyle="--",
                lw=1.8,
                label=f"Corrente Média ({i_media:.3f} A)",
            )
            ax2.set_title(
                "Corrente Elétrica Exigida pelos Servos e Dreno Total na Bateria (500Hz)",
                fontsize=10,
                fontweight="bold",
            )
            ax2.set_ylabel("Corrente (A)")
            ax2.set_xlabel("Time (s)")
            ax2.set_xlim(t0, max(t0 + 1e-4, t1))
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper right", ncol=2, fontsize=8.5)

        # =====================================================================
        # MODO 3: "reward_analysis" (ax1 responsivo ao slider | ax2 global robusto)
        # =====================================================================
        elif estado_ui["modo"] == "reward_analysis":
            r_vals = np.array(telemetria.reward_step, dtype=np.float64)
            t_rew = np.array(telemetria.reward_time, dtype=np.float64)

            if len(r_vals) < 2:
                ax1.text(
                    0.5,
                    0.5,
                    "Sem dados de recompensa registrados neste voo.",
                    ha="center",
                    va="center",
                    transform=ax1.transAxes,
                )
                fig.canvas.draw_idle()
                return

            r_max_teo = telemetria.R_MAX_PASSO  # 0.80 por passo

            # Estatísticas não paramétricas globais do episódio (Agarwal et al., NeurIPS 2021)
            q25, mediana, q75 = np.percentile(r_vals, [25.0, 50.0, 75.0])
            p05 = float(np.percentile(r_vals, 5.0))
            r_min_obs = float(np.min(r_vals))
            r_max_obs = float(np.max(r_vals))
            mask_iqr = (r_vals >= q25) & (r_vals <= q75)
            iqm = float(np.mean(r_vals[mask_iqr])) if np.any(mask_iqr) else float(mediana)

            soma_real = float(np.sum(r_vals))
            soma_max_teo = float(len(r_vals) * r_max_teo)
            aproveitamento_ep = 100.0 * (soma_real / max(soma_max_teo, 1e-9))

            # --- Gráfico Superior (ax1): Responsivo ao slider [t0, t1] ---
            mask_rew = (t_rew >= t0) & (t_rew <= t1)
            if not np.any(mask_rew):
                idx_prox = int(np.argmin(np.abs(t_rew - t0)))
                mask_rew[idx_prox] = True

            t_rew_win = t_rew[mask_rew]
            r_vals_win = r_vals[mask_rew]
            media_win = float(np.mean(r_vals_win))
            aprov_win = 100.0 * (media_win / r_max_teo)

            ax1.axhline(
                r_max_teo,
                color="#d62728",
                linestyle="--",
                lw=1.8,
                label=f"Teto Teórico ({r_max_teo:.2f}/passo)",
            )
            ax1.plot(
                t_rew_win,
                r_vals_win,
                color="#1f77b4",
                lw=1.8,
                label="Pontuação Momentânea R(t)",
            )
            ax1.axhline(
                media_win,
                color="#2ca02c",
                linestyle="-.",
                lw=1.6,
                label=f"Média na Janela = {media_win:.4f} ({aprov_win:.1f}%)",
            )
            ax1.axhspan(
                q25,
                q75,
                color="#ff7f0e",
                alpha=0.10,
                label=f"IQR Global [{q25:.3f} – {q75:.3f}]",
            )

            ax1.set_title(
                f"Janela [{t0:.2f}s – {t1:.2f}s] (Aprov. Janela: {aprov_win:.1f}%) | "
                f"Episódio Total: {soma_real:.1f}/{soma_max_teo:.1f} pts ({aproveitamento_ep:.1f}%)",
                fontsize=10.2,
                fontweight="bold",
            )
            ax1.set_ylabel("Pontuação (50Hz)")
            ax1.set_xlabel("Tempo do Episódio (s)")
            ax1.set_xlim(t0, max(t0 + 1e-4, t1))
            ax1.set_ylim(min(0.0, float(np.min(r_vals_win)) - 0.05), r_max_teo + 0.08)
            ax1.grid(True, alpha=0.4)
            ax1.legend(loc="lower right", ncol=2, fontsize=8.3)

            # --- Gráfico Inferior (ax2): Histograma Global Não Paramétrico (fixo no episódio) ---
            n_bins = min(35, max(10, int(np.sqrt(len(r_vals)))))
            ax2.hist(
                r_vals,
                bins=n_bins,
                density=True,
                color="#4c78a8",
                alpha=0.65,
                edgecolor="white",
                label=f"Distribuição no Episódio (N={len(r_vals)} passos)",
            )

            ax2.axvspan(
                q25,
                q75,
                color="#ff7f0e",
                alpha=0.18,
                label=f"IQR 50% Central [{q25:.4f} – {q75:.4f}]",
            )
            ax2.axvline(mediana, color="#2ca02c", lw=2.2, label=f"Mediana (Q50) = {mediana:.4f}")
            ax2.axvline(iqm, color="#ff7f0e", linestyle="-.", lw=2.0, label=f"IQM = {iqm:.4f}")
            ax2.axvline(p05, color="#8c564b", linestyle=":", lw=1.8, label=f"Percentil 5% (P5) = {p05:.4f}")
            ax2.axvline(r_min_obs, color="#7f7f7f", linestyle=":", lw=1.4, label=f"Mín = {r_min_obs:.4f}")
            ax2.axvline(r_max_teo, color="#d62728", linestyle="--", lw=1.8, label=f"Teto = {r_max_teo:.2f}")

            ax2.set_title(
                f"Distribuição Global de Pontuações — Mediana: {mediana:.4f} | IQM: {iqm:.4f} | "
                f"IQR: {q75 - q25:.4f} | Máx Obs: {r_max_obs:.4f}",
                fontsize=9.8,
                fontweight="bold",
            )
            ax2.set_xlabel("Pontuação Instantânea R(t)")
            ax2.set_ylabel("Densidade")
            ax2.set_xlim(min(r_min_obs - 0.02, p05 - 0.02), r_max_teo + 0.02)
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper left", ncol=2, fontsize=8.0)

        fig.canvas.draw_idle()

    def on_janela_change(val):
        estado_ui["atualizando_sliders"] = True
        try:
            nova_janela = float(val)
            estado_ui["duracao_janela"] = nova_janela
            novo_max_t0 = max(t_min + 0.001, t_max - nova_janela)
            slider_t.valmax = novo_max_t0
            slider_t.ax.set_xlim(t_min, novo_max_t0)
            if slider_t.val > novo_max_t0:
                slider_t.set_val(novo_max_t0)
        finally:
            estado_ui["atualizando_sliders"] = False
        atualizar_graficos()

    def on_full_episode_clicked(_event):
        slider_t.set_val(t_min)
        slider_janela.set_val(span_total)

    def on_modo_change(label):
        estado_ui["modo"] = label
        atualizar_graficos()

    def on_lado_change(label):
        estado_ui["lado"] = label
        atualizar_graficos()

    def on_unid_change(label):
        estado_ui["unidade_ang"] = label
        atualizar_graficos()

    def on_save_clicked(_event):
        nome_base = f"grafico_{estado_ui['modo']}_t{slider_t.val:.1f}s_dt{estado_ui['duracao_janela']:.1f}s"
        fig.savefig(f"{nome_base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{nome_base}.pdf", bbox_inches="tight")
        print(f"[SALVO] Figuras exportadas como '{nome_base}.png' e '{nome_base}.pdf'!")

    radio_modo.on_clicked(on_modo_change)
    radio_lado.on_clicked(on_lado_change)
    radio_unid.on_clicked(on_unid_change)
    slider_janela.on_changed(on_janela_change)
    btn_full.on_clicked(on_full_episode_clicked)
    slider_t.on_changed(atualizar_graficos)
    btn_save.on_clicked(on_save_clicked)

    atualizar_graficos()
    plt.show()


def teste_t_welch_episodios(retornos_a, retornos_b, nome_a="Nominal", nome_b="Com Ruído e Vento", alfa=0.05):
    """
    Executa o Teste t de Welch (variâncias desiguais) sobre os retornos médios de episódios
    independentes (Colas et al., 2018) e imprime a tabela estatística para o TCC1.
    """
    a = np.asarray(retornos_a, dtype=np.float64)
    b = np.asarray(retornos_b, dtype=np.float64)
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        raise ValueError("São necessários pelo menos 2 episódios independentes em cada grupo.")

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))

    se = np.sqrt((var_a / n_a) + (var_b / n_b))
    t_stat = float((mean_a - mean_b) / max(se, 1e-12))

    # Graus de liberdade de Welch-Satterthwaite
    num = ((var_a / n_a) + (var_b / n_b)) ** 2
    den = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
    df = float(num / max(den, 1e-12))

    try:
        from scipy import stats
        p_valor = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    except ImportError:
        p_valor = float("nan")

    print(f"\n=== TESTE t DE WELCH ({nome_a} vs. {nome_b}) ===")
    print(f"  {nome_a:20s}: N={n_a} | Média={mean_a:.4f} | DP={np.sqrt(var_a):.4f}")
    print(f"  {nome_b:20s}: N={n_b} | Média={mean_b:.4f} | DP={np.sqrt(var_b):.4f}")
    print(f"  Estatística t = {t_stat:.4f} | gl (Welch) = {df:.2f} | p-valor = {p_valor:.4e}")
    if not np.isnan(p_valor):
        conclusao = "Diferença estatisticamente significativa" if p_valor < alfa else "Sem diferença significativa (generalização mantida)"
        print(f"  Conclusão (α={alfa}): {conclusao}")

    return {"t": t_stat, "df": df, "p_valor": p_valor, "media_a": mean_a, "media_b": mean_b}