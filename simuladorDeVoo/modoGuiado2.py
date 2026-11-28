from dataclasses import dataclass
import numpy as np
import mujoco


@dataclass
class ConfigModoGuiado:
    """Parâmetros dos modos guiados por IA (Horizonte e FPV) com cobra ancorada no nariz."""

    # Trimagem virtual (deslocamento da esfera inicial k=0 à frente e acima da aeronave):
    # Compensa a tendência natural de descida e mantém energia de batimento nas curvas.
    #   - Horizonte: "acima" = vertical global (+Z mundo); "à frente" = proa horizontal atual
    #   - FPV:       "acima" = eixo +Z local do corpo;    "à frente" = eixo +X local do nariz
    trim_frente_m: float = 0.45
    trim_cima_m: float = 0.35

    # Velocidade longitudinal (D-Pad Cima / Baixo segurado — padrão testeControleRemoto)
    vel_inicial_m_s: float = 3.8
    vel_min_m_s: float = 2.0
    vel_max_m_s: float = 5.5
    accel_lon_m_s2: float = 1.8

    # Dinâmica horizontal compartilhada (guinada da cobra a partir do ponto de trimagem)
    max_yaw_rate_deg_s: float = 35.0
    accel_yaw_deg_s2: float = 80.0

    # --- MODO HORIZONTE (referencial alinhado à gravidade) ---
    max_pitch_subida_deg: float = 15.0
    max_pitch_descida_deg: float = 15.0
    taxa_transicao_gamma_deg_s: float = 35.0
    # True  = rampa vertical reta (igual ao treino PPO) + arco curvo horizontal
    # False = cobra curva também na vertical (usando taxas abaixo)
    usar_rampa_vertical_horizonte: bool = True

    # --- MODO FPV (referencial local da aeronave — cobra 3D completa) ---
    max_pitch_rate_subida_deg_s: float = 20.0
    max_pitch_rate_descida_deg_s: float = 35.0
    accel_pitch_deg_s2: float = 90.0

    # Convenção de sentidos (idêntica ao testeControleRemoto.py):
    #   inverter_pitch=False -> puxar analógico direito para BAIXO cabra/sobe; empurrar para CIMA pica/desce
    #   inverter_yaw=True    -> empurrar analógico direito para DIREITA gira à direita (-yaw no MuJoCo)
    inverter_pitch: bool = False
    inverter_yaw: bool = True


class ModoGuiado:
    """
    Modo de Voo Guiado por IA com trajetória ("cobra") e trimagem virtual:
      - referencial="horizonte": trimagem virtual e plano horizontal alinhados à gravidade
        (autonivelamento) com rampa vertical ou curva 3D.
      - referencial="fpv": trimagem virtual e cobra 3D completa no referencial local do corpo.

    Controles (padrão testeControleRemoto.py):
      - Analógico Direito Vertical   : subir / descer (puxar para baixo cabra)
      - Analógico Direito Horizontal : curvar para esquerda / direita
      - D-Pad Vertical (Cima/Baixo)  : acelerar / reduzir velocidade das esferas
    """

    usa_ia: bool = True
    mostrar_esferas_alvo: bool = True
    mostrar_rastro: bool = True

    def __init__(
        self,
        modelo_ppo,
        referencial: str = "horizonte",
        cfg: ConfigModoGuiado = None,
    ):
        if modelo_ppo is None:
            raise ValueError("ModoGuiado requer um modelo PPO carregado (modelo_ppo).")

        ref = referencial.strip().lower()
        if ref not in ("horizonte", "fpv"):
            raise ValueError(f"referencial inválido: '{referencial}'. Use 'horizonte' ou 'fpv'.")

        self.modelo_ppo = modelo_ppo
        self.referencial = ref
        self.cfg = cfg if cfg is not None else ConfigModoGuiado()

        if self.referencial == "horizonte":
            self.nome = "GUIADO - HORIZONTE (IA)"
        else:
            self.nome = "GUIADO - FPV (IA)"

        # Conversão de limites para radianos
        self.max_yaw_rate = float(np.deg2rad(self.cfg.max_yaw_rate_deg_s))
        self.accel_yaw = float(np.deg2rad(self.cfg.accel_yaw_deg_s2))

        self.max_gamma_subida = float(np.deg2rad(self.cfg.max_pitch_subida_deg))
        self.max_gamma_descida = float(np.deg2rad(self.cfg.max_pitch_descida_deg))
        self.taxa_transicao_gamma = float(np.deg2rad(self.cfg.taxa_transicao_gamma_deg_s))

        self.max_pitch_rate_subida = float(np.deg2rad(self.cfg.max_pitch_rate_subida_deg_s))
        self.max_pitch_rate_descida = float(np.deg2rad(self.cfg.max_pitch_rate_descida_deg_s))
        self.accel_pitch = float(np.deg2rad(self.cfg.accel_pitch_deg_s2))

        self.resetar_estado()

    @staticmethod
    def _mover_com_aceleracao(atual: float, alvo: float, accel_max: float, dt: float) -> float:
        """Transição suave com aceleração angular constante (sem teletransporte de esferas)."""
        delta_max = accel_max * dt
        return float(atual + np.clip(alvo - atual, -delta_max, delta_max))

    @staticmethod
    def _quat_para_matriz(quat: np.ndarray) -> np.ndarray:
        """Constrói matriz R (corpo -> mundo) a partir do quatérnion (w, x, y, z) da IMU."""
        mat_flat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat_flat, np.ascontiguousarray(quat, dtype=np.float64))
        return mat_flat.reshape(3, 3)

    @staticmethod
    def _vetor_direcao_yaw_pitch(yaw_rad: float, pitch_rad: float) -> np.ndarray:
        """
        Primeira coluna de Rz(yaw) @ Ry(-pitch):
          - pitch_rad > 0 aponta para CIMA (+Z)
          - yaw_rad   > 0 aponta para ESQUERDA (+Y)
        """
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        return np.array([cy * cp, sy * cp, sp], dtype=np.float64)

    def resetar_estado(self):
        """Restaura velocidade nominal e zera curvaturas da cobra."""
        self.vel_cmd = float(self.cfg.vel_inicial_m_s)
        self.gamma_atual = 0.0
        self.pitch_rate_atual = 0.0
        self.yaw_rate_atual = 0.0

        self.pontos_virtuais_rel_global = [np.zeros(3, dtype=np.float64) for _ in range(31)]
        self.future_traj_local = [np.zeros(3, dtype=np.float64) for _ in range(30)]

    def ao_entrar(self, env):
        """Configura visuais e realiza transferência suave (preserva modo de câmera do L1)."""
        env.ocultar_cilindro_ideal()
        env.definir_visibilidade_esferas(self.mostrar_esferas_alvo)

        # Entra com trajetória reta na velocidade nominal para transição suave no ar
        self.gamma_atual = 0.0
        self.pitch_rate_atual = 0.0
        self.yaw_rate_atual = 0.0

        self._recalcular_trajetoria(env)
        self.atualizar_visual(env)

    def ao_sair(self, env):
        """Chamado ao trocar para outro modo de voo."""
        pass

    def processar_entrada(self, estado_gamepad, dt: float):
        """Atualiza velocidade (D-Pad) e taxas/ângulos suavizados da cobra (analógico direito)."""
        cfg = self.cfg

        # 1. Velocidade longitudinal contínua enquanto segura D-Pad Cima/Baixo
        if estado_gamepad.dpad_y != 0:
            self.vel_cmd = float(np.clip(
                self.vel_cmd + estado_gamepad.dpad_y * cfg.accel_lon_m_s2 * dt,
                cfg.vel_min_m_s,
                cfg.vel_max_m_s,
            ))

        # 2. Conversão dos eixos padronizados (dir_y > 0 = CIMA, dir_x > 0 = DIREITA)
        #    para a convenção de testeControleRemoto.py (puxar para baixo = +pitch, direita = -yaw)
        pitch_norm = estado_gamepad.dir_y if cfg.inverter_pitch else -estado_gamepad.dir_y
        yaw_norm = -estado_gamepad.dir_x if cfg.inverter_yaw else estado_gamepad.dir_x

        # 3. Guinada suavizada (compartilhada por Horizonte e FPV)
        yaw_rate_alvo = yaw_norm * self.max_yaw_rate
        self.yaw_rate_atual = self._mover_com_aceleracao(
            self.yaw_rate_atual, yaw_rate_alvo, self.accel_yaw, dt
        )

        # 4. Arfagem suavizada (assimétrica entre subida e descida)
        if self.referencial == "horizonte" and cfg.usar_rampa_vertical_horizonte:
            if pitch_norm >= 0.0:
                gamma_alvo = pitch_norm * self.max_gamma_subida
            else:
                gamma_alvo = pitch_norm * self.max_gamma_descida

            self.gamma_atual = self._mover_com_aceleracao(
                self.gamma_atual, gamma_alvo, self.taxa_transicao_gamma, dt
            )
            self.pitch_rate_atual = 0.0
        else:
            if pitch_norm >= 0.0:
                pitch_rate_alvo = pitch_norm * self.max_pitch_rate_subida
            else:
                pitch_rate_alvo = pitch_norm * self.max_pitch_rate_descida

            self.pitch_rate_atual = self._mover_com_aceleracao(
                self.pitch_rate_atual, pitch_rate_alvo, self.accel_pitch, dt
            )
            self.gamma_atual = 0.0

    def _recalcular_trajetoria(self, env):
        """
        Projeta os 30 pontos futuros a partir do ponto de trimagem virtual:
          - Horizonte: origem deslocada (trim_frente_m, trim_cima_m) no referencial da gravidade
            e curva horizontal perpendicular à gravidade.
          - FPV: origem deslocada (trim_frente_m, 0, trim_cima_m) no referencial local do corpo
            e cobra 3D completa nos eixos da aeronave.
        """
        cfg = self.cfg
        dt = env.dt_ia
        n_fut = env.lim_fut
        R_b2w = self._quat_para_matriz(env.sensores_atuais.quat)
        R_w2b = R_b2w.T

        if self.referencial == "horizonte":
            yaw_atual = float(np.arctan2(R_b2w[1, 0], R_b2w[0, 0]))
            pos_acum = np.array([
                cfg.trim_frente_m * np.cos(yaw_atual),
                cfg.trim_frente_m * np.sin(yaw_atual),
                cfg.trim_cima_m,
            ], dtype=np.float64)
            pontos_rel_global = [pos_acum.copy()]

            psi_k = yaw_atual
            if cfg.usar_rampa_vertical_horizonte:
                v_xy = self.vel_cmd * np.cos(self.gamma_atual)
                v_z = self.vel_cmd * np.sin(self.gamma_atual)
                for _ in range(n_fut):
                    psi_k += self.yaw_rate_atual * dt
                    pos_acum = pos_acum + np.array([
                        v_xy * dt * np.cos(psi_k),
                        v_xy * dt * np.sin(psi_k),
                        v_z * dt,
                    ], dtype=np.float64)
                    pontos_rel_global.append(pos_acum.copy())
            else:
                pitch_k = 0.0
                for _ in range(n_fut):
                    psi_k += self.yaw_rate_atual * dt
                    pitch_k = float(np.clip(
                        pitch_k + self.pitch_rate_atual * dt,
                        -self.max_gamma_descida,
                        self.max_gamma_subida,
                    ))
                    dir_k = self._vetor_direcao_yaw_pitch(psi_k, pitch_k)
                    pos_acum = pos_acum + dir_k * (self.vel_cmd * dt)
                    pontos_rel_global.append(pos_acum.copy())

            self.pontos_virtuais_rel_global = pontos_rel_global
            self.future_traj_local = [R_w2b @ p for p in pontos_rel_global[1:]]

        else:
            # Modo FPV: trimagem virtual e cobra 3D no referencial local do corpo (+X nariz, +Z cima)
            pos_local_acum = np.array([
                cfg.trim_frente_m,
                0.0,
                cfg.trim_cima_m,
            ], dtype=np.float64)
            pontos_local = [pos_local_acum.copy()]

            yaw_k = 0.0
            pitch_k = 0.0
            for _ in range(n_fut):
                yaw_k += self.yaw_rate_atual * dt
                pitch_k += self.pitch_rate_atual * dt
                dir_local = self._vetor_direcao_yaw_pitch(yaw_k, pitch_k)
                pos_local_acum = pos_local_acum + dir_local * (self.vel_cmd * dt)
                pontos_local.append(pos_local_acum.copy())

            self.future_traj_local = pontos_local[1:]
            self.pontos_virtuais_rel_global = [R_b2w @ p for p in pontos_local]

    def calcular_acao(self, env, obs=None) -> np.ndarray:
        """Recalcula a cobra com o comando recém-lido do controle e consulta a política PPO."""
        self._recalcular_trajetoria(env)
        obs_ia = env.montar_obs_com_trajetoria(self.future_traj_local)
        action, _ = self.modelo_ppo.predict(obs_ia, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def atualizar_apos_fisica(self, env):
        """Atualiza a posição da cobra para o novo estado físico antes da renderização."""
        self._recalcular_trajetoria(env)

    def atualizar_visual(self, env):
        """Posiciona as 6 esferas mocap ao longo da cobra projetada à frente da aeronave."""
        env.atualizar_mocap_esferas(self.pontos_virtuais_rel_global)

    def formatar_telemetria(self, env) -> str:
        """Retorna resumo dos comandos ativos e da trimagem virtual para o terminal."""
        yaw_deg_s = float(np.rad2deg(self.yaw_rate_atual))
        trim_str = f"Trim=({self.cfg.trim_frente_m:+.2f},{self.cfg.trim_cima_m:+.2f})m"
        if self.referencial == "horizonte" and self.cfg.usar_rampa_vertical_horizonte:
            gamma_deg = float(np.rad2deg(self.gamma_atual))
            return (
                f"VelCmd={self.vel_cmd:4.2f}m/s | "
                f"Gamma={gamma_deg:+5.1f}° | YawRate={yaw_deg_s:+5.1f}°/s | {trim_str}"
            )
        pitch_deg_s = float(np.rad2deg(self.pitch_rate_atual))
        return (
            f"VelCmd={self.vel_cmd:4.2f}m/s | "
            f"PitchRate={pitch_deg_s:+5.1f}°/s | YawRate={yaw_deg_s:+5.1f}°/s | {trim_str}"
        )


if __name__ == "__main__":
    # Permite testar os dois modos guiados (Horizonte <-> FPV no R1, câmera no L1) diretamente
    from simuladorUnificado import (
        ConfigGamepad,
        ConfigSimulador,
        carregar_modelo_ppo,
        executar_simulador,
    )

    cfg_sim = ConfigSimulador()
    modelo = carregar_modelo_ppo(cfg_sim.model_path)
    executar_simulador(
        modos=[
            ModoGuiado(modelo, referencial="horizonte", cfg=ConfigModoGuiado()),
            ModoGuiado(modelo, referencial="fpv", cfg=ConfigModoGuiado()),
        ],
        cfg_sim=cfg_sim,
        cfg_gp=ConfigGamepad(),
    )
