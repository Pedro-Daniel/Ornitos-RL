from dataclasses import dataclass
import numpy as np
import mujoco


@dataclass
class ConfigModoGuiado:
    """Parâmetros dos modos guiados por IA (Horizonte e FPV) com trimagem virtual dinâmica."""

    # 1) Trimagem virtual ESTÁTICA (posição da esfera k=0 com sticks neutros e vel nominal):
    #   - Horizonte: frente = proa horizontal atual; cima = vertical global (+Z mundo)
    #   - FPV:       frente = eixo +X do nariz;        cima = eixo +Z local do corpo
    trim_frente_base_m: float = 0.45
    trim_cima_base_m: float = 0.35
    trim_lat_base_m: float = 0.0

    # 2) Trimagem virtual DINÂMICA (deslocamento extra de k=0 proporcional aos comandos):
    max_trim_lat_m: float = 0.60          # Deslocamento lateral máximo de k=0 nas curvas (m)
    max_trim_subida_m: float = 0.15       # Deslocamento vertical extra para cima ao cabrar (m)
    max_trim_descida_m: float = 0.60      # Deslocamento vertical para baixo ao picar (m)
    ganho_trim_vel_s: float = 0.30        # Ganho longitudinal por m/s acima/abaixo de vel_inicial
    min_trim_frente_m: float = 0.15       # Limite mínimo à frente do nariz ao reduzir velocidade (m)
    max_trim_frente_m: float = 0.40       # Limite máximo à frente do nariz ao acelerar (m)
    taxa_suavizacao_trim_s: float = 8.0   # Velocidade de resposta do offset dinâmico (1/s)

    # 3) Velocidade longitudinal (D-Pad Cima / Baixo segurado — padrão testeControleRemoto)
    vel_inicial_m_s: float = 3.8
    vel_min_m_s: float = 2.0
    vel_max_m_s: float = 5.0
    accel_lon_m_s2: float = 1.8

    # 4) Dinâmica horizontal compartilhada (guinada da cobra a partir do ponto de trimagem)
    max_yaw_rate_deg_s: float = 55.0
    accel_yaw_deg_s2: float = 110.0

    # 5) MODO HORIZONTE (referencial alinhado à gravidade)
    max_pitch_subida_deg: float = 15.0
    max_pitch_descida_deg: float = 15.0
    taxa_transicao_gamma_deg_s: float = 35.0
    # True  = rampa vertical reta (igual ao treino PPO) + arco curvo horizontal
    # False = cobra curva também na vertical (usando taxas abaixo)
    usar_rampa_vertical_horizonte: bool = True

    # 6) MODO FPV (referencial local da aeronave — cobra 3D completa)
    max_pitch_rate_subida_deg_s: float = 30.0
    max_pitch_rate_descida_deg_s: float = 40.0
    accel_pitch_deg_s2: float = 100.0

    # Convenção de sentidos (idêntica ao testeControleRemoto.py):
    #   inverter_pitch=False -> puxar analógico direito para BAIXO cabra/sobe; empurrar para CIMA pica/desce
    #   inverter_yaw=True    -> empurrar analógico direito para DIREITA gira à direita (-yaw no MuJoCo)
    inverter_pitch: bool = False
    inverter_yaw: bool = True


class ModoGuiado:
    """
    Modo de Voo Guiado por IA com trajetória ("cobra") e trimagem virtual dinâmica:
      - A esfera inicial (k=0) parte de um viés estático (frente + cima) e desloca-se
        dinamicamente em frente, lado e altura proporcionalmente aos comandos do piloto.
      - referencial="horizonte": trimagem e curvatura horizontal alinhadas à gravidade.
      - referencial="fpv": trimagem e cobra 3D completa (curva horizontal + vertical)
        no referencial local da aeronave.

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
        """Transição suave com taxa máxima constante (sem teletransporte de esferas)."""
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
        """Restaura velocidade nominal, zera curvaturas e retorna trimagem ao viés estático."""
        self.vel_cmd = float(self.cfg.vel_inicial_m_s)
        self.gamma_atual = 0.0
        self.pitch_rate_atual = 0.0
        self.yaw_rate_atual = 0.0

        self.pitch_norm_suave = 0.0
        self.yaw_norm_suave = 0.0

        self.trim_atual_local = np.array([
            self.cfg.trim_frente_base_m,
            self.cfg.trim_lat_base_m,
            self.cfg.trim_cima_base_m,
        ], dtype=np.float64)

        self.pontos_virtuais_rel_global = [np.zeros(3, dtype=np.float64) for _ in range(31)]
        self.future_traj_local = [np.zeros(3, dtype=np.float64) for _ in range(30)]

    def ao_entrar(self, env):
        """Configura visuais e realiza transferência suave (preserva modo de câmera do L1)."""
        env.ocultar_cilindro_ideal()
        env.definir_visibilidade_esferas(self.mostrar_esferas_alvo)

        # Entra com trajetória reta na trimagem estática para transição suave no ar
        self.gamma_atual = 0.0
        self.pitch_rate_atual = 0.0
        self.yaw_rate_atual = 0.0
        self.pitch_norm_suave = 0.0
        self.yaw_norm_suave = 0.0

        self._atualizar_offset_trimagem()
        self._recalcular_trajetoria(env)
        self.atualizar_visual(env)

    def ao_sair(self, env):
        """Chamado ao trocar para outro modo de voo."""
        pass

    def _atualizar_offset_trimagem(self):
        """
        Calcula o deslocamento [frente, lateral, cima] de k=0 somando:
          - Viés estático (trim_frente_base_m, trim_lat_base_m, trim_cima_base_m)
          - Parcela dinâmica proporcional à velocidade, comando lateral e comando vertical
        """
        cfg = self.cfg

        # 1. Longitudinal: afasta mais à frente ao acelerar e aproxima ao desacelerar
        delta_vel = self.vel_cmd - cfg.vel_inicial_m_s
        trim_frente = float(np.clip(
            cfg.trim_frente_base_m + cfg.ganho_trim_vel_s * delta_vel,
            cfg.min_trim_frente_m,
            cfg.max_trim_frente_m,
        ))

        # 2. Lateral: desloca k=0 para o lado da curva (yaw_norm_suave > 0 = esquerda / +Y)
        trim_lat = float(
            cfg.trim_lat_base_m + self.yaw_norm_suave * cfg.max_trim_lat_m
        )

        # 3. Vertical: desloca k=0 para cima ao cabrar e para baixo ao picar
        if self.pitch_norm_suave >= 0.0:
            delta_z = self.pitch_norm_suave * cfg.max_trim_subida_m
        else:
            delta_z = self.pitch_norm_suave * cfg.max_trim_descida_m
        trim_cima = float(cfg.trim_cima_base_m + delta_z)

        self.trim_atual_local[:] = [trim_frente, trim_lat, trim_cima]

    def processar_entrada(self, estado_gamepad, dt: float):
        """Atualiza velocidade (D-Pad), trimagem dinâmica e taxas suavizadas da cobra."""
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
        pitch_norm_alvo = estado_gamepad.dir_y if cfg.inverter_pitch else -estado_gamepad.dir_y
        yaw_norm_alvo = -estado_gamepad.dir_x if cfg.inverter_yaw else estado_gamepad.dir_x

        self.pitch_norm_suave = self._mover_com_aceleracao(
            self.pitch_norm_suave, pitch_norm_alvo, cfg.taxa_suavizacao_trim_s, dt
        )
        self.yaw_norm_suave = self._mover_com_aceleracao(
            self.yaw_norm_suave, yaw_norm_alvo, cfg.taxa_suavizacao_trim_s, dt
        )

        # Atualiza deslocamento [frente, lateral, cima] de k=0
        self._atualizar_offset_trimagem()

        # 3. Guinada suavizada (compartilhada por Horizonte e FPV)
        yaw_rate_alvo = yaw_norm_alvo * self.max_yaw_rate
        self.yaw_rate_atual = self._mover_com_aceleracao(
            self.yaw_rate_atual, yaw_rate_alvo, self.accel_yaw, dt
        )

        # 4. Arfagem suavizada (assimétrica entre subida e descida)
        if self.referencial == "horizonte" and cfg.usar_rampa_vertical_horizonte:
            if pitch_norm_alvo >= 0.0:
                gamma_alvo = pitch_norm_alvo * self.max_gamma_subida
            else:
                gamma_alvo = pitch_norm_alvo * self.max_gamma_descida

            self.gamma_atual = self._mover_com_aceleracao(
                self.gamma_atual, gamma_alvo, self.taxa_transicao_gamma, dt
            )
            self.pitch_rate_atual = 0.0
        else:
            if pitch_norm_alvo >= 0.0:
                pitch_rate_alvo = pitch_norm_alvo * self.max_pitch_rate_subida
            else:
                pitch_rate_alvo = pitch_norm_alvo * self.max_pitch_rate_descida

            self.pitch_rate_atual = self._mover_com_aceleracao(
                self.pitch_rate_atual, pitch_rate_alvo, self.accel_pitch, dt
            )
            self.gamma_atual = 0.0

    def _recalcular_trajetoria(self, env):
        """
        Projeta os 30 pontos futuros a partir do ponto de trimagem virtual dinâmica:
          - Horizonte: origem deslocada no referencial alinhado à gravidade (+Z mundo,
            proa horizontal e perpendicular horizontal) e curva horizontal.
          - FPV: origem deslocada no referencial local do corpo (+X nariz, +Y asa esq, +Z cima)
            e cobra 3D completa curvando tanto na horizontal quanto na vertical do corpo.
        """
        dt = env.dt_ia
        n_fut = env.lim_fut
        R_b2w = self._quat_para_matriz(env.sensores_atuais.quat)
        R_w2b = R_b2w.T
        trim_frente, trim_lat, trim_cima = self.trim_atual_local

        if self.referencial == "horizonte":
            yaw_atual = float(np.arctan2(R_b2w[1, 0], R_b2w[0, 0]))
            cy, sy = np.cos(yaw_atual), np.sin(yaw_atual)

            # Projeta frente (+cy, +sy) e lateral esquerda (-sy, +cy) no plano horizontal global
            pos_acum = np.array([
                trim_frente * cy - trim_lat * sy,
                trim_frente * sy + trim_lat * cy,
                trim_cima,
            ], dtype=np.float64)
            pontos_rel_global = [pos_acum.copy()]

            psi_k = yaw_atual
            if self.cfg.usar_rampa_vertical_horizonte:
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
            # Modo FPV: trimagem virtual dinâmica e cobra 3D completa no referencial do corpo
            pos_local_acum = np.array([
                trim_frente,
                trim_lat,
                trim_cima,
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
        """Retorna resumo dos comandos ativos e da trimagem virtual dinâmica para o terminal."""
        yaw_deg_s = float(np.rad2deg(self.yaw_rate_atual))
        tf, tl, tc = self.trim_atual_local
        trim_str = f"Trim=({tf:+.2f},{tl:+.2f},{tc:+.2f})m"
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