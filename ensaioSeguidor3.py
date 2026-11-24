import time
from collections import deque
import numpy as np
import mujoco
import gymnasium as gym
from stable_baselines3 import PPO

from ambienteOrnitos2 import OrnitoEnv
from graficosOrnitos import TelemetriaOrnitos, handle_flight_plots


# ==============================================================================
# CONFIGURAÇÕES DO TESTE SEGUIDOR (DEAD RECKONING + BARÔMETRO IDEAL)
# ==============================================================================
MODEL_PATH = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Tuned/PPO_Voo_Reto_Tuned_final.zip"
FLAG_GRAFICO = "action_4_actual"  # "action_4_actual" ou "voltage_and_current"

# 1) Janela de passos passados (dt_ia = 0.02s cada) para o integrador de posição:
#    -1 ou float('inf') -> Histórico completo desde t=0 (Dead Reckoning puro)
#    25 ou 30           -> Soma apenas os últimos 0.5s / 0.6s
#    2                  -> Soma apenas os últimos 2 passos (0.04s)
#    0                  -> Integrador desligado (cenoura colada no pássaro)
JANELA_INTEGRADOR = -1

# 2) Correção de altitude via barômetro relativo (fora da rede neural):
#    True  -> Corrige Z usando o barômetro ideal (qpos[2] - z_inicial)
#    False -> Usa o mesmo integrador inercial (Pitot + IMU) também no eixo Z
USAR_BAROMETRO = True

# 3) Mantém a proa de referência fixa (Heading Hold via yaw da IMU)
USAR_HEADING_HOLD = True

# 4) Limite de saturação do erro virtual (anti-windup para manter a IA na zona treinada < 3.0m)
LIMITE_ERRO_VIRTUAL = 2.1 # metros

# 5) Comandos simulados de Rádio Controle (RC)
CMD_VEL_ALVO = 3.8         # m/s
CMD_PITCH_DEG = 0.0        # Ângulo desejado da trajetória (graus)
CMD_YAW_RATE_DEG_S = 0.0   # Taxa de curva desejada (graus/s)

# Sintonização do controlador lateral (elimina a oscilação senoidal)
KI_LAT = 0.75          # Ganho do integrador lateral (era 1.0 implícito)
KD_LAT = 0.35          # Amortecimento antecipativo pela velocidade lateral
DAMPING_SLIP = 4.0     # Amortecimento do estimador vy_body_est (era 2.5)
LIMITE_ERRO_LAT = 2.1  # Saturação lateral exclusiva (metros)

# ==============================================================================


class OrnitoEnvSeguidorVirtual(OrnitoEnv):
    """
    Validação Sim-to-Real sem posição global (X, Y) na entrada da rede:
    - X e Y são estimados por integração da velocidade do Pitot projetada pelo quatérnion (IMU).
    - Z pode ser corrigido pelo barômetro ideal relativo (ou integrado via Pitot + IMU).
    - Um cilindro azul-ciano exibe a rota ideal para comparação visual em tempo real.
    """

    def __init__(
        self,
        janela_integrador=-1,
        usar_barometro=True,
        usar_heading_hold=True,
        limite_erro_virtual=2.5,
        vel_cmd=3.8,
        pitch_cmd_deg=0.0,
        yaw_rate_cmd_deg_s=0.0,
    ):
        super().__init__()
        self.janela_integrador = janela_integrador
        self.janela_infinita = (janela_integrador == -1) or np.isinf(janela_integrador)
        self.usar_barometro = usar_barometro
        self.usar_heading_hold = usar_heading_hold
        self.limite_erro_virtual = float(limite_erro_virtual)

        self.vel_cmd = vel_cmd
        self.gamma_cmd = np.deg2rad(pitch_cmd_deg)
        self.yaw_rate_cmd = np.deg2rad(yaw_rate_cmd_deg_s)

        # Estado do integrador (no referencial global, somando apenas sensores embarcados)
        self.erro_acumulado_world = np.zeros(3, dtype=np.float64)
        self.hist_erro_world = (
            deque(maxlen=max(1, int(janela_integrador)))
            if (not self.janela_infinita and janela_integrador > 0)
            else deque(maxlen=1)
        )
        self.erro_virtual_atual_world = np.zeros(3, dtype=np.float64)

        # Estado do barômetro relativo (referência zerada em t = 0)
        self.z_inicial = 50.0
        self.z_ideal_rel = 0.0
        self.z_est_rel = 0.0

        self.vy_body_est = 0.0

        # Proa virtual e buffer de pontos relativos para renderizar as esferas mocap
        self.heading_virtual = 0.0
        self.pontos_virtuais_rel_global = [np.zeros(3) for _ in range(self.lim_fut + 1)]

        # Referência ideal no mundo (apenas para visualização do cilindro azul-ciano)
        self.pos_ideal_global = np.array([0.0, 0.0, 50.0], dtype=np.float64)
        self.heading_ideal = 0.0

    @staticmethod
    def _quat_para_matriz(quat):
        """Constrói a matriz R (corpo -> mundo) usando APENAS o quatérnion da IMU."""
        mat_flat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat_flat, np.ascontiguousarray(quat, dtype=np.float64))
        return mat_flat.reshape(3, 3)

    def _avancar_referencia_ideal_visual(self):
        """Avança a posição ideal desejada (usada no cilindro guia e na referência Z)."""
        self.heading_ideal += self.yaw_rate_cmd * self.dt_ia
        v_xy = self.vel_cmd * np.cos(self.gamma_cmd)
        v_z = self.vel_cmd * np.sin(self.gamma_cmd)

        self.pos_ideal_global += np.array([
            v_xy * self.dt_ia * np.cos(self.heading_ideal),
            v_xy * self.dt_ia * np.sin(self.heading_ideal),
            v_z * self.dt_ia,
        ], dtype=np.float64)
        self.z_ideal_rel += v_z * self.dt_ia

    def _gerar_trajetoria_virtual_local(self, atualizar_integrador=True):
        """Gera os 30 pontos futuros no referencial LOCAL da aeronave."""
        quat = self.data.qpos[3:7]
        vx_pitot = float(self.data.sensor('pitot').data[0])

        R_b2w = self._quat_para_matriz(quat)
        R_w2b = R_b2w.T
        yaw_atual = np.arctan2(R_b2w[1, 0], R_b2w[0, 0])

        if self.usar_heading_hold:
            if atualizar_integrador:
                self.heading_virtual += self.yaw_rate_cmd * self.dt_ia
                self.heading_virtual = np.arctan2(
                    np.sin(self.heading_virtual), np.cos(self.heading_virtual)
                )
            psi_ref = self.heading_virtual
        else:
            psi_ref = yaw_atual

        # 1. Velocidade desejada vs. velocidade estimada a bordo (IMU + Pitot)
        v_xy_cmd = self.vel_cmd * np.cos(self.gamma_cmd)
        v_z_cmd = self.vel_cmd * np.sin(self.gamma_cmd)
        v_cmd_world = np.array([
            v_xy_cmd * np.cos(psi_ref),
            v_xy_cmd * np.sin(psi_ref),
            v_z_cmd,
        ], dtype=np.float64)

        # 1. Estimativa de velocidade no corpo (Pitot + escorregamento lateral amortecido)
        r_gyro = float(self.data.qvel[5])
        if atualizar_integrador:
            ay_slip = -9.81 * R_b2w[2, 1] - r_gyro * vx_pitot - DAMPING_SLIP * self.vy_body_est
            self.vy_body_est += ay_slip * self.dt_ia

        vz_body_est = -(R_b2w[2, 0] / max(R_b2w[2, 2], 0.2)) * vx_pitot
        v_bird_world_est = R_b2w @ np.array(
            [vx_pitot, self.vy_body_est, vz_body_est], dtype=np.float64
        )

        # Decompõe o erro de velocidade em Longitudinal e Lateral em relação à proa psi_ref
        c_p, s_p = np.cos(psi_ref), np.sin(psi_ref)
        v_erro_world = v_cmd_world - v_bird_world_est
        v_erro_lon = c_p * v_erro_world[0] + s_p * v_erro_world[1]
        v_erro_lat = -s_p * v_erro_world[0] + c_p * v_erro_world[1]

        # 2. Atualização do integrador (aguarda 1.5s / 75 passos de estabilização inicial)
        if atualizar_integrador and self.ep_step > 75:
            # Guarda [erro_lon_acum, erro_lat_acum, erro_z_acum] no referencial da trajetória
            self.erro_acumulado_world[0] = np.clip(
                self.erro_acumulado_world[0] + v_erro_lon * self.dt_ia,
                -self.limite_erro_virtual,
                self.limite_erro_virtual,
            )
            self.erro_acumulado_world[1] = np.clip(
                self.erro_acumulado_world[1] + (KI_LAT * v_erro_lat) * self.dt_ia,
                -LIMITE_ERRO_LAT,
                LIMITE_ERRO_LAT,
            )

        # Soma o termo derivativo/amortecedor na lateral (KD_LAT * v_erro_lat) e converte para World
        erro_lon_total = self.erro_acumulado_world[0]
        erro_lat_total = np.clip(
            self.erro_acumulado_world[1] + KD_LAT * v_erro_lat,
            -LIMITE_ERRO_LAT,
            LIMITE_ERRO_LAT,
        )

        erro_rel_global = np.array([
            c_p * erro_lon_total - s_p * erro_lat_total,
            s_p * erro_lon_total + c_p * erro_lat_total,
            self.erro_acumulado_world[2],
        ], dtype=np.float64)

        # r_gyro = float(self.data.qvel[5])  # Taxa de guinada (yaw rate) do giroscópio
        # if atualizar_integrador:
        #     ay_slip = -9.81 * R_b2w[2, 1] - r_gyro * vx_pitot - 2.5 * self.vy_body_est
        #     self.vy_body_est += ay_slip * self.dt_ia

        # vz_body_est = -(R_b2w[2, 0] / max(R_b2w[2, 2], 0.2)) * vx_pitot
        # v_bird_world_est = R_b2w @ np.array(
        #     [vx_pitot, self.vy_body_est, vz_body_est], dtype=np.float64
        # )

        # # 2. Atualização do integrador de posição (janela configurável)
        # if atualizar_integrador:
        #     delta_erro_world = (v_cmd_world - v_bird_world_est) * self.dt_ia

        #     if self.janela_infinita:
        #         self.erro_acumulado_world += delta_erro_world
        #         # Anti-windup preservando a direção no plano XY
        #         norma_xy = np.linalg.norm(self.erro_acumulado_world[:2])
        #         if norma_xy > self.limite_erro_virtual:
        #             self.erro_acumulado_world[:2] *= self.limite_erro_virtual / norma_xy
        #         self.erro_acumulado_world[2] = np.clip(
        #             self.erro_acumulado_world[2],
        #             -self.limite_erro_virtual,
        #             self.limite_erro_virtual,
        #         )
        #         erro_rel_global = self.erro_acumulado_world.copy()

        #     elif self.janela_integrador == 0:
        #         erro_rel_global = np.zeros(3, dtype=np.float64)

        #     else:
        #         self.hist_erro_world.append(delta_erro_world)
        #         erro_rel_global = np.sum(self.hist_erro_world, axis=0)
        # else:
        #     erro_rel_global = np.zeros(3, dtype=np.float64)

        # 3. Leitura do barômetro relativo para correção do eixo Z
        if self.usar_barometro:
            # Sinal ideal do barômetro (altitude relativa ao instante inicial t = 0)
            z_baro_rel = float(self.data.qpos[2]) - self.z_inicial
            self.z_est_rel = z_baro_rel

            # --- TESTE FUTURO: BARÔMETRO REALISTA (DISCRETIZAÇÃO + RUÍDO + FILTRO COMPLEMENTAR) ---
            # passo_baro = 0.02    # Resolução típica MS5611 / BMP388 (~2 cm)
            # sigma_baro = 0.12    # Ruído branco típico (~12 cm)
            # beta_comp  = 0.03    # Peso do barômetro no filtro complementar (a 50 Hz)
            # z_baro_sujo = passo_baro * np.floor(z_baro_rel / passo_baro) + np.random.normal(0.0, sigma_baro)
            # self.z_est_rel = (1.0 - beta_comp) * (self.z_est_rel + v_bird_world_est[2] * self.dt_ia) + beta_comp * z_baro_sujo
            # ---------------------------------------------------------------------------------------

            erro_rel_global[2] = self.z_ideal_rel - self.z_est_rel

        # Saturação final de segurança para a entrada da rede neural
        norma_xy = np.linalg.norm(erro_rel_global[:2])
        if norma_xy > self.limite_erro_virtual:
            erro_rel_global[:2] *= self.limite_erro_virtual / norma_xy
        erro_rel_global[2] = np.clip(
            erro_rel_global[2], -self.limite_erro_virtual, self.limite_erro_virtual
        )

        self.erro_virtual_atual_world = erro_rel_global.copy()

        # 4. Projeta os 30 passos futuros a partir do erro de posição atual
        pontos_rel_global = [erro_rel_global.copy()]
        pos_acum = erro_rel_global.copy()
        psi_k = psi_ref

        for _ in range(self.lim_fut):
            psi_k += self.yaw_rate_cmd * self.dt_ia
            pos_acum = pos_acum + np.array([
                v_xy_cmd * self.dt_ia * np.cos(psi_k),
                v_xy_cmd * self.dt_ia * np.sin(psi_k),
                v_z_cmd * self.dt_ia,
            ], dtype=np.float64)
            pontos_rel_global.append(pos_acum.copy())

        self.pontos_virtuais_rel_global = pontos_rel_global
        return [R_w2b @ p for p in pontos_rel_global[1:]]

    def _atualizar_cilindro_ideal(self):
        """Desenha um cilindro esbelto azul-ciano e um marcador no caminho ideal."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        dir_ideal = np.array([
            np.cos(self.gamma_cmd) * np.cos(self.heading_ideal),
            np.cos(self.gamma_cmd) * np.sin(self.heading_ideal),
            np.sin(self.gamma_cmd),
        ], dtype=np.float64)

        p_tras = self.pos_ideal_global - 2.5 * dir_ideal
        p_frente = self.pos_ideal_global + 3.5 * dir_ideal

        with self.viewer.lock():
            scn = self.viewer.user_scn
            if scn.maxgeom < 3:
                return

            rgba_cilindro = np.array([0.05, 0.55, 0.95, 0.38], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[0],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_cilindro,
            )
            mujoco.mjv_connector(
                scn.geoms[0],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.009,
                p_tras,
                p_frente,
            )

            rgba_ponto = np.array([0.05, 0.75, 1.0, 0.85], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[1],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.045, 0.0, 0.0], dtype=np.float64),
                self.pos_ideal_global,
                np.eye(3).flatten(),
                rgba_ponto,
            )

            if scn.ngeom < 2:
                scn.ngeom = 2

    def _adicionar_capsula_rastro(self):
        """Mantém o rastro verde a partir do slot 2 para preservar o cilindro ideal."""
        if self.viewer is None or not self.viewer.is_running():
            return

        pos_atual = self.data.qpos[:3].copy()
        if self.ultima_pos_rastro is None:
            self.ultima_pos_rastro = pos_atual
            return

        with self.viewer.lock():
            scn = self.viewer.user_scn
            offset_slots = 2
            limite_geoms = min(self.max_rastro, scn.maxgeom - offset_slots)
            slot = offset_slots + (self.rastro_idx % limite_geoms)

            rgba_verde = np.array([0.1, 0.65, 0.25, 0.75], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_verde,
            )
            mujoco.mjv_connector(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.004,
                self.ultima_pos_rastro,
                pos_atual,
            )

            self.rastro_idx += 1
            scn.ngeom = min(offset_slots + self.rastro_idx, offset_slots + limite_geoms)

        self.ultima_pos_rastro = pos_atual

    def _atualizar_esferas_visuais(self):
        """Posiciona as esferas mocap (cenoura virtual) e o cilindro ideal."""
        if not self.render_mode:
            return
        pos_real_passaro = self.data.qpos[:3]
        indices_esferas = [0, 6, 12, 18, 24, 30]
        for mocap_i, idx_buf in enumerate(indices_esferas):
            self.data.mocap_pos[mocap_i] = (
                pos_real_passaro + self.pontos_virtuais_rel_global[idx_buf]
            )
        self._atualizar_cilindro_ideal()

    def _get_obs(self, atualizar_integrador=True):
        quat = self.data.qpos[3:7]
        pqr = self.data.qvel[3:6]
        qj = self.data.qpos[7:12]
        vx = np.array([self.data.sensor('pitot').data[0]])

        current_obs = np.concatenate([quat, pqr, qj, vx, self.last_policy_action])
        self.history.append(current_obs)

        future_traj_local = self._gerar_trajetoria_virtual_local(
            atualizar_integrador=atualizar_integrador
        )

        return np.concatenate([
            np.array(self.history).flatten(),
            np.array(future_traj_local).flatten(),
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        R_b2w = self._quat_para_matriz(self.data.qpos[3:7])
        self.heading_virtual = np.arctan2(R_b2w[1, 0], R_b2w[0, 0])
        self.heading_ideal = self.heading_virtual
        self.pos_ideal_global = self.data.qpos[:3].copy()

        # Zera o barômetro e o integrador no início do voo
        self.z_inicial = float(self.data.qpos[2])
        self.z_ideal_rel = 0.0
        self.z_est_rel = 0.0

        self.vy_body_est = 0.0

        self.erro_acumulado_world = np.zeros(3, dtype=np.float64)
        self.erro_virtual_atual_world = np.zeros(3, dtype=np.float64)
        self.hist_erro_world.clear()

        self.history.clear()
        while len(self.history) < 25:
            self.history.append(np.zeros(18))

        obs = self._get_obs(atualizar_integrador=False)
        self._atualizar_esferas_visuais()
        return obs, {}

    def step(self, angular_action):
        if self.render_mode:
            self._atualizar_esferas_visuais()
            self._adicionar_capsula_rastro()

        self.prev_policy_action = self.last_policy_action.copy()
        self.last_policy_action = np.copy(angular_action)
        self.ep_step += 1

        self._avancar_referencia_ideal_visual()

        for _ in range(self.passos_de_fisica_por_ia):
            potencia_mecanica = np.sum(
                np.abs(self.data.qfrc_actuator[6:11] * self.data.qvel[6:11])
            )
            potencia_eletrica = (potencia_mecanica / 0.50) + 0.8
            self.energia_bateria -= potencia_eletrica * self.dt_sim

            if self.energia_bateria > 0:
                self.data.ctrl[:] = angular_action * (self.amplitude_rad / 2.0)
            else:
                self.data.qfrc_actuator[6:11] = np.zeros(5)
                print("Bateria acabou!")

            mujoco.mj_step(self.model, self.data)

            if hasattr(self, 'telemetria') and self.telemetria is not None:
                self.telemetria.registrar_passo()

            if (
                np.any(np.abs(self.data.qvel) > 150)
                or np.any(np.isnan(self.data.qpos))
                or np.any(np.isnan(self.data.qvel))
            ):
                print("Ops... Um erro infinito/NaN aconteceu.")
                obs_segura = np.zeros(self.observation_space.shape, dtype=np.float32)
                return obs_segura, -100.0, True, False, {}

            if self.render_mode and self.viewer is not None and self.viewer.is_running():
                self.viewer.cam.lookat = self.data.body('torso').xpos
                self.viewer.sync()
                time.sleep(self.dt_sim/3.0)

        obs = self._get_obs(atualizar_integrador=True)
        self._atualizar_esferas_visuais()

        R_b2w = self._quat_para_matriz(self.data.qpos[3:7])
        pitch = np.arcsin(np.clip(R_b2w[2, 0], -1.0, 1.0))
        roll = np.arctan2(R_b2w[2, 1], R_b2w[2, 2])
        morte_orientacao = abs(pitch) > (np.pi / 2.0) or abs(roll) > (np.pi / 2.0)
        bateu_no_chao = self.data.qpos[2] < 1.0

        terminated = bool(morte_orientacao or bateu_no_chao)
        truncated = bool(self.ep_step >= 5000)

        return obs, 0.0, terminated, truncated, {}


# ==============================================================================
# EXECUÇÃO DO TESTE
# ==============================================================================
if __name__ == "__main__":
    base_env = OrnitoEnvSeguidorVirtual(
        janela_integrador=JANELA_INTEGRADOR,
        usar_barometro=USAR_BAROMETRO,
        usar_heading_hold=USAR_HEADING_HOLD,
        limite_erro_virtual=LIMITE_ERRO_VIRTUAL,
        vel_cmd=CMD_VEL_ALVO,
        pitch_cmd_deg=CMD_PITCH_DEG,
        yaw_rate_cmd_deg_s=CMD_YAW_RATE_DEG_S,
    )
    base_env.set_render_mode(True)
    env = gym.wrappers.TimeLimit(base_env, max_episode_steps=5000)

    telemetria = TelemetriaOrnitos(env)
    env.unwrapped.telemetria = telemetria

    model = PPO.load(MODEL_PATH, env=env, learning_rate=1e-4)
    obs, info = env.reset()

    rotulo_janela = "INFINITA" if base_env.janela_infinita else f"{JANELA_INTEGRADOR} passos"
    print(
        f"\n[TESTE SEGUIDOR] Janela Integrador: {rotulo_janela} | "
        f"Barômetro Ideal: {USAR_BAROMETRO} | Vel Alvo: {CMD_VEL_ALVO} m/s\n"
    )

    try:
        while env.unwrapped.viewer.is_running():
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            if env.unwrapped.ep_step % 50 == 0:
                u = env.unwrapped
                pos_real = u.data.qpos[:3]
                erro_real_vec = pos_real - u.pos_ideal_global

                # Decompõe erro REAL (pássaro - ideal) em Lon, Lat, Z
                c, s = np.cos(u.heading_ideal), np.sin(u.heading_ideal)
                real_lon = c * erro_real_vec[0] + s * erro_real_vec[1]
                real_lat = -s * erro_real_vec[0] + c * erro_real_vec[1]
                real_z = erro_real_vec[2]

                # Decompõe erro ESTIMADO (ideal - estimado) visto pela rede
                est_vec = u.erro_virtual_atual_world
                est_lon = c * est_vec[0] + s * est_vec[1]
                est_lat = -s * est_vec[0] + c * est_vec[1]
                est_z = est_vec[2]

                v_real = np.linalg.norm(u.data.qvel[:3])
                print(
                    f"t={u.data.time:5.1f}s | Z={pos_real[2]:5.2f}m | V={v_real:4.2f}m/s | "
                    f"Real(Lon,Lat,Z)=({real_lon:+.2f},{real_lat:+.2f},{real_z:+.2f})m | "
                    f"EstAlvo=({est_lon:+.2f},{est_lat:+.2f},{est_z:+.2f})m"
                )

            if terminated or truncated:
                print("\nEpisódio finalizado! Abrindo painel de análise gráfica...")
                break

    except KeyboardInterrupt:
        print("\nSimulação interrompida pelo usuário! Abrindo painel de análise gráfica...")

    finally:
        env.close()
        handle_flight_plots(telemetria, flag=FLAG_GRAFICO, janela_s=1.0)