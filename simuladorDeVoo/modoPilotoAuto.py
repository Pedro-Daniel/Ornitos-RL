from dataclasses import dataclass
import numpy as np
import mujoco


@dataclass
class ConfigModoPilotoAuto:
    """Parâmetros do Modo Piloto Automático (cruzeiro retilíneo sem GPS)."""

    # Referências nominais de voo (idênticas ao ensaioSeguidor3_4.py)
    vel_cmd_m_s: float = 3.8
    pitch_cmd_deg: float = 0.0
    yaw_rate_cmd_deg_s: float = 0.0

    # Malhas de estabilização virtual (sem GPS)
    usar_barometro: bool = True
    usar_heading_hold: bool = True
    passos_estabilizacao_lon: int = 75  # 1.5 s a 50 Hz antes de ativar integrador longitudinal

    # Ganhos e limites de saturação (anti-windup dentro da zona treinada < 3.0 m)
    kp_yaw: float = 1.0                 # Ganho proporcional de proa (m/rad) — sem integrador lateral
    limite_erro_virtual_m: float = 2.1
    limite_erro_lat_m: float = 2.1

    # Modelo de barômetro realista (ativo quando env.sensor_noise=True)
    passo_baro_m: float = 0.02          # Resolução típica MS5611 / BMP388 (~2 cm)
    sigma_baro_m: float = 0.12          # Ruído branco típico (~12 cm)
    beta_comp_baro: float = 0.03        # Peso do barômetro no filtro complementar (50 Hz)

    # Elementos visuais auxiliares
    mostrar_cilindro_ideal: bool = True


class ModoPilotoAuto:
    """
    Modo de Voo Piloto Automático (Autopilot sem GPS):
      - Mantém voo retilíneo em proa constante (Heading Hold via IMU com ganho proporcional kp_yaw).
      - Mantém altitude constante via barômetro relativo (ideal ou com filtro complementar sob ruído).
      - Mantém velocidade de cruzeiro via integrador longitudinal baseado em Pitot + IMU.
      - Projeta as 30 esferas futuras no referencial local da aeronave para inferência da rede PPO.
    """

    nome: str = "PILOTO AUTOMATICO (Cruzeiro Reto)"
    usa_ia: bool = True
    mostrar_esferas_alvo: bool = True
    mostrar_rastro: bool = True
    modo_camera: str = "livre"

    def __init__(self, modelo_ppo, cfg: ConfigModoPilotoAuto = None):
        if modelo_ppo is None:
            raise ValueError("ModoPilotoAuto requer um modelo PPO carregado (modelo_ppo).")
        self.modelo_ppo = modelo_ppo
        self.cfg = cfg if cfg is not None else ConfigModoPilotoAuto()

        self.vel_cmd = float(self.cfg.vel_cmd_m_s)
        self.gamma_cmd = float(np.deg2rad(self.cfg.pitch_cmd_deg))
        self.yaw_rate_cmd = float(np.deg2rad(self.cfg.yaw_rate_cmd_deg_s))

        self.resetar_estado()

    @staticmethod
    def _quat_para_matriz(quat: np.ndarray) -> np.ndarray:
        """Constrói matriz R (corpo -> mundo) a partir do quatérnion (w, x, y, z) da IMU."""
        mat_flat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat_flat, np.ascontiguousarray(quat, dtype=np.float64))
        return mat_flat.reshape(3, 3)

    def resetar_estado(self):
        """Zera acumuladores e buffers internos do piloto automático."""
        self.passos_no_modo = 0
        self.erro_acumulado_world = np.zeros(3, dtype=np.float64)
        self.erro_virtual_atual_world = np.zeros(3, dtype=np.float64)

        self.z_inicial = 50.0
        self.z_ideal_rel = 0.0
        self.z_est_rel = 0.0

        self.heading_virtual = 0.0
        self.heading_ideal = 0.0
        self.pos_ideal_global = np.array([0.0, 0.0, 50.0], dtype=np.float64)

        self.pontos_virtuais_rel_global = [np.zeros(3, dtype=np.float64) for _ in range(31)]
        self.future_traj_local = [np.zeros(3, dtype=np.float64) for _ in range(30)]

    def ao_entrar(self, env):
        """
        Configura visuais e realiza transferência suave (bumpless transfer):
        ancora altitude e proa de referência no estado atual da aeronave.
        """
        env.definir_visibilidade_esferas(self.mostrar_esferas_alvo)
        env.definir_modo_camera(self.modo_camera)

        self.passos_no_modo = 0
        self.erro_acumulado_world[:] = 0.0
        self.erro_virtual_atual_world[:] = 0.0

        # Referência real para o cilindro azul-ciano
        q_real = env.data.qpos[3:7].copy()
        R_real = self._quat_para_matriz(q_real)
        self.heading_ideal = float(np.arctan2(R_real[1, 0], R_real[0, 0]))
        self.pos_ideal_global = env.data.qpos[:3].copy()

        # Proa de referência da IMU (alinhada ao bias médio, como na inicialização em campo)
        if env.sensor_noise:
            delta_q_bias = env._euler_zyx_para_quat(*env.bias_att_rad)
            quat_init_imu = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(quat_init_imu, q_real, delta_q_bias)
            R_imu = self._quat_para_matriz(quat_init_imu)
            self.heading_virtual = float(np.arctan2(R_imu[1, 0], R_imu[0, 0]))
        else:
            self.heading_virtual = self.heading_ideal

        # Zera o barômetro relativo na altitude atual da aeronave
        self.z_inicial = float(env.data.qpos[2])
        self.z_ideal_rel = 0.0
        self.z_est_rel = 0.0

        # Projeta trajetória inicial imediatamente para o primeiro passo da rede PPO
        self.future_traj_local = self._gerar_trajetoria_virtual_local(
            env, atualizar_integrador=False
        )
        self.atualizar_visual(env)

    def ao_sair(self, env):
        """Oculta o cilindro azul-ciano ao sair do Modo Piloto Automático."""
        env.ocultar_cilindro_ideal()

    def processar_entrada(self, estado_gamepad, dt: float):
        """Piloto automático mantém cruzeiro reto autônomo (ignora sticks manuais)."""
        pass

    def _avancar_referencia_ideal_visual(self, dt: float):
        """Avança o marcador azul-ciano e a referência de altitude relativa."""
        self.heading_ideal += self.yaw_rate_cmd * dt
        v_xy = self.vel_cmd * np.cos(self.gamma_cmd)
        v_z = self.vel_cmd * np.sin(self.gamma_cmd)

        self.pos_ideal_global += np.array([
            v_xy * dt * np.cos(self.heading_ideal),
            v_xy * dt * np.sin(self.heading_ideal),
            v_z * dt,
        ], dtype=np.float64)
        self.z_ideal_rel += v_z * dt

    def _gerar_trajetoria_virtual_local(self, env, atualizar_integrador: bool = True) -> list[np.ndarray]:
        """Gera os 30 pontos futuros no referencial LOCAL usando apenas sensores embarcados."""
        cfg = self.cfg
        dt = env.dt_ia
        sensores = env.sensores_atuais

        R_b2w = self._quat_para_matriz(sensores.quat)
        R_w2b = R_b2w.T
        yaw_atual = float(np.arctan2(R_b2w[1, 0], R_b2w[0, 0]))

        if cfg.usar_heading_hold:
            if atualizar_integrador:
                self.heading_virtual += self.yaw_rate_cmd * dt
                self.heading_virtual = float(np.arctan2(
                    np.sin(self.heading_virtual), np.cos(self.heading_virtual)
                ))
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

        vz_body_est = -(R_b2w[2, 0] / max(R_b2w[2, 2], 0.2)) * sensores.vx_ar
        v_bird_world_est = R_b2w @ np.array(
            [sensores.vx_ar, 0.0, vz_body_est], dtype=np.float64
        )

        # Decompõe erro de velocidade longitudinal em relação à proa psi_ref
        c_p, s_p = np.cos(psi_ref), np.sin(psi_ref)
        v_erro_world = v_cmd_world - v_bird_world_est
        v_erro_lon = c_p * v_erro_world[0] + s_p * v_erro_world[1]

        # 2. Integrador longitudinal (aguarda estabilização inicial ao entrar no modo)
        if atualizar_integrador and self.passos_no_modo > cfg.passos_estabilizacao_lon:
            self.erro_acumulado_world[0] = float(np.clip(
                self.erro_acumulado_world[0] + v_erro_lon * dt,
                -cfg.limite_erro_virtual_m,
                cfg.limite_erro_virtual_m,
            ))

        erro_lon_total = self.erro_acumulado_world[0]

        # Controle lateral puramente proporcional ao erro de proa (sem windup)
        erro_yaw = float(np.arctan2(np.sin(psi_ref - yaw_atual), np.cos(psi_ref - yaw_atual)))
        erro_lat_total = float(np.clip(
            cfg.kp_yaw * erro_yaw,
            -cfg.limite_erro_lat_m,
            cfg.limite_erro_lat_m,
        ))

        erro_rel_global = np.array([
            c_p * erro_lon_total - s_p * erro_lat_total,
            s_p * erro_lon_total + c_p * erro_lat_total,
            self.erro_acumulado_world[2],
        ], dtype=np.float64)

        # 3. Correção vertical pelo barômetro relativo
        if cfg.usar_barometro:
            z_baro_rel = float(env.data.qpos[2]) - self.z_inicial
            if env.sensor_noise:
                z_baro_sujo = (
                    cfg.passo_baro_m * np.floor(z_baro_rel / cfg.passo_baro_m)
                    + float(env.np_random.normal(0.0, cfg.sigma_baro_m))
                )
                self.z_est_rel = (
                    (1.0 - cfg.beta_comp_baro) * (self.z_est_rel + v_bird_world_est[2] * dt)
                    + cfg.beta_comp_baro * z_baro_sujo
                )
            else:
                self.z_est_rel = z_baro_rel

            erro_rel_global[2] = self.z_ideal_rel - self.z_est_rel

        # Saturação final de segurança para manter a rede na zona treinada
        norma_xy = float(np.linalg.norm(erro_rel_global[:2]))
        if norma_xy > cfg.limite_erro_virtual_m:
            erro_rel_global[:2] *= cfg.limite_erro_virtual_m / norma_xy
        erro_rel_global[2] = float(np.clip(
            erro_rel_global[2], -cfg.limite_erro_virtual_m, cfg.limite_erro_virtual_m
        ))

        self.erro_virtual_atual_world = erro_rel_global.copy()

        # 4. Projeção dos 30 pontos futuros a partir do erro virtual atual
        pontos_rel_global = [erro_rel_global.copy()]
        pos_acum = erro_rel_global.copy()
        psi_k = psi_ref

        for _ in range(env.lim_fut):
            psi_k += self.yaw_rate_cmd * dt
            pos_acum = pos_acum + np.array([
                v_xy_cmd * dt * np.cos(psi_k),
                v_xy_cmd * dt * np.sin(psi_k),
                v_z_cmd * dt,
            ], dtype=np.float64)
            pontos_rel_global.append(pos_acum.copy())

        self.pontos_virtuais_rel_global = pontos_rel_global
        return [R_w2b @ p for p in pontos_rel_global[1:]]

    def calcular_acao(self, env, obs=None) -> np.ndarray:
        """Executa inferência determinística da política PPO com a trajetória virtual local."""
        obs_ia = env.montar_obs_com_trajetoria(self.future_traj_local)
        action, _ = self.modelo_ppo.predict(obs_ia, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def atualizar_apos_fisica(self, env):
        """Atualiza referência ideal e recalcula a trajetória virtual após o passo físico."""
        self.passos_no_modo += 1
        self._avancar_referencia_ideal_visual(env.dt_ia)
        self.future_traj_local = self._gerar_trajetoria_virtual_local(
            env, atualizar_integrador=True
        )

    def atualizar_visual(self, env):
        """Atualiza as 6 esferas mocap e o cilindro azul-ciano da trajetória nominal."""
        env.atualizar_mocap_esferas(self.pontos_virtuais_rel_global)
        if self.cfg.mostrar_cilindro_ideal:
            env.atualizar_cilindro_ideal(
                self.pos_ideal_global, self.heading_ideal, self.gamma_cmd
            )
        else:
            env.ocultar_cilindro_ideal()

    def formatar_telemetria(self, env) -> str:
        """Exibe erro real em relação ao cilindro ideal e erro virtual visto pela rede."""
        pos_real = env.data.qpos[:3]
        erro_real_vec = pos_real - self.pos_ideal_global

        c, s = np.cos(self.heading_ideal), np.sin(self.heading_ideal)
        real_lon = c * erro_real_vec[0] + s * erro_real_vec[1]
        real_lat = -s * erro_real_vec[0] + c * erro_real_vec[1]
        real_z = erro_real_vec[2]

        est_vec = self.erro_virtual_atual_world
        est_lon = c * est_vec[0] + s * est_vec[1]
        est_lat = -s * est_vec[0] + c * est_vec[1]
        est_z = est_vec[2]

        return (
            f"Real(Lon,Lat,Z)=({real_lon:+.2f},{real_lat:+.2f},{real_z:+.2f})m | "
            f"EstAlvo=({est_lon:+.2f},{est_lat:+.2f},{est_z:+.2f})m"
        )


if __name__ == "__main__":
    # Permite executar modoPilotoAuto.py isoladamente via orquestrador unificado
    from simuladorUnificado import (
        ConfigGamepad,
        ConfigSimulador,
        carregar_modelo_ppo,
        executar_simulador,
    )

    cfg_sim = ConfigSimulador()
    modelo = carregar_modelo_ppo(cfg_sim.model_path)
    executar_simulador(
        modos=[ModoPilotoAuto(modelo, ConfigModoPilotoAuto())],
        cfg_sim=cfg_sim,
        cfg_gp=ConfigGamepad(),
    )
