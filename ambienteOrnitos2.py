import time
from collections import deque
from dataclasses import dataclass
import numpy as np
import mujoco
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces


# ==============================================================================
# CHAVES GLOBAIS PADRÃO (PODEM SER SOBRESCRITAS VIA ARGUMENTOS NO __init__)
# ==============================================================================
XML_PATH = "Modelos XML/Peregrin_Model_ScotchYoke.xml"

MODO_COMANDO = "protocolar"        # "aleatorio" (treino geral) | "protocolar" (rampas fixas)
PARAM_RANDOMIZATION = False        # Estágio 2: Física, aerodinâmica e vento 3D
LAUNCH_RANDOMIZATION = True        # Posição (esfera 25 cm), roll/pitch e velocidades iniciais
SENSOR_NOISE = True                # Estágio 3: Bias por episódio + ruído gaussiano nos 13 sensores
NORMALIZAR_OBS = True              # SEMPRE TRUE - Normalização por constantes fixas (portável para C/ESP32)

HABILITAR_ARFAGEM_GUINADA = True  # False = mantém voo reto; True = ativa transições em step()

VISUALIZAR_VENTO = True            # Exibe seta 1m acima da aeronave se houver vento (1.0 m/s = 1.0 m)

MAX_STEPS = 1500


# ==============================================================================
# CONFIGURAÇÕES SEM NÚMEROS MÁGICOS (DATACLASSES)
# ==============================================================================
@dataclass(frozen=True)
class ConfigLancamento:
    # Posição inicial aleatória uniforme no volume de uma esfera centrada em [0, 0, z_inicial_nominal]
    raio_pos_inicial_m: float = 0.25

    # Velocidade alvo por episódio (m/s) — faixa sustentável para o Peregrin_Model_4.xml
    vel_target_base: float = 6.25
    faixa_vel_target_m_s: tuple = (4.8, 6.25)

    # Velocidade inicial como múltiplo de vel_target, com limites absolutos de segurança (m/s)
    faixa_vel_inicial_mult: tuple = (0.75, 1.15)
    vel_inicial_min_m_s: float = 4.0
    vel_inicial_max_m_s: float = 8.0
    tempo_rampa_vel_s: float = 2.0

    # Atitude inicial de lançamento (graus)
    roll_inicial_max_deg: float = 15.0
    pitch_inicial_min_deg: float = 15.0  # Negativo no quatérnion => nariz para cima (+15°)
    pitch_inicial_max_deg: float = 2.0   # Positivo no quatérnion => nariz para baixo (-2°)

    # Comandos de arfagem/guinada (usados quando HABILITAR_ARFAGEM_GUINADA = True)
    intervalo_comando_s: float = 3.0
    tempo_transicao_protocolar_s: float = 2.0
    faixa_gamma_protocolar_deg: tuple = (-25.0, 15.0)  # Ex.: (-25.0, 10.0) para faixa mais conservadora


@dataclass(frozen=True)
class ConfigRandomizacao:
    # Tabela III de Cai et al. adaptada ao modelo
    faixa_damping: tuple = (0.9, 1.1)            # Multiplicador em dof_damping[6:11]
    faixa_atuador: tuple = (0.9, 1.1)            # Multiplicador em kp e forcerange (queda de bateria)
    faixa_massa_inercia: tuple = (0.9, 1.1)      # Multiplicador em body_mass e body_inertia
    faixa_com_m: tuple = (-0.03, 0.03)           # Deslocamento de CoM (±3 cm)
    faixa_com_m_ajuste: tuple = (-0.005, 0.005)  # Ajuste fino assimétrico entre asas (±5 mm)
    faixa_coef_aero: tuple = (0.7, 1.3)          # Multiplicador nos 5 fluidcoef (geom_fluid[:, 1:6])
    faixa_massa_adicionada: tuple = (0.9, 1.1)   # Multiplicador em m_A e I_A (geom_fluid[:, 6:12])

    # Vento constante por episódio no referencial global (m/s)
    vento_x_max: float = 0.25
    vento_y_max: float = 0.25
    vento_z_max: float = 0.4
    vento_z_min: float = 0.2  # (negativo)

    # Corpos principais que recebem perturbação de CoM (4 elipsoides de Cai et al.)
    corpos_com_principais: tuple = ("torso", "asa_esq", "asa_dir", "cauda")


@dataclass(frozen=True)
class ConfigRuidoSensores:
    # 1) Atitude / Quatérnion (EKF Pixhawk): bias por episódio + ruído por passo (graus)
    bias_roll_pitch_deg: float = 1.5
    bias_yaw_deg: float = 2.5
    sigma_atitude_deg: float = 0.75

    # 2) Giroscópio p, q, r (rad/s)
    bias_pqr_rad_s: float = 0.02
    sigma_pqr_rad_s: float = 0.04

    # 3) Posição angular das 5 juntas qj (rad)
    bias_qj_rad: float = 0.02
    sigma_qj_rad: float = 0.012

    # 4) Tubo de Pitot 4525DO (m/s e fator de escala)
    bias_pitot_m_s: float = 0.15
    faixa_escala_pitot: tuple = (0.97, 1.03)
    sigma_pitot_m_s: float = 0.12


@dataclass(frozen=True)
class ConfigNormalizacao:
    # Constantes fixas (replicar exatamente estes mesmos valores no firmware em C)
    escala_pqr: float = 5.0         # rad/s -> ~[-1, 1] em voo nominal
    offset_pitot: float = 6.25      # m/s   -> cruzeiro centralizado em 0.0
    escala_pitot: float = 4.0       # m/s   -> [0, 7.8] m/s mapeado em ~[-0.95, +1.0]
    escala_pos_futura: float = 3.0  # m     -> horizonte de 30 passos + raio de 3m em ~[-1, 1.8]


# ==============================================================================
# AMBIENTE PRINCIPAL
# ==============================================================================
class OrnitoEnv(gym.Env):
    def __init__(
        self,
        num_steps=MAX_STEPS,
        modo_comando=MODO_COMANDO,
        launch_randomization=LAUNCH_RANDOMIZATION,
        habilitar_arfagem_guinada=HABILITAR_ARFAGEM_GUINADA,
        param_randomization=PARAM_RANDOMIZATION,
        sensor_noise=SENSOR_NOISE,
        normalizar_obs=NORMALIZAR_OBS,
        xml_path=XML_PATH,
        visualizar_vento=VISUALIZAR_VENTO,
        cfg_lanc: ConfigLancamento = None,
        cfg_rand: ConfigRandomizacao = None,
        cfg_ruido: ConfigRuidoSensores = None,
        cfg_norm: ConfigNormalizacao = None,
    ):
        super(OrnitoEnv, self).__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.num_steps = num_steps
        # "aleatorio" para o treinamento da IA | "protocolar" para rampas/testes padronizados
        self.modo_comando = modo_comando

        # Chaves de configuração de estágio
        self.launch_randomization = bool(launch_randomization)
        self.habilitar_arfagem_guinada = bool(habilitar_arfagem_guinada)
        self.param_randomization = bool(param_randomization)
        self.sensor_noise = bool(sensor_noise)
        self.normalizar_obs = bool(normalizar_obs)
        self.visualizar_vento = bool(visualizar_vento)

        self.cfg_lanc = cfg_lanc if cfg_lanc is not None else ConfigLancamento()
        self.cfg_rand = cfg_rand if cfg_rand is not None else ConfigRandomizacao()
        self.cfg_ruido = cfg_ruido if cfg_ruido is not None else ConfigRuidoSensores()
        self.cfg_norm = cfg_norm if cfg_norm is not None else ConfigNormalizacao()

        # Atuadores (5 motores)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)

        # Observação: ((13 sensores + 5 ações) * 25 frames) + (30 pontos futuro * 3 coords) = 540
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(540,), dtype=np.float32)

        # Variáveis para gravação de dados para simular comportamento no ESP32
        self.buffer_sensores = []
        self.gravacao_concluida = False

        # Contador de episódios para carrossel de direções em torno de Z
        self.ep_counter = 0
        self.multidir_counter = 0
        self.heading_angle = 0.0

        # Filtro e Frequências
        self.dt_ia = 0.02  # -> 50 Hz
        self.dt_sim = self.model.opt.timestep  # 0.002 s -> 500 Hz
        self.passos_de_fisica_por_ia = int(round(self.dt_ia / self.dt_sim))  # 10 passos

        self.last_policy_action = np.zeros(5, dtype=np.float64)
        self.my_policy_action = np.zeros(5, dtype=np.float64)

        self.lim_hist = 25
        self.num_sensores_frame = 18  # 13 sensores + 5 ações anteriores
        self.history = deque(maxlen=self.lim_hist)

        self.max_rastro = 150
        self.rastro_idx = 0
        self.ultima_pos_rastro = None

        self.energia_bateria = float("inf")

        self.render_mode = False
        self.viewer = None

        # Valores iniciais nominais (re-sorteados a cada reset() quando launch_randomization=True)
        self.vel_target_base = float(self.cfg_lanc.vel_target_base)
        self.vel_target = self.vel_target_base
        self.vel_inicial = self.vel_target_base
        self.z_inicial_nominal = 50.0
        self.lim_area = 3.0

        # Parâmetros para currículo interno
        self.enable_curriculo = False
        self.global_step = 0
        self.passo_final_rampa = max(1.0, self.num_steps - MAX_STEPS)

        self.pitch_max_atual = np.deg2rad(4.0)
        self.pitch_min_atual = np.deg2rad(-4.0)
        self.yaw_rate_max_atual = np.deg2rad(4.0)

        # Variáveis de Navegação 3D
        self.ultimo_tempo_comando = 0.0
        self.target_heading = 0.0
        self.target_yaw_rate = 0.0
        self.target_gamma = 0.0
        self.vel_dinamica_target = self.vel_target

        self.tempo_rampa_vel = float(self.cfg_lanc.tempo_rampa_vel_s)
        self.gerador_step = 0

        self.lim_fut = 30
        self.target_buffer = deque(maxlen=self.lim_fut + 1)
        self.pos_alvo_gerador = np.array([0.0, 0.0, self.z_inicial_nominal], dtype=np.float64)

        self.ep_step = 0
        self.amplitude_rad = np.deg2rad(np.array([100.0, 70.0, 100.0, 70.0, 80.0], dtype=np.float64))
        self.semiamplitude_rad = self.amplitude_rad / 2.0

        self.vel_video = 1.0  # Velocidade de reprodução do vídeo (1.0 = tempo real, 3.0 = 3x mais rápido)

        self.initial_gamma_rand = 0.0

        # Velocidade máxima das manivelas no Scotch Yoke (31.416 rad/s = 5.0 Hz)
        self.omega_max_crank = 31.416

        # Mapeamento dinâmico: atuador -> índice DOF em qvel/qfrc_actuator
        # No Peregrin_Model_ScotchYoke.xml resulta em [11, 7, 14, 9, 10]
        self.act_dof_ids = np.array([
            int(self.model.jnt_dofadr[self.model.actuator_trnid[i, 0]])
            for i in range(self.model.nu)
        ], dtype=int)

        # Guarda os parâmetros físicos nominais para restauração limpa a cada reset()
        self._salvar_parametros_nominais()

        # Biases fixos por episódio (atualizados no reset() se sensor_noise=True)
        self._zerar_biases_sensores()

    ################ AUXILIARES DE RANDOMIZAÇÃO, RUÍDO E QUATÉRNIONS ################

    def _salvar_parametros_nominais(self):
        """Armazena cópias profundas dos parâmetros nominais do XML e resolve IDs dinamicamente."""
        self.default_dof_damping = self.model.dof_damping.copy()
        self.default_body_mass = self.model.body_mass.copy()
        self.default_body_inertia = self.model.body_inertia.copy()
        self.default_body_ipos = self.model.body_ipos.copy()
        self.default_geom_fluid = self.model.geom_fluid.copy()
        self.default_actuator_gainprm = self.model.actuator_gainprm.copy()
        self.default_actuator_biasprm = self.model.actuator_biasprm.copy()
        self.default_actuator_forcerange = self.model.actuator_forcerange.copy()
        self.default_wind = self.model.opt.wind.copy()

        # Corpos dinâmicos da aeronave (exclui worldbody=0 e esferas mocap)
        self.robot_body_ids = [
            bid for bid in range(1, self.model.nbody)
            if self.model.body_mocapid[bid] == -1
        ]

        # Corpos principais que recebem deslocamento de CoM (±3 cm)
        self.com_body_ids = []
        for nome in self.cfg_rand.corpos_com_principais:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, nome)
            if bid > 0:
                self.com_body_ids.append(bid)

        # Geometrias com modelo fluidodinâmico de elipsoide ativo (geom_fluid[:, 0] > 0)
        self.aero_geom_ids = [
            gid for gid in range(self.model.ngeom)
            if self.default_geom_fluid[gid, 0] > 0.0
        ]

    def _restaurar_parametros_nominais(self):
        """Restaura o modelo físico para o estado exato do XML antes de cada episódio."""
        self.model.dof_damping[:] = self.default_dof_damping
        self.model.body_mass[:] = self.default_body_mass
        self.model.body_inertia[:] = self.default_body_inertia
        self.model.body_ipos[:] = self.default_body_ipos
        self.model.geom_fluid[:] = self.default_geom_fluid
        self.model.actuator_gainprm[:] = self.default_actuator_gainprm
        self.model.actuator_biasprm[:] = self.default_actuator_biasprm
        self.model.actuator_forcerange[:] = self.default_actuator_forcerange
        self.model.opt.wind[:] = self.default_wind

    def _aplicar_randomizacao_dominio(self):
        """Aplica randomização física, aerodinâmica e de vento no MjModel."""
        rng = self.np_random
        cfg = self.cfg_rand

        # 1. Joint Damping nas 5 juntas atuadas (DOFs 6..10; 0..5 pertencem à freejoint)
        fatores_damp = rng.uniform(cfg.faixa_damping[0], cfg.faixa_damping[1], size=5)
        self.model.dof_damping[6:11] = self.default_dof_damping[6:11] * fatores_damp

        # 2. Ganho (kp) e limite de torque: multiplicador ÚNICO global (queda de bateria)
        fator_atuador = float(rng.uniform(cfg.faixa_atuador[0], cfg.faixa_atuador[1]))
        self.model.actuator_gainprm[:, 0] = self.default_actuator_gainprm[:, 0] * fator_atuador
        self.model.actuator_biasprm[:, 1] = self.default_actuator_biasprm[:, 1] * fator_atuador
        self.model.actuator_forcerange[:, :] = (
            self.default_actuator_forcerange * fator_atuador
        )

        # 3. Massa e Inércia dos links da aeronave (mesmo fator por link preserva positividade)
        for bid in self.robot_body_ids:
            fator_m = rng.uniform(cfg.faixa_massa_inercia[0], cfg.faixa_massa_inercia[1])
            self.model.body_mass[bid] = self.default_body_mass[bid] * fator_m
            self.model.body_inertia[bid] = self.default_body_inertia[bid] * fator_m

        # 4. Posição do Centro de Massa (CoM)
        # Sorteia deslocamento simétrico para o par de asas + ajuste assimétrico (±5 mm)
        pos_asa_base = rng.uniform(cfg.faixa_com_m[0], cfg.faixa_com_m[1], size=3)

        for bid in self.com_body_ids:
            nome_corpo = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            ajuste_asas = rng.uniform(cfg.faixa_com_m_ajuste[0], cfg.faixa_com_m_ajuste[1], size=3)

            if nome_corpo == "asa_esq":
                # Asa Esquerda: +X frente, +Y esquerda (envergadura), +Z cima
                delta_com = pos_asa_base + ajuste_asas

            elif nome_corpo == "asa_dir":
                # Asa Direita: espelhada em Y (-pos_asa_base) + ajuste assimétrico
                delta_com = np.array([
                    pos_asa_base[0] + ajuste_asas[0],
                    -pos_asa_base[1] + ajuste_asas[1],
                    pos_asa_base[2] + ajuste_asas[2],
                ], dtype=np.float64)

            else:
                # Torso e cauda: ±3 cm independentes nos 3 eixos (X, Y, Z)
                delta_com = rng.uniform(cfg.faixa_com_m[0], cfg.faixa_com_m[1], size=3)

            self.model.body_ipos[bid] = self.default_body_ipos[bid] + delta_com

        # 5. Coeficientes Aerodinâmicos globais no episódio (mesmo ar para todas as superfícies)
        # Índices em geom_fluid[:, 1:6]: [CD_blunt, CD_slender, CD_angular, CK, CM]
        fatores_aero_episodio = rng.uniform(cfg.faixa_coef_aero[0], cfg.faixa_coef_aero[1], size=5)
        fatores_added_episodio = rng.uniform(
            cfg.faixa_massa_adicionada[0], cfg.faixa_massa_adicionada[1], size=6
        )

        for gid in self.aero_geom_ids:
            self.model.geom_fluid[gid, 1:6] = (
                self.default_geom_fluid[gid, 1:6] * fatores_aero_episodio
            )
            self.model.geom_fluid[gid, 6:12] = (
                self.default_geom_fluid[gid, 6:12] * fatores_added_episodio
            )

        # 6. Vento 3D global (m/s)
        self.model.opt.wind[:] = np.array([
            rng.uniform(-cfg.vento_x_max, cfg.vento_x_max),
            rng.uniform(-cfg.vento_y_max, cfg.vento_y_max),
            rng.uniform(-cfg.vento_z_min, cfg.vento_z_max),
        ], dtype=np.float64)

    def _sortear_posicao_esfera(self, centro: np.ndarray, raio_max: float) -> np.ndarray:
        """Sorteia ponto uniformemente distribuído no volume de uma esfera de raio raio_max."""
        rng = self.np_random
        dir_esfera = rng.normal(0.0, 1.0, size=3)
        norma_dir = float(np.linalg.norm(dir_esfera))
        if norma_dir > 1e-12:
            dir_esfera /= norma_dir
        raio = raio_max * (rng.random() ** (1.0 / 3.0))
        return centro + raio * dir_esfera

    def _zerar_biases_sensores(self):
        self.bias_att_rad = np.zeros(3, dtype=np.float64)
        self.bias_pqr = np.zeros(3, dtype=np.float64)
        self.bias_qj = np.zeros(5, dtype=np.float64)
        self.bias_pitot = 0.0
        self.escala_pitot = 1.0

    def _sortear_biases_sensores(self):
        """Sorteia erros sistemáticos fixos (calibração/montagem) válidos para todo o episódio."""
        rng = self.np_random
        cfg = self.cfg_ruido

        rp_rad = np.deg2rad(cfg.bias_roll_pitch_deg)
        yaw_rad = np.deg2rad(cfg.bias_yaw_deg)
        self.bias_att_rad = np.array([
            rng.uniform(-rp_rad, rp_rad),
            rng.uniform(-rp_rad, rp_rad),
            rng.uniform(-yaw_rad, yaw_rad),
        ], dtype=np.float64)

        self.bias_pqr = rng.uniform(-cfg.bias_pqr_rad_s, cfg.bias_pqr_rad_s, size=3)
        self.bias_qj = rng.uniform(-cfg.bias_qj_rad, cfg.bias_qj_rad, size=5)
        self.bias_pitot = float(rng.uniform(-cfg.bias_pitot_m_s, cfg.bias_pitot_m_s))
        self.escala_pitot = float(rng.uniform(cfg.faixa_escala_pitot[0], cfg.faixa_escala_pitot[1]))

    @staticmethod
    def _euler_zyx_para_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
        """Constrói quatérnion unitário (w, x, y, z) para rotação intrínseca Z-Y-X."""
        qz = np.array([np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)], dtype=np.float64)
        qy = np.array([np.cos(pitch_rad / 2.0), 0.0, np.sin(pitch_rad / 2.0), 0.0], dtype=np.float64)
        qx = np.array([np.cos(roll_rad / 2.0), np.sin(roll_rad / 2.0), 0.0, 0.0], dtype=np.float64)

        q_zy = np.zeros(4, dtype=np.float64)
        q_zyx = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_zy, qz, qy)
        mujoco.mju_mulQuat(q_zyx, q_zy, qx)
        return q_zyx

    def _aplicar_ruido_sensores(self, quat_real, pqr_real, qj_real, vx_ar_real):
        """Aplica bias por episódio + ruído branco gaussiano mantendo ||quat|| == 1."""
        rng = self.np_random
        cfg = self.cfg_ruido

        # 1. Quatérnion: perturbação angular composta por multiplicação de quatérnios
        sigma_att_rad = np.deg2rad(cfg.sigma_atitude_deg)
        delta_rpy = self.bias_att_rad + rng.normal(0.0, sigma_att_rad, size=3)
        delta_q = self._euler_zyx_para_quat(delta_rpy[0], delta_rpy[1], delta_rpy[2])

        quat_ruidoso = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(quat_ruidoso, np.ascontiguousarray(quat_real, dtype=np.float64), delta_q)
        norma_q = np.linalg.norm(quat_ruidoso)
        if norma_q > 1e-12:
            quat_ruidoso /= norma_q

        # 2. Giroscópio p, q, r
        pqr_ruidoso = pqr_real + self.bias_pqr + rng.normal(0.0, cfg.sigma_pqr_rad_s, size=3)

        # 3. Posição angular das juntas qj
        qj_ruidoso = qj_real + self.bias_qj + rng.normal(0.0, cfg.sigma_qj_rad, size=5)

        # 4. Velocidade aerodinâmica do Pitot (escala + bias + ruído branco)
        vx_ruidoso = (
            vx_ar_real * self.escala_pitot
            + self.bias_pitot
            + float(rng.normal(0.0, cfg.sigma_pitot_m_s))
        )

        return quat_ruidoso, pqr_ruidoso, qj_ruidoso, vx_ruidoso

    def _normalizar_frame_sensores(self, quat, pqr, qj, vx_ar):
        """Normaliza os 13 sensores usando constantes fixas."""
        cfg = self.cfg_norm
        pqr_norm = pqr / cfg.escala_pqr
        qj_norm = qj / self.semiamplitude_rad
        vx_norm = (vx_ar - cfg.offset_pitot) / cfg.escala_pitot
        return quat, pqr_norm, qj_norm, vx_norm

    ################ MÉTODOS DO AMBIENTE ################

    def _atualizar_seta_vento(self):
        """Desenha uma seta 1m acima da aeronave na direção e magnitude do vento (1m/s = 1m)."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        vento = self.model.opt.wind
        norma_vento = float(np.linalg.norm(vento))

        with self.viewer.lock():
            scn = self.viewer.user_scn
            if scn.maxgeom < 1:
                return

            if not self.visualizar_vento or norma_vento <= 1e-4:
                mujoco.mjv_initGeom(
                    scn.geoms[0],
                    mujoco.mjtGeom.mjGEOM_NONE,
                    np.zeros(3), np.zeros(3), np.zeros(9),
                    np.zeros(4, dtype=np.float32),
                )
                return

            p_inicio = self.data.qpos[:3] + np.array([0.0, 0.0, 1.0], dtype=np.float64)
            p_fim = p_inicio + vento

            rgba_vento = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[0],
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_vento,
            )
            mujoco.mjv_connector(
                scn.geoms[0],
                mujoco.mjtGeom.mjGEOM_ARROW,
                0.05,
                p_inicio,
                p_fim,
            )
            if scn.ngeom < 1:
                scn.ngeom = 1

    def imprimir_diagnostico_episodio(self):
        """Imprime um relatório detalhado de todos os parâmetros randomizados e vieses do episódio."""
        sep = "=" * 88
        sub = "-" * 88

        def _fator_seguro(atual, nominal):
            return np.divide(
                atual,
                nominal,
                out=np.ones_like(atual, dtype=np.float64),
                where=np.abs(nominal) > 1e-12,
            )

        print(f"\n{sep}")
        print(f"DIAGNÓSTICO DO EPISÓDIO | Seed: {getattr(self, 'last_seed', 'N/A')}")
        print(
            f"Passos executados: {self.ep_step}/{MAX_STEPS} ({self.data.time:.2f} s) | "
            f"Launch Rand: {self.launch_randomization} | "
            f"Arfagem/Guinada: {self.habilitar_arfagem_guinada}"
        )
        print(
            f"Modo: {self.modo_comando} | Domain Rand: {self.param_randomization} | "
            f"Sensor Noise: {self.sensor_noise}"
        )
        print(sep)

        # ----------------------------------------------------------------------
        # 1. CONDIÇÕES INICIAIS DE LANÇAMENTO E VENTO GLOBAL
        # ----------------------------------------------------------------------
        pos_nom = np.array([0.0, 0.0, self.z_inicial_nominal])
        pos_ini = getattr(self, "pos_inicial", pos_nom)
        delta_pos_cm = (pos_ini - pos_nom) * 100.0
        dist_esfera_cm = float(np.linalg.norm(delta_pos_cm))
        mult_vel = self.vel_inicial / max(self.vel_target, 1e-9)

        vento = self.model.opt.wind
        norma_vento = float(np.linalg.norm(vento))

        print("[1] LANÇAMENTO E VENTO 3D GLOBAL")
        print(
            f"  Posição Inicial (m)  : [{pos_ini[0]:+.3f}, {pos_ini[1]:+.3f}, {pos_ini[2]:+.3f}] "
            f"(Δ = [{delta_pos_cm[0]:+.2f}, {delta_pos_cm[1]:+.2f}, {delta_pos_cm[2]:+.2f}] cm | r = {dist_esfera_cm:.2f} cm)"
        )
        print(
            f"  Velocidade Alvo      : {self.vel_target:.3f} m/s (Base: {self.vel_target_base:.2f} m/s) | "
            f"Gamma Protocolar: {self.initial_gamma_rand:+.2f}°"
        )
        print(
            f"  Velocidade Inicial   : {self.vel_inicial:.3f} m/s ({mult_vel * 100.0:5.1f}% de vel_target)"
        )
        print(
            f"  Atitude Inicial (°)  : Roll = {getattr(self, 'roll_init_deg', 0.0):+6.2f}° | "
            f"Pitch = {getattr(self, 'pitch_init_deg', 0.0):+6.2f}° | "
            f"Heading = {np.rad2deg(self.heading_angle):+7.2f}°"
        )
        print(
            f"  Vento Global (m/s)   : Vx = {vento[0]:+.3f} | Vy = {vento[1]:+.3f} | "
            f"Vz = {vento[2]:+.3f} (||V|| = {norma_vento:.3f} m/s)"
        )

        # ----------------------------------------------------------------------
        # 2. MASSA, INÉRCIA E CENTRO DE MASSA (CoM) POR CORPO DA AERONAVE
        # ----------------------------------------------------------------------
        print(f"\n{sub}")
        print("[2] MASSA, INÉRCIA E DESLOCAMENTO DE CoM POR CORPO (body_mass / body_ipos)")
        massa_total_nom = 0.0
        massa_total_atual = 0.0

        for bid in self.robot_body_ids:
            nome_corpo = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            m_nom = float(self.default_body_mass[bid])
            m_cur = float(self.model.body_mass[bid])
            fator_m = (m_cur / m_nom) if m_nom > 1e-12 else 1.0

            massa_total_nom += m_nom
            massa_total_atual += m_cur

            ipos_cur = self.model.body_ipos[bid]
            delta_com_mm = (ipos_cur - self.default_body_ipos[bid]) * 1000.0
            iner_cur = self.model.body_inertia[bid]

            print(
                f"  {nome_corpo:<14s}: Massa = {m_cur * 1000.0:6.2f} g ({fator_m * 100.0:5.1f}%) | "
                f"ΔCoM = [{delta_com_mm[0]:+6.2f}, {delta_com_mm[1]:+6.2f}, {delta_com_mm[2]:+6.2f}] mm | "
                f"Inércia = [{iner_cur[0]:.2e}, {iner_cur[1]:.2e}, {iner_cur[2]:.2e}] kg·m²"
            )

        print(
            f"  {'MASSA TOTAL':<14s}: {massa_total_atual * 1000.0:6.2f} g "
            f"(Nominal: {massa_total_nom * 1000.0:6.2f} g | {(massa_total_atual / max(massa_total_nom, 1e-9)) * 100.0:5.1f}%)"
        )

        # ----------------------------------------------------------------------
        # 3. ATUADORES E AMORTECIMENTO DAS 5 JUNTAS
        # ----------------------------------------------------------------------
        print(f"\n{sub}")
        print("[3] ATUADORES (kp, Torque Máx) E AMORTECIMENTO VISCOSO POR JUNTA (dof_damping)")
        for idx_act in range(self.model.nu):
            nome_act = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, idx_act) or f"act_{idx_act}"
            dof_idx = 6 + idx_act

            damp_nom = float(self.default_dof_damping[dof_idx])
            damp_cur = float(self.model.dof_damping[dof_idx])
            mult_damp = (damp_cur / damp_nom) if damp_nom > 1e-12 else 1.0

            kp_nom = float(self.default_actuator_gainprm[idx_act, 0])
            kp_cur = float(self.model.actuator_gainprm[idx_act, 0])
            mult_kp = (kp_cur / kp_nom) if kp_nom > 1e-12 else 1.0

            tau_max = float(self.model.actuator_forcerange[idx_act, 1])

            print(
                f"  {nome_act:<14s}: kp = {kp_cur:6.2f} ({mult_kp * 100.0:5.1f}%) | "
                f"τ_máx = ±{tau_max:5.3f} N·m | "
                f"Damping = {damp_cur:.4f} N·m·s/rad ({mult_damp * 100.0:5.1f}%)"
            )

        # ----------------------------------------------------------------------
        # 4. COEFICIENTES AERODINÂMICOS E MASSA/INÉRCIA ADICIONADAS POR SUPERFÍCIE
        # ----------------------------------------------------------------------
        print(f"\n{sub}")
        print("[4] AERODINÂMICA DE ELIPSOIDE POR SUPERFÍCIE (geom_fluid)")
        for gid in self.aero_geom_ids:
            nome_geom = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if not nome_geom:
                bid_pai = int(self.model.geom_bodyid[gid])
                nome_pai = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid_pai) or f"body_{bid_pai}"
                nome_geom = f"{nome_pai}_geom_{gid}"

            f_nom = self.default_geom_fluid[gid, 1:6]
            f_cur = self.model.geom_fluid[gid, 1:6]
            m_coef = _fator_seguro(f_cur, f_nom)

            ma_nom = self.default_geom_fluid[gid, 6:9]
            ma_cur = self.model.geom_fluid[gid, 6:9]
            m_ma = _fator_seguro(ma_cur, ma_nom)

            ia_nom = self.default_geom_fluid[gid, 9:12]
            ia_cur = self.model.geom_fluid[gid, 9:12]
            m_ia = _fator_seguro(ia_cur, ia_nom)

            print(f"  Superfície: {nome_geom}")
            print(
                f"    Coef. Aero : CD_blunt={f_cur[0]:.3f} ({m_coef[0]*100:5.1f}%) | "
                f"CD_slender={f_cur[1]:.3f} ({m_coef[1]*100:5.1f}%) | "
                f"CD_ang={f_cur[2]:.3f} ({m_coef[2]*100:5.1f}%) | "
                f"CK={f_cur[3]:.3f} ({m_coef[3]*100:5.1f}%) | "
                f"CM={f_cur[4]:.3f} ({m_coef[4]*100:5.1f}%)"
            )
            print(
                f"    Added Mass : m_A = [{ma_cur[0]:.4f}, {ma_cur[1]:.4f}, {ma_cur[2]:.4f}] kg "
                f"(mult: [{m_ma[0]*100:5.1f}%, {m_ma[1]*100:5.1f}%, {m_ma[2]*100:5.1f}%])"
            )
            print(
                f"    Added Iner.: I_A = [{ia_cur[0]:.2e}, {ia_cur[1]:.2e}, {ia_cur[2]:.2e}] kg·m² "
                f"(mult: [{m_ia[0]*100:5.1f}%, {m_ia[1]*100:5.1f}%, {m_ia[2]*100:5.1f}%])"
            )

        # ----------------------------------------------------------------------
        # 5. VIESES FIXOS DOS 13 SENSORES NO EPISÓDIO
        # ----------------------------------------------------------------------
        print(f"\n{sub}")
        print("[5] VIESES SISTEMÁTICOS DOS SENSORES (BIASES FIXOS DO EPISÓDIO)")
        att_deg = np.rad2deg(self.bias_att_rad)
        pqr_deg = np.rad2deg(self.bias_pqr)
        qj_deg = np.rad2deg(self.bias_qj)

        print(
            f"  Atitude (EKF)        : ΔRoll = {att_deg[0]:+.3f}° | ΔPitch = {att_deg[1]:+.3f}° | ΔYaw = {att_deg[2]:+.3f}°"
        )
        print(
            f"  Giroscópio (p, q, r) : [{self.bias_pqr[0]:+.4f}, {self.bias_pqr[1]:+.4f}, {self.bias_pqr[2]:+.4f}] rad/s "
            f"([{pqr_deg[0]:+.2f}, {pqr_deg[1]:+.2f}, {pqr_deg[2]:+.2f}] °/s)"
        )
        print(
            f"  Juntas q1..q5 (bias) : [{', '.join(f'{v:+.4f}' for v in self.bias_qj)}] rad "
            f"([{', '.join(f'{v:+.2f}°' for v in qj_deg)}])"
        )
        print(
            f"  Tubo de Pitot        : Escala = {self.escala_pitot:.4f} ({self.escala_pitot * 100.0:5.1f}%) | "
            f"Bias = {self.bias_pitot:+.4f} m/s"
        )
        print(f"{sep}\n")

    def _adicionar_capsula_rastro(self):
        """Adiciona 1 cápsula nova a cada 20ms a partir do slot 1 (preserva a seta do vento)."""
        if self.viewer is None or not self.viewer.is_running():
            return

        pos_atual = self.data.qpos[:3].copy()

        if self.ultima_pos_rastro is None:
            self.ultima_pos_rastro = pos_atual
            return

        with self.viewer.lock():
            scn = self.viewer.user_scn
            offset_slots = 1
            limite_geoms = min(self.max_rastro, scn.maxgeom - offset_slots)
            if limite_geoms <= 0:
                return
            slot = offset_slots + (self.rastro_idx % limite_geoms)

            rgba_verde = np.array([0.1, 0.55, 0.2, 0.75], dtype=np.float32)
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

    def _exportar_amostras_c(self, obs, max_amostras=100, nome_arquivo="sensores_voo.h"):
        if self.gravacao_concluida:
            return

        self.buffer_sensores.append(obs)

        if len(self.buffer_sensores) >= max_amostras:
            with open(nome_arquivo, "w") as f:
                f.write("#ifndef SENSORES_VOO_H\n#define SENSORES_VOO_H\n\n")
                f.write("// Look-up table gerada automaticamente pelo MuJoCo\n")
                f.write(f"// Duração: ~{max_amostras * self.dt_ia:.2f} segundos ({max_amostras} amostras)\n\n")
                f.write(f"const int NUM_AMOSTRAS = {max_amostras};\n")
                f.write(f"const int NUM_SENSORES = {len(obs)};\n\n")
                f.write(f"const float sensores_voo[{max_amostras}][{len(obs)}] = {{\n")

                for amostra in self.buffer_sensores:
                    linha = ", ".join([f"{val:.6f}f" for val in amostra])
                    f.write(f"    {{{linha}}},\n")

                f.write("};\n\n#endif // SENSORES_VOO_H\n")

            print(f"\n[EXPORTAÇÃO] Matriz de {max_amostras}x{len(obs)} salva com sucesso em '{nome_arquivo}'!")
            self.gravacao_concluida = True

    def set_global_step(self, step_atual):
        self.global_step = step_atual

    def set_curriculo(self):
        alfa = min(max(self.global_step / self.passo_final_rampa, 0.0), 1.0)
        self.pitch_max_atual = np.deg2rad(15.0) + alfa * (np.deg2rad(45.0) - np.deg2rad(15.0))
        self.pitch_min_atual = np.deg2rad(-15.0) + alfa * (np.deg2rad(-60.0) - np.deg2rad(-15.0))
        self.yaw_rate_max_atual = np.deg2rad(10.0) + alfa * (np.deg2rad(35.0) - np.deg2rad(10.0))

    def set_render_mode(self, mode: bool):
        self.render_mode = mode
        if mode:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            self.viewer.cam.azimuth = np.rad2deg(self.heading_angle)
            self.viewer.cam.distance = 8.0
            self.viewer.cam.elevation = -20.0
        elif not mode:
            self.viewer = None

    def _obter_cronograma_protocolar(self):
        return [
            # (self.cfg_lanc.tempo_transicao_protocolar_s, self.initial_gamma_rand, 0.0),
            (15.0, 35.0, 0.0),
            # (6.0, 0.0, 5.0),
            # (9.0, 0.0, 0.0),
            # (12.0, 2.0, 10.0),
        ]

    def _sortear_novo_comando(self, flag=None):
        if flag is None:
            flag = self.modo_comando

        self.ultimo_tempo_comando = self.data.time

        if flag == "protocolar":
            cronograma = self._obter_cronograma_protocolar()

            novo_pitch_deg = 0.0
            novo_yaw_rate_deg = 0.0
            for tempo_transicao, pitch_deg, yaw_rate_deg in reversed(cronograma):
                if self.data.time >= tempo_transicao:
                    novo_pitch_deg = pitch_deg
                    novo_yaw_rate_deg = yaw_rate_deg
                    break

            self.target_gamma = np.deg2rad(novo_pitch_deg)
            self.target_yaw_rate = np.deg2rad(novo_yaw_rate_deg)

        elif flag == "aleatorio":
            rng = self.np_random
            limite_delta_pitch = np.deg2rad(8.0)
            gamma_candidato = rng.uniform(self.pitch_min_atual, self.pitch_max_atual)
            self.target_gamma = np.clip(
                gamma_candidato,
                self.target_gamma - limite_delta_pitch,
                self.target_gamma + limite_delta_pitch,
            )

            if rng.random() < 0.30:
                self.target_yaw_rate = 0.0
            else:
                limite_delta_yaw = np.deg2rad(8.0)
                yaw_rate_cand = rng.uniform(-self.yaw_rate_max_atual, self.yaw_rate_max_atual)
                self.target_yaw_rate = np.clip(
                    yaw_rate_cand,
                    self.target_yaw_rate - limite_delta_yaw,
                    self.target_yaw_rate + limite_delta_yaw,
                )

        if self.target_gamma > 0:
            fator_gravidade = 1.0 - (0.45 * np.sin(self.target_gamma))
        else:
            fator_gravidade = 1.0 

        self.vel_dinamica_target = self.vel_target * fator_gravidade

    def _avancar_gerador_alvo(self):
        self.target_heading += self.target_yaw_rate * self.dt_ia
        self.target_heading = np.arctan2(np.sin(self.target_heading), np.cos(self.target_heading))

        beta = min(1.0, (self.gerador_step * self.dt_ia) / self.tempo_rampa_vel)
        vel_atual_gerador = (1.0 - beta) * self.vel_inicial + beta * self.vel_dinamica_target
        self.gerador_step += 1

        v_xy = vel_atual_gerador * np.cos(self.target_gamma)
        v_z = vel_atual_gerador * np.sin(self.target_gamma)

        delta_x = v_xy * self.dt_ia * np.cos(self.target_heading)
        delta_y = v_xy * self.dt_ia * np.sin(self.target_heading)
        delta_z = v_z * self.dt_ia

        self.pos_alvo_gerador += np.array([delta_x, delta_y, delta_z], dtype=np.float64)

    def _compute_reward(self, action):
        # 1. Rastreamento de Posição 3D (Gaussiana)
        dist = np.linalg.norm(self.data.qpos[:3] - self.target_buffer[0])
        r_pos = np.exp(-1.0 * (dist ** 2))

        # 2. Estabilidade Angular 3D compensada pelo vento (permite crabbing em vento lateral)
        vetor_tangente = self.target_buffer[5] - self.target_buffer[0]
        v_solo_ref = vetor_tangente / (5.0 * self.dt_ia)
        v_ar_ref = v_solo_ref - self.model.opt.wind

        dist_xy_ar = np.hypot(v_ar_ref[0], v_ar_ref[1])
        gamma_aero = np.arctan2(v_ar_ref[2], max(dist_xy_ar, 1e-5))
        heading_aero = np.arctan2(v_ar_ref[1], v_ar_ref[0])

        mat = self.data.body("torso").xmat.reshape(3, 3)
        pitch = np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))
        roll = np.arctan2(mat[2, 1], mat[2, 2])
        yaw = np.arctan2(mat[1, 0], mat[0, 0])

        erro_pitch = pitch - gamma_aero
        erro_yaw = np.arctan2(np.sin(yaw - heading_aero), np.cos(yaw - heading_aero))

        roll_coordenado = np.clip(
            -np.arctan2(dist_xy_ar * self.target_yaw_rate, 9.81),
            np.deg2rad(-35.0),
            np.deg2rad(35.0),
        )
        erro_roll = roll - roll_coordenado

        r_att = np.exp(-2.0 * (erro_pitch ** 2 + erro_yaw ** 2 + 0.5 * erro_roll ** 2))

        # 3. Taxa de Rotação do Corpo (Suavidade giroscópica)
        r_omega = np.exp(-0.1 * np.sum(np.square(self.data.qvel[3:6])))

        # 4. Penalidade de Variação Brusca de Ação
        delta_action = action - self.last_policy_action
        r_en = np.sum(np.square(delta_action))

        return 0.5 * r_pos + 0.1 * r_omega + 0.2 * r_att - 0.05 * r_en

    def _get_obs(self):
        mat_global_to_local = self.data.body("torso").xmat.reshape(3, 3).T

        quat = self.data.qpos[3:7].copy()
        pqr = self.data.qvel[3:6].copy()
        qj = self.data.qpos[7:12].copy()

        # Correção do Pitot com vento ativo: velocidade relativa ao ar no eixo X do corpo
        v_pitot_solo = float(self.data.sensor("pitot").data[0])
        v_vento_local_x = float((mat_global_to_local @ self.model.opt.wind)[0])
        vx_ar = v_pitot_solo - v_vento_local_x

        if self.sensor_noise:
            quat, pqr, qj, vx_ar = self._aplicar_ruido_sensores(quat, pqr, qj, vx_ar)

        if self.normalizar_obs:
            quat, pqr, qj, vx_ar = self._normalizar_frame_sensores(quat, pqr, qj, vx_ar)

        current_obs = np.concatenate([quat, pqr, qj, np.array([vx_ar]), self.my_policy_action])
        self.history.append(current_obs)

        escala_pos = self.cfg_norm.escala_pos_futura if self.normalizar_obs else 1.0
        future_traj = []
        for i in range(1, self.lim_fut + 1):
            pos_f_global = self.target_buffer[i] - self.data.qpos[:3]
            pos_f_local = (mat_global_to_local @ pos_f_global) / escala_pos
            future_traj.append(pos_f_local)

        return np.concatenate([
            np.array(self.history, dtype=np.float32).flatten(),
            np.array(future_traj, dtype=np.float32).flatten(),
        ]).astype(np.float32)

    def step(self, angular_action):
        if self.render_mode:
            self.data.mocap_pos[0] = self.target_buffer[0]
            self.data.mocap_pos[1] = self.target_buffer[6]
            self.data.mocap_pos[2] = self.target_buffer[12]
            self.data.mocap_pos[3] = self.target_buffer[18]
            self.data.mocap_pos[4] = self.target_buffer[24]
            self.data.mocap_pos[5] = self.target_buffer[30]
            self._adicionar_capsula_rastro()

        self.last_policy_action = self.my_policy_action.copy()
        self.my_policy_action = np.copy(angular_action)
        self.ep_step += 1

        # Transições de arfagem e guinada controladas pela chave habilitar_arfagem_guinada
        if self.habilitar_arfagem_guinada:
            if self.modo_comando == "protocolar":
                cronograma = self._obter_cronograma_protocolar()
                if any(
                    self.ultimo_tempo_comando < t_trans <= self.data.time
                    for t_trans, _, _ in cronograma
                ):
                    self._sortear_novo_comando("protocolar")
            elif (self.data.time - self.ultimo_tempo_comando) >= self.cfg_lanc.intervalo_comando_s:
                self._sortear_novo_comando(self.modo_comando)

        # Avança o corredor 3D
        self.target_buffer.popleft()
        self._avancar_gerador_alvo()
        self.target_buffer.append(np.copy(self.pos_alvo_gerador))

        # Loop da Física (500 Hz)
        for _ in range(self.passos_de_fisica_por_ia):
            potencia_mecanica = np.sum(np.abs(self.data.qfrc_actuator[self.act_dof_ids] * self.data.qvel[self.act_dof_ids]))
            potencia_eletrica = (potencia_mecanica / 0.50) + 0.8
            self.energia_bateria -= potencia_eletrica * self.dt_sim

            if self.energia_bateria > 0:
                # Escala unidirecional [-1, 1] -> [0, 31.416] rad/s nas 2 manivelas (ESCs)
                self.data.ctrl[0] = 0.5 * (angular_action[0] + 1.0) * self.omega_max_crank
                self.data.ctrl[2] = 0.5 * (angular_action[2] + 1.0) * self.omega_max_crank
                # Servos de pitch das asas e cauda continuam por posição (rad)
                self.data.ctrl[1] = angular_action[1] * self.semiamplitude_rad[1]
                self.data.ctrl[3] = angular_action[3] * self.semiamplitude_rad[3]
                self.data.ctrl[4] = angular_action[4] * self.semiamplitude_rad[4]
            else:
                self.data.qfrc_actuator[self.act_dof_ids] = 0.0
                print("Bateria acabou!")

            mujoco.mj_step(self.model, self.data)

            if hasattr(self, "telemetria") and self.telemetria is not None:
                self.telemetria.registrar_passo()

            if (
                np.any(np.abs(self.data.qvel) > 150)
                or np.any(np.isnan(self.data.qpos))
                or np.any(np.isnan(self.data.qvel))
            ):
                print("Ops... Um erro infinito/NaN aconteceu.")
                obs_segura = np.zeros(self.observation_space.shape, dtype=np.float32)
                return obs_segura, -100.0, True, False, {}

            # Configura a visualização
            if self.render_mode and self.viewer is not None and self.viewer.is_running():
                self._atualizar_seta_vento()
                self.viewer.cam.lookat = self.data.body("torso").xpos
                self.viewer.sync()
                time.sleep(self.dt_sim / self.vel_video)

        obs = self._get_obs()
        reward = self._compute_reward(angular_action)

        mat = self.data.body("torso").xmat.reshape(3, 3)
        pitch = np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))
        roll = np.arctan2(mat[2, 1], mat[2, 2])

        if self.data.time <= 13.0:
            morte_orientacao = abs(pitch) > (np.pi / 2.0) or abs(roll) > (np.pi / 2.0)
        
        dist = np.linalg.norm(self.data.qpos[:3] - self.target_buffer[0])

        terminated = bool(dist > self.lim_area or morte_orientacao)
        if terminated:
            reward -= 30.0

        truncated = bool(self.ep_step >= MAX_STEPS)
        if truncated:
            print("Episódio concluído com sucesso!")
            reward += MAX_STEPS / 100.0

        # if truncated or terminated:
        #     self.imprimir_diagnostico_episodio()

        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        self.ep_step = 0

        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        self.last_seed = seed

        if self.enable_curriculo:
            self.set_curriculo()

        super().reset(seed=seed)
        rng = self.np_random
        cfg_lanc = self.cfg_lanc

        # 1. Restauração nominal + Randomização de Domínio (antes de mj_setConst e mj_resetData)
        self._restaurar_parametros_nominais()
        if self.param_randomization:
            self._aplicar_randomizacao_dominio()

        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)

        # 2. Biases fixos por episódio para os 13 sensores
        if self.sensor_noise:
            self._sortear_biases_sensores()
        else:
            self._zerar_biases_sensores()

        # 3. Direção inicial (carrossel de 8 direções a cada 10 episódios)
        if self.ep_counter % 10 == 0:
            angulos_fixos = [
                0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi,
                -np.pi, -0.75 * np.pi, -0.5 * np.pi, -0.25 * np.pi,
            ]
            self.heading_angle = angulos_fixos[self.multidir_counter]
            self.multidir_counter = (self.multidir_counter + 1) % 8
        else:
            self.heading_angle = float(rng.uniform(-np.pi, np.pi))

        self.ep_counter += 1
        self.target_heading = self.heading_angle
        self.target_yaw_rate = 0.0
        self.target_gamma = 0.0

        # 4. Condições iniciais de lançamento (esfera de 25 cm, velocidades e roll/pitch)
        pos_nominal = np.array([0.0, 0.0, self.z_inicial_nominal], dtype=np.float64)
        if self.launch_randomization:
            # Posição uniforme no volume da esfera de raio cfg_lanc.raio_pos_inicial_m (0,25 m)
            pos_inicial = self._sortear_posicao_esfera(pos_nominal, cfg_lanc.raio_pos_inicial_m)

            # Velocidade alvo na faixa sustentável e velocidade inicial como múltiplo limitado
            self.vel_target = float(
                rng.uniform(cfg_lanc.faixa_vel_target_m_s[0], cfg_lanc.faixa_vel_target_m_s[1])
            )
            mult_v = float(
                rng.uniform(cfg_lanc.faixa_vel_inicial_mult[0], cfg_lanc.faixa_vel_inicial_mult[1])
            )
            self.vel_inicial = float(
                np.clip(self.vel_target * mult_v, cfg_lanc.vel_inicial_min_m_s, cfg_lanc.vel_inicial_max_m_s)
            )

            # Atitude inicial: roll em ±15° e pitch entre -15° (+15° nariz acima) e +2° (-2° abaixo)
            roll_init = np.deg2rad(rng.uniform(-cfg_lanc.roll_inicial_max_deg, cfg_lanc.roll_inicial_max_deg))
            pitch_init = np.deg2rad(rng.uniform(-cfg_lanc.pitch_inicial_min_deg, cfg_lanc.pitch_inicial_max_deg))
        else:
            pos_inicial = pos_nominal.copy()
            self.vel_target = self.vel_target_base
            self.vel_inicial = self.vel_target_base
            roll_init = 0.0
            pitch_init = 0.0

        self.vel_dinamica_target = self.vel_target

        q_init = self._euler_zyx_para_quat(roll_init, pitch_init, self.heading_angle)
        self.data.qpos[0:3] = pos_inicial
        self.data.qpos[3:7] = q_init

        # Guarda condições iniciais do episódio para o relatório pós-voo
        self.pos_inicial = pos_inicial.copy()
        self.roll_init_deg = float(np.rad2deg(roll_init))
        self.pitch_init_deg = float(np.rad2deg(pitch_init))

        # Sorteia o ângulo protocolar do episódio (aplicado apenas se habilitar_arfagem_guinada=True)
        self.initial_gamma_rand = float(
            rng.uniform(cfg_lanc.faixa_gamma_protocolar_deg[0], cfg_lanc.faixa_gamma_protocolar_deg[1])
        )

        # Velocidade inicial alinhada ao eixo longitudinal do lançamento
        mat_init = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat_init, q_init)
        dir_lancamento = mat_init.reshape(3, 3)[:, 0]
        self.data.qvel[0:3] = self.vel_inicial * dir_lancamento

        # 5. Limpeza do histórico e estado interno
        self.history.clear()
        while len(self.history) < self.lim_hist:
            self.history.append(np.zeros(self.num_sensores_frame, dtype=np.float64))

        self.last_policy_action = np.zeros(5, dtype=np.float64)
        self.my_policy_action = np.zeros(5, dtype=np.float64)

        mujoco.mj_forward(self.model, self.data)

        self.energia_bateria = float("inf")

        # Trajetória de referência sempre nasce no centro nominal [0, 0, 50]
        self.ultimo_tempo_comando = self.data.time
        self.pos_alvo_gerador = pos_nominal.copy()
        self.gerador_step = 0
        self.target_buffer.clear()

        self.target_buffer.append(np.copy(self.pos_alvo_gerador))
        for _ in range(self.lim_fut):
            self._avancar_gerador_alvo()
            self.target_buffer.append(np.copy(self.pos_alvo_gerador))

        if self.render_mode:
            self.data.mocap_pos[0] = self.target_buffer[0]
            self.data.mocap_pos[1] = self.target_buffer[6]
            self.data.mocap_pos[2] = self.target_buffer[12]
            self.data.mocap_pos[3] = self.target_buffer[18]
            self.data.mocap_pos[4] = self.target_buffer[24]
            self.data.mocap_pos[5] = self.target_buffer[30]

        self.rastro_idx = 0
        self.ultima_pos_rastro = None
        if self.render_mode and self.viewer is not None:
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
            self._atualizar_seta_vento()

        return self._get_obs(), {}

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
