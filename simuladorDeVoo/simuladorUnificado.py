import time
from dataclasses import dataclass
import numpy as np
import mujoco
import pygame

from collections import deque

from ambienteOrnitos28112026 import OrnitoEnv
from modoManual import ConfigModoManual, ModoManual
from modoGuiado import ConfigModoGuiado, ModoGuiado
from modoPilotoAuto import ConfigModoPilotoAuto, ModoPilotoAuto

try:
    from graficosOrnitos import TelemetriaOrnitos, handle_flight_plots
    GRAFICOS_DISPONIVEIS = True
except ImportError:
    GRAFICOS_DISPONIVEIS = False


# ==============================================================================
# CONFIGURAÇÕES SEM NÚMEROS MÁGICOS
# ==============================================================================
@dataclass
class ConfigGamepad:
    """Mapeamento do controle genérico PS2 USB (Dayly) via pygame."""

    # Eixos dos analógicos (ajuste ativando debug_controle=True se necessário)
    eixo_esq_x: int = 0
    eixo_esq_y: int = 1
    eixo_dir_x: int = 3
    eixo_dir_y: int = 4

    hat_dpad_idx: int = 0
    zona_morta: float = 0.12

    # Botões (índices típicos de controle PS2 USB no pygame; confira com debug_controle=True)
    botao_trava_x: int = 2   # Botão X -> trava comandos no Modo Manual
    botao_l1: int = 4        # Botão L1 -> alterna câmera ("livre" <-> "fpv") ao soltar
    botao_r1: int = 5        # Botão R1 -> alterna modo de voo ao soltar
    botao_reset: int = 9     # Botão START -> reinicia o voo

    debug_controle: bool = False  # Mostra eixos, hats e botões pressionados no terminal (1 Hz)


@dataclass
class ConfigSimulador:
    """Parâmetros gerais do simulador unificado."""

    xml_path: str = "./Modelos XML/Current_Model.xml"
    model_path: str = (
        "C:/Users/pedro/Desktop/Ornitos/models/"
        "PPO_Voo_Reto_Coreless_Random_1/PPO_Voo_Reto_Coreless_Random_1_7999680_steps.zip"
    )

    param_randomization: bool = False
    sensor_noise: bool = True    # False = sensores ideais | True = bias + ruído realista
    normalizar_obs: bool = True  # SEMPRE True para modelos treinados com observação normalizada
    visualizar_vento: bool = True

    # Cadência da visualização (1.0 = tempo real | 0.5 = câmera lenta 2x)
    escala_tempo: float = 1.0
    altitude_reset_m: float = 0.5

    desligar_asa_upstroke: bool = False     # True = zera aerodinâmica e visibilidade na subida
    alpha_asa_upstroke: float = 0.08       # 0.0 = totalmente invisível | 0.08 = efeito "fantasma"

    # Câmera Livre vs. Câmera FPV (alternada pelo botão L1)
    modo_camera_inicial: str = "livre"
    distancia_camera_livre: float = 6.0
    elevacao_camera_livre: float = -18.0
    distancia_camera_fpv: float = 5.0
    elevacao_camera_fpv: float = -10.0
    offset_lookat_fpv_m: float = 0.65   # Desloca o foco à frente do bico para enquadrar a cobra
    suavizacao_camera_fpv: float = 0.05 # Filtra a vibração de 4.5 Hz do batimento das asas
    zfar_camera_mult: float = 250.0     # Garante visibilidade total do grid do chão desde t=0

    # Telemetria e gráficos ao fechar
    freq_print_hz: float = 1.0
    abrir_graficos_ao_sair: bool = False
    flag_grafico: str = "action_4_actual"

    janela_pitch_efetivo_s: float = 1.0     # Janela temporal para cancelar o batimento (s)
    suavizacao_pitch_efetivo: float = 0.25  # Polimento final sobre a janela (0..1)


@dataclass
class EstadoGamepad:
    """Leitura instantânea e padronizada do controle (CIMA e DIREITA são sempre positivos)."""

    esq_x: float = 0.0
    esq_y: float = 0.0
    dir_x: float = 0.0
    dir_y: float = 0.0
    dpad_x: int = 0
    dpad_y: int = 0

    # Eventos de clique único (disparados apenas ao soltar o botão; segurar não repete)
    l1_clicado: bool = False
    r1_clicado: bool = False
    x_clicado: bool = False
    reset_clicado: bool = False


@dataclass
class LeituraSensores:
    """Última leitura dos 13 sensores embarcados (já pós-ruído, em unidades físicas)."""

    quat: np.ndarray
    pqr: np.ndarray
    qj: np.ndarray
    vx_ar: float


# ==============================================================================
# UTILITÁRIO DE CARREGAMENTO DA REDE NEURAL (CARREGADO UMA ÚNICA VEZ)
# ==============================================================================
def carregar_modelo_ppo(model_path: str):
    """Carrega a política PPO em CPU para baixa latência passo a passo."""
    from stable_baselines3 import PPO

    print(f"[IA] Carregando modelo PPO: {model_path}")
    modelo = PPO.load(model_path, device="cpu")
    print("[IA] Modelo carregado com sucesso.\n")
    return modelo


# ==============================================================================
# LEITOR DE GAMEPAD UNIFICADO (PYGAME)
# ==============================================================================
class LeitorGamepadUnificado:
    """Gerencia a leitura dos dois analógicos, D-Pad e detecção de borda dos botões."""

    def __init__(self, cfg: ConfigGamepad):
        self.cfg = cfg
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError(
                "Nenhum controle detectado! Conecte o controle USB e lembre-se "
                "de ligar o LED ANALOG antes de executar."
            )

        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        self.num_eixos = self.joy.get_numaxes()
        self.num_hats = self.joy.get_numhats()
        self.num_botoes = self.joy.get_numbuttons()

        # Estados anteriores para detecção de borda de soltura (apertar e soltar)
        self._l1_prev = False
        self._r1_prev = False
        self._x_prev = False
        self._reset_prev = False

        print(
            f"[CONTROLE] Conectado: '{self.joy.get_name()}' | "
            f"Eixos: {self.num_eixos} | Hats: {self.num_hats} | Botões: {self.num_botoes}"
        )
        print("[DICA] Certifique-se de que o LED ANALOG do controle esteja aceso.\n")

    def _ler_stick_normalizado(self, idx_x: int, idx_y: int) -> tuple[float, float]:
        """Aplica zona morta radial e padroniza CIMA = +1.0, DIREITA = +1.0."""
        rx = self.joy.get_axis(idx_x) if 0 <= idx_x < self.num_eixos else 0.0
        ry = self.joy.get_axis(idx_y) if 0 <= idx_y < self.num_eixos else 0.0

        mag = float(np.hypot(rx, ry))
        if mag <= self.cfg.zona_morta:
            return 0.0, 0.0

        mag_escalada = min((mag - self.cfg.zona_morta) / (1.0 - self.cfg.zona_morta), 1.0)
        nx = (rx / mag) * mag_escalada
        ny = (ry / mag) * mag_escalada
        # No pygame, eixo Y para CIMA é negativo -> inverte para CIMA = +1.0
        return float(nx), float(-ny)

    def _ler_botao(self, idx: int) -> bool:
        if 0 <= idx < self.num_botoes:
            return bool(self.joy.get_button(idx))
        return False

    def ler(self) -> EstadoGamepad:
        pygame.event.pump()

        esq_x, esq_y = self._ler_stick_normalizado(self.cfg.eixo_esq_x, self.cfg.eixo_esq_y)
        dir_x, dir_y = self._ler_stick_normalizado(self.cfg.eixo_dir_x, self.cfg.eixo_dir_y)

        dpad_x, dpad_y = 0, 0
        if 0 <= self.cfg.hat_dpad_idx < self.num_hats:
            dpad_x, dpad_y = self.joy.get_hat(self.cfg.hat_dpad_idx)

        l1_atual = self._ler_botao(self.cfg.botao_l1)
        r1_atual = self._ler_botao(self.cfg.botao_r1)
        x_atual = self._ler_botao(self.cfg.botao_trava_x)
        reset_atual = self._ler_botao(self.cfg.botao_reset)

        # Dispara apenas na borda de soltura (apertar e soltar -> segurar não alterna)
        l1_clicado = self._l1_prev and (not l1_atual)
        r1_clicado = self._r1_prev and (not r1_atual)
        x_clicado = self._x_prev and (not x_atual)
        reset_clicado = self._reset_prev and (not reset_atual)

        self._l1_prev = l1_atual
        self._r1_prev = r1_atual
        self._x_prev = x_atual
        self._reset_prev = reset_atual

        return EstadoGamepad(
            esq_x=esq_x,
            esq_y=esq_y,
            dir_x=dir_x,
            dir_y=dir_y,
            dpad_x=int(dpad_x),
            dpad_y=int(dpad_y),
            l1_clicado=l1_clicado,
            r1_clicado=r1_clicado,
            x_clicado=x_clicado,
            reset_clicado=reset_clicado,
        )

    def debug_string(self) -> str:
        eixos = [round(self.joy.get_axis(i), 2) for i in range(self.num_eixos)]
        hats = [self.joy.get_hat(i) for i in range(self.num_hats)]
        botoes_ativos = [i for i in range(self.num_botoes) if self.joy.get_button(i)]
        return f"Eixos={eixos} | Hats={hats} | Botoes={botoes_ativos}"

    def fechar(self):
        pygame.quit()


# ==============================================================================
# AMBIENTE FÍSICO UNIFICADO (NÚCLEO MUJOCO COMPARTILHADO POR TODOS OS MODOS)
# ==============================================================================
class AmbienteSimuladorUnificado(OrnitoEnv):
    """
    Estende OrnitoEnv para desacoplar a física, sensores e renderização dos modos de voo:
      - Reserva slots fixos na cena do usuário:
          slot 0 : seta de vento
          slot 1 : cilindro azul-ciano da rota ideal (Piloto Automático)
          slot 2 : esfera azul da posição ideal (Piloto Automático)
          slot 3+: cápsulas verdes de rastro
      - Lê os 13 sensores uma única vez por passo (50 Hz), mantém o histórico de 25 frames
        e permite a qualquer modo de IA injetar seus 30 pontos futuros locais.
      - Controla câmera Livre vs. FPV (alternada via botão L1).
    """

    SLOTS_RESERVADOS = 3
    INDICES_MOCAP_ESFERAS = (0, 6, 12, 18, 24, 30)

    def __init__(self, cfg_sim: ConfigSimulador):
        super().__init__(
            param_randomization=cfg_sim.param_randomization,
            sensor_noise=cfg_sim.sensor_noise,
            normalizar_obs=cfg_sim.normalizar_obs,
            xml_path=cfg_sim.xml_path,
            visualizar_vento=cfg_sim.visualizar_vento,
        )
        self.cfg_sim = cfg_sim
        self.modo_camera_atual = (
            cfg_sim.modo_camera_inicial
            if cfg_sim.modo_camera_inicial in ("livre", "fpv")
            else "livre"
        )
        self.mostrar_esferas_atual = True
        self._cam_yaw_suave_rad = 0.0
        self._cam_pitch_suave_deg = 0.0

        n_amostras_hud = max(2, int(round(cfg_sim.janela_pitch_efetivo_s / self.dt_ia)) + 1)
        self._hist_pos_hud = deque(maxlen=n_amostras_hud)
        self._pitch_efetivo_suave_deg = 0.0

        # Amplia o plano de recorte distante (zfar) para o grid do chão aparecer inteiro desde t=0
        self.model.vis.map.zfar = float(cfg_sim.zfar_camera_mult)

        self.sensores_atuais = LeituraSensores(
            quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            pqr=np.zeros(3, dtype=np.float64),
            qj=np.zeros(5, dtype=np.float64),
            vx_ar=float(self.vel_target),
        )

        # Identifica todas as geometrias pertencentes a corpos mocap (esferas de alvo)
        self._mocap_geom_ids = [
            gid for gid in range(self.model.ngeom)
            if self.model.body_mocapid[self.model.geom_bodyid[gid]] != -1
        ]
        self._default_mocap_alpha = {
            gid: float(self.model.geom_rgba[gid, 3]) for gid in self._mocap_geom_ids
        }

        # Identifica apenas as geometrias das asas (exclui cauda e torso)
        self._wing_geom_ids = []
        for gid in range(self.model.ngeom):
            if self.model.geom_fluid[gid, 0] <= 0.0:
                continue
            nome_geom = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            nome_body = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid]
            ) or ""
            identificador = f"{nome_geom} {nome_body}".lower()
            if not any(termo in identificador for termo in ("cauda", "tail", "elev", "prof", "torso")):
                self._wing_geom_ids.append(gid)

        self._wing_fluid_orig = self.model.geom_fluid[self._wing_geom_ids].copy()
        self._wing_alpha_orig = self.model.geom_rgba[self._wing_geom_ids, 3].copy()

    # ---------------- CONTROLES VISUAIS E DE CÂMERA ----------------

    def _inicializar_slots_reservados(self):
        """Inicializa slots 0, 1 e 2 como invisíveis para evitar artefatos no user_scn."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return
        with self.viewer.lock():
            scn = self.viewer.user_scn
            limite = min(self.SLOTS_RESERVADOS, scn.maxgeom)
            for slot in range(limite):
                mujoco.mjv_initGeom(
                    scn.geoms[slot],
                    mujoco.mjtGeom.mjGEOM_NONE,
                    np.zeros(3), np.zeros(3), np.zeros(9),
                    np.zeros(4, dtype=np.float32),
                )
            scn.ngeom = limite

    def _atualizar_diodo_aerodinamico_asas(self):
        """Desativa aerodinâmica e deixa cada asa transparente durante o upstroke."""
        if not self.cfg_sim.desligar_asa_upstroke:
            return

        R_b2w = self.data.body("torso").xmat.reshape(3, 3)
        eixo_cima_world = R_b2w[:, 2]
        vel_torso = self.data.cvel[self.model.body("torso").id, 3:6]
        vel_6d = np.zeros(6, dtype=np.float64)

        for idx, gid in enumerate(self._wing_geom_ids):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel_6d, 0
            )
            vel_rel_cima = float(np.dot(vel_6d[3:6] - vel_torso, eixo_cima_world))

            if vel_rel_cima > 0.0:
                # UPSTROKE: desliga fluido (coluna 0 = 0.0) e deixa asa invisível/fantasma
                self.model.geom_fluid[gid, 0] = 0.0
                self.model.geom_rgba[gid, 3] = self.cfg_sim.alpha_asa_upstroke
            else:
                # DOWNSTROKE: restaura coeficientes aerodinâmicos e opacidade originais
                self.model.geom_fluid[gid, :] = self._wing_fluid_orig[idx]
                self.model.geom_rgba[gid, 3] = self._wing_alpha_orig[idx]

    def definir_visibilidade_esferas(self, visivel: bool):
        """Mostra ou oculta as esferas mocap instantaneamente alterando o canal alpha."""
        self.mostrar_esferas_atual = bool(visivel)
        if self.viewer is not None and self.viewer.is_running():
            with self.viewer.lock():
                for gid in self._mocap_geom_ids:
                    self.model.geom_rgba[gid, 3] = self._default_mocap_alpha[gid] if visivel else 0.0
        else:
            for gid in self._mocap_geom_ids:
                self.model.geom_rgba[gid, 3] = self._default_mocap_alpha[gid] if visivel else 0.0

    def atualizar_mocap_esferas(self, pontos_rel_global: list[np.ndarray]):
        """Posiciona as 6 esferas mocap relativas à posição real atual da aeronave."""
        if not self.render_mode or not self.mostrar_esferas_atual:
            return
        pos_real = self.data.qpos[:3]
        for mocap_i, idx_buf in enumerate(self.INDICES_MOCAP_ESFERAS):
            if mocap_i < self.model.nmocap and idx_buf < len(pontos_rel_global):
                self.data.mocap_pos[mocap_i] = pos_real + pontos_rel_global[idx_buf]

    def atualizar_cilindro_ideal(self, pos_ideal_global: np.ndarray, heading_ideal: float, gamma_cmd: float):
        """Desenha cilindro azul-ciano (slot 1) e marcador esférico (slot 2) da rota nominal."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        dir_ideal = np.array([
            np.cos(gamma_cmd) * np.cos(heading_ideal),
            np.cos(gamma_cmd) * np.sin(heading_ideal),
            np.sin(gamma_cmd),
        ], dtype=np.float64)

        p_tras = pos_ideal_global - 2.5 * dir_ideal
        p_frente = pos_ideal_global + 3.5 * dir_ideal

        with self.viewer.lock():
            scn = self.viewer.user_scn
            if scn.maxgeom < self.SLOTS_RESERVADOS:
                return

            rgba_cilindro = np.array([0.05, 0.55, 0.95, 0.38], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[1],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_cilindro,
            )
            mujoco.mjv_connector(
                scn.geoms[1],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.009,
                p_tras,
                p_frente,
            )

            rgba_ponto = np.array([0.05, 0.75, 1.0, 0.85], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[2],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.045, 0.0, 0.0], dtype=np.float64),
                pos_ideal_global,
                np.eye(3).flatten(),
                rgba_ponto,
            )

            if scn.ngeom < self.SLOTS_RESERVADOS:
                scn.ngeom = self.SLOTS_RESERVADOS

    def ocultar_cilindro_ideal(self):
        """Limpa os slots 1 e 2 (cilindro e esfera azul-ciano) ao sair do Piloto Automático."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return
        with self.viewer.lock():
            scn = self.viewer.user_scn
            for slot in (1, 2):
                if slot < scn.maxgeom:
                    mujoco.mjv_initGeom(
                        scn.geoms[slot],
                        mujoco.mjtGeom.mjGEOM_NONE,
                        np.zeros(3), np.zeros(3), np.zeros(9),
                        np.zeros(4, dtype=np.float32),
                    )

    def _adicionar_capsula_rastro(self):
        """Mantém o rastro verde a partir do slot 3 para preservar vento e cilindro ideal."""
        if self.viewer is None or not self.viewer.is_running():
            return

        pos_atual = self.data.qpos[:3].copy()
        if self.ultima_pos_rastro is None:
            self.ultima_pos_rastro = pos_atual
            return

        with self.viewer.lock():
            scn = self.viewer.user_scn
            offset_slots = self.SLOTS_RESERVADOS
            limite_geoms = min(self.max_rastro, scn.maxgeom - offset_slots)
            if limite_geoms <= 0:
                return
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
            scn.ngeom = max(
                scn.ngeom,
                min(offset_slots + self.rastro_idx, offset_slots + limite_geoms),
            )

        self.ultima_pos_rastro = pos_atual

    def definir_modo_camera(self, modo_camera: str):
        """Define comportamento da câmera ('livre' ou 'fpv') e ajusta enquadramento."""
        modo = modo_camera if modo_camera in ("livre", "fpv") else "livre"
        self.modo_camera_atual = modo

        mat = self.data.body("torso").xmat.reshape(3, 3)
        self._cam_yaw_suave_rad = float(np.arctan2(mat[1, 0], mat[0, 0]))
        self._cam_pitch_suave_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))

        if self.viewer is None or not self.viewer.is_running():
            return

        with self.viewer.lock():
            if modo == "fpv":
                self.viewer.cam.distance = self.cfg_sim.distancia_camera_fpv
                self.viewer.cam.azimuth = float(np.rad2deg(self._cam_yaw_suave_rad))
                self.viewer.cam.elevation = self.cfg_sim.elevacao_camera_fpv + 0.35 * self._cam_pitch_suave_deg
            else:
                self.viewer.cam.distance = self.cfg_sim.distancia_camera_livre
                self.viewer.cam.elevation = self.cfg_sim.elevacao_camera_livre

    def alternar_modo_camera(self) -> str:
        """Alterna entre câmera 'livre' e 'fpv' (acionado pelo botão L1)."""
        novo_modo = "fpv" if self.modo_camera_atual == "livre" else "livre"
        self.definir_modo_camera(novo_modo)
        return novo_modo

    def configurar_camera_inicial(self):
        self.definir_modo_camera(self.modo_camera_atual)
        if self.viewer is None or not self.viewer.is_running():
            return
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = self.data.body("torso").xpos
            if self.modo_camera_atual == "livre":
                self.viewer.cam.azimuth = np.rad2deg(self.heading_angle)

    def _atualizar_camera(self):
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        pos_torso = self.data.body("torso").xpos
        mat = self.data.body("torso").xmat.reshape(3, 3)

        with self.viewer.lock():
            if self.modo_camera_atual == "fpv":
                alpha = float(np.clip(self.cfg_sim.suavizacao_camera_fpv, 0.05, 1.0))
                yaw_alvo = float(np.arctan2(mat[1, 0], mat[0, 0]))
                pitch_alvo_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))

                # Interpolação angular segura (sem salto em +-180°) para evitar tremor do batimento
                delta_yaw = float(np.arctan2(
                    np.sin(yaw_alvo - self._cam_yaw_suave_rad),
                    np.cos(yaw_alvo - self._cam_yaw_suave_rad),
                ))
                self._cam_yaw_suave_rad += alpha * delta_yaw
                self._cam_pitch_suave_deg += alpha * (pitch_alvo_deg - self._cam_pitch_suave_deg)

                dir_frente = np.array([
                    np.cos(self._cam_yaw_suave_rad),
                    np.sin(self._cam_yaw_suave_rad),
                    0.0,
                ], dtype=np.float64)
                self.viewer.cam.lookat[:] = pos_torso + self.cfg_sim.offset_lookat_fpv_m * dir_frente
                self.viewer.cam.distance = self.cfg_sim.distancia_camera_fpv
                self.viewer.cam.azimuth = float(np.rad2deg(self._cam_yaw_suave_rad))
                self.viewer.cam.elevation = (
                    self.cfg_sim.elevacao_camera_fpv + 0.35 * self._cam_pitch_suave_deg
                )
            else:
                self.viewer.cam.lookat[:] = pos_torso

    def _atualizar_hud_overlay(self, modo_ativo):
        """Renderiza telemetria 2D no canto superior esquerdo da janela do MuJoCo."""
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        pos = self.data.qpos[:3].copy()
        vel = self.data.qvel[:3]
        v_total = float(np.linalg.norm(vel))

        # Atitude geométrica do nariz (Roll, Pitch, Yaw)
        mat = self.data.body("torso").xmat.reshape(3, 3)
        roll_deg = float(np.rad2deg(np.arctan2(mat[2, 1], mat[2, 2])))
        pitch_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))
        yaw_deg = float(np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0])))

        # Pitch efetivo (gamma) calculado na janela temporal + suavização leve
        self._hist_pos_hud.append(pos)
        if len(self._hist_pos_hud) >= 2:
            delta_pos = self._hist_pos_hud[-1] - self._hist_pos_hud[0]
            dist_horiz = float(np.hypot(delta_pos[0], delta_pos[1]))
            gamma_bruto_deg = float(np.rad2deg(np.arctan2(delta_pos[2], max(dist_horiz, 1e-6))))
            alpha = float(np.clip(self.cfg_sim.suavizacao_pitch_efetivo, 0.05, 1.0))
            self._pitch_efetivo_suave_deg += alpha * (gamma_bruto_deg - self._pitch_efetivo_suave_deg)

        col_labels = (
            "Modo\n"
            "Pos (X, Y, Z)\n"
            "Vel (Vx, Vy, Vz)\n"
            "Atitude (R, P, Y)\n"
            f"Pitch Efetivo ({self.cfg_sim.janela_pitch_efetivo_s:.1f}s)"
        )
        col_valores = (
            f"{modo_ativo.nome} [{self.modo_camera_atual.upper()}]\n"
            f"{pos[0]:+6.2f}, {pos[1]:+6.2f}, {pos[2]:6.2f} m\n"
            f"{vel[0]:+5.2f}, {vel[1]:+5.2f}, {vel[2]:+5.2f} m/s  (|V|={v_total:4.2f})\n"
            f"{roll_deg:+5.1f}, {pitch_deg:+5.1f}, {yaw_deg:+6.1f} deg\n"
            f"{self._pitch_efetivo_suave_deg:+5.2f} deg"
        )

        # Exibe parâmetros da senoide exclusivamente quando o Modo Manual estiver ativo
        if hasattr(modo_ativo, "freq_hz") and hasattr(modo_ativo, "amp_flap_deg"):
            col_labels += "\nFreq Senoide\nAmp Senoide"
            col_valores += f"\n{modo_ativo.freq_hz:4.2f} Hz\n{modo_ativo.amp_flap_deg:4.1f} deg"

        if hasattr(self.viewer, "set_texts"):
            self.viewer.set_texts([
                (
                    mujoco.mjtFont.mjFONT_SHADOW,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    col_labels,
                    col_valores,
                )
            ])

    # ---------------- SENSORES, OBSERVAÇÕES E LOOP FÍSICO ----------------

    def _get_obs(self):
        """
        Lê os 13 sensores (com ruído se ativo), salva em self.sensores_atuais,
        normaliza e empilha no histórico de 25 frames.
        """
        mat_global_to_local = self.data.body("torso").xmat.reshape(3, 3).T

        quat = self.data.qpos[3:7].copy()
        pqr = self.data.qvel[3:6].copy()
        qj = self.data.qpos[7:12].copy()

        v_pitot_solo = float(self.data.sensor("pitot").data[0])
        v_vento_local_x = float((mat_global_to_local @ self.model.opt.wind)[0])
        vx_ar = v_pitot_solo - v_vento_local_x

        if self.sensor_noise:
            quat, pqr, qj, vx_ar = self._aplicar_ruido_sensores(quat, pqr, qj, vx_ar)

        self.sensores_atuais = LeituraSensores(
            quat=quat.copy(),
            pqr=pqr.copy(),
            qj=qj.copy(),
            vx_ar=float(vx_ar),
        )

        if self.normalizar_obs:
            quat_o, pqr_o, qj_o, vx_o = self._normalizar_frame_sensores(quat, pqr, qj, vx_ar)
        else:
            quat_o, pqr_o, qj_o, vx_o = quat, pqr, qj, vx_ar

        current_obs = np.concatenate([
            quat_o, pqr_o, qj_o, np.array([vx_o], dtype=np.float64), self.my_policy_action
        ])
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

    def montar_obs_com_trajetoria(self, future_traj_local: list[np.ndarray]) -> np.ndarray:
        """
        Combina o histórico de 25 frames (450 floats) com os 30 pontos locais do modo ativo
        (90 floats, em metros -> normalizados se normalizar_obs=True), retornando 540 floats.
        """
        escala_pos = self.cfg_norm.escala_pos_futura if self.normalizar_obs else 1.0
        future_norm = [np.asarray(p, dtype=np.float64) / escala_pos for p in future_traj_local]
        return np.concatenate([
            np.array(self.history, dtype=np.float32).flatten(),
            np.array(future_norm, dtype=np.float32).flatten(),
        ]).astype(np.float32)

    def passo_unificado(self, angular_action: np.ndarray, modo_ativo) -> tuple[np.ndarray, bool]:
        """
        Executa um passo de controle (50 Hz = 10 subpassos de 500 Hz) para qualquer modo de voo.
        Retorna (obs_atualizada, precisa_resetar).
        """
        self.last_policy_action = self.my_policy_action.copy()
        self.my_policy_action = np.asarray(angular_action, dtype=np.float64).copy()
        self.ep_step += 1

        if self.render_mode and getattr(modo_ativo, "mostrar_rastro", True):
            self._adicionar_capsula_rastro()

        for _ in range(self.passos_de_fisica_por_ia):
            potencia_mecanica = np.sum(
                np.abs(self.data.qfrc_actuator[6:11] * self.data.qvel[6:11])
            )
            potencia_eletrica = (potencia_mecanica / 0.50) + 0.8
            self.energia_bateria -= potencia_eletrica * self.dt_sim

            if self.energia_bateria > 0.0:
                self.data.ctrl[:] = self.my_policy_action * self.semiamplitude_rad
            else:
                self.data.qfrc_actuator[6:11] = np.zeros(5)

            self._atualizar_diodo_aerodinamico_asas()
            mujoco.mj_step(self.model, self.data)

            if hasattr(self, "telemetria") and self.telemetria is not None:
                self.telemetria.registrar_passo()

            if (
                np.any(np.abs(self.data.qvel) > 150.0)
                or np.any(np.isnan(self.data.qpos))
                or np.any(np.isnan(self.data.qvel))
            ):
                print("\n[AVISO] Instabilidade numérica (NaN/Infinito) detectada. Reiniciando voo...")
                return np.zeros(self.observation_space.shape, dtype=np.float32), True

        # Atualiza sensores embarcados e histórico (1 única leitura com ruído por passo de 50 Hz)
        obs = self._get_obs()

        # Permite ao modo ativo atualizar integradores/trajetórias com os sensores recém-lidos
        if hasattr(modo_ativo, "atualizar_apos_fisica"):
            modo_ativo.atualizar_apos_fisica(self)

        if self.render_mode and self.viewer is not None and self.viewer.is_running():
            self._atualizar_seta_vento()
            modo_ativo.atualizar_visual(self)
            self._atualizar_camera()
            self._atualizar_hud_overlay(modo_ativo)
            self.viewer.sync()

        bateu_no_chao = float(self.data.qpos[2]) < self.cfg_sim.altitude_reset_m
        if bateu_no_chao:
            print(f"\n[COLISÃO] Aeronave atingiu o solo (Z={self.data.qpos[2]:.2f}m). Reiniciando voo...")
            return obs, True

        return obs, False

    def reset_voo(self, seed=None):
        """Reinicia a física em voo reto nivelado e prepara slots visuais e câmera."""
        obs, info = super().reset(seed=seed)
        self._inicializar_slots_reservados()
        self.configurar_camera_inicial()
        self._hist_pos_hud.clear()
        self._pitch_efetivo_suave_deg = 0.0
        return obs, info


# ==============================================================================
# ORQUESTRADOR PRINCIPAL
# ==============================================================================
def imprimir_resumo_controles(cfg_gp: ConfigGamepad, modos: list):
    nomes_modos = " -> ".join([f"{i}: {m.nome}" for i, m in enumerate(modos)])
    print("=" * 88)
    print("SIMULADOR UNIFICADO - ORNITÓPTERO")
    print("=" * 88)
    print(f"Modos carregados ({len(modos)}): {nomes_modos}")
    print("-" * 88)
    print(f"  - Botão R1 (idx {cfg_gp.botao_r1})    : Alternar modo de voo (ao soltar)")
    print(f"  - Botão L1 (idx {cfg_gp.botao_l1})    : Alternar câmera Livre <-> FPV (ao soltar)")
    print(f"  - Botão START (idx {cfg_gp.botao_reset}) : Reiniciar voo em altitude nominal")
    print(f"  - Botão X (idx {cfg_gp.botao_trava_x})     : Travar/destravar analógicos no Modo Manual")
    print("  - [Horizonte / FPV]   : Stick Dir (Arfagem/Guinada) e D-Pad Cima/Baixo (Velocidade)")
    print("  - [Modo Manual] D-Pad : Frequência (Cima/Baixo) e Amplitude (Dir/Esq)")
    print("  - [Modo Manual] Sticks: Coletivo q2/q4 (Esq Y), Profundor (Dir Y), Aileron (Dir X)")
    print("=" * 88 + "\n")


def executar_simulador(
    modos: list = None,
    cfg_sim: ConfigSimulador = None,
    cfg_gp: ConfigGamepad = None,
):
    cfg_sim = cfg_sim if cfg_sim is not None else ConfigSimulador()
    cfg_gp = cfg_gp if cfg_gp is not None else ConfigGamepad()

    if not modos:
        modelo = carregar_modelo_ppo(cfg_sim.model_path)
        modos = [
            ModoPilotoAuto(modelo, ConfigModoPilotoAuto()),
            ModoGuiado(modelo, referencial="horizonte", cfg=ConfigModoGuiado()),
            ModoGuiado(modelo, referencial="fpv", cfg=ConfigModoGuiado()),
            ModoManual(ConfigModoManual()),
        ]

    controle = LeitorGamepadUnificado(cfg_gp)
    env = AmbienteSimuladorUnificado(cfg_sim)
    env.set_render_mode(True)

    telemetria = None
    if cfg_sim.abrir_graficos_ao_sair and GRAFICOS_DISPONIVEIS:
        telemetria = TelemetriaOrnitos(env)
        env.telemetria = telemetria

    idx_modo = 0
    modo_atual = modos[idx_modo]

    obs, _ = env.reset_voo()
    for m in modos:
        m.resetar_estado()
    modo_atual.ao_entrar(env)

    # Sincroniza o frame inicial (t=0) com as esferas já posicionadas pelo modo ativo
    if env.viewer is not None and env.viewer.is_running():
        mujoco.mj_forward(env.model, env.data)
        env.viewer.sync()

    imprimir_resumo_controles(cfg_gp, modos)
    print(f"[MODO ATIVO] {modo_atual.nome} | [CÂMERA] {env.modo_camera_atual.upper()}\n")

    passos_por_print = max(1, int(round((1.0 / cfg_sim.freq_print_hz) / env.dt_ia)))
    dt_alvo = env.dt_ia / max(cfg_sim.escala_tempo, 1e-3)

    try:
        while env.viewer is not None and env.viewer.is_running():
            t_inicio = time.perf_counter()

            estado_gp = controle.ler()

            # 1. Troca de câmera pelo botão L1 (borda de soltura -> Livre <-> FPV)
            if estado_gp.l1_clicado:
                cam_nova = env.alternar_modo_camera()
                rotulo_cam = "FPV (Perseguição)" if cam_nova == "fpv" else "LIVRE (Mouse)"
                print(f"\n>>> [CÂMERA (L1)] Modo de visualização: {rotulo_cam} <<<\n")

            # 2. Troca de modo pelo botão R1 (borda de soltura -> segurar não alterna)
            if estado_gp.r1_clicado:
                if len(modos) > 1:
                    modo_atual.ao_sair(env)
                    idx_modo = (idx_modo + 1) % len(modos)
                    modo_atual = modos[idx_modo]
                    modo_atual.ao_entrar(env)
                    print(f"\n>>> [TROCA DE MODO (R1)] Modo atual: {modo_atual.nome} <<<\n")
                else:
                    print(f"\n>>> [R1] Apenas 1 modo carregado no momento: {modo_atual.nome} <<<\n")

            # 3. Reset manual pelo botão START
            if estado_gp.reset_clicado:
                print("\n[RESET] Reiniciando aeronave na condição inicial...\n")
                obs, _ = env.reset_voo()
                for m in modos:
                    m.resetar_estado()
                modo_atual.ao_entrar(env)
                continue

            # 4. Atualiza entradas do modo ativo e calcula ação de 5 juntas
            modo_atual.processar_entrada(estado_gp, env.dt_ia)
            action = modo_atual.calcular_acao(env, obs)

            # 5. Avança física de 500 Hz (10 passos) e visuais
            obs, precisa_resetar = env.passo_unificado(action, modo_atual)

            if precisa_resetar:
                obs, _ = env.reset_voo()
                for m in modos:
                    m.resetar_estado()
                modo_atual.ao_entrar(env)
                continue

            # 6. Telemetria periódica no terminal
            if env.ep_step % passos_por_print == 0:
                pos = env.data.qpos[:3]
                vel = float(np.linalg.norm(env.data.qvel[:3]))
                mat = env.data.body("torso").xmat.reshape(3, 3)
                pitch_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))
                roll_deg = float(np.rad2deg(np.arctan2(mat[2, 1], mat[2, 2])))
                yaw_deg = float(np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0])))

                linha = (
                    f"t={env.data.time:5.1f}s | [{modo_atual.nome}] [Cam:{env.modo_camera_atual.upper()}] "
                    f"Z={pos[2]:5.2f}m | V={vel:4.2f}m/s | "
                    f"RPY=({roll_deg:+5.1f},{pitch_deg:+5.1f},{yaw_deg:+6.1f})° | "
                    f"{modo_atual.formatar_telemetria(env)}"
                )
                if cfg_gp.debug_controle:
                    linha += f" | {controle.debug_string()}"
                # guloso
                # print(linha)

            # 7. Mantém cadência em tempo real (50 Hz / escala_tempo)
            restante = dt_alvo - (time.perf_counter() - t_inicio)
            if restante > 0.0:
                time.sleep(restante)

    except KeyboardInterrupt:
        print("\nSimulação encerrada pelo usuário.")

    finally:
        env.close()
        controle.fechar()
        if telemetria is not None and cfg_sim.abrir_graficos_ao_sair:
            handle_flight_plots(telemetria, flag=cfg_sim.flag_grafico, janela_s=1.0)


if __name__ == "__main__":
    cfg_sim = ConfigSimulador()
    modelo_ppo = carregar_modelo_ppo(cfg_sim.model_path)

    modos_ativos = [
        ModoPilotoAuto(modelo_ppo, ConfigModoPilotoAuto()),
        ModoGuiado(modelo_ppo, referencial="horizonte", cfg=ConfigModoGuiado()),
        ModoGuiado(modelo_ppo, referencial="fpv", cfg=ConfigModoGuiado()),
        ModoManual(ConfigModoManual()),
    ]
    executar_simulador(
        modos=modos_ativos,
        cfg_sim=cfg_sim,
        cfg_gp=ConfigGamepad(),
    )
