import time
from dataclasses import dataclass
import numpy as np
import mujoco
import pygame

from ambienteOrnitos2 import OrnitoEnv
from ensaioFlapeio2 import ConfigModoManual, ModoManual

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
    botao_r1: int = 5        # Botão R1 -> alterna modo de voo ao soltar
    botao_reset: int = 9     # Botão START -> reinicia o voo

    debug_controle: bool = True  # Mostra eixos, hats e botões pressionados no terminal (1 Hz)


@dataclass
class ConfigSimulador:
    """Parâmetros gerais do simulador unificado."""

    xml_path: str = "./Modelos XML/Current_Model.xml"
    param_randomization: bool = False
    sensor_noise: bool = False
    normalizar_obs: bool = True
    visualizar_vento: bool = False

    # Cadência da visualização (1.0 = tempo real | 0.5 = câmera lenta 2x)
    escala_tempo: float = 1.0
    altitude_reset_m: float = 0.5
    distancia_camera_inicial: float = 6.0
    elevacao_camera_inicial: float = -18.0

    # Telemetria e gráficos ao fechar
    freq_print_hz: float = 1.0
    abrir_graficos_ao_sair: bool = False
    flag_grafico: str = "action_4_actual"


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
    r1_clicado: bool = False
    x_clicado: bool = False
    reset_clicado: bool = False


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

        r1_atual = self._ler_botao(self.cfg.botao_r1)
        x_atual = self._ler_botao(self.cfg.botao_trava_x)
        reset_atual = self._ler_botao(self.cfg.botao_reset)

        # Dispara apenas na borda de soltura (apertar e soltar -> segurar não alterna)
        r1_clicado = self._r1_prev and (not r1_atual)
        x_clicado = self._x_prev and (not x_atual)
        reset_clicado = self._reset_prev and (not reset_atual)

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
    Estende OrnitoEnv para desacoplar a física e a renderização dos modos de voo:
      - Permite alternar visibilidade das esferas mocap em tempo real.
      - Controla câmera livre vs. FPV conforme o modo ativo.
      - Mantém o histórico de sensores/ações atualizado para transições suaves entre modos.
    """

    def __init__(self, cfg_sim: ConfigSimulador):
        super().__init__(
            param_randomization=cfg_sim.param_randomization,
            sensor_noise=cfg_sim.sensor_noise,
            normalizar_obs=cfg_sim.normalizar_obs,
            xml_path=cfg_sim.xml_path,
            visualizar_vento=cfg_sim.visualizar_vento,
        )
        self.cfg_sim = cfg_sim
        self.modo_camera_atual = "livre"
        self.mostrar_esferas_atual = True
        self.mostrar_rastro_atual = True

        # Identifica todas as geometrias pertencentes a corpos mocap (esferas de alvo)
        self._mocap_geom_ids = [
            gid for gid in range(self.model.ngeom)
            if self.model.body_mocapid[self.model.geom_bodyid[gid]] != -1
        ]
        self._default_mocap_alpha = {
            gid: float(self.model.geom_rgba[gid, 3]) for gid in self._mocap_geom_ids
        }

    def definir_visibilidade_esferas(self, visivel: bool):
        """Mostra ou oculta as esferas mocap instantaneamente alterando o canal alpha."""
        self.mostrar_esferas_atual = bool(visivel)
        for gid in self._mocap_geom_ids:
            self.model.geom_rgba[gid, 3] = self._default_mocap_alpha[gid] if visivel else 0.0

    def definir_modo_camera(self, modo_camera: str):
        """Define comportamento da câmera ('livre' ou 'fpv')."""
        self.modo_camera_atual = modo_camera

    def configurar_camera_inicial(self):
        if self.viewer is None or not self.viewer.is_running():
            return
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = self.data.body("torso").xpos
            self.viewer.cam.distance = self.cfg_sim.distancia_camera_inicial
            self.viewer.cam.elevation = self.cfg_sim.elevacao_camera_inicial
            self.viewer.cam.azimuth = np.rad2deg(self.heading_angle)

    def _atualizar_camera(self):
        if not self.render_mode or self.viewer is None or not self.viewer.is_running():
            return

        pos_torso = self.data.body("torso").xpos
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = pos_torso
            if self.modo_camera_atual == "fpv":
                mat = self.data.body("torso").xmat.reshape(3, 3)
                yaw_deg = float(np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0])))
                pitch_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))
                self.viewer.cam.azimuth = yaw_deg
                self.viewer.cam.elevation = -12.0 + 0.4 * pitch_deg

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

        # Loop físico de 500 Hz (sem sleep por subpasso; a cadência é mantida no loop de 50 Hz)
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

        # Mantém o histórico de sensores e ações sincronizado para futuras transições de modo
        obs = self._get_obs()

        if self.render_mode and self.viewer is not None and self.viewer.is_running():
            self._atualizar_seta_vento()
            modo_ativo.atualizar_visual(self)
            self._atualizar_camera()
            self.viewer.sync()

        bateu_no_chao = float(self.data.qpos[2]) < self.cfg_sim.altitude_reset_m
        if bateu_no_chao:
            print(f"\n[COLISÃO] Aeronave atingiu o solo (Z={self.data.qpos[2]:.2f}m). Reiniciando voo...")
            return obs, True

        return obs, False

    def reset_voo(self, seed=None):
        """Reinicia a física em voo reto nivelado mantendo a configuração de visuais limpa."""
        obs, info = super().reset(seed=seed)
        self.configurar_camera_inicial()
        return obs, info


# ==============================================================================
# ORQUESTRADOR PRINCIPAL
# ==============================================================================
def imprimir_resumo_controles(cfg_gp: ConfigGamepad, modos: list):
    nomes_modos = " -> ".join([f"{i}: {m.nome}" for i, m in enumerate(modos)])
    print("=" * 78)
    print("SIMULADOR UNIFICADO - ORNITÓPTERO")
    print("=" * 78)
    print(f"Modos carregados ({len(modos)}): {nomes_modos}")
    print("-" * 78)
    print(f"  - Botão R1 (idx {cfg_gp.botao_r1})    : Alternar modo de voo (ao soltar)")
    print(f"  - Botão START (idx {cfg_gp.botao_reset}) : Reiniciar voo em altitude nominal")
    print(f"  - Botão X (idx {cfg_gp.botao_trava_x})     : Travar/destravar analógicos no Modo Manual")
    print("  - D-Pad Cima/Baixo    : Ajustar frequência do flapeio (Manual)")
    print("  - D-Pad Dir/Esq       : Ajustar amplitude do flapeio (Manual)")
    print("  - Stick Esq Vertical  : Passo coletivo das asas q2 e q4 (Manual)")
    print("  - Stick Dir Vertical  : Profundor da cauda q5 (Manual)")
    print("  - Stick Dir Horizontal: Ailerons diferenciais q2/q4 ±15° (Manual)")
    print("=" * 78 + "\n")


def executar_simulador(
    modos: list = None,
    cfg_sim: ConfigSimulador = None,
    cfg_gp: ConfigGamepad = None,
):
    cfg_sim = cfg_sim if cfg_sim is not None else ConfigSimulador()
    cfg_gp = cfg_gp if cfg_gp is not None else ConfigGamepad()

    if not modos:
        modos = [ModoManual(ConfigModoManual())]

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
    modo_atual.resetar_estado()
    modo_atual.ao_entrar(env)

    imprimir_resumo_controles(cfg_gp, modos)
    print(f"[MODO ATIVO] {modo_atual.nome}\n")

    passos_por_print = max(1, int(round((1.0 / cfg_sim.freq_print_hz) / env.dt_ia)))
    dt_alvo = env.dt_ia / max(cfg_sim.escala_tempo, 1e-3)

    try:
        while env.viewer is not None and env.viewer.is_running():
            t_inicio = time.perf_counter()

            estado_gp = controle.ler()

            # 1. Troca de modo pelo botão R1 (borda de soltura)
            if estado_gp.r1_clicado:
                if len(modos) > 1:
                    modo_atual.ao_sair(env)
                    idx_modo = (idx_modo + 1) % len(modos)
                    modo_atual = modos[idx_modo]
                    modo_atual.ao_entrar(env)
                    print(f"\n>>> [TROCA DE MODO (R1)] Modo atual: {modo_atual.nome} <<<\n")
                else:
                    print(f"\n>>> [R1] Apenas 1 modo carregado no momento: {modo_atual.nome} <<<\n")

            # 2. Reset manual pelo botão START
            if estado_gp.reset_clicado:
                print("\n[RESET] Reiniciando aeronave na condição inicial...\n")
                obs, _ = env.reset_voo()
                modo_atual.resetar_estado()
                modo_atual.ao_entrar(env)
                continue

            # 3. Atualiza entradas do modo ativo e calcula ação de 5 juntas
            modo_atual.processar_entrada(estado_gp, env.dt_ia)
            action = modo_atual.calcular_acao(env, obs)

            # 4. Avança física de 500 Hz (10 passos) e visuais
            obs, precisa_resetar = env.passo_unificado(action, modo_atual)

            if precisa_resetar:
                obs, _ = env.reset_voo()
                modo_atual.resetar_estado()
                modo_atual.ao_entrar(env)
                continue

            # 5. Telemetria periódica no terminal
            if env.ep_step % passos_por_print == 0:
                pos = env.data.qpos[:3]
                vel = float(np.linalg.norm(env.data.qvel[:3]))
                mat = env.data.body("torso").xmat.reshape(3, 3)
                pitch_deg = float(np.rad2deg(np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))))
                roll_deg = float(np.rad2deg(np.arctan2(mat[2, 1], mat[2, 2])))
                yaw_deg = float(np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0])))

                linha = (
                    f"t={env.data.time:5.1f}s | [{modo_atual.nome}] "
                    f"Z={pos[2]:5.2f}m | V={vel:4.2f}m/s | "
                    f"RPY=({roll_deg:+5.1f},{pitch_deg:+5.1f},{yaw_deg:+6.1f})° | "
                    f"{modo_atual.formatar_telemetria(env)}"
                )
                if cfg_gp.debug_controle:
                    linha += f" | {controle.debug_string()}"
                print(linha)

            # 6. Mantém cadência em tempo real (50 Hz / escala_tempo)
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
    # Sequência preparada para receber futuramente:
    # [ModoPilotoAuto(...), ModoGuiado("horizonte", ...), ModoGuiado("fpv", ...), ModoManual(...)]
    modos_ativos = [
        ModoManual(ConfigModoManual()),
    ]
    executar_simulador(
        modos=modos_ativos,
        cfg_sim=ConfigSimulador(),
        cfg_gp=ConfigGamepad(),
    )
