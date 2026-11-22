import time
from collections import deque
from dataclasses import dataclass
import numpy as np
import mujoco
import mujoco.viewer
import pygame


# ==============================================================================
# CONFIGURAÇÕES EDITÁVEIS (CONE DE MANOBRA, VELOCIDADE E MAPEAMENTO DO CONTROLE)
# ==============================================================================
@dataclass
class ConfigControle:
    # Frequência e horizonte (idênticos ao ambienteOrnitos_3.py)
    dt: float = 0.02               # 50 Hz
    lim_fut: int = 30              # 1 esfera atual (vermelha) + 30 futuros
    max_rastro: int = 250          # Cápsulas verdes atrás da esfera vermelha

    # Velocidade longitudinal (D-pad Cima / Baixo segurado)
    vel_inicial: float = 3.8       # m/s (velocidade da esfera azul ideal)
    vel_min: float = 1.5           # m/s
    vel_max: float = 7.0           # m/s
    accel_lon_m_s2: float = 1.8    # Aceleração longitudinal constante (m/s²)

    # Taxas angulares máximas e acelerações constantes (definem o "cone" suave)
    max_pitch_rate_deg_s: float = 45.0   # Taxa máxima de arfagem (°/s)
    max_yaw_rate_deg_s: float = 40.0     # Taxa máxima de guinada (°/s)
    accel_pitch_deg_s2: float = 90.0     # Aceleração angular de arfagem (°/s²)
    accel_yaw_deg_s2: float = 80.0       # Aceleração angular de guinada (°/s²)

    # Condição inicial
    z_inicial: float = 50.0        # metros
    heading_inicial_deg: float = 0.0

    # Mapeamento do controle genérico PS2 (Dayly) via pygame
    # Nota: Em alguns controles USB genéricos o analógico direito usa (2, 3) ou (3, 2).
    # Ative debug_controle=True para conferir os índices exatos no terminal.
    eixo_stick_dir_x: int = 3
    eixo_stick_dir_y: int = 4
    inverter_pitch: bool = False    # True: stick para CIMA cabra (+pitch)
    inverter_yaw: bool = True      # True: stick para DIREITA gira à direita (-yaw)
    zona_morta: float = 0.12       # Zona morta radial antes da normalização
    hat_dpad_idx: int = 0          # Índice do D-pad (setinhas)
    botao_reset: int = 9           # Botão START (geralmente 9 no PS2) para resetar cena
    debug_controle: bool = True   # Imprime valores crus dos eixos/hat a 1 Hz


# Cena minimalista em memória: sem pássaro, mantendo os 6 mocaps e o grid do Current_Model.xml
SCENE_XML = """
<mujoco model="Controle_Esferas_3D">
    <compiler angle="degree" coordinate="local"/>
    <statistic center="0 0 50" extent="4"/>
    <option timestep="0.02" gravity="0 0 -9.81"/>

    <visual>
        <headlight ambient="0.45 0.45 0.45" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2"/>
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.53 0.81 0.92" rgb2="0.25 0.40 0.45" width="512" height="512"/>
        <texture name="grid" type="2d" builtin="checker" rgb1=".1 .2 .3" rgb2=".2 .3 .4" width="300" height="300"/>
        <material name="grid" texture="grid" texrepeat="64 64" reflectance=".2"/>
    </asset>

    <worldbody>
        <light diffuse=".6 .6 .6" pos="0 0 120" dir="0 0 -1"/>
        <geom name="floor" type="plane" material="grid" size="400 400 0.1"/>

        <body name="target" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0 0 0.65" contype="0" conaffinity="0"/>
        </body>
        <body name="target_fut_4" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0.5 0 0.55" contype="0" conaffinity="0"/>
        </body>
        <body name="target_fut_3" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0.5 0 0.55" contype="0" conaffinity="0"/>
        </body>
        <body name="target_fut_2" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0.5 0 0.55" contype="0" conaffinity="0"/>
        </body>
        <body name="target_fut_1" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0.5 0 0.55" contype="0" conaffinity="0"/>
        </body>
        <body name="target_fut_0" mocap="true" pos="0 0 50">
            <geom type="sphere" size="0.1" rgba="1 0.5 0 0.55" contype="0" conaffinity="0"/>
        </body>
    </worldbody>
</mujoco>
"""


class LeitorGamepadPS2:
    """Lê o analógico direito normalizado no círculo unitário e o D-pad via pygame."""

    def __init__(self, cfg: ConfigControle):
        self.cfg = cfg
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError(
                "Nenhum controle detectado! Conecte o controle USB e lembre-se "
                "de ligar o botão ANALOG antes de executar."
            )

        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        self.num_eixos = self.joy.get_numaxes()
        self.num_hats = self.joy.get_numhats()
        self.num_botoes = self.joy.get_numbuttons()

        print(
            f"[CONTROLE] Conectado: '{self.joy.get_name()}' | "
            f"Eixos: {self.num_eixos} | Hats (D-pad): {self.num_hats} | Botões: {self.num_botoes}"
        )
        print("[DICA] Certifique-se de que o LED ANALOG do controle esteja aceso.\n")

    def ler_comandos(self):
        """
        Retorna (yaw_norm, pitch_norm, dpad_y, reset_pressionado):
          - (yaw_norm, pitch_norm): vetor normalizado dentro do círculo unitário (norma <= 1.0)
          - dpad_y: +1 (cima segurado), -1 (baixo segurado), 0 (neutro)
          - reset_pressionado: bool
        """
        pygame.event.pump()

        rx = self.joy.get_axis(self.cfg.eixo_stick_dir_x) if self.cfg.eixo_stick_dir_x < self.num_eixos else 0.0
        ry = self.joy.get_axis(self.cfg.eixo_stick_dir_y) if self.cfg.eixo_stick_dir_y < self.num_eixos else 0.0

        # Zona morta radial + normalização para o círculo unitário
        mag = float(np.hypot(rx, ry))
        if mag <= self.cfg.zona_morta:
            nx, ny = 0.0, 0.0
        else:
            mag_escalada = min((mag - self.cfg.zona_morta) / (1.0 - self.cfg.zona_morta), 1.0)
            nx = (rx / mag) * mag_escalada
            ny = (ry / mag) * mag_escalada

        yaw_norm = -nx if self.cfg.inverter_yaw else nx
        pitch_norm = -ny if self.cfg.inverter_pitch else ny

        # D-pad (hat vertical): +1 para cima, -1 para baixo
        dpad_y = 0
        if self.cfg.hat_dpad_idx < self.num_hats:
            _, dpad_y = self.joy.get_hat(self.cfg.hat_dpad_idx)

        reset_cmd = False
        if 0 <= self.cfg.botao_reset < self.num_botoes:
            reset_cmd = bool(self.joy.get_button(self.cfg.botao_reset))

        return yaw_norm, pitch_norm, dpad_y, reset_cmd

    def debug_string(self):
        eixos = [round(self.joy.get_axis(i), 2) for i in range(self.num_eixos)]
        hats = [self.joy.get_hat(i) for i in range(self.num_hats)]
        return f"Eixos={eixos} | Hats={hats}"

    def fechar(self):
        pygame.quit()


class SimuladorEsferasControle:
    """Simula a trajetória 3D pilotada por controle com deque histórico e referência reta."""

    INDICES_MOCAP = (0, 6, 12, 18, 24, 30)

    def __init__(self, cfg: ConfigControle):
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

        # Limites convertidos para radianos
        self.max_pitch_rate = np.deg2rad(cfg.max_pitch_rate_deg_s)
        self.max_yaw_rate = np.deg2rad(cfg.max_yaw_rate_deg_s)
        self.accel_pitch = np.deg2rad(cfg.accel_pitch_deg_s2)
        self.accel_yaw = np.deg2rad(cfg.accel_yaw_deg_s2)
        self.heading_inicial = np.deg2rad(cfg.heading_inicial_deg)

        self.target_buffer = deque(maxlen=cfg.lim_fut + 1)
        self.reset()
        self._configurar_camera_inicial()

    @staticmethod
    def _mover_com_aceleracao(atual: float, alvo: float, accel_max: float, dt: float) -> float:
        """Aplica variação suave com aceleração constante até atingir o valor alvo."""
        delta_max = accel_max * dt
        return float(atual + np.clip(alvo - atual, -delta_max, delta_max))

    @staticmethod
    def _matriz_orientacao(yaw_rad: float, pitch_rad: float) -> np.ndarray:
        """
        Constrói R_traj = Rz(yaw) @ Ry(-pitch).
        Garante loops de 360° sem Gimbal Lock e sem acúmulo de rolagem.
        """
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)

        Rz = np.array([
            [cy, -sy, 0.0],
            [sy,  cy, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        Ry_neg = np.array([
            [ cp, 0.0, -sp],
            [0.0, 1.0, 0.0],
            [ sp, 0.0,  cp],
        ], dtype=np.float64)

        return Rz @ Ry_neg

    def _configurar_camera_inicial(self):
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = self.target_buffer[0]
            self.viewer.cam.distance = 8.0
            self.viewer.cam.elevation = -18.0
            self.viewer.cam.azimuth = np.rad2deg(self.heading_inicial)

    def reset(self):
        self.step_count = 0
        self.tempo_sim = 0.0

        # Estado cinemático da ponta dianteira (gerador do deque)
        self.vel_cmd = float(self.cfg.vel_inicial)
        self.pitch_acum = 0.0
        self.yaw_acum = float(self.heading_inicial)
        self.pitch_rate_atual = 0.0
        self.yaw_rate_atual = 0.0

        # Posição inicial da esfera vermelha e da referência reta azul-ciano
        pos_ini = np.array([0.0, 0.0, self.cfg.z_inicial], dtype=np.float64)
        self.pos_ideal_global = pos_ini.copy()
        self.dir_ideal = np.array([
            np.cos(self.heading_inicial),
            np.sin(self.heading_inicial),
            0.0,
        ], dtype=np.float64)

        # Preenche o deque inicialmente em linha reta (0 = esfera vermelha, 30 = ponta dianteira)
        self.target_buffer.clear()
        self.pos_alvo_gerador = pos_ini.copy()
        self.target_buffer.append(self.pos_alvo_gerador.copy())
        for _ in range(self.cfg.lim_fut):
            self.pos_alvo_gerador = self.pos_alvo_gerador + self.dir_ideal * (self.vel_cmd * self.cfg.dt)
            self.target_buffer.append(self.pos_alvo_gerador.copy())

        # Limpa rastro verde mantendo slots 0 e 1 para cilindro e esfera azuis
        self.rastro_idx = 0
        self.ultima_pos_rastro = None
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0

        self._atualizar_visuais(adicionar_rastro=False)

    def _atualizar_cilindro_ideal(self):
        p_tras = self.pos_ideal_global - 2.5 * self.dir_ideal
        p_frente = self.pos_ideal_global + 3.5 * self.dir_ideal

        with self.viewer.lock():
            scn = self.viewer.user_scn
            if scn.maxgeom < 3:
                return

            # Slot 0: Cilindro esbelto azul-ciano da rota reta inicial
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

            # Slot 1: Esfera azul marcando a posição longitudinal da trajetória inicial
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
        pos_atual = self.target_buffer[0].copy()
        if self.ultima_pos_rastro is None:
            self.ultima_pos_rastro = pos_atual
            return

        with self.viewer.lock():
            scn = self.viewer.user_scn
            offset_slots = 2
            limite_geoms = min(self.cfg.max_rastro, scn.maxgeom - offset_slots)
            if limite_geoms <= 0:
                return
            slot = offset_slots + (self.rastro_idx % limite_geoms)

            rgba_verde = np.array([0.1, 0.75, 0.3, 0.75], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_verde,
            )
            mujoco.mjv_connector(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.005,
                self.ultima_pos_rastro,
                pos_atual,
            )

            self.rastro_idx += 1
            scn.ngeom = min(offset_slots + self.rastro_idx, offset_slots + limite_geoms)

        self.ultima_pos_rastro = pos_atual

    def _atualizar_visuais(self, adicionar_rastro=True):
        for mocap_i, buf_idx in enumerate(self.INDICES_MOCAP):
            self.data.mocap_pos[mocap_i] = self.target_buffer[buf_idx]

        mujoco.mj_forward(self.model, self.data)
        self._atualizar_cilindro_ideal()
        if adicionar_rastro:
            self._adicionar_capsula_rastro()

        with self.viewer.lock():
            self.viewer.cam.lookat[:] = self.target_buffer[0]
            self.viewer.cam.distance = 8.0
            self.viewer.cam.elevation = -18.0
            self.viewer.cam.azimuth = np.rad2deg(self.heading_inicial)
        self.viewer.sync()

    def passo(self, yaw_norm: float, pitch_norm: float, dpad_y: int):
        dt = self.cfg.dt

        # 1. Velocidade longitudinal contínua enquanto segura D-pad Cima/Baixo
        if dpad_y != 0:
            self.vel_cmd = float(np.clip(
                self.vel_cmd + dpad_y * self.cfg.accel_lon_m_s2 * dt,
                self.cfg.vel_min,
                self.cfg.vel_max,
            ))

        # 2. Taxas angulares suavizadas por aceleração constante (cone de manobra)
        pitch_rate_alvo = pitch_norm * self.max_pitch_rate
        yaw_rate_alvo = yaw_norm * self.max_yaw_rate

        self.pitch_rate_atual = self._mover_com_aceleracao(
            self.pitch_rate_atual, pitch_rate_alvo, self.accel_pitch, dt
        )
        self.yaw_rate_atual = self._mover_com_aceleracao(
            self.yaw_rate_atual, yaw_rate_alvo, self.accel_yaw, dt
        )

        # 3. Integração 3D da ponta dianteira (idx 30) e atualização do deque
        self.pitch_acum += self.pitch_rate_atual * dt
        self.yaw_acum += self.yaw_rate_atual * dt

        R_traj = self._matriz_orientacao(self.yaw_acum, self.pitch_acum)
        dir_frente = R_traj[:, 0]

        self.pos_alvo_gerador = self.pos_alvo_gerador + dir_frente * (self.vel_cmd * dt)
        self.target_buffer.popleft()
        self.target_buffer.append(self.pos_alvo_gerador.copy())

        # 4. Avanço da referência reta original (cilindro + esfera azul-ciano)
        self.pos_ideal_global = self.pos_ideal_global + self.dir_ideal * (self.cfg.vel_inicial * dt)

        self.step_count += 1
        self.tempo_sim += dt
        self._atualizar_visuais(adicionar_rastro=True)

    def formatar_telemetria(self) -> str:
        # Ângulos relativos ao início do episódio
        pitch_deg = ((np.rad2deg(self.pitch_acum) + 180.0) % 360.0) - 180.0
        delta_yaw = np.arctan2(
            np.sin(self.yaw_acum - self.heading_inicial),
            np.cos(self.yaw_acum - self.heading_inicial),
        )
        delta_yaw_deg = np.rad2deg(delta_yaw)
        tag_inv = " [INVERTIDO]" if np.cos(self.pitch_acum) < 0.0 else ""

        # Desvio da esfera vermelha em relação à esfera azul da rota inicial
        erro = self.target_buffer[0] - self.pos_ideal_global
        c, s = np.cos(self.heading_inicial), np.sin(self.heading_inicial)
        d_lon = c * erro[0] + s * erro[1]
        d_lat = -s * erro[0] + c * erro[1]
        d_z = erro[2]

        return (
            f"t={self.tempo_sim:5.1f}s | Vel={self.vel_cmd:4.2f}m/s | "
            f"dPitch={pitch_deg:+6.1f}° | dYaw={delta_yaw_deg:+6.1f}°{tag_inv} | "
            f"DesvioAzul(Lon,Lat,Z)=({d_lon:+6.2f}, {d_lat:+6.2f}, {d_z:+6.2f})m"
        )

    def esta_rodando(self) -> bool:
        return self.viewer is not None and self.viewer.is_running()

    def fechar(self):
        if self.viewer is not None:
            self.viewer.close()


def main():
    cfg = ConfigControle()
    controle = LeitorGamepadPS2(cfg)
    sim = SimuladorEsferasControle(cfg)

    passos_por_print = int(round(1.0 / cfg.dt))  # 1 Hz (50 passos)
    reset_anterior = False

    print("Controles ativos:")
    print("  - Analógico Direito : Arfagem (Cima/Baixo) e Guinada (Esq/Dir)")
    print("  - D-pad Cima/Baixo  : Segure para acelerar / reduzir velocidade das esferas")
    print(f"  - Botão {cfg.botao_reset} (START)   : Resetar posição das esferas\n")

    try:
        while sim.esta_rodando():
            t_inicio = time.perf_counter()

            yaw_norm, pitch_norm, dpad_y, reset_cmd = controle.ler_comandos()

            if reset_cmd and not reset_anterior:
                print("\n[RESET] Trajetória reiniciada na linha azul-ciano.\n")
                sim.reset()
            reset_anterior = reset_cmd

            sim.passo(yaw_norm, pitch_norm, dpad_y)

            if sim.step_count % passos_por_print == 0:
                linha = sim.formatar_telemetria()
                if cfg.debug_controle:
                    linha += f" | {controle.debug_string()}"
                print(linha)

            # Mantém cadência exata em tempo real (50 Hz)
            restante = cfg.dt - (time.perf_counter() - t_inicio)
            if restante > 0.0:
                time.sleep(restante)

    except KeyboardInterrupt:
        print("\nSimulação encerrada pelo usuário.")
    finally:
        sim.fechar()
        controle.fechar()


if __name__ == "__main__":
    main()