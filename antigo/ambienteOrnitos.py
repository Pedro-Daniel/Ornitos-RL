import time
import numpy as np
import mujoco
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces
from collections import deque

xml_path = "./Modelos XML/Current_Model.xml"

# AMBIENTE
class OrnitoEnv(gym.Env):
    def __init__(self, num_steps=5e3, modo_comando="aleatorio"):
        super(OrnitoEnv, self).__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.num_steps = num_steps
        # "aleatorio" para o treinamento da IA | "protocolar" para testes visuais padronizados
        self.modo_comando = modo_comando

        # Atuadores (5 motores)
        self.action_space = spaces.Box(low=-1, high=1, shape=(5,), dtype=np.float32)
        
        # Observação: ((13 sensores + 5 ações) * 25 frames) + (30 pontos futuro * 3 coords) = 540
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(540,), dtype=np.float32)

        # Variáveis para gravação de dados para simular comportamento no ESP32
        self.buffer_sensores = []
        self.gravacao_concluida = False

        # Contador de episódios para carrossel de direções em torno de Z
        self.ep_counter = 0
        self.multidir_counter = 0

        # Variável para armazenar a direção inicial do voo no episódio atual
        self.heading_angle = 0.0

        # Filtro e Frequências
        self.dt_ia = 0.02

        # O relógio da FÍSICA idêntico ao do XML (0.002s -> 500Hz)
        self.dt_sim = self.model.opt.timestep

        self.alpha_sim = 1.0 - np.exp(-2 * np.pi * 7.0 * self.dt_sim)
        self.passos_de_fisica_por_ia = int(round(self.dt_ia / self.dt_sim))  # 10 passos

        self.prev_policy_action = np.zeros(5)     # Guarda a ação t-1 para calcular r_en corretamente
        self.last_policy_action = np.zeros(5)     # Guarda a ação t atual
        self.filtered_angular_action = np.zeros(5)

        self.history = deque(maxlen=25)

        self.max_rastro = 150          # 150 cápsulas (3 segundos a 50Hz)
        self.rastro_idx = 0            # Ponteiro circular no user_scn
        self.ultima_pos_rastro = None  # Guarda apenas o último ponto (x, y, z)

        self.energia_bateria = float('inf') # Energia em Joules de uma LiPo 2S 7.4V de 500 mAh

        self.render_mode = False
        self.viewer = None

        self.vel_target = 3.8

        #### Parâmetros iniciais para currículo: ####
        self.enable_curriculo = False
        self.global_step = 0
        self.passo_final_rampa = max(1.0, self.num_steps - 5e3)

        # Limites dinâmicos de arfagem e taxa de guinada (ajustáveis pelo currículo)
        self.pitch_max_atual = np.deg2rad(45.0)
        self.pitch_min_atual = np.deg2rad(-60.0)
        self.yaw_rate_max_atual = np.deg2rad(30.0)  # Até 30 graus/s de curva lateral

        # self.vel_inicial = np.random.uniform(self.vel_target*0.333, self.vel_target)
        self.vel_inicial = self.vel_target

        # Variáveis de Navegação 3D (Arfagem + Guinada/Movimento Lateral)
        self.ultimo_tempo_comando = 0.0
        self.target_heading = 0.0    # Direção XY instantânea do gerador (Yaw em rad)
        self.target_yaw_rate = 0.0   # Taxa de variação transversal/guinada (rad/s)
        self.target_gamma = 0.0      # Ângulo de Subida/Descida (Pitch em rad)
        self.vel_dinamica_target = self.vel_target

        self.lim_fut = 30
        
        # BUFFER DE TRAJETÓRIA (1 atual + 30 futuros)
        self.target_buffer = deque(maxlen=self.lim_fut + 1)
        self.pos_alvo_gerador = np.array([0.0, 0.0, 50.0])

        self.ep_step = 0

        self.amplitude_rad = np.deg2rad(np.array([100.0, 70.0, 100.0, 70.0, 80.0]))

    ################ MÉTODOS DO AMBIENTE ################

    def _adicionar_capsula_rastro(self):
        """Adiciona APENAS 1 cápsula nova a cada 20ms usando buffer circular."""
        if self.viewer is None or not self.viewer.is_running():
            return

        pos_atual = self.data.qpos[:3].copy()

        if self.ultima_pos_rastro is None:
            self.ultima_pos_rastro = pos_atual
            return

        with self.viewer.lock():
            scn = self.viewer.user_scn
            limite_geoms = min(self.max_rastro, scn.maxgeom)
            slot = self.rastro_idx % limite_geoms

            rgba_verde = np.array([0.1, 0.55, 0.2, 0.75], dtype=np.float32)
            mujoco.mjv_initGeom(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3), np.zeros(3), np.zeros(9),
                rgba_verde
            )
            mujoco.mjv_connector(
                scn.geoms[slot],
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                0.004,
                self.ultima_pos_rastro,
                pos_atual
            )

            self.rastro_idx += 1
            if scn.ngeom < limite_geoms:
                scn.ngeom = self.rastro_idx

        self.ultima_pos_rastro = pos_atual

    def _exportar_amostras_c(self, obs, max_amostras=100, nome_arquivo="sensores_voo.h"):
        if self.gravacao_concluida:
            return

        self.buffer_sensores.append(obs)

        if len(self.buffer_sensores) >= max_amostras:
            with open(nome_arquivo, 'w') as f:
                f.write("#ifndef SENSORES_VOO_H\n#define SENSORES_VOO_H\n\n")
                f.write(f"// Look-up table gerada automaticamente pelo MuJoCo\n")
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
        # Expande progressivamente o leque de arfagem e de curvas laterais
        self.pitch_max_atual = np.deg2rad(15.0) + alfa * (np.deg2rad(45.0) - np.deg2rad(15.0))
        self.pitch_min_atual = np.deg2rad(-15.0) + alfa * (np.deg2rad(-60.0) - np.deg2rad(-15.0))
        self.yaw_rate_max_atual = np.deg2rad(10.0) + alfa * (np.deg2rad(35.0) - np.deg2rad(10.0))

    def set_render_mode(self, mode: bool):
        self.render_mode = mode
        if mode:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        elif not mode:
            self.viewer = None

    def _sortear_novo_comando(self, flag=None):
        if flag is None:
            flag = self.modo_comando

        self.ultimo_tempo_comando = self.data.time
        
        if flag == "protocolar":
            # Cronograma 3D: (tempo_s, pitch_deg, yaw_rate_deg_s)
            cronograma = [
                (6.0,  15.0,   0.0),   # Sobe a +15° reto
                (12.0,  0.0,  20.0),   # Nivela e faz curva à esquerda a 20°/s
                (18.0, -15.0, -20.0),  # Mergulha a -15° revertendo curva à direita a -20°/s
                (24.0,  0.0,   0.0),   # Voo nivelado reto
                (30.0, 25.0,  15.0),   # Subida em espiral
            ]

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
            limite_delta_pitch = np.deg2rad(15.0)
            gamma_candidato = np.random.uniform(self.pitch_min_atual, self.pitch_max_atual)
            self.target_gamma = np.clip(
                gamma_candidato,
                self.target_gamma - limite_delta_pitch,
                self.target_gamma + limite_delta_pitch
            )

            # Sorteia taxa de guinada (30% de chance de voar reto em XY, 70% de fazer curva suave)
            if np.random.rand() < 0.30:
                self.target_yaw_rate = 0.0
            else:
                limite_delta_yaw = np.deg2rad(15.0)
                yaw_rate_cand = np.random.uniform(-self.yaw_rate_max_atual, self.yaw_rate_max_atual)
                self.target_yaw_rate = np.clip(
                    yaw_rate_cand,
                    self.target_yaw_rate - limite_delta_yaw,
                    self.target_yaw_rate + limite_delta_yaw
                )
        
        # Ajuste da velocidade dinâmica em mergulhos
        if self.target_gamma < 0:
            fator_gravidade = 1.0 - (0.45 * np.sin(self.target_gamma))
        else:
            fator_gravidade = 1.0
        
        self.vel_dinamica_target = self.vel_target * fator_gravidade

    def _avancar_gerador_alvo(self):
        # Integra a taxa de guinada (mudando a velocidade transversal no plano XY ao longo do tempo)
        self.target_heading += self.target_yaw_rate * self.dt_ia
        # Mantém target_heading no intervalo [-pi, pi]
        self.target_heading = np.arctan2(np.sin(self.target_heading), np.cos(self.target_heading))

        v_xy = self.vel_dinamica_target * np.cos(self.target_gamma)
        v_z = self.vel_dinamica_target * np.sin(self.target_gamma)
        
        delta_x = v_xy * self.dt_ia * np.cos(self.target_heading)
        delta_y = v_xy * self.dt_ia * np.sin(self.target_heading)
        delta_z = v_z * self.dt_ia
        
        self.pos_alvo_gerador += np.array([delta_x, delta_y, delta_z])


    def _compute_reward(self, action):
        # 1. Rastreamento de Posição 3D (Gaussiana)
        dist = np.linalg.norm(self.data.qpos[:3] - self.target_buffer[0])
        r_pos = np.exp(-0.2 * (dist**2))

        # 2. Estabilidade Angular 3D (Sincronizada com a tangente local da trajetória)
        # Usa o segmento imediatamente à frente da esfera vermelha (0 -> 5, ~0.1s)
        vetor_tangente = self.target_buffer[5] - self.target_buffer[0]
        dist_xy = np.hypot(vetor_tangente[0], vetor_tangente[1])
        gamma_local = np.arctan2(vetor_tangente[2], max(dist_xy, 1e-5))
        heading_local = np.arctan2(vetor_tangente[1], vetor_tangente[0])

        mat = self.data.body('torso').xmat.reshape(3, 3)
        pitch = np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))
        roll = np.arctan2(mat[2, 1], mat[2, 2])
        yaw = np.arctan2(mat[1, 0], mat[0, 0])

        erro_pitch = pitch - gamma_local
        # Diferença angular de guinada (Yaw) restrita a [-pi, pi]
        erro_yaw = np.arctan2(np.sin(yaw - heading_local), np.cos(yaw - heading_local))

        # Inclinação lateral (bank angle) coordenada para curvas suaves
        v_xy_atual = self.vel_dinamica_target * np.cos(gamma_local)
        roll_coordenado = np.clip(-np.arctan2(v_xy_atual * self.target_yaw_rate, 9.81), np.deg2rad(-35.0), np.deg2rad(35.0))
        erro_roll = roll - roll_coordenado

        r_att = np.exp(-2.0 * (erro_pitch**2 + erro_yaw**2 + 0.5 * erro_roll**2))

        # 3. Taxa de Rotação do Corpo (Suavidade giroscópica)
        r_omega = np.exp(-0.1 * np.sum(np.square(self.data.qvel[3:6])))

        # 4. Penalidade de Variação Brusca de Ação (Calculada contra prev_policy_action!)
        delta_action = action - self.prev_policy_action
        r_en = np.sum(np.square(delta_action))

        return 0.5 * r_pos + 0.1 * r_omega + 0.2 * r_att - 0.05 * r_en

    def _get_obs(self):
        mat_global_to_local = self.data.body('torso').xmat.reshape(3, 3).T

        quat = self.data.qpos[3:7]
        pqr = self.data.qvel[3:6]
        qj = self.data.qpos[7:12]
        vx = np.array([self.data.sensor('pitot').data[0]])
        
        current_obs = np.concatenate([quat, pqr, qj, vx, self.last_policy_action])
        self.history.append(current_obs)
        
        future_traj = []
        for i in range(1, self.lim_fut + 1):
            pos_f_global = self.target_buffer[i] - self.data.qpos[:3]
            pos_f_local = mat_global_to_local @ pos_f_global
            future_traj.append(pos_f_local)
        
        return np.concatenate([np.array(self.history).flatten(), np.array(future_traj).flatten()])

    def step(self, angular_action):
        if self.render_mode:
            self.data.mocap_pos[0] = self.target_buffer[0]
            self.data.mocap_pos[1] = self.target_buffer[6]
            self.data.mocap_pos[2] = self.target_buffer[12]
            self.data.mocap_pos[3] = self.target_buffer[18]
            self.data.mocap_pos[4] = self.target_buffer[24]
            self.data.mocap_pos[5] = self.target_buffer[30]
            self._adicionar_capsula_rastro()

        # Salva a ação anterior ANTES de atualizar last_policy_action (Corrige o bug do r_en = 0)
        self.prev_policy_action = self.last_policy_action.copy()
        self.last_policy_action = np.copy(angular_action)
        self.ep_step += 1

        # Lógica de atualização dos comandos de navegação (a cada 6 segundos após os 6s iniciais)

        # if (self.data.time - self.ultimo_tempo_comando) >= 6.0:
        #     self._sortear_novo_comando(self.modo_comando)

        # Avança o corredor 3D
        self.target_buffer.popleft()
        self._avancar_gerador_alvo()
        self.target_buffer.append(np.copy(self.pos_alvo_gerador))

        # Loop da Física (500Hz)
        for _ in range(self.passos_de_fisica_por_ia):
            # self.filtered_angular_action = (
            #     self.alpha_sim * angular_action + (1.0 - self.alpha_sim) * self.filtered_angular_action
            # )

            potencia_mecanica = np.sum(np.abs(self.data.qfrc_actuator[6:11] * self.data.qvel[6:11]))
            potencia_eletrica = (potencia_mecanica / 0.50) + 0.8 # 0.8W é o consumo estimado do ESP32 | 0.50 é a eficiência estimada do servo-motor.
            energia_gasta = potencia_eletrica * self.dt_sim
            self.energia_bateria -= energia_gasta


            if self.energia_bateria > 0:
                # self.data.ctrl[:] = self.filtered_angular_action * (self.amplitude_rad / 2.0)
                self.data.ctrl[:] = angular_action * (self.amplitude_rad / 2.0) # Testar sem o filtro primeiro...
            else:
                self.data.qfrc_actuator[6:11] = np.zeros(5)
                print("Bateria acabou!")

            mujoco.mj_step(self.model, self.data)

            if hasattr(self, 'telemetria') and self.telemetria is not None:
                self.telemetria.registrar_passo()

            if np.any(np.abs(self.data.qvel) > 150) or np.any(np.isnan(self.data.qpos)) or np.any(np.isnan(self.data.qvel)):
                print("Ops... Um erro infinito/NaN aconteceu.")
                # Retorna observação neutra e deixa o VecEnv do SB3 chamar o reset() uma única vez
                obs_segura = np.zeros(self.observation_space.shape, dtype=np.float32)
                return obs_segura, -100.0, True, False, {}

            # Visualização
            if self.render_mode and self.viewer is not None and self.viewer.is_running():
                self.viewer.cam.lookat = self.data.body('torso').xpos
                self.viewer.sync()
                vel_video = 2.0
                time.sleep(self.dt_sim/vel_video)

        obs = self._get_obs()
        reward = self._compute_reward(angular_action)

        lim_area = 3.0
        mat = self.data.body('torso').xmat.reshape(3, 3)
        pitch = np.arcsin(np.clip(mat[2, 0], -1.0, 1.0))
        roll = np.arctan2(mat[2, 1], mat[2, 2])
        
        morte_orientacao = abs(pitch) > (np.pi / 2.0) or abs(roll) > (np.pi / 2.0)
        dist = np.linalg.norm(self.data.qpos[:3] - self.target_buffer[0])
        
        terminated = bool(dist > lim_area or morte_orientacao)
        # terminated = False
        if terminated:
            reward -= 30.0

        truncated = bool(self.ep_step >= 5000)
        if truncated:
            print("Episódio concluído com sucesso!")
            reward += 50.0

        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        self.ep_step = 0

        if self.enable_curriculo:
            self.set_curriculo()

        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[2] = 50.0

        if self.ep_counter % 10 == 0:
            angulos_fixos = [
                0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi,
                -np.pi, -0.75 * np.pi, -0.5 * np.pi, -0.25 * np.pi
            ]
            self.heading_angle = angulos_fixos[self.multidir_counter]
            self.multidir_counter = (self.multidir_counter + 1) % 8
        else:
            self.heading_angle = np.random.uniform(-np.pi, np.pi)
        
        self.ep_counter += 1
        self.target_heading = self.heading_angle
        self.target_yaw_rate = 0.0
        self.target_gamma = 0.0
        self.vel_dinamica_target = self.vel_target

        # self.vel_inicial = np.random.uniform(self.vel_target*0.333, self.vel_target)
        self.vel_inicial = self.vel_target

        self.data.qpos[3:7] = [np.cos(self.heading_angle / 2.0), 0.0, 0.0, np.sin(self.heading_angle / 2.0)]
        self.data.qvel[0] = self.vel_inicial * np.cos(self.heading_angle)
        self.data.qvel[1] = self.vel_inicial * np.sin(self.heading_angle)

        lim_hist = 25
        num_sensors = 18
        self.history.clear()
        while len(self.history) < lim_hist:
            self.history.append(np.zeros(num_sensors))

        self.prev_policy_action = np.zeros(5)
        self.last_policy_action = np.zeros(5)
        # CORRIGIDO: Zera a variável real do filtro passa-baixa no início do episódio
        self.filtered_angular_action = np.zeros(5)

        mujoco.mj_forward(self.model, self.data)

        self.energia_bateria = float('inf') # Energia em Joules de uma LiPo 2S 7.4V de 500 mAh

        self.ultimo_tempo_comando = self.data.time
        self.pos_alvo_gerador = np.array([0.0, 0.0, 50.0])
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

        return self._get_obs(), {}

    def close(self):
        if self.viewer is not None:
            self.viewer.close()