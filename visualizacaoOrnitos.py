from OpenGL.GL.ARB import invalidate_subdata
import gymnasium as gym
from stable_baselines3 import PPO
from torch import seed

from ambienteOrnitos2 import OrnitoEnv
from graficosOrnitos2 import TelemetriaOrnitos, handle_flight_plots

# --- ESCOLHA A FLAG INICIAL DO GRÁFICO ---
# Opções: "action_4_actual" ou "voltage_and_current"
FLAG_GRAFICO = "action_4_actual"

env = OrnitoEnv()
env.set_render_mode(True)  # Ativa a renderização para visualização
env = gym.wrappers.TimeLimit(env, max_episode_steps=5000)

# Instancia o gravador externo de telemetria
telemetria = TelemetriaOrnitos(env)
env.unwrapped.telemetria = telemetria # Permite gravação a 500Hz se adicionado no loop do mj_step

# 2. Carregar o modelo treinado
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_64_1/PPO_Voo_Reto_64_1_2999880_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_64_2/PPO_Voo_Reto_64_2_5699772_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Tuned/PPO_Voo_Reto_Tuned_final.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Normalized/PPO_Voo_Reto_Normalized_7499700_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless/PPO_Voo_Reto_Coreless_2999880_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Arfagem/PPO_Voo_Reto_Coreless_Arfagem_5999760_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_1/PPO_Voo_Reto_Coreless_Random_1_7299708_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_2/PPO_Voo_Reto_Coreless_Random_2_8000000_steps"
model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Peregrin_1/PPO_Voo_Reto_Peregrin_1_1500000_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Quinada/PPO_Voo_Reto_Coreless_Quinada_2899884_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random/PPO_Voo_Reto_Coreless_Random_7999680_steps.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/sucessos/PPO_Voo_Reto_novo_25_3899844_steps_GOAT_igual_berkeley_otimizado.zip"
# model_path = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Normalized_Randomized/PPO_Voo_Reto_Normalized_Randomized_7899684_steps.zip"

model = PPO.load(model_path, env=env, learning_rate=1e-4)

# 3. Loop de Execução (Sem treino, apenas ação)
# env.unwrapped.vel_video = 1.0
# seed = 1836486638
# obs, info = env.reset(seed=seed)

# env.unwrapped.vel_video = 3.0
obs, info = env.reset()

try:
    while env.unwrapped.viewer.is_running():
        action, _states = model.predict(obs, deterministic=True)

        # print(f"Ângulo Atual (rad): {env.unwrapped.data.qpos[7:12].round(3)}, Ação: {action.round(3)}")

        obs, reward, terminated, truncated, info = env.step(action)

        # Teste comparativo dentro do loop de qualquer ensaio (após mj_step ou mj_forward):
        # mat_global_to_local = env.unwrapped.data.body('torso').xmat.reshape(3, 3).T
        # vx_matricial = (mat_global_to_local @ env.unwrapped.data.qvel[:3])[0]
        # vx_sensor_pitot = env.unwrapped.data.sensor('pitot').data[0]

        # print(f"Vx Matricial: {vx_matricial:.6f} m/s | Vx Sensor Pitot: {vx_sensor_pitot:.6f} m/s | Dif: {abs(vx_matricial - vx_sensor_pitot):.2e}")

        if terminated or truncated:
            print(f"Seed do episódio: {env.unwrapped.last_seed}")
            # env.unwrapped.imprimir_diagnostico_episodio()
            print("\nEpisódio finalizado! Abrindo painel de análise gráfica...")
            break

except KeyboardInterrupt:
    print("\nSimulação interrompida pelo usuário! Abrindo painel de análise gráfica...")

finally:
    env.close()

    # Abre o gerenciador de gráficos com a flag escolhida e botões de opção interativos
    # handle_flight_plots(telemetria, flag=FLAG_GRAFICO, janela_s=1.0)