import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from ambienteOrnitos2 import OrnitoEnv, MAX_STEPS

# ==============================================================================
# CONFIGURAÇÕES DO ENSAIO EM LOTE PARALELO (NOMINAL / MULTIDIRECIONAL / SEM VENTO)
# ==============================================================================
# MODEL_PATH = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_2/PPO_Voo_Reto_Coreless_Random_2_8000000_steps.zip"
MODEL_PATH = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Peregrin/PPO_Voo_Reto_Peregrin_7899684_steps.zip"
# MODEL_PATH = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Arfagem/PPO_Voo_Reto_Coreless_Arfagem_5999760_steps.zip"
# MODEL_PATH = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Quinada/PPO_Voo_Reto_Coreless_Quinada_2899884_steps.zip"
NUM_EPISODIOS = 100
USAR_RUIDO_SENSORES = True  # False = nominal puro | True = nominal + ruído/bias nos sensores
USAR_RANDOMIZACAO = False
# SEED_BASE = 42
N_ENVS = max(1, (os.cpu_count() or 4) - 2)  # Deixa 2 threads livres para o Windows


class AvaliacaoWrapper(gym.Wrapper):
    """Acumula a pontuação de cada episódio dentro do processo paralelo."""

    def __init__(self, env):
        super().__init__(env)
        self.pontuacao_ep = 0.0

    def reset(self, **kwargs):
        self.pontuacao_ep = 0.0
        obs, info = self.env.reset(**kwargs)
        self.env.unwrapped.target_gamma = 0.0
        self.env.unwrapped.target_yaw_rate = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.pontuacao_ep += float(reward)

        if terminated or truncated:
            info["eval_final"] = {
                "pontuacao": self.pontuacao_ep,
                "sobreviveu": bool(truncated and not terminated),
                "ep_step": int(self.env.unwrapped.ep_step),
            }
        return obs, reward, terminated, truncated, info


def make_env(rank: int):
    def _init():
        env = OrnitoEnv(
            num_steps=MAX_STEPS,
            param_randomization=USAR_RANDOMIZACAO,
            sensor_noise=USAR_RUIDO_SENSORES,
            visualizar_vento=False,
        )
        env.set_render_mode(False)

        # Garante vento zero mesmo se o XML tiver algum valor residual
        env.default_wind[:] = np.zeros(3, dtype=np.float64)
        env.model.opt.wind[:] = np.zeros(3, dtype=np.float64)

        # Desloca o carrossel inicial entre os workers para variar as direções desde o início
        env.multidir_counter = rank % 8
        return AvaliacaoWrapper(env)

    return _init


def avaliar_modelo():
    torch.set_num_threads(1)

    vec_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    # vec_env.seed(SEED_BASE)
    model = PPO.load(MODEL_PATH, device="cpu")

    # Teto teórico: 0.8 pts/passo (0.5 pos + 0.1 omega + 0.2 att - 0 energia) + bônus de conclusão
    pontuacao_max_episodio = (0.8 * MAX_STEPS) + (MAX_STEPS / 100.0)

    soma_pontuacoes = 0.0
    episodios_sobrevividos = 0
    ep_concluidos = 0
    inicio_geral = time.time()

    print(
        f"Iniciando avaliação paralela ({N_ENVS} workers) em {NUM_EPISODIOS} episódios "
        f"({MAX_STEPS} steps/ep)..."
    )
    print(f"Pontuação máxima teórica por episódio: {pontuacao_max_episodio:.2f} pts\n")

    obs = vec_env.reset()

    try:
        while ep_concluidos < NUM_EPISODIOS:
            actions, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = vec_env.step(actions)

            for i, done in enumerate(dones):
                if done and ep_concluidos < NUM_EPISODIOS:
                    res = infos[i]["eval_final"]
                    ep_concluidos += 1
                    faltam = NUM_EPISODIOS - ep_concluidos

                    pontuacao_ep = res["pontuacao"]
                    sobreviveu = res["sobreviveu"]
                    ep_step = res["ep_step"]

                    soma_pontuacoes += pontuacao_ep
                    if sobreviveu:
                        episodios_sobrevividos += 1

                    pct_ep = (pontuacao_ep / pontuacao_max_episodio) * 100.0
                    status = "SOBREVIVEU" if sobreviveu else f"CAIU (step {ep_step}/{MAX_STEPS})"

                    print(
                        f"Episódio {ep_concluidos:4d}/{NUM_EPISODIOS} (Faltam {faltam:4d}) | "
                        f"Pts: {pontuacao_ep:7.2f}/{pontuacao_max_episodio:.2f} ({pct_ep:5.1f}%) | "
                        f"{status}"
                    )

    except KeyboardInterrupt:
        print("\nAvaliação interrompida manualmente antes do fim.")

    finally:
        vec_env.close()

    if ep_concluidos > 0:
        max_total_executado = ep_concluidos * pontuacao_max_episodio
        media_pontos = soma_pontuacoes / ep_concluidos
        aproveitamento_geral = (soma_pontuacoes / max_total_executado) * 100.0
        taxa_sobrevivencia = (episodios_sobrevividos / ep_concluidos) * 100.0
        tempo_total = time.time() - inicio_geral

        print("\n" + "=" * 72)
        print(f"RESULTADO FINAL ({ep_concluidos} episódios avaliados em {tempo_total:.1f}s)")
        print("=" * 72)
        print(
            f"1) Pontuação Efetiva vs. Máxima: "
            f"{soma_pontuacoes:,.2f} / {max_total_executado:,.2f} pts "
            f"({aproveitamento_geral:.2f}% | Média: {media_pontos:.2f} pts/ep)"
        )
        print(
            f"2) Sobrevivência sem morrer:     "
            f"{episodios_sobrevividos} / {ep_concluidos} episódios "
            f"({taxa_sobrevivencia:.2f}%)"
        )
        print("=" * 72)


if __name__ == "__main__":
    avaliar_modelo()