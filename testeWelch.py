import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import torch
import gymnasium as gym
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from ambienteOrnitos2 import OrnitoEnv, MAX_STEPS

# ==============================================================================
# MODELOS A COMPARAR NO ENSAIO ESTATÍSTICO (TESTE t DE WELCH)
# ==============================================================================
MODELOS = {
    "Arfagem (Nominal)": (
        "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Arfagem/"
        "PPO_Voo_Reto_Coreless_Arfagem_5999760_steps.zip"
    ),
    "Random_2 (Robusto)": (
        "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_2/"
        "PPO_Voo_Reto_Coreless_Random_2_8000000_steps.zip"
    ),
}

# Cenários pareados: ambos os modelos são submetidos exatamente às mesmas condições
CENARIOS = [
    {
        "nome": "Cenario_1_Nominal",
        "titulo": "Cenário 1: Ambiente Nominal (Sem Randomização e Sem Ruído)",
        "usar_randomizacao": False,
        "usar_ruido_sensores": False,
    },
    {
        "nome": "Cenario_2_Perturbado",
        "titulo": "Cenário 2: Ambiente Perturbado (Domain Randomization + Vento + Ruído)",
        "usar_randomizacao": True,
        "usar_ruido_sensores": True,
    },
]

NUM_EPISODIOS = 100
SEED_BASE = 42
N_ENVS = max(1, (os.cpu_count() or 4) - 2)  # Deixa 2 threads livres para o Windows


class AvaliacaoWrapper(gym.Wrapper):
    """
    Acumula a pontuação de cada episódio e garante semente determinística por episódio
    para que os dois modelos enfrentem exatamente os mesmos ventos, massas e ruídos,
    mesmo que um deles caia antes do fim.
    """

    def __init__(self, env, rank: int, seed_base: int):
        super().__init__(env)
        self.rank = rank
        self.seed_base = seed_base
        self.ep_local = 0
        self.pontuacao_ep = 0.0

    def reset(self, **kwargs):
        self.pontuacao_ep = 0.0
        semente_ep = self.seed_base + (self.rank * 10000) + self.ep_local
        self.ep_local += 1

        kwargs["seed"] = semente_ep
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


def make_env(rank: int, usar_randomizacao: bool, usar_ruido: bool, seed_base: int):
    def _init():
        env = OrnitoEnv(
            num_steps=MAX_STEPS,
            param_randomization=usar_randomizacao,
            sensor_noise=usar_ruido,
            visualizar_vento=False,
        )
        env.set_render_mode(False)

        # Garante vento zero como baseline antes de _aplicar_randomizacao_dominio()
        env.default_wind[:] = np.zeros(3, dtype=np.float64)
        env.model.opt.wind[:] = np.zeros(3, dtype=np.float64)

        # Desloca o carrossel inicial entre os workers para cobrir as 8 direções
        env.multidir_counter = rank % 8
        return AvaliacaoWrapper(env, rank=rank, seed_base=seed_base)

    return _init


def avaliar_um_modelo(nome_modelo: str, model_path: str, cenario: dict):
    torch.set_num_threads(1)

    vec_env = SubprocVecEnv([
        make_env(
            rank=i,
            usar_randomizacao=cenario["usar_randomizacao"],
            usar_ruido=cenario["usar_ruido_sensores"],
            seed_base=SEED_BASE,
        )
        for i in range(N_ENVS)
    ])
    model = PPO.load(model_path, device="cpu")

    # Teto teórico: 0.8 pts/passo + bônus de conclusão (MAX_STEPS / 100)
    pontuacao_max_ep = (0.8 * MAX_STEPS) + (MAX_STEPS / 100.0)

    pontuacoes = []
    sobrevivencias = []
    passos_finais = []
    inicio = time.time()

    print(f"\n--- Avaliando [{nome_modelo}] em [{cenario['nome']}] ({NUM_EPISODIOS} eps) ---")
    obs = vec_env.reset()

    try:
        while len(pontuacoes) < NUM_EPISODIOS:
            actions, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = vec_env.step(actions)

            for i, done in enumerate(dones):
                if done and len(pontuacoes) < NUM_EPISODIOS:
                    res = infos[i]["eval_final"]
                    pontuacoes.append(float(res["pontuacao"]))
                    sobrevivencias.append(bool(res["sobreviveu"]))
                    passos_finais.append(int(res["ep_step"]))

                    ep_atual = len(pontuacoes)
                    if ep_atual % 20 == 0 or ep_atual == NUM_EPISODIOS:
                        pct = (res["pontuacao"] / pontuacao_max_ep) * 100.0
                        status = "OK" if res["sobreviveu"] else f"CAIU ({res['ep_step']})"
                        print(
                            f"  Progresso {ep_atual:3d}/{NUM_EPISODIOS} | "
                            f"Último ep: {res['pontuacao']:7.2f} pts ({pct:5.1f}%) [{status}]"
                        )
    finally:
        vec_env.close()

    arr_pts = np.array(pontuacoes, dtype=np.float64)
    arr_surv = np.array(sobrevivencias, dtype=bool)
    q25, mediana, q75 = np.percentile(arr_pts, [25.0, 50.0, 75.0])
    mask_iqr = (arr_pts >= q25) & (arr_pts <= q75)
    iqm = float(np.mean(arr_pts[mask_iqr])) if np.any(mask_iqr) else float(mediana)

    duracao = time.time() - inicio
    print(
        f"  Concluído em {duracao:.1f}s | Média: {np.mean(arr_pts):.2f} ± {np.std(arr_pts, ddof=1):.2f} | "
        f"IQM: {iqm:.2f} | Sobrevivência: {np.mean(arr_surv) * 100.0:.1f}%"
    )

    return {
        "pontuacoes": arr_pts,
        "sobrevivencias": arr_surv,
        "passos_finais": np.array(passos_finais, dtype=np.int32),
        "media": float(np.mean(arr_pts)),
        "dp": float(np.std(arr_pts, ddof=1)),
        "mediana": float(mediana),
        "iqm": iqm,
        "iqr": float(q75 - q25),
        "taxa_sobrevivencia": float(np.mean(arr_surv) * 100.0),
    }


def executar_teste_t_welch(res_a: dict, res_b: dict, nome_a: str, nome_b: str, titulo_cenario: str, alfa=0.05):
    a = res_a["pontuacoes"]
    b = res_b["pontuacoes"]
    n_a, n_b = len(a), len(b)

    mean_a, mean_b = res_a["media"], res_b["media"]
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))

    se = np.sqrt((var_a / n_a) + (var_b / n_b))
    t_stat = float((mean_b - mean_a) / max(se, 1e-12))  # Positivo indica ganho de B sobre A

    # Graus de liberdade de Welch-Satterthwaite
    num = ((var_a / n_a) + (var_b / n_b)) ** 2
    den = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
    df = float(num / max(den, 1e-12))

    # Teste t de Welch bicaudal + Intervalo de Confiança de 95% para (Média_B - Média_A)
    res_scipy = stats.ttest_ind(b, a, equal_var=False)
    p_valor = float(res_scipy.pvalue)
    t_crit = float(stats.t.ppf(1.0 - alfa / 2.0, df))
    diff_medias = mean_b - mean_a
    ic_inf = diff_medias - t_crit * se
    ic_sup = diff_medias + t_crit * se

    print("\n" + "=" * 78)
    print(f"RESULTADO DO TESTE t DE WELCH — {titulo_cenario}")
    print("=" * 78)
    print(
        f"  {nome_a:22s}: Média = {mean_a:7.2f} | DP = {res_a['dp']:6.2f} | "
        f"IQM = {res_a['iqm']:7.2f} | Sobrev. = {res_a['taxa_sobrevivencia']:5.1f}%"
    )
    print(
        f"  {nome_b:22s}: Média = {mean_b:7.2f} | DP = {res_b['dp']:6.2f} | "
        f"IQM = {res_b['iqm']:7.2f} | Sobrev. = {res_b['taxa_sobrevivencia']:5.1f}%"
    )
    print("-" * 78)
    print(f"  Diferença ({nome_b} - {nome_a}): {diff_medias:+.2f} pts (IC 95%: [{ic_inf:+.2f}, {ic_sup:+.2f}])")
    print(f"  Estatística t = {t_stat:.4f} | gl (Welch) = {df:.2f} | p-valor = {p_valor:.4e}")

    if p_valor < alfa:
        vencedor = nome_b if diff_medias > 0 else nome_a
        print(f"  Conclusão (α = {alfa}): Diferença ESTATISTICAMENTE SIGNIFICATIVA a favor de {vencedor}.")
    else:
        print(f"  Conclusão (α = {alfa}): SEM diferença estatisticamente significativa entre os modelos.")
    print("=" * 78)


def rodar_bateria_completa():
    nomes_modelos = list(MODELOS.keys())
    nome_a, nome_b = nomes_modelos[0], nomes_modelos[1]
    dados_salvos = {}

    for cenario in CENARIOS:
        res_a = avaliar_um_modelo(nome_a, MODELOS[nome_a], cenario)
        res_b = avaliar_um_modelo(nome_b, MODELOS[nome_b], cenario)

        executar_teste_t_welch(res_a, res_b, nome_a, nome_b, cenario["titulo"])

        dados_salvos[f"{cenario['nome']}_A_pts"] = res_a["pontuacoes"]
        dados_salvos[f"{cenario['nome']}_A_surv"] = res_a["sobrevivencias"]
        dados_salvos[f"{cenario['nome']}_B_pts"] = res_b["pontuacoes"]
        dados_salvos[f"{cenario['nome']}_B_surv"] = res_b["sobrevivencias"]

    np.savez("resultados_welch_tcc.npz", **dados_salvos)
    print("\n[SALVO] Todos os vetores de episódios foram salvos em 'resultados_welch_tcc.npz'.")


if __name__ == "__main__":
    rodar_bateria_completa()