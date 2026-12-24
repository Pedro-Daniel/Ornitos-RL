import numpy as np
import matplotlib.pyplot as plt

dados = np.load("resultados_welch_tcc.npz")
print("Chaves disponíveis:", dados.files)

c1_a = dados["Cenario_1_Nominal_A_pts"]
c1_b = dados["Cenario_1_Nominal_B_pts"]
c2_a = dados["Cenario_2_Perturbado_A_pts"]
c2_b = dados["Cenario_2_Perturbado_B_pts"]

print(f"Cenário 2 - Máximo obtido por Arfagem : {np.max(c2_a):.2f} pts")
print(f"Cenário 2 - Máximo obtido por Random_1: {np.max(c2_b):.2f} pts")

# Boxplot comparativo pronto para visualização
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].boxplot([c1_a, c1_b], labels=["Arfagem", "Random_1"], showmeans=True)
axes[0].set_title("Cenário 1: Ambiente Nominal")
axes[0].set_ylabel("Pontuação por Episódio")
axes[0].grid(True, alpha=0.3)

axes[1].boxplot([c2_a, c2_b], labels=["Arfagem", "Random_1"], showmeans=True)
axes[1].set_title("Cenário 2: Ambiente Perturbado")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()