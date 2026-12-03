# import torch
# import numpy as np
from stable_baselines3 import PPO

def exportar_pesos_para_c(caminho_modelo, arquivo_saida="policy_pesos.h", escalas_norm=None):
    print(f"Carregando modelo: {caminho_modelo}")
    model = PPO.load(caminho_modelo, device="cpu")
    
    # Extrai o dicionário de estados (pesos e vieses) do modelo PyTorch
    state_dict = model.policy.state_dict()
    
    # Filtra APENAS a rede do Actor (que gera as ações determinísticas)
    actor_keys = [k for k in state_dict.keys() if 'mlp_extractor.policy_net' in k or 'action_net' in k]
    
    with open(arquivo_saida, 'w') as f:
        f.write("#ifndef POLICY_PESOS_H\n#define POLICY_PESOS_H\n\n")
        f.write("// --- Pesos e Escalas do Controlador do Ornitoptero (PPO) ---\n\n")

        # Exporta também as constantes de normalização dos sensores para o firmware C++
        if escalas_norm:
            f.write("// Constantes de normalizacao das entradas (sincronizadas com o ambiente Python)\n")
            f.write("// valor_normalizado = (valor - offset) / escala\n")
            for nome_const, valor in escalas_norm.items():
                f.write(f"const float {nome_const} = {valor:.6f}f;\n")
            f.write("\n")
        
        for key in actor_keys:
            tensor = state_dict[key].cpu().numpy()
            var_name = key.replace('.', '_')
            
            if len(tensor.shape) == 2:  # Matriz de Pesos (Weights)
                out_dim, in_dim = tensor.shape
                f.write(f"const float {var_name}[{out_dim}][{in_dim}] = {{\n")
                for row in tensor:
                    row_str = ", ".join([f"{val:.6f}f" for val in row])
                    f.write(f"    {{{row_str}}},\n")
                f.write("};\n\n")
                
            elif len(tensor.shape) == 1:  # Vetor de Vieses (Biases)
                dim = tensor.shape[0]
                f.write(f"const float {var_name}[{dim}] = {{\n    ")
                val_str = ", ".join([f"{val:.6f}f" for val in tensor])
                f.write(f"{val_str}\n}};\n\n")
                
        f.write("#endif // POLICY_PESOS_H\n")
        
    print(f"Sucesso! Pesos formatados e salvos em: {arquivo_saida}")


if __name__ == "__main__":
    # 1. Atualize para o .zip do modelo treinado com observações normalizadas
    caminho_do_zip = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_1/PPO_Voo_Reto_Coreless_Random_1_7999680_steps.zip"

    # 2. Ajuste estas constantes exatamente conforme as escalas do seu ambiente Python
    escalas_sensores = {
        "NORM_ESCALA_PQR": 5.0,         # rad/s -> ~[-1, 1] em voo nominal
        "NORM_OFFSET_PITOT": 3.8,       # m/s   -> cruzeiro centralizado em 0.0
        "NORM_ESCALA_PITOT": 4.0,       # m/s   -> [0, 7.8] m/s mapeado em ~[-0.95, +1.0]
        "NORM_ESCALA_POS_FUTURA": 3.0   # m     -> horizonte de 30 passos + raio de 3m em ~[-1, 1.8]
    }

    exportar_pesos_para_c(caminho_do_zip, escalas_norm=escalas_sensores)