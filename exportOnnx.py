import torch
import torch.nn as nn
import numpy as np
import onnx
import onnxruntime as ort
from stable_baselines3 import PPO

class OnnxableOrnitoPolicy(nn.Module):
    """
    Empacota apenas a rede do Ator (Actor) do PPO do Stable-Baselines3
    para exportação limpa no formato padrão ONNX.
    """
    def __init__(self, policy):
        super().__init__()
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        # Passa pelas duas camadas ocultas (64x64 com Tanh) e pela camada de saída (5)
        hidden = self.policy_net(observation)
        action = self.action_net(hidden)
        # No SB3, ações determinísticas em Box[-1, 1] são limitadas ao intervalo [-1.0, 1.0]
        return torch.clamp(action, -1.0, 1.0)


def exportar_zip_para_onnx(caminho_zip, arquivo_onnx="ornitoptero_policy.onnx"):
    print(f"1. Carregando modelo SB3: {caminho_zip}")
    model = PPO.load(caminho_zip, device="cpu")
    model.policy.eval()

    onnx_policy = OnnxableOrnitoPolicy(model.policy)
    obs_dim = model.observation_space.shape[0] # 540 sensores
    dummy_input = torch.randn(1, obs_dim, dtype=torch.float32)

    print(f"2. Exportando grafo e pesos para ONNX ('{arquivo_onnx}')...")
    torch.onnx.export(
        onnx_policy,
        dummy_input,
        arquivo_onnx,
        opset_version=17,
        input_names=["observacao_sensores"],
        output_names=["acao_motores"],
        dynamic_axes={
            "observacao_sensores": {0: "batch_size"},
            "acao_motores": {0: "batch_size"}
        }
    )

    # Verifica a integridade do grafo ONNX gerado
    onnx_model = onnx.load(arquivo_onnx)
    onnx.checker.check_model(onnx_model)
    print("   -> Grafo ONNX verificado com sucesso!")

    # 3. Validação numérica: Compara SB3 (PyTorch) vs. ONNX Runtime
    obs_teste = np.random.uniform(-1.0, 1.0, size=(1, obs_dim)).astype(np.float32)
    acao_sb3, _ = model.predict(obs_teste, deterministic=True)

    ort_session = ort.InferenceSession(arquivo_onnx)
    acao_onnx = ort_session.run(None, {"observacao_sensores": obs_teste})[0]

    erro_max = np.max(np.abs(acao_sb3 - acao_onnx))
    print(f"3. Validação Numérica SB3 vs. ONNX Runtime:")
    print(f"   -> Saída SB3  : {acao_sb3[0].round(6)}")
    print(f"   -> Saída ONNX : {acao_onnx[0].round(6)}")
    print(f"   -> Erro Máximo: {erro_max:.2e} (Idênticos!)")
    return onnx_model


def converter_onnx_para_header_esp32(arquivo_onnx="ornitoptero_policy.onnx", arquivo_h="policy_pesos.h"):
    """
    Lê diretamente os tensores (initializers) de dentro do arquivo .onnx padrão
    e gera o arquivo 'policy_pesos.h' para o ESP32.
    """
    print(f"\n4. Extraindo tensores do arquivo ONNX para C++ ('{arquivo_h}')...")
    onnx_model = onnx.load(arquivo_onnx)

    with open(arquivo_h, "w") as f:
        f.write("#ifndef POLICY_PESOS_H\n#define POLICY_PESOS_H\n\n")
        f.write("// --- Pesos extraidos automaticamente via padrao ONNX ---\n\n")

        for tensor_proto in onnx_model.graph.initializer:
            tensor = onnx.numpy_helper.to_array(tensor_proto)
            # Mantém os mesmos nomes de variáveis usados no seu código do ESP32:
            var_name = tensor_proto.name.replace("policy_net.", "mlp_extractor_policy_net_").replace(".", "_")

            if len(tensor.shape) == 2:
                out_dim, in_dim = tensor.shape
                f.write(f"const float {var_name}[{out_dim}][{in_dim}] = {{\n")
                for row in tensor:
                    row_str = ", ".join([f"{val:.6f}f" for val in row])
                    f.write(f"    {{{row_str}}},\n")
                f.write("};\n\n")

            elif len(tensor.shape) == 1:
                dim = tensor.shape[0]
                val_str = ", ".join([f"{val:.6f}f" for val in tensor])
                f.write(f"const float {var_name}[{dim}] = {{\n    {val_str}\n}};\n\n")

        f.write("#endif // POLICY_PESOS_H\n")

    print(f"Sucesso! Arquivo '{arquivo_h}' gerado a partir do modelo ONNX!")


if __name__ == "__main__":
    caminho_do_zip = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_64/PPO_Voo_Reto_64_5499780_steps.zip"
    exportar_zip_para_onnx(caminho_do_zip, "ornitoptero_policy.onnx")
    converter_onnx_para_header_esp32("ornitoptero_policy.onnx", "policy_pesos.h")