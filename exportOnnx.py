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

    # # Verifica a integridade do grafo ONNX gerado
    # onnx_model = onnx.load(arquivo_onnx)
    # onnx.checker.check_model(onnx_model)
    # print("   -> Grafo ONNX verificado com sucesso!")

    # # 3. Validação numérica: Compara SB3 (PyTorch) vs. ONNX Runtime
    # obs_teste = np.random.uniform(-1.0, 1.0, size=(1, obs_dim)).astype(np.float32)
    # acao_sb3, _ = model.predict(obs_teste, deterministic=True)

    # ort_session = ort.InferenceSession(arquivo_onnx)
    # acao_onnx = ort_session.run(None, {"observacao_sensores": obs_teste})[0]

    # erro_max = np.max(np.abs(acao_sb3 - acao_onnx))
    # print(f"3. Validação Numérica SB3 vs. ONNX Runtime:")
    # print(f"   -> Saída SB3  : {acao_sb3[0].round(6)}")
    # print(f"   -> Saída ONNX : {acao_onnx[0].round(6)}")
    # print(f"   -> Erro Máximo: {erro_max:.2e} (Idênticos!)")
    # return onnx_model

if __name__ == "__main__":
    caminho_do_zip = "C:/Users/pedro/Desktop/Ornitos/models/PPO_Voo_Reto_Coreless_Random_2/PPO_Voo_Reto_Coreless_Random_2_8000000_steps"
    exportar_zip_para_onnx(caminho_do_zip, "ornitoptero_policy.onnx")