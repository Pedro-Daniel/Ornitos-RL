import os
import serial
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import medfilt, savgol_filter
from scipy.optimize import minimize

# =====================================================================
# CONFIGURAÇÕES DE CONEXÃO, DIRETÓRIO DE SAÍDA E INÉRCIA
# =====================================================================
PORTA_COM = "COM4"
BAUD_RATE = 115200
LER_DA_SERIAL = True       # Coloque False para reprocessar o CSV já salvo, ou True para fazer um novo ensaio

PASTA_SAIDA = r"C:\Users\pedro\Desktop\Ornitos\embarcadoESP32\testeOndaQuadrada"
os.makedirs(PASTA_SAIDA, exist_ok=True)
ARQUIVO_CSV = os.path.join(PASTA_SAIDA, "dados_servo_real chunk.csv")

J_MUJOCO = 0.000052

def capturar_dados_esp32(porta, baud, arquivo_saida):
    print(f"Conectando ao ESP32 na porta {porta} ({baud} bps)...", flush=True)
    with serial.Serial(porta, baud, timeout=1.5) as ser:
        time.sleep(1.5)
        ser.reset_input_buffer()

        print("Enviando comando 's' para o ESP32...", flush=True)
        ser.write(b"g\n")
        ser.flush()

        linhas_csv = []
        gravando = False
        ensaio_iniciado = False
        tentativas_reenvio = 0

        while True:
            raw_bytes = ser.readline()
            if not raw_bytes:
                if not ensaio_iniciado and tentativas_reenvio < 5:
                    tentativas_reenvio += 1
                    ser.write(b"r\n")
                    ser.flush()
                continue

            linha = raw_bytes.decode("utf-8", errors="ignore").strip()
            if not linha:
                continue

            if linha.startswith("#"):
                ensaio_iniciado = True
                print(linha, flush=True)
            elif "INICIO_CSV" in linha:
                ensaio_iniciado = True
                gravando = True
                print("\nRecebendo pacote de 4000 amostras da RAM do ESP32...", flush=True)
            elif "FIM_CSV" in linha:
                break
            elif gravando:
                linhas_csv.append(linha)

    with open(arquivo_saida, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(linhas_csv) + "\n")

    print(f"Sucesso! {len(linhas_csv) - 1} amostras salvas (sobrescritas) em:\n  -> {arquivo_saida}\n", flush=True)


def simular_servo_real_mujoco(t, u, kp, kv, b, j_total, delay_s, tau_stall):
    """
    Simula a equação EXATA do MuJoCo com forcerange, separando kv (dentro do clip) e b (fora do clip):
      tau_motor = clip(kp * (u_delayed - theta) - kv * theta_dot, -tau_stall, +tau_stall)
      j_total * theta_ddot = tau_motor - b * theta_dot
    """
    dt = np.mean(np.diff(t))
    n = len(t)
    theta = np.zeros(n)
    theta_dot = np.zeros(n)
    theta[0] = -u[0]

    passos_delay = int(round(delay_s / dt))

    for k in range(n - 1):
        idx_u = max(0, k - passos_delay)
        u_atual = u[idx_u]

        # Controlador PD interno saturado pelo Torque de Stall (forcerange do XML)
        tau_pd = np.clip(kp * (u_atual - theta[k]) - kv * theta_dot[k], -tau_stall, +tau_stall)

        # Dinâmica mecânica da junta (J * theta_ddot + b * theta_dot = tau_motor)
        acc = (tau_pd - b * theta_dot[k]) / j_total
        theta_dot[k + 1] = theta_dot[k] + acc * dt
        theta[k + 1] = theta[k] + theta_dot[k + 1] * dt

    return theta

def analisar_e_identificar():
    if LER_DA_SERIAL:
        capturar_dados_esp32(PORTA_COM, BAUD_RATE, ARQUIVO_CSV)

    df = pd.read_csv(ARQUIVO_CSV)
    t = df["tempo_s"].to_numpy()
    target = df["target_rad"].to_numpy()
    actual_raw = df["actual_rad"].to_numpy()          # Sinal antigo (só Pino 34)
    actual_diff = df["actual_diff_rad"].to_numpy()    # Sinal diferencial (Pino 34 - ΔPino 32)
    adc_mv = df["adc_mv"].to_numpy()
    gnd_mv = df["gnd_mv"].to_numpy()                  # Tensão medida na porta 32

    if np.mean(adc_mv) < 1100:
        print("\n[ALERTA CRÍTICO] A tensão média do ADC foi menor que 1.1V (Fonte 5V desligada)!\n")
        return

    TAU_STALL_MG90S = 0.216  # N.m
    J_HASTES_ESTIMADO = 0.000224  # kg.m^2 (3 hashis de 20cm / ~8g nas hastes)

    # Otimiza [kp, kv, b_damping, J_total, delay_s] usando o SINAL DIFERENCIAL (actual_diff)
    def custo(params):
        kp_try, kv_try, b_try, delay_try = params
        if kp_try < 0.5 or kp_try > 15.0:
            return 1e9
        if kv_try < 0.0 or kv_try > 0.4:
            return 1e9
        if b_try < 0.000 or b_try > 0.060:
            return 1e9
        if delay_try < 0.002 or delay_try > 0.060:
            return 1e9
        y_sim = simular_servo_real_mujoco(t, target, kp_try, kv_try, b_try, J_HASTES_ESTIMADO, delay_try, TAU_STALL_MG90S)
        return np.mean((y_sim - actual_diff) ** 2)

    res = minimize(custo, x0=[4.5, 0.04, 0.032, 0.015], method="Nelder-Mead", options={"maxiter": 10000})
    kp_id, kv_id, b_id, delay_id  = res.x
    curva_identificada = simular_servo_real_mujoco(t, target, kp_id, kv_id, b_id, J_HASTES_ESTIMADO, delay_id, TAU_STALL_MG90S)

    vel_max_id_rads = TAU_STALL_MG90S / b_id
    b_eq_chegada = b_id + kv_id
    wn_linear = np.sqrt(kp_id / J_HASTES_ESTIMADO)
    zeta_linear = b_eq_chegada / (2.0 * np.sqrt(kp_id * J_HASTES_ESTIMADO))

    print("=" * 74)
    print("   IDENTIFICAÇÃO FÍSICA DO SERVO MG90S (LEITURA DIFERENCIAL P34 - P32)")
    print("=" * 74)
    print(f"Tensão no Pino 32 (GND Pot)      : Mín = {np.min(gnd_mv):.1f} mV | Máx = {np.max(gnd_mv):.1f} mV (Δ = {np.max(gnd_mv)-np.min(gnd_mv):.1f} mV)")
    print(f"Velocidade de Cruzeiro (Rampa)   : {vel_max_id_rads:.2f} rad/s ({np.rad2deg(vel_max_id_rads):.1f} °/s)")
    print(f"Atraso de Transporte + Filtro RC : {delay_id*1000:.1f} ms")
    print(f"Polos Lineares na Frenagem       : ω_n = {wn_linear:.1f} rad/s | ζ_efetivo = {zeta_linear:.2f}")
    print(f"Inércia Total Medida (J_ESTIMADO)   : {J_HASTES_ESTIMADO:.6f} kg·m² (Hastes + Engrenagens)")
    print("-" * 74)
    print("PARÂMETROS FÍSICOS DIRETOS PARA O MUJOCO (MG90S):")
    print(f"  -> kp (no <position>)          : {kp_id:.3f} N·m/rad")
    print(f"  -> kv (no <position>)          : {kv_id:.4f} N·m·s/rad (Frenagem ativa interna)")
    print(f"  -> damping (na <joint>)        : {b_id:.4f} N·m·s/rad (Limitador de vel. máxima)")
    print(f"  -> forcerange (no <position>)  : \"-{TAU_STALL_MG90S} {TAU_STALL_MG90S}\" N·m")
    print("=" * 74)

    # Plotagem com 2 Subplots: Ângulos (Superior) e Tensão na Porta 32 (Inferior)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3.0, 1.0]})

    # --- SUBPLOT 1: Comparação Angular (Antigo vs. Diferencial vs. MuJoCo) ---
    ax1.plot(t, target, "b-", lw=1.8, label="Referência Angular")
    ax1.plot(t, actual_raw, color="orange", alpha=0.55, lw=1.5, linestyle=":", label="Sinal Servo (GPIO34)")
    ax1.plot(t, actual_diff, color="red", lw=2.0, label="Sinal Servo 'Diferencial' (GPIO34 - ΔGND GPIO32)")
    # ax1.plot(
    #     t,
    #     curva_identificada,
    #     "g--",
    #     lw=2.2,
    #     label=f"Modelo MuJoCo (Kp={kp_id:.2f}, Kv={kv_id:.3f}, b={b_id:.3f}, J_est={J_HASTES_ESTIMADO*1e4:.2f} kg·cm²)",
    # )
    ax1.set_title("Ensaio MG90S Onda Quadrada (Freq. Amostragem = 500 Hz / 8.0 s)")
    ax1.set_ylabel("Amplitude (rad)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper right")

    # --- SUBPLOT 2: Sinal Recebido na Porta 32 (Elevação do GND do Potenciômetro) ---
    ax2.plot(t, gnd_mv, color="purple", lw=1.8, label="Leitura Bruta GPIO32 (gnd_mv)")
    ax2.axhline(np.median(gnd_mv), color="gray", linestyle="--", lw=1.0, label=f"Base em Repouso (~{np.median(gnd_mv):.0f} mV)")
    ax2.set_title("Sinal Medido na GPIO32 (5º Fio — GND Interno do Potenciômetro)")
    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Tensão GND (mV)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    analisar_e_identificar()