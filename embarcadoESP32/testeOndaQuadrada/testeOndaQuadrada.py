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
LER_DA_SERIAL = True       # Coloque False para reprocessar o CSV já salvo, ou True para novo ensaio

PASTA_SAIDA = r"C:\Users\pedro\Desktop\Ornitos\embarcadoESP32\testeOndaQuadrada"
os.makedirs(PASTA_SAIDA, exist_ok=True)
ARQUIVO_CSV = os.path.join(PASTA_SAIDA, "dados_servo_real.csv")

J_MUJOCO = 0.000052


def capturar_dados_esp32(porta, baud, arquivo_saida):
    print(f"Conectando ao ESP32 na porta {porta} ({baud} bps)...", flush=True)
    with serial.Serial(porta, baud, timeout=1.5) as ser:
        time.sleep(1.5)
        ser.reset_input_buffer()

        print("Enviando comando 'r' para o ESP32...", flush=True)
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
                print("\nRecebendo pacote de 2000 amostras da RAM do ESP32...", flush=True)
            elif "FIM_CSV" in linha:
                break
            elif gravando:
                linhas_csv.append(linha)

    with open(arquivo_saida, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(linhas_csv) + "\n")

    print(f"Sucesso! {len(linhas_csv) - 1} amostras salvas (sobrescritas) em:\n  -> {arquivo_saida}\n", flush=True)


def limpar_sinal_potenciometro(t, target, raw):
    """Remove o pente de 50 Hz (1 amostra a cada 10) e saltos de Ground Bounce."""
    dt = np.mean(np.diff(t))
    # 1. Como o ruído de 50 Hz dura 1-2 amostras a cada 10, uma mediana curta de 5 amostras (10 ms)
    # elimina as agulhas preservando 100% da inclinação rápida das subidas de pequeno sinal!
    clean = medfilt(raw, kernel_size=5)

    # 2. Impede que o Ground Bounce de partida jogue o sinal para fora dos patamares físicos
    amp_alvo = np.max(np.abs(target))
    clean = np.clip(clean, -amp_alvo * 1.05, +amp_alvo * 1.05)

    # 3. Bloqueia reversão falsa nos primeiros 40 ms após inversão da onda quadrada
    idx_trocas = np.where(np.abs(np.diff(target)) > 0.01)[0] + 1
    idx_trocas = np.insert(idx_trocas, 0, 0)
    janela_inrush = int(round(0.040 / dt))

    for idx0 in idx_trocas:
        direcao = np.sign(target[idx0] - (target[idx0 - 1] if idx0 > 0 else -target[idx0]))
        val_ant = -target[idx0] if idx0 == 0 else clean[idx0 - 1]
        fim = min(len(clean), idx0 + janela_inrush)
        for k in range(idx0, fim):
            if direcao < 0 and clean[k] > val_ant:
                clean[k] = val_ant
            elif direcao > 0 and (k - idx0) < 10:
                ref_ant = val_ant if k == idx0 else clean[k - 1]
                if clean[k] > ref_ant + 12.0 * dt:
                    clean[k] = ref_ant

    return savgol_filter(clean, window_length=11, polyorder=2)


def simular_servo_real_mujoco(t, u, kp, b, j_total, delay_s, tau_stall=0.216):
    """
    Simula a equação EXATA do MuJoCo com forcerange:
      tau_motor = clip(kp * (u_delayed - theta), -tau_stall, +tau_stall)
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

        # Torque do controlador proporcional saturado pelo Torque de Stall (forcerange do XML)
        tau_pd = np.clip(kp * (u_atual - theta[k]), -tau_stall, +tau_stall)

        # Dinâmica da junta (J * theta_ddot + b * theta_dot = tau_pd)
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
    actual_raw = df["actual_rad"].to_numpy()
    adc_mv = df["adc_mv"].to_numpy()

    # Verifica se a fonte de 5V estava desligada durante o ensaio
    if np.mean(adc_mv) < 1100:
        print("\n[ALERTA CRÍTICO] A tensão média do ADC foi menor que 1.1V!")
        print("A fonte de 5V do servo estava DESLIGADA! Os dados são apenas ruído de back-powering do PWM.\n")
        return

    actual_filt = limpar_sinal_potenciometro(t, target, actual_raw)
    TAU_STALL_MG90S = 0.216 # N.m

    # Otimiza diretamente os parâmetros físicos do MuJoCo: [kp, b_damping, J_total, delay_s]
    def custo(params):
        kp_try, b_try, j_try, delay_try = params
        if kp_try < 0.8 or kp_try > 15.0 or b_try < 0.008 or b_try > 0.08:
            return 1e9
        if j_try < 2e-5 or j_try > 8e-4 or delay_try < 0.002 or delay_try > 0.045:
            return 1e9
        y_sim = simular_servo_real_mujoco(t, target, kp_try, b_try, j_try, delay_try, TAU_STALL_MG90S)
        return np.mean((y_sim - actual_filt) ** 2)

    res = minimize(custo, x0=[3.0, 0.028, 0.00012, 0.015], method="Nelder-Mead")
    kp_id, b_id, j_id, delay_id = res.x
    curva_identificada = simular_servo_real_mujoco(t, target, kp_id, b_id, j_id, delay_id, TAU_STALL_MG90S)

    vel_max_id_rads = TAU_STALL_MG90S / b_id
    banda_prop_deg = np.rad2deg(TAU_STALL_MG90S / kp_id)
    wn_linear = np.sqrt(kp_id / j_id)
    zeta_linear = b_id / (2.0 * np.sqrt(kp_id * j_id))

    print("=" * 72)
    print("   IDENTIFICAÇÃO FÍSICA DO SERVO MG90S (MODELO COM FORCERANGE DO MUJOCO)")
    print("=" * 72)
    print(f"Velocidade Máxima Real (No-Load) : {vel_max_id_rads:.2f} rad/s ({np.rad2deg(vel_max_id_rads):.1f} °/s)")
    print(f"Banda Proporcional (100% Torque) : ±{banda_prop_deg:.2f}° (Atraso PWM: {delay_id*1000:.1f} ms)")
    print(f"Polos Lineares (Fim de Curso)    : ω_n = {wn_linear:.1f} rad/s | ζ = {zeta_linear:.2f}")
    print("-" * 72)
    print("PARÂMETROS FÍSICOS DIRETOS PARA O XML DO MUJOCO (MG90S):")
    print(f"  -> kp (no <position>)          : {kp_id:.3f} N·m/rad")
    print(f"  -> damping (na <joint>)        : {b_id:.4f} N·m·s/rad")
    print(f"  -> armature (na <joint>)       : {j_id:.6f} kg·m² (Inércia interna das engrenagens)")
    print(f"  -> forcerange (no <position>)  : \"-{TAU_STALL_MG90S} {TAU_STALL_MG90S}\" N·m")
    print("=" * 72)

    plt.figure(figsize=(12, 5.5))
    plt.plot(t, target, "b-", lw=2.0, label="Sinal A (Comando / Referência)")
    plt.plot(t, actual_raw, color="orange", alpha=0.30, lw=1.0, label="Sinal B Bruto (ADC ESP32)")
    plt.plot(t, actual_filt, color="darkorange", lw=2.4, label="Sinal B Limpo (MG90S Real)")
    plt.plot(
        t,
        curva_identificada,
        "g--",
        lw=2.2,
        label=f"Modelo MuJoCo Identificado (Kp={kp_id:.2f} N·m/rad, b={b_id:.3f}, J_arm={j_id*1e4:.2f} kg·cm²)",
    )
    plt.title("Comparação Onda Quadrada (500 Hz / 4.0 s) — MG90S Real vs. Modelo Físico MuJoCo")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Amplitude (rad)")
    plt.grid(True, alpha=0.4)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# def rejeitar_spikes_ground_bounce(t, target, raw):
#     """
#     Remove os dois artefatos elétricos da Ponte H do servo (sem distorcer a dinâmica mecânica):
#     1. Salto positivo de Ground Bounce no inrush de partida (primeiros ~50 ms após inversão do comando).
#     2. Pente de agulhas de 50 Hz (pulsos curtos de 2-4 ms da Ponte H nos patamares).
#     """
#     dt = np.mean(np.diff(t))
#     clean = np.copy(raw)

#     # 1. Corta as agulhas estreitas de 50 Hz da Ponte H com filtro de mediana (janela de 11 amostras = 22 ms)
#     clean = medfilt(clean, kernel_size=11)

#     # 2. Nos degraus de descida (ex: t=1.0s e t=3.0s), o Ground Bounce joga a tensão ACIMA do patamar
#     # anterior (+target). Fisicamente, o servo partindo do repouso em +A rumo a -A não pode subir > +A:
#     amp_alvo = np.max(np.abs(target))
#     tol_ruido = 0.03 * amp_alvo
#     clean = np.clip(clean, -amp_alvo - tol_ruido, +amp_alvo + tol_ruido)

#     # 3. Nos primeiros 45 ms após qualquer inversão de comando, impede saltos espúrios de inrush
#     idx_trocas = np.where(np.abs(np.diff(target)) > 0.01)[0] + 1
#     idx_trocas = np.insert(idx_trocas, 0, 0)
#     janela_inrush = int(round(0.045 / dt))

#     for idx0 in idx_trocas:
#         direcao = np.sign(target[idx0] - (target[idx0 - 1] if idx0 > 0 else -target[idx0]))
#         valor_anterior = -target[idx0] if idx0 == 0 else clean[idx0 - 1]
#         fim = min(len(clean), idx0 + janela_inrush)

#         for k in range(idx0, fim):
#             # Se o degrau é de SUBIDA, descarta picos elétricos súbitos na 1ª amostra antes da rampa mecânica
#             if direcao > 0 and (k - idx0) < 12:
#                 taxa_max_passo = 16.0 * dt # ~900 deg/s máximo físico
#                 if clean[k] > clean[k - 1] + taxa_max_passo if k > idx0 else clean[k] > valor_anterior + taxa_max_passo:
#                     clean[k] = clean[k - 1] if k > idx0 else valor_anterior
#             # Se o degrau é de DESCIDA, o ângulo não pode subir acima do valor anterior
#             elif direcao < 0 and clean[k] > valor_anterior:
#                 clean[k] = valor_anterior

#     # Suavização final leve após remoção dos outliers elétricos
#     return savgol_filter(clean, window_length=15, polyorder=3)


# def simular_2a_ordem(t, u, wn, zeta, delay_s, vmax_rads):
#     """Simula a EDO de 2ª ordem do MuJoCo: theta_ddot + 2*zeta*wn*theta_dot + wn^2*theta = wn^2*u"""
#     dt = np.mean(np.diff(t))
#     n = len(t)
#     theta = np.zeros(n)
#     theta_dot = np.zeros(n)
#     theta[0] = -u[0] # Parte do patamar negativo onde o servo aguardava no fim da calibração

#     passos_delay = int(round(delay_s / dt))

#     for k in range(n - 1):
#         idx_u = max(0, k - passos_delay)
#         u_atual = u[idx_u]

#         acc = (wn**2) * (u_atual - theta[k]) - (2.0 * zeta * wn) * theta_dot[k]
#         theta_dot[k + 1] = np.clip(theta_dot[k] + acc * dt, -vmax_rads, vmax_rads)
#         theta[k + 1] = theta[k] + theta_dot[k + 1] * dt

#     return theta


# def analisar_e_identificar():
#     if LER_DA_SERIAL:
#         capturar_dados_esp32(PORTA_COM, BAUD_RATE, ARQUIVO_CSV)

#     df = pd.read_csv(ARQUIVO_CSV)
#     t = df["tempo_s"].to_numpy()
#     target = df["target_rad"].to_numpy()
#     actual_raw = df["actual_rad"].to_numpy()

#     # Rejeita os spikes elétricos de Ground Bounce da Ponte H antes de suavizar
#     actual_filt = rejeitar_spikes_ground_bounce(t, target, actual_raw)

#     # Calcula a velocidade máxima real na rampa limpa (usando percentil 98 das rampas de transição)
#     vel_rad_s = np.gradient(actual_filt, t)
#     vmax_medida_rads = np.percentile(np.abs(vel_rad_s), 98)
#     vmax_medida_degs = np.rad2deg(vmax_medida_rads)

#     def custo(params):
#         wn_try, zeta_try, delay_try = params
#         if wn_try <= 5.0 or zeta_try <= 0.2 or zeta_try > 2.5 or delay_try < 0.0 or delay_try > 0.045:
#             return 1e9
#         y_sim = simular_2a_ordem(t, target, wn_try, zeta_try, delay_try, vmax_medida_rads)
#         return np.mean((y_sim - actual_filt) ** 2)

#     res = minimize(custo, x0=[45.0, 0.95, 0.015], method="Nelder-Mead")
#     wn_id, zeta_id, delay_id = res.x
#     curva_identificada = simular_2a_ordem(t, target, wn_id, zeta_id, delay_id, vmax_medida_rads)

#     kp_mujoco = (wn_id**2) * J_MUJOCO
#     b_mujoco = 2.0 * zeta_id * wn_id * J_MUJOCO

#     print("=" * 70)
#     print("   RESULTADO DA IDENTIFICAÇÃO DE SISTEMAS DO SERVO REAL (MG90S)")
#     print("=" * 70)
#     print(f"Arquivo CSV analisado            : {ARQUIVO_CSV}")
#     print(f"Duração total / Passo médio (dt) : {t[-1]:.3f} s / {np.mean(np.diff(t))*1000:.3f} ms")
#     print(f"Velocidade de Pico Real (Rampa)  : {vmax_medida_rads:.2f} rad/s ({vmax_medida_degs:.1f} °/s)")
#     print(f"Atraso de Transporte PWM (Delay) : {delay_id*1000:.1f} ms")
#     print(f"Frequência Natural Identificada  : ω_n = {wn_id:.2f} rad/s ({wn_id/(2*np.pi):.2f} Hz)")
#     print(f"Fator de Amortecimento Real      : ζ   = {zeta_id:.3f}")
#     print("-" * 70)
#     print(f"PARÂMETROS EQUIVALENTES PARA O MUJOCO (para J = {J_MUJOCO:.6f} kg·m²):")
#     print(f"  -> kp (no <position>)          : {kp_mujoco:.4f} N·m/rad")
#     print(f"  -> damping (na <joint>)        : {b_mujoco:.5f} N·m·s/rad")
#     print(f"  -> Razão b / Kp (constante τ_d): {b_mujoco/kp_mujoco:.5f} s (invariante à inércia!)")
#     print("=" * 70)

#     plt.figure(figsize=(12, 5.5))
#     plt.plot(t, target, "b-", lw=2.0, label="Sinal A (Comando / Referência)")
#     plt.plot(t, actual_raw, color="orange", alpha=0.30, lw=1.0, label="Sinal B Bruto (Com Ground Bounce da Ponte H)")
#     plt.plot(t, actual_filt, color="darkorange", lw=2.4, label="Sinal B Limpo (Rejeição Mediana + Savitzky-Golay)")
#     plt.plot(
#         t,
#         curva_identificada,
#         "g--",
#         lw=2.2,
#         label=f"Modelo 2ª Ordem Identificado (ω_n={wn_id:.1f} rad/s, ζ={zeta_id:.2f})",
#     )

#     plt.title("Comparação Onda Quadrada (500 Hz / 4.0 s) — Bancada Física MG90S vs. Modelo de 2ª Ordem")
#     plt.xlabel("Tempo (s)")
#     plt.ylabel("Amplitude (rad)")
#     plt.grid(True, alpha=0.4)
#     plt.legend(loc="upper right")
#     plt.tight_layout()
#     plt.show()


if __name__ == "__main__":
    analisar_e_identificar()






# para comparar


# import os
# import serial
# import time
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.signal import savgol_filter
# from scipy.optimize import minimize

# # =====================================================================
# # CONFIGURAÇÕES DE CONEXÃO, DIRETÓRIO DE SAÍDA E INÉRCIA
# # =====================================================================
# PORTA_COM = "COM4"
# BAUD_RATE = 115200
# LER_DA_SERIAL = True

# # Diretório fixo solicitado (cria a pasta se não existir e sempre sobrescreve o CSV)
# PASTA_SAIDA = r"C:\Users\pedro\Desktop\Ornitos\embarcadoESP32\testeOndaQuadrada"
# os.makedirs(PASTA_SAIDA, exist_ok=True)
# ARQUIVO_CSV = os.path.join(PASTA_SAIDA, "dados_servo_real.csv")

# # Inércia da junta no MuJoCo onde o servo será sintonizado (em kg.m^2):
# # - Para q2_pitch_esq (MG90S): J ≈ 0.000052 kg.m^2
# # - Para q5_pitch_tail (MG90S): J ≈ 0.000154 kg.m^2
# # - Para q1_flap_esq (Asa inteira): J ≈ 0.001363 kg.m^2
# J_MUJOCO = 0.000052


# def capturar_dados_esp32(porta, baud, arquivo_saida):
#     print(f"Conectando ao ESP32 na porta {porta} ({baud} bps)...", flush=True)
#     with serial.Serial(porta, baud, timeout=1.5) as ser:
#         # Aguarda o boot do ESP32 após o pulso DTR da abertura da porta
#         time.sleep(1.5)
#         ser.reset_input_buffer()

#         print("Enviando comando 'g' para o ESP32...", flush=True)
#         ser.write(b"g\n")
#         ser.flush()

#         linhas_csv = []
#         gravando = False
#         ensaio_iniciado = False
#         tentativas_reenvio = 0

#         while True:
#             raw_bytes = ser.readline()
#             if not raw_bytes:
#                 # Se o ESP32 ainda estava terminando o boot quando enviamos 'r', reenvia automaticamente
#                 if not ensaio_iniciado and tentativas_reenvio < 5:
#                     tentativas_reenvio += 1
#                     ser.write(b"r\n")
#                     ser.flush()
#                 continue

#             linha = raw_bytes.decode("utf-8", errors="ignore").strip()
#             if not linha:
#                 continue

#             # Exibe todas as mensagens de status e calibração '#' imediatamente no terminal
#             if linha.startswith("#"):
#                 ensaio_iniciado = True
#                 print(linha, flush=True)
#             elif "INICIO_CSV" in linha:
#                 ensaio_iniciado = True
#                 gravando = True
#                 print("\nRecebendo pacote de 2000 amostras da RAM do ESP32...", flush=True)
#             elif "FIM_CSV" in linha:
#                 break
#             elif gravando:
#                 linhas_csv.append(linha)

#     # Modo "w" garante que o arquivo existente seja sempre sobrescrito do zero
#     with open(arquivo_saida, "w", encoding="utf-8", newline="") as f:
#         f.write("\n".join(linhas_csv) + "\n")

#     print(f"Sucesso! {len(linhas_csv) - 1} amostras salvas (sobrescritas) em:\n  -> {arquivo_saida}\n", flush=True)


# def simular_2a_ordem(t, u, wn, zeta, delay_s, vmax_rads):
#     """Simula a EDO de 2ª ordem do MuJoCo: theta_ddot + 2*zeta*wn*theta_dot + wn^2*theta = wn^2*u"""
#     dt = np.mean(np.diff(t))
#     n = len(t)
#     theta = np.zeros(n)
#     theta_dot = np.zeros(n)
#     theta[0] = u[0]

#     passos_delay = int(round(delay_s / dt))

#     for k in range(n - 1):
#         idx_u = max(0, k - passos_delay)
#         u_atual = u[idx_u]

#         acc = (wn**2) * (u_atual - theta[k]) - (2.0 * zeta * wn) * theta_dot[k]
#         theta_dot[k + 1] = np.clip(theta_dot[k] + acc * dt, -vmax_rads, vmax_rads)
#         theta[k + 1] = theta[k] + theta_dot[k + 1] * dt

#     return theta


# def analisar_e_identificar():
#     if LER_DA_SERIAL:
#         capturar_dados_esp32(PORTA_COM, BAUD_RATE, ARQUIVO_CSV)

#     df = pd.read_csv(ARQUIVO_CSV)
#     t = df["tempo_s"].to_numpy()
#     target = df["target_rad"].to_numpy()
#     actual_raw = df["actual_rad"].to_numpy()

#     # Filtro savgol usado apenas para visualização e cálculo de derivada no gráfico final
#     actual_filt = savgol_filter(actual_raw, window_length=15, polyorder=3)

#     vel_rad_s = np.gradient(actual_filt, t)
#     vmax_medida_rads = np.percentile(np.abs(vel_rad_s), 99)
#     vmax_medida_degs = np.rad2deg(vmax_medida_rads)

#     def custo(params):
#         wn_try, zeta_try, delay_try = params
#         if wn_try <= 1.0 or zeta_try <= 0.05 or delay_try < 0.0 or delay_try > 0.08:
#             return 1e9
#         y_sim = simular_2a_ordem(t, target, wn_try, zeta_try, delay_try, vmax_medida_rads * 1.2)
#         return np.mean((y_sim - actual_filt) ** 2)

#     res = minimize(custo, x0=[60.0, 0.85, 0.015], method="Nelder-Mead")
#     wn_id, zeta_id, delay_id = res.x
#     curva_identificada = simular_2a_ordem(t, target, wn_id, zeta_id, delay_id, vmax_medida_rads * 1.2)

#     kp_mujoco = (wn_id**2) * J_MUJOCO
#     b_mujoco = 2.0 * zeta_id * wn_id * J_MUJOCO

#     print("=" * 70)
#     print("   RESULTADO DA IDENTIFICAÇÃO DE SISTEMAS DO SERVO REAL (MG90S)")
#     print("=" * 70)
#     print(f"Arquivo CSV analisado            : {ARQUIVO_CSV}")
#     print(f"Duração total / Passo médio (dt) : {t[-1]:.3f} s / {np.mean(np.diff(t))*1000:.3f} ms")
#     print(f"Velocidade de Pico Medida        : {vmax_medida_rads:.2f} rad/s ({vmax_medida_degs:.1f} °/s)")
#     print(f"Atraso de Transporte PWM (Delay) : {delay_id*1000:.1f} ms")
#     print(f"Frequência Natural Identificada  : ω_n = {wn_id:.2f} rad/s ({wn_id/(2*np.pi):.2f} Hz)")
#     print(f"Fator de Amortecimento Real      : ζ   = {zeta_id:.3f}")
#     print("-" * 70)
#     print(f"PARÂMETROS EQUIVALENTES PARA O MUJOCO (para J = {J_MUJOCO:.6f} kg·m²):")
#     print(f"  -> kp (no <position>)          : {kp_mujoco:.4f} N·m/rad")
#     print(f"  -> damping (na <joint>)        : {b_mujoco:.5f} N·m·s/rad")
#     print(f"  -> Razão b / Kp (constante τ_d): {b_mujoco/kp_mujoco:.5f} s (invariante à inércia!)")
#     print("=" * 70)

#     plt.figure(figsize=(12, 5.5))
#     plt.plot(t, target, "b-", lw=2.0, label="Sinal A (Comando / Referência)")
#     plt.plot(t, actual_raw, color="orange", alpha=0.35, lw=1.0, label="Sinal B Bruto (ADC ESP32 sem filtro)")
#     plt.plot(t, actual_filt, color="darkorange", lw=2.2, label="Sinal B Filtrado (Savitzky-Golay)")
#     plt.plot(
#         t,
#         curva_identificada,
#         "g--",
#         lw=2.0,
#         label=f"Modelo 2ª Ordem Identificado (ω_n={wn_id:.1f} rad/s, ζ={zeta_id:.2f})",
#     )

#     plt.title("Comparação Onda Quadrada (500 Hz / 4.0 s) — Bancada Física MG90S vs. Modelo de 2ª Ordem")
#     plt.xlabel("Tempo (s)")
#     plt.ylabel("Amplitude (rad)")
#     plt.grid(True, alpha=0.4)
#     plt.legend(loc="upper right")
#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     analisar_e_identificar()