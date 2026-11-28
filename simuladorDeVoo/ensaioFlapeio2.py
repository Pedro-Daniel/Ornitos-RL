from dataclasses import dataclass
import numpy as np


@dataclass
class ConfigModoManual:
    """Parâmetros físicos e de pilotagem do Modo Manual (sem números mágicos)."""

    # Limites mecânicos do Current_Model_2.xml (graus)
    lim_flap_deg: float = 50.0
    lim_pitch_asa_deg: float = 35.0
    lim_profundor_deg: float = 40.0

    # Senoide de batimento das asas (controlada pelo D-Pad segurado)
    freq_inicial_hz: float = 4.5
    freq_min_hz: float = 0.0
    freq_max_hz: float = 7.0
    taxa_freq_hz_s: float = 1.5

    amp_flap_inicial_deg: float = 40.0
    amp_flap_min_deg: float = 0.0
    amp_flap_max_deg: float = 50.0
    taxa_amp_deg_s: float = 20.0
    offset_flap_deg: float = 0.0

    # Componente senoidal opcional de torção das asas (0.0 = desligado por padrão)
    amp_pitch_seno_deg: float = 0.0
    defasagem_pitch_deg: float = 90.0

    # Superfícies controladas pelos analógicos (retornam ao neutro ao soltar, salvo trava X)
    max_pitch_coletivo_deg: float = 20.0  # Analógico Esquerdo Vertical (q2 e q4 juntos)
    max_aileron_deg: float = 15.0         # Analógico Direito Horizontal (q2 e q4 opostos; <= 15° evita parafuso)
    max_profundor_deg: float = 40.0       # Analógico Direito Vertical (q5)
    trim_profundor_deg: float = 0.0

    # Inversão de sentidos dos eixos (ajuste rápido conforme sua preferência de voo RC)
    # Nota MuJoCo (axis="0 1 0"): ângulo negativo eleva o bordo de ataque / cabra; positivo pica.
    inverter_pitch_coletivo: bool = False
    inverter_profundor: bool = False
    inverter_aileron: bool = True


class ModoManual:
    """
    Modo de Voo Manual em malha aberta (sem rede neural):
      - D-Pad Vertical (Cima/Baixo)   : aumenta / reduz frequência da senoide de flapeio
      - D-Pad Horizontal (Dir/Esq)    : aumenta / reduz amplitude da senoide de flapeio
      - Analógico Esquerdo Vertical   : passo coletivo das asas (q2 e q4 juntos)
      - Analógico Direito Vertical    : profundor da cauda (q5)
      - Analógico Direito Horizontal  : ailerons diferenciais em q2 e q4 (limitados a ±15°)
      - Botão X (clique/soltura)      : trava / destrava os comandos dos analógicos (Command Hold)
    """

    nome: str = "MANUAL (Flapeio Direto)"
    usa_ia: bool = False
    mostrar_esferas_alvo: bool = False
    mostrar_rastro: bool = True
    modo_camera: str = "livre"

    def __init__(self, cfg: ConfigModoManual = None):
        self.cfg = cfg if cfg is not None else ConfigModoManual()
        self.resetar_estado()

    def resetar_estado(self):
        """Restaura frequência, amplitude, fase e destrava os comandos."""
        self.freq_hz = float(self.cfg.freq_inicial_hz)
        self.amp_flap_deg = float(self.cfg.amp_flap_inicial_deg)
        self.fase_flap_rad = 0.0

        self.comandos_travados = False
        self.coletivo_deg = 0.0
        self.profundor_deg = 0.0
        self.aileron_deg = 0.0

        self.ultimo_q_deg = np.zeros(5, dtype=np.float64)

    def ao_entrar(self, env):
        """Configura o ambiente ao ativar o Modo Manual (ocultando esferas e liberando câmera)."""
        env.definir_visibilidade_esferas(self.mostrar_esferas_alvo)
        env.definir_modo_camera(self.modo_camera)
        self.comandos_travados = False

    def ao_sair(self, env):
        """Chamado ao trocar para outro modo de voo."""
        self.comandos_travados = False

    def processar_entrada(self, estado_gamepad, dt: float):
        """Atualiza trims do D-Pad, trava de comandos (X) e leituras dos analógicos."""
        cfg = self.cfg

        # 1. Trava de comandos por borda de soltura no botão X (Command Hold)
        if estado_gamepad.x_clicado:
            self.comandos_travados = not self.comandos_travados
            status = "ATIVADA (analógicos congelados)" if self.comandos_travados else "DESATIVADA (controle livre)"
            print(
                f"[MANUAL] Trava de comandos (X): {status} | "
                f"Col={self.coletivo_deg:+5.1f}° | Prof={self.profundor_deg:+5.1f}° | "
                f"Ail={self.aileron_deg:+5.1f}°"
            )

        # 2. D-Pad controla a senoide continuamente enquanto segurado (trim com memória)
        if estado_gamepad.dpad_y != 0:
            self.freq_hz = float(np.clip(
                self.freq_hz + estado_gamepad.dpad_y * cfg.taxa_freq_hz_s * dt,
                cfg.freq_min_hz,
                cfg.freq_max_hz,
            ))

        if estado_gamepad.dpad_x != 0:
            self.amp_flap_deg = float(np.clip(
                self.amp_flap_deg + estado_gamepad.dpad_x * cfg.taxa_amp_deg_s * dt,
                cfg.amp_flap_min_deg,
                cfg.amp_flap_max_deg,
            ))

        # 3. Analógicos (só atualizam se a trava X estiver desligada)
        if not self.comandos_travados:
            sinal_col = -1.0 if cfg.inverter_pitch_coletivo else 1.0
            sinal_prof = -1.0 if cfg.inverter_profundor else 1.0
            sinal_ail = -1.0 if cfg.inverter_aileron else 1.0

            # Analógico Esquerdo Vertical -> passo coletivo de q2 e q4
            # (esq_y > 0 = stick para CIMA; no MuJoCo axis +Y, ângulo negativo eleva o bordo de ataque)
            self.coletivo_deg = float(np.clip(
                -sinal_col * estado_gamepad.esq_y * cfg.max_pitch_coletivo_deg,
                -cfg.max_pitch_coletivo_deg,
                cfg.max_pitch_coletivo_deg,
            ))

            # Analógico Direito Vertical -> profundor q5
            # Padrão RC: puxar stick para BAIXO (dir_y < 0) cabra a aeronave
            self.profundor_deg = float(np.clip(
                sinal_prof * estado_gamepad.dir_y * cfg.max_profundor_deg,
                -cfg.max_profundor_deg,
                cfg.max_profundor_deg,
            ))

            # Analógico Direito Horizontal -> ailerons diferenciais em q2 e q4 (±15° máx.)
            self.aileron_deg = float(np.clip(
                sinal_ail * estado_gamepad.dir_x * cfg.max_aileron_deg,
                -cfg.max_aileron_deg,
                cfg.max_aileron_deg,
            ))

    def calcular_acao(self, env, obs=None) -> np.ndarray:
        """
        Gera o vetor de ação normalizado em [-1, 1]^5 compatível com o AmbienteSimuladorUnificado.
        Usa integração contínua de fase para evitar saltos bruscos quando a frequência varia.
        """
        cfg = self.cfg
        dt = env.dt_ia

        # Integração contínua de fase (sem descontinuidade ao variar freq_hz)
        self.fase_flap_rad = (self.fase_flap_rad + 2.0 * np.pi * self.freq_hz * dt) % (2.0 * np.pi)

        # Batimento simétrico das asas (eixo +X em ambas -> q3 tem sinal oposto a q1)
        flap_deg = cfg.offset_flap_deg + self.amp_flap_deg * np.sin(self.fase_flap_rad)
        q1_deg = float(np.clip(flap_deg, -cfg.lim_flap_deg, cfg.lim_flap_deg))
        q3_deg = float(np.clip(-flap_deg, -cfg.lim_flap_deg, cfg.lim_flap_deg))

        # Torção senoidal opcional (0° por padrão) + coletivo + aileron diferencial (±15°)
        if cfg.amp_pitch_seno_deg > 0.0 and self.amp_flap_deg > 1e-3:
            fase_pitch = self.fase_flap_rad + np.deg2rad(cfg.defasagem_pitch_deg)
            pitch_seno_deg = cfg.amp_pitch_seno_deg * np.sin(fase_pitch)
        else:
            pitch_seno_deg = 0.0

        q2_deg = float(np.clip(
            pitch_seno_deg + self.coletivo_deg + self.aileron_deg,
            -cfg.lim_pitch_asa_deg,
            cfg.lim_pitch_asa_deg,
        ))
        q4_deg = float(np.clip(
            pitch_seno_deg + self.coletivo_deg - self.aileron_deg,
            -cfg.lim_pitch_asa_deg,
            cfg.lim_pitch_asa_deg,
        ))

        # Profundor da cauda
        q5_deg = float(np.clip(
            cfg.trim_profundor_deg + self.profundor_deg,
            -cfg.lim_profundor_deg,
            cfg.lim_profundor_deg,
        ))

        self.ultimo_q_deg[:] = [q1_deg, q2_deg, q3_deg, q4_deg, q5_deg]

        # Normaliza para [-1, 1] usando exatamente as semiamplitudes mecânicas do XML
        limites_deg = np.array([
            cfg.lim_flap_deg,
            cfg.lim_pitch_asa_deg,
            cfg.lim_flap_deg,
            cfg.lim_pitch_asa_deg,
            cfg.lim_profundor_deg,
        ], dtype=np.float64)

        return np.clip(self.ultimo_q_deg / limites_deg, -1.0, 1.0).astype(np.float32)

    def atualizar_visual(self, env):
        """Modo Manual não exibe esferas futuras; mantém apenas o rastro (gerido pelo ambiente)."""
        pass

    def formatar_telemetria(self, env) -> str:
        """Retorna resumo legível do estado do Modo Manual para impressão no terminal."""
        tag_trava = " [TRAVADO]" if self.comandos_travados else ""
        return (
            f"Freq={self.freq_hz:4.2f}Hz | Amp={self.amp_flap_deg:4.1f}° | "
            f"Col={self.coletivo_deg:+5.1f}° | Ail={self.aileron_deg:+5.1f}° | "
            f"Prof={self.profundor_deg:+5.1f}°{tag_trava}"
        )


if __name__ == "__main__":
    # Permite executar ensaioFlapeio2.py diretamente usando o orquestrador unificado
    from simuladorUnificado import ConfigSimulador, executar_simulador

    executar_simulador(
        modos=[ModoManual(ConfigModoManual())],
        cfg_sim=ConfigSimulador(),
    )
