import time
from dataclasses import dataclass
import numpy as np
import mujoco
import mujoco.viewer


# ==============================================================================
# CONFIGURAÇÕES DO ENSAIO (SEM NÚMEROS MÁGICOS)
# ==============================================================================
@dataclass(frozen=True)
class ConfigFlapeio:
    xml_path: str = "Modelos XML/Peregrin_Model_ScotchYoke.xml"

    # Modo de execução:
    # - "voo_livre": abre viewer e simula o voo com os parâmetros abaixo
    # - "varredura": roda sem viewer e imprime tabela comparativa (freq x pitch x fase)
    modo: str = "varredura"

    # Condições iniciais de voo
    altitude_inicial_m: float = 50.0
    vel_inicial_m_s: float = 6.25
    pitch_corpo_init_deg: float = 5.0   # Positivo = nariz para cima (convertido p/ sinal MuJoCo)
    duracao_s: float = 6.0
    vel_video: float = 1.0              # 1.0 = tempo real | 0.25 = câmera lenta 4x

    # Comandos de batimento (velocidade angular constante nas duas manivelas)
    freq_flap_hz: float = 3.0           # Ex.: 2.0 a 4.5 Hz (teto do XML: 5.0 Hz = 31.416 rad/s)
    amp_pitch_asa_deg: float = 15.0     # 0.0 = pitch fixo | > 0 = torção sincronizada com a manivela
    # Convenção de fase em relação a theta (0°=subindo, 90°=topo, 180°=descendo, 270°=baixo):
    # - +90°: nariz p/ cima na subida e nariz p/ baixo na descida (feathering bio-inspirado)
    # - -90°: nariz p/ baixo na subida e nariz p/ cima na descida (explora modelo sin(2a) sem estol)
    fase_pitch_deg: float = 90.0
    offset_pitch_asa_deg: float = 0.0   # Positivo = nariz da asa para cima
    angle_cauda_deg: float = 5.0        # Positivo = bordo de fuga p/ cima (levanta o nariz da ave)

    # Raio da manivela do XML (usado apenas no diagnóstico de folga pino-no-rasgo)
    raio_manivela_m: float = 0.015

    # Grade para o modo "varredura"
    freqs_varredura_hz: tuple = (2.0, 2.5, 3.0, 3.5, 4.0)
    amps_pitch_varredura_deg: tuple = (0.0, 15.0, 25.0)
    fases_varredura_deg: tuple = (-90.0, 90.0)


def _euler_pitch_quat(pitch_nariz_cima_deg: float) -> np.ndarray:
    """Retorna quatérnion (w, x, y, z) para pitch de nariz para cima (+deg)."""
    # No referencial MuJoCo (X frente, Y esquerda, Z cima), rotação +Y inclina nariz p/ baixo
    theta_y = -np.deg2rad(pitch_nariz_cima_deg)
    return np.array([np.cos(theta_y / 2.0), 0.0, np.sin(theta_y / 2.0), 0.0], dtype=np.float64)


class BancadaScotchYoke:
    """Executa ensaios de voo livre e varreduras paramétricas com os dois Scotch Yokes."""

    def __init__(self, cfg: ConfigFlapeio):
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(cfg.xml_path)
        self.data = mujoco.MjData(self.model)
        self._resolver_indices()

    def _resolver_indices(self):
        """Resolve IDs de juntas, corpos e atuadores dinamicamente pelos nomes no XML."""
        def _qpos_adr(nome_junta: str) -> int:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nome_junta)
            if jid < 0:
                raise ValueError(f"Junta '{nome_junta}' não encontrada no XML.")
            return int(self.model.jnt_qposadr[jid])

        def _dof_adr(nome_junta: str) -> int:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nome_junta)
            return int(self.model.jnt_dofadr[jid])

        def _act_id(nome_act: str) -> int:
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, nome_act)
            if aid < 0:
                raise ValueError(f"Atuador '{nome_act}' não encontrado no XML.")
            return int(aid)

        self.qadr_flap_l = _qpos_adr("q1_flap_esq")
        self.qadr_flap_r = _qpos_adr("q3_flap_dir")
        self.qadr_crank_l = _qpos_adr("q_crank_esq")
        self.qadr_crank_r = _qpos_adr("q_crank_dir")

        self.dadr_crank_l = _dof_adr("q_crank_esq")
        self.dadr_crank_r = _dof_adr("q_crank_dir")

        self.act_crank_l = _act_id("motor_q1")
        self.act_pitch_l = _act_id("motor_q2")
        self.act_crank_r = _act_id("motor_q3")
        self.act_pitch_r = _act_id("motor_q4")
        self.act_tail = _act_id("motor_q5")

        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.crank_l_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "crank_l")
        self.slider_l_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "slot_slider_l")

    def _preparar_estado_inicial(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, self.cfg.altitude_inicial_m]
        q_init = _euler_pitch_quat(self.cfg.pitch_corpo_init_deg)
        self.data.qpos[3:7] = q_init

        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, q_init)
        dir_x = mat.reshape(3, 3)[:, 0]
        self.data.qvel[0:3] = self.cfg.vel_inicial_m_s * dir_x
        mujoco.mj_forward(self.model, self.data)

    def _erro_pino_rasgo_mm(self) -> float:
        """Mede a deflexão instantânea (em mm) do vínculo pino-no-rasgo esquerdo."""
        r_mat = self.data.xmat[self.crank_l_bid].reshape(3, 3)
        pin_local = np.array([0.0, self.cfg.raio_manivela_m, 0.0], dtype=np.float64)
        pos_pino = self.data.xpos[self.crank_l_bid] + r_mat @ pin_local
        pos_slider = self.data.xpos[self.slider_l_bid]
        return float(np.linalg.norm(pos_pino - pos_slider) * 1000.0)

    def _calcular_comandos(
        self,
        freq_hz: float,
        amp_pitch_deg: float,
        fase_pitch_deg: float,
        offset_pitch_deg: float,
        angle_cauda_deg: float,
    ):
        omega_alvo = 2.0 * np.pi * freq_hz
        # Limita comando exatamente ao ctrlrange do atuador de velocidade no XML (rad/s)
        u_min, u_max = self.model.actuator_ctrlrange[self.act_crank_l]
        omega_cmd = float(np.clip(omega_alvo, u_min, u_max))

        # Torção (pitch) sincronizada com o ângulo real de cada manivela
        # Sinal negativo converte "nariz p/ cima (+deg)" para o eixo +Y do MuJoCo
        fase_rad = np.deg2rad(fase_pitch_deg)
        amp_rad = np.deg2rad(amp_pitch_deg)
        off_rad = np.deg2rad(offset_pitch_deg)

        theta_l = float(self.data.qpos[self.qadr_crank_l])
        theta_r = float(self.data.qpos[self.qadr_crank_r])

        pitch_l_cmd = -(off_rad + amp_rad * np.sin(theta_l + fase_rad))
        pitch_r_cmd = -(off_rad + amp_rad * np.sin(theta_r + fase_rad))
        # Cauda: bordo de fuga p/ cima (+angle_cauda_deg) -> rotação positiva em +Y no MuJoCo
        tail_cmd = np.deg2rad(angle_cauda_deg)

        self.data.ctrl[self.act_crank_l] = omega_cmd
        self.data.ctrl[self.act_crank_r] = omega_cmd
        self.data.ctrl[self.act_pitch_l] = pitch_l_cmd
        self.data.ctrl[self.act_pitch_r] = pitch_r_cmd
        self.data.ctrl[self.act_tail] = tail_cmd

    def simular(
        self,
        freq_hz: float,
        amp_pitch_deg: float,
        fase_pitch_deg: float,
        offset_pitch_deg: float,
        angle_cauda_deg: float,
        renderizar: bool = False,
    ) -> dict:
        self._preparar_estado_inicial()
        dt = float(self.model.opt.timestep)
        n_passos = int(round(self.cfg.duracao_s / dt))

        # Coleta regime permanente na segunda metade do ensaio
        idx_inicio_regime = n_passos // 2
        z_ini_reg, x_ini_reg = None, None
        max_flap_l, max_flap_r = 0.0, 0.0
        max_tau_crank = 0.0
        max_erro_pino_mm = 0.0
        pot_mec_soma = 0.0
        vel_reg_soma = 0.0
        n_reg = 0
        estavel = True

        viewer = None
        if renderizar:
            viewer = mujoco.viewer.launch_passive(self.model, self.data)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            viewer.cam.azimuth = 135.0
            viewer.cam.distance = 3.2
            viewer.cam.elevation = -15.0

        try:
            t_quadro_ref = time.perf_counter()
            for k in range(n_passos):
                self._calcular_comandos(
                    freq_hz, amp_pitch_deg, fase_pitch_deg, offset_pitch_deg, angle_cauda_deg
                )
                mujoco.mj_step(self.model, self.data)

                if np.any(np.isnan(self.data.qpos)) or np.any(np.abs(self.data.qvel) > 150.0):
                    estavel = False
                    break

                q1_deg = abs(float(np.rad2deg(self.data.qpos[self.qadr_flap_l])))
                q3_deg = abs(float(np.rad2deg(self.data.qpos[self.qadr_flap_r])))
                max_flap_l = max(max_flap_l, q1_deg)
                max_flap_r = max(max_flap_r, q3_deg)
                max_erro_pino_mm = max(max_erro_pino_mm, self._erro_pino_rasgo_mm())

                tau_l = float(self.data.qfrc_actuator[self.dadr_crank_l])
                tau_r = float(self.data.qfrc_actuator[self.dadr_crank_r])
                w_l = float(self.data.qvel[self.dadr_crank_l])
                w_r = float(self.data.qvel[self.dadr_crank_r])
                max_tau_crank = max(max_tau_crank, abs(tau_l), abs(tau_r))

                if k == idx_inicio_regime:
                    x_ini_reg = float(self.data.qpos[0])
                    z_ini_reg = float(self.data.qpos[2])

                if k >= idx_inicio_regime:
                    pot_mec_soma += abs(tau_l * w_l) + abs(tau_r * w_r)
                    vel_reg_soma += float(np.linalg.norm(self.data.qvel[0:3]))
                    n_reg += 1

                if renderizar and viewer is not None:
                    if not viewer.is_running():
                        break
                    if k % 10 == 0:
                        with viewer.lock():
                            viewer.cam.lookat[:] = self.data.xpos[self.torso_bid]
                        viewer.sync()
                        alvo = (10.0 * dt) / self.cfg.vel_video
                        rest = alvo - (time.perf_counter() - t_quadro_ref)
                        if rest > 0.0:
                            time.sleep(rest)
                        t_quadro_ref = time.perf_counter()
        finally:
            if viewer is not None:
                viewer.close()

        if not estavel or n_reg == 0 or z_ini_reg is None:
            return {"estavel": False}

        dt_reg = n_reg * dt
        dx_reg = float(self.data.qpos[0]) - x_ini_reg
        dz_reg = float(self.data.qpos[2]) - z_ini_reg
        v_z_med = dz_reg / dt_reg
        v_med = vel_reg_soma / n_reg
        gamma_deg = float(np.rad2deg(np.arctan2(dz_reg, max(abs(dx_reg), 1e-6))))
        pot_mec_med = pot_mec_soma / n_reg

        return {
            "estavel": True,
            "freq_hz": freq_hz,
            "amp_pitch_deg": amp_pitch_deg,
            "fase_pitch_deg": fase_pitch_deg,
            "dz_total_m": float(self.data.qpos[2]) - self.cfg.altitude_inicial_m,
            "v_z_med": v_z_med,
            "v_med": v_med,
            "gamma_deg": gamma_deg,
            "max_flap_l_deg": max_flap_l,
            "max_flap_r_deg": max_flap_r,
            "max_tau_crank_Nm": max_tau_crank,
            "max_erro_pino_mm": max_erro_pino_mm,
            "pot_mec_crank_W": pot_mec_med,
        }


def main():
    cfg = ConfigFlapeio()
    bancada = BancadaScotchYoke(cfg)

    if cfg.modo == "voo_livre":
        res = bancada.simular(
            freq_hz=cfg.freq_flap_hz,
            amp_pitch_deg=cfg.amp_pitch_asa_deg,
            fase_pitch_deg=cfg.fase_pitch_deg,
            offset_pitch_deg=cfg.offset_pitch_asa_deg,
            angle_cauda_deg=cfg.angle_cauda_deg,
            renderizar=True,
        )
        print("\n" + "=" * 72)
        print(f"RESULTADO DO ENSAIO SCOTCH YOKE (f = {cfg.freq_flap_hz:.2f} Hz)")
        print("=" * 72)
        if not res["estavel"]:
            print("Simulação instável (NaN / velocidade excessiva).")
        else:
            print(f"Δz total ({cfg.duracao_s:.1f} s)          : {res['dz_total_m']:+.2f} m")
            print(f"Velocidade média (regime)   : {res['v_med']:.2f} m/s")
            print(f"Razão de subida V_z         : {res['v_z_med']:+.2f} m/s")
            print(f"Ângulo de trajetória γ      : {res['gamma_deg']:+.2f}°")
            print(f"Excursão máx. asa E / D     : ±{res['max_flap_l_deg']:.2f}° / ±{res['max_flap_r_deg']:.2f}°")
            print(f"Folga máx. pino-rasgo       : {res['max_erro_pino_mm']:.3f} mm")
            print(f"Torque pico na manivela     : {res['max_tau_crank_Nm']:.3f} N·m")
            print(f"Potência mec. média (2x)    : {res['pot_mec_crank_W']:.2f} W")
        print("=" * 72)

    elif cfg.modo == "varredura":
        print("\n" + "=" * 106)
        print(f"VARREDURA SCOTCH YOKE | V_ini={cfg.vel_inicial_m_s:.2f} m/s | Cauda={cfg.angle_cauda_deg:+.1f}°")
        print("=" * 106)
        print(
            f"{'Freq(Hz)':>8} | {'Pitch(°)':>8} | {'Fase(°)':>7} | {'V_med':>6} | "
            f"{'Vz(m/s)':>7} | {'γ(°)':>6} | {'FlapE/D':>11} | {'ErroPino':>8} | {'τ_pk':>5} | {'P_mec':>6}"
        )
        print("-" * 106)
        for f in cfg.freqs_varredura_hz:
            for ap in cfg.amps_pitch_varredura_deg:
                fases = (0.0,) if ap == 0.0 else cfg.fases_varredura_deg
                for ph in fases:
                    r = bancada.simular(
                        freq_hz=f,
                        amp_pitch_deg=ap,
                        fase_pitch_deg=ph,
                        offset_pitch_deg=cfg.offset_pitch_asa_deg,
                        angle_cauda_deg=cfg.angle_cauda_deg,
                        renderizar=False,
                    )
                    if not r["estavel"]:
                        print(f"{f:8.2f} | {ap:8.1f} | {ph:+7.1f} | INSTÁVEL")
                    else:
                        print(
                            f"{f:8.2f} | {ap:8.1f} | {ph:+7.1f} | {r['v_med']:6.2f} | "
                            f"{r['v_z_med']:+7.2f} | {r['gamma_deg']:+6.2f} | "
                            f"{r['max_flap_l_deg']:4.1f}/{r['max_flap_r_deg']:4.1f}° | "
                            f"{r['max_erro_pino_mm']:6.3f}mm | {r['max_tau_crank_Nm']:5.2f} | {r['pot_mec_crank_W']:5.2f}W"
                        )
        print("=" * 106)
    else:
        raise ValueError(f"Modo inválido: '{cfg.modo}'. Use 'voo_livre' ou 'varredura'.")


if __name__ == "__main__":
    main()
