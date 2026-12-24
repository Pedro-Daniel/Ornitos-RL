import matplotlib.pyplot as plt
import matplotlib.patches as patches


def gerar_diagrama_str(c_ia_ms=7.63, c_ctrl_ms=0.047, periodo_ms=20.0, arquivo_saida="diagrama_str_esp32.png"):
    fig, (ax_arch, ax_time) = plt.subplots(
        2, 1, figsize=(11, 7.2), gridspec_kw={"height_ratios": [1.05, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PAINEL A: ARQUITETURA DE ESCALONAMENTO PARTICIONADO (DUAL-CORE)
    # =========================================================================
    ax_arch.set_xlim(0, 100)
    ax_arch.set_ylim(0, 42)
    ax_arch.axis("off")
    ax_arch.set_title(
        "A) Arquitetura de Tempo Real Particionada no ESP32 (FreeRTOS Dual-Core)",
        fontsize=11, fontweight="bold", loc="left", pad=6
    )

    # Core 0
    ax_arch.add_patch(patches.FancyBboxPatch(
        (2, 6), 34, 31, boxstyle="round,pad=0.6", facecolor="#EEF5FC", edgecolor="#2B6CB0", lw=1.5
    ))
    ax_arch.text(19, 34.5, "CORE 0 (PRO_CPU)", ha="center", va="center", fontweight="bold", fontsize=9.5, color="#1A365D")
    ax_arch.add_patch(patches.FancyBboxPatch(
        (4.5, 11), 29, 19, boxstyle="round,pad=0.4", facecolor="#3182CE", edgecolor="#1A365D", lw=1.2
    ))
    ax_arch.text(
        19, 20.5,
        f"TaskInferenciaIA\nPrioridade: 1 | T = {int(periodo_ms)} ms (50 Hz)\n"
        f"Normalização (540) + MLP (64×64×5)\nWCET medido: {c_ia_ms:.2f} ms",
        ha="center", va="center", color="white", fontsize=8.3, fontweight="bold"
    )

    # Memória Compartilhada
    ax_arch.add_patch(patches.FancyBboxPatch(
        (40, 15), 20, 12, boxstyle="round,pad=0.4", facecolor="#FEFCBF", edgecolor="#B7791F", lw=1.4
    ))
    ax_arch.text(
        50, 21,
        "Memória Compartilhada\ntarget_action[5]\n(volatile float)",
        ha="center", va="center", color="#744210", fontsize=8.2, fontweight="bold"
    )

    ax_arch.annotate("", xy=(39.5, 21), xytext=(34.2, 21), arrowprops=dict(arrowstyle="->", lw=1.6, color="#2D3748"))
    ax_arch.annotate("", xy=(65.8, 21), xytext=(60.5, 21), arrowprops=dict(arrowstyle="->", lw=1.6, color="#2D3748"))

    # Core 1
    ax_arch.add_patch(patches.FancyBboxPatch(
        (64, 6), 34, 31, boxstyle="round,pad=0.6", facecolor="#F0FFF4", edgecolor="#2F855A", lw=1.5
    ))
    ax_arch.text(81, 34.5, "CORE 1 (APP_CPU)", ha="center", va="center", fontweight="bold", fontsize=9.5, color="#22543D")
    ax_arch.add_patch(patches.FancyBboxPatch(
        (66.5, 15), 29, 15, boxstyle="round,pad=0.4", facecolor="#38A169", edgecolor="#22543D", lw=1.2
    ))
    ax_arch.text(
        81, 22.5,
        f"TaskControleSeguranca\nPrioridade: 2 | T = {int(periodo_ms)} ms (50 Hz)\n"
        f"Máquina de Estados + PWM Direto\nWCET medido: {c_ctrl_ms:.3f} ms (47 µs)",
        ha="center", va="center", color="white", fontsize=8.3, fontweight="bold"
    )
    ax_arch.add_patch(patches.FancyBboxPatch(
        (66.5, 8), 29, 4.8, boxstyle="round,pad=0.3", facecolor="#E2E8F0", edgecolor="#718096", lw=1.0
    ))
    ax_arch.text(
        81, 10.4,
        "loop(): vTaskDelay(portMAX_DELAY) [Suspenso]",
        ha="center", va="center", color="#4A5568", fontsize=7.6
    )

    # Periféricos Hardware PWM
    ax_arch.text(
        50, 2.0,
        "Periféricos Autônomos (Hardware): Timers LEDC 0 e 1 geram PWM dos 3 Servos (50 Hz) e 2 LEDs (5 kHz) sem uso de CPU",
        ha="center", va="center", fontsize=8.2, style="italic", color="#2D3748",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EDF2F7", edgecolor="#CBD5E0")
    )

    # =========================================================================
    # PAINEL B: DIAGRAMA TEMPORAL DE ESCALONAMENTO (GANTT / TIMING)
    # =========================================================================
    ax_time.set_xlim(-1.5, 43.5)
    ax_time.set_ylim(0.3, 3.8)
    ax_time.set_title(
        f"B) Diagrama Temporal de Escalonamento (2 Ciclos Consecutivos de {int(periodo_ms)} ms — vTaskDelayUntil)",
        fontsize=11, fontweight="bold", loc="left", pad=8
    )
    ax_time.set_xlabel("Tempo de Execução (ms)", fontsize=9.5, fontweight="bold")
    ax_time.set_yticks([1.0, 2.0, 3.0])
    ax_time.set_yticklabels([
        "Hardware PWM\n(Timers 0 e 1)",
        f"Core 1: Controle\n(Prio 2 | T={int(periodo_ms)} ms)",
        f"Core 0: IA (MLP)\n(Prio 1 | T={int(periodo_ms)} ms)"
    ], fontsize=8.8, fontweight="bold")
    ax_time.grid(axis="x", linestyle="--", alpha=0.45)

    for k in [0, 1]:
        t0 = k * periodo_ms
        td = (k + 1) * periodo_ms

        ax_time.barh(3.0, periodo_ms - c_ia_ms, left=t0 + c_ia_ms, height=0.42,
                     color="#E2E8F0", edgecolor="#A0AEC0", hatch="//",
                     label="Bloqueado / Folga (Slack)" if k == 0 else "")
        ax_time.barh(2.0, periodo_ms - c_ctrl_ms, left=t0 + c_ctrl_ms, height=0.42,
                     color="#E2E8F0", edgecolor="#A0AEC0", hatch="//")

        ax_time.barh(3.0, c_ia_ms, left=t0, height=0.42,
                     color="#3182CE", edgecolor="#1A365D",
                     label=f"Execução IA ({c_ia_ms:.2f} ms)" if k == 0 else "")
        ax_time.barh(2.0, max(c_ctrl_ms, 0.35), left=t0, height=0.42,
                     color="#38A169", edgecolor="#22543D",
                     label=f"Execução Controle ({c_ctrl_ms:.2f} ms)" if k == 0 else "")

        ax_time.barh(1.0, periodo_ms, left=t0, height=0.32,
                     color="#D69E2E", edgecolor="#975A16", alpha=0.85,
                     label="Geração PWM em Hardware (Zero CPU)" if k == 0 else "")

        ax_time.axvline(t0, color="#2B6CB0", linestyle=":", lw=1.2)
        ax_time.annotate(
            f"Ativação r_{k}\n(t={int(t0)} ms)", xy=(t0, 3.30), xytext=(t0 + 0.4, 3.55),
            arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=1.3),
            fontsize=7.8, fontweight="bold", color="#1A365D"
        )

        ax_time.axvline(td, color="#C53030", linestyle="--", lw=1.3)
        ax_time.annotate(
            f"Deadline D_{k}\n(t={int(td)} ms)", xy=(td, 2.65), xytext=(td - 5.2, 2.52),
            arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.3),
            fontsize=7.8, fontweight="bold", color="#9B2C2C"
        )

        folga_ia = periodo_ms - c_ia_ms
        ax_time.text(
            t0 + c_ia_ms + folga_ia / 2, 3.0,
            f"Folga (Slack): {folga_ia:.2f} ms ({folga_ia / periodo_ms * 100:.1f}%)",
            ha="center", va="center", fontsize=8.0, color="#2D3748", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
        )

    ax_time.legend(loc="lower right", fontsize=8.0, framealpha=0.95, ncol=2)
    plt.tight_layout()
    plt.savefig(arquivo_saida, dpi=300)
    print(f"Figura salva em: {arquivo_saida}")


if __name__ == "__main__":
    TEMPO_INFERENCIA_MS = 7.63  # WCET medido no Core 0 (7627 us)
    gerar_diagrama_str(c_ia_ms=TEMPO_INFERENCIA_MS, c_ctrl_ms=0.047)