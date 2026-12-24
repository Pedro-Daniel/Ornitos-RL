import re
from pathlib import Path
from datetime import datetime

# Caminho da pasta models e arquivo consolidado de saída
PASTA_MODELS = Path(r"C:\Users\pedro\Desktop\Ornitos\models")
TXT_SAIDA = Path(__file__).resolve().parent / "cronologia_modelos_tcc.txt"


def ler_texto_seguro(caminho: Path) -> str:
    """Lê arquivos de texto do Windows sem falhar por diferença de encoding."""
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return caminho.read_text(encoding=enc).strip()
        except UnicodeDecodeError:
            continue
    return caminho.read_text(encoding="utf-8", errors="replace").strip()


def extrair_max_steps(zips: list[Path]) -> str:
    """Identifica o maior número de steps entre os checkpoints .zip da pasta."""
    max_s = -1
    for z in zips:
        m = re.search(r"(\d+)_steps\.zip$", z.name)
        if m:
            max_s = max(max_s, int(m.group(1)))
    return f"{max_s:,} steps".replace(",", ".") if max_s >= 0 else "N/A"


def gerar_cronologia_experimentos():
    if not PASTA_MODELS.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {PASTA_MODELS}")

    experimentos = []

    for subpasta in PASTA_MODELS.iterdir():
        if not subpasta.is_dir():
            continue

        # Lista os .zip da pasta ordenados por data para pegar apenas um como referência
        zips = sorted(subpasta.glob("*.zip"), key=lambda p: p.stat().st_mtime)
        notas = sorted(subpasta.glob("notas_experimento*"))

        if not zips and not notas:
            continue

        if zips:
            zip_ref = zips[0]  # Primeiro checkpoint salvo na pasta (marco inicial do treino)
            ts = zip_ref.stat().st_mtime
            info_zip = (
                f"{zip_ref.name} | Total: {len(zips)} checkpoints | "
                f"Alcance máx.: {extrair_max_steps(zips)}"
            )
        else:
            ts = notas[0].stat().st_mtime
            info_zip = f"Sem arquivo .zip (data obtida via {notas[0].name})"

        if notas:
            blocos_notas = []
            for arq_nota in notas:
                conteudo = ler_texto_seguro(arq_nota)
                blocos_notas.append(f"--- Arquivo: {arq_nota.name} ---\n{conteudo}")
            texto_notas = "\n\n".join(blocos_notas)
        else:
            texto_notas = "[Nenhum arquivo 'notas_experimento*' encontrado nesta pasta]"

        experimentos.append({
            "timestamp": ts,
            "data_str": datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M"),
            "pasta": subpasta.name,
            "info_zip": info_zip,
            "notas": texto_notas,
        })

    # Ordena do experimento mais antigo para o mais recente
    experimentos.sort(key=lambda item: item["timestamp"])

    linhas_saida = []
    sep = "=" * 88
    sub = "-" * 88

    linhas_saida.append(sep)
    linhas_saida.append("LINHA DO TEMPO CRONOLÓGICA DOS EXPERIMENTOS DE TREINAMENTO (TCC1)")
    linhas_saida.append(f"Total de modelos catalogados: {len(experimentos)}")
    linhas_saida.append(sep)
    linhas_saida.append("\nÍNDICE CRONOLÓGICO RESUMIDO:")

    for idx, exp in enumerate(experimentos, start=1):
        linhas_saida.append(f"  {idx:02d}. [{exp['data_str']}] {exp['pasta']}")

    linhas_saida.append(f"\n{sep}\n")

    for idx, exp in enumerate(experimentos, start=1):
        linhas_saida.append(f"[{idx:02d}/{len(experimentos):02d}] {exp['data_str']} — {exp['pasta']}")
        linhas_saida.append(f"Referência: {exp['info_zip']}")
        linhas_saida.append(sub)
        linhas_saida.append(exp["notas"])
        linhas_saida.append(f"\n{sep}\n")

    TXT_SAIDA.write_text("\n".join(linhas_saida), encoding="utf-8")
    print(f"Concluído! {len(experimentos)} experimentos ordenados em: {TXT_SAIDA}")


if __name__ == "__main__":
    gerar_cronologia_experimentos()