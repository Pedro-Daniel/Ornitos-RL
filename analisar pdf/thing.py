import re
from pathlib import Path
from pypdf import PdfReader

PASTA_SCRIPT = Path(__file__).resolve().parent
PDF_ENTRADA = PASTA_SCRIPT / "conversa_tcc_05122026.pdf"
TXT_SAIDA = PASTA_SCRIPT / "historico_limpo_tcc.txt"

MIN_LINHAS_BLOCO_CODIGO = 4  # Preserva snippets curtos (1 a 3 linhas) e apaga scripts longos

PADROES_CODIGO = re.compile(
    r"^(\s*(import |from |def |class |return |yield |raise |try:|except|finally:|"
    r"if |elif |else:|for |while |with |self\.|np\.|plt\.|mujoco\.|torch\.|gym\.|"
    r"print\(|assert |@dataclass|#include|const |void |float |int |"
    r"\\documentclass|\\usepackage|\\begin\{|\\end\{|\\section|\\subsection|"
    r"\\subsubsection|\\item|\\bibitem|\\hline|<mujoco|<worldbody|<body|<geom|<joint|<actuator)|"
    r".*[;{}]\s*$)"
)


def parece_codigo(linha: str) -> bool:
    s = linha.strip()
    if not s:
        return False
    if PADROES_CODIGO.match(s):
        return True
    simbolos = sum(s.count(c) for c in "=_[](){}<>\\|")
    if len(s) > 12 and (simbolos / len(s)) > 0.22:
        return True
    return False


if not PDF_ENTRADA.exists():
    pdfs_na_pasta = [p.name for p in PASTA_SCRIPT.glob("*.pdf")]
    raise FileNotFoundError(
        f"Arquivo não encontrado em: {PDF_ENTRADA}\n"
        f"PDFs encontrados nessa pasta: {pdfs_na_pasta}"
    )

reader = PdfReader(str(PDF_ENTRADA))
linhas_limpas = []
buffer_codigo = []
bloco_crase_ativo = False

for page in reader.pages:
    texto = page.extract_text() or ""
    for linha in texto.splitlines():
        if linha.strip().startswith("```"):
            bloco_crase_ativo = not bloco_crase_ativo
            continue

        if bloco_crase_ativo or parece_codigo(linha):
            buffer_codigo.append(linha)
        else:
            if len(buffer_codigo) < MIN_LINHAS_BLOCO_CODIGO:
                linhas_limpas.extend(buffer_codigo)
            buffer_codigo.clear()
            linhas_limpas.append(linha)

if len(buffer_codigo) < MIN_LINHAS_BLOCO_CODIGO:
    linhas_limpas.extend(buffer_codigo)

texto_final = re.sub(r"\n{3,}", "\n\n", "\n".join(linhas_limpas))

with open(TXT_SAIDA, "w", encoding="utf-8") as f:
    f.write(texto_final)

print(f"Concluído! Páginas lidas: {len(reader.pages)} -> Caracteres restantes: {len(texto_final):,}")
print(f"Arquivo salvo em: {TXT_SAIDA}")